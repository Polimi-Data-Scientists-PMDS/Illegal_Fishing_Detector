"""Bivi: dove le navi con la stessa posizione e la stessa direzione si dividono in due strade?
Quanto pesano sull'errore della previsione, e si puo' indovinare il ramo?

Nessuna rete. Dati di training (sequenze 300 s della v3, come regola_corrente.py) e di validazione.
Per ogni punto di una nave in movimento (SOG >= 2 nodi, anche nell'ora dopo) si guarda dove la nave
e' H passi dopo (H = 6: 30 min, H = 12: 1 h), nel riferimento della sua rotta:
    phi = angolo fra la COG di adesso e la direzione del punto H passi dopo
    u   = spostamento (lungo la rotta, di traverso) / (SOG * tempo vero)
Esempio: nave a 10 nodi verso nord; dopo un'ora e' 15 km a nord e 5 km a est: phi = +18 gradi,
u = (0,81, 0,27).

Gruppi = casella (0,05 gradi) x settore di direzione (16 da 22,5 gradi). In ogni gruppo con almeno
N_MIN punti si cercano due rami: la divisione migliore dei phi in due (2-medie esatta in una
dimensione). E' un bivio se i due rami sono lontani almeno GAP_MIN gradi, ben separati (distanza
delle medie >= SEP_MIN volte la dispersione dentro i rami) e il ramo piu' piccolo ha almeno il 15%
dei punti (e almeno 10).

Previsioni confrontate sui punti di validazione (stessa regola: posizione = SOG * tempo * u medio,
girato sulla COG):
    va dritta        u = (1, 0)
    media            u medio del gruppo (come fa oggi la tabella: la via di mezzo)
    ramo piu' comune u medio del ramo con piu' punti
    ramo giusto      u medio del ramo che la nave ha preso davvero (limite: indovinare sempre)
    ramo da arrivo   ramo piu' comune fra le navi del gruppo arrivate dalla stessa direzione
                     (direzione dello spostamento dei 30 minuti prima, rispetto alla COG di adesso)
    ramo da cella    ramo piu' comune fra le navi del gruppo che 30 minuti prima erano nella stessa
                     casella da 0,05 gradi
    ramo da velocita ramo piu' comune fra le navi del gruppo con velocita' simile

    python biforcazioni.py [--max-finestre N]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
V3 = REPO / "training" / "checkpoints" / "300s_v3"
NODO = 1852.0 / 3600.0
PASSATO = 6                       # 30 minuti prima: da dove arriva
N_MIN, GAP_MIN, SEP_MIN, PESO_MIN, MIN_RAMO = 40, 20.0, 4.0, 0.15, 10
CAMPI = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
BIN_ARRIVO = np.array([-45.0, -15.0, 15.0, 45.0])     # gradi: 5 classi di direzione di arrivo
BIN_SOG = np.array([8.0, 12.0, 16.0])                 # nodi: 4 classi di velocita'


def carica(percorso, n_max, rng):
    conf = json.loads((V3 / "config.json").read_text())
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    d = np.load(percorso)
    x, m = d["x"], d["mask"] > 0
    if n_max and len(x) > n_max:
        i = np.sort(rng.choice(len(x), n_max, replace=False))
        x, m = x[i], m[i]
    raw = {f: x[..., fo.index(f)].astype(np.float64) * stats[f]["std"] + stats[f]["mean"] for f in CAMPI}
    return raw, m


def angolo(a):
    return (a + 180.0) % 360.0 - 180.0


def campioni(raw, m, H):
    T = m.shape[1]
    pezzi = []
    for t0 in range(PASSATO, T - H):
        ok = m[:, t0 - PASSATO:t0 + H + 1].all(1)
        sog0 = raw["SOG"][:, t0]
        ok &= (sog0 >= 2.0) & (np.median(raw["SOG"][:, t0:t0 + H + 1], 1) >= 2.0)
        Ts = raw["delta_t"][:, t0 + 1:t0 + H + 1].sum(1)
        ok &= (Ts > 0.8 * H * 300) & (Ts < 1.25 * H * 300)
        i = np.flatnonzero(ok)
        c = np.arctan2(raw["COG_sin"][i, t0], raw["COG_cos"][i, t0])
        N, E = raw["dN"][i, t0 + 1:t0 + H + 1].sum(1), raw["dE"][i, t0 + 1:t0 + H + 1].sum(1)
        pN, pE = raw["dN"][i, t0 - PASSATO + 1:t0 + 1].sum(1), raw["dE"][i, t0 - PASSATO + 1:t0 + 1].sum(1)
        L = sog0[i] * NODO * Ts[i]
        pezzi.append({
            "lat": raw["Latitude"][i, t0], "lon": raw["Longitude"][i, t0],
            "lat_p": raw["Latitude"][i, t0 - PASSATO], "lon_p": raw["Longitude"][i, t0 - PASSATO],
            "cog": c, "sog": sog0[i], "L": L, "N": N, "E": E,
            "along": (N * np.cos(c) + E * np.sin(c)) / L, "cross": (-N * np.sin(c) + E * np.cos(c)) / L,
            "arr": angolo(np.degrees(np.arctan2(pE, pN) - c))})
    return {k: np.concatenate([p[k] for p in pezzi]) for k in pezzi[0]}


def chiave_cella(lat, lon, passo):
    return (np.floor(lat / passo).astype(np.int64) + 100000) * 1000000 + np.floor(lon / passo).astype(np.int64) + 100000


def chiave_gruppo(c, passo, S=16):
    sett = (np.floor(np.mod(c["cog"], 2 * np.pi) / (2 * np.pi / S)).astype(np.int64)) % S
    return chiave_cella(c["lat"], c["lon"], passo) * S + sett


def due_rami(phi):
    """Divisione migliore di phi in due (2-medie esatta in 1D, ramo piccolo >= PESO_MIN)."""
    s = np.sort(phi)
    n = len(s)
    k = np.arange(1, n)
    cs, cs2 = np.cumsum(s), np.cumsum(s * s)
    sl, sr = cs[:-1], cs[-1] - cs[:-1]
    w = (cs2[:-1] - sl ** 2 / k) + ((cs2[-1] - cs2[:-1]) - sr ** 2 / (n - k))
    lecito = (np.minimum(k, n - k) >= max(PESO_MIN * n, MIN_RAMO))
    if not lecito.any():
        return None
    w = np.where(lecito, w, np.inf)
    j = int(np.argmin(w))
    m1, m2 = sl[j] / k[j], sr[j] / (n - k[j])
    disp = np.sqrt(max(w[j], 1e-9) / n)
    return {"taglio": 0.5 * (s[j] + s[j + 1]), "m1": m1, "m2": m2, "gap": m2 - m1, "sep": (m2 - m1) / disp,
            "p1": k[j] / n}


def costruisci(tr, passo):
    g = chiave_gruppo(tr, passo)
    phi = np.degrees(np.arctan2(tr["cross"], tr["along"]))
    ordine = np.argsort(g, kind="stable")
    gs = g[ordine]
    u, inizio, conta = np.unique(gs, return_index=True, return_counts=True)
    tab = {}
    for chiave, a, n in zip(u, inizio, conta):
        if n < N_MIN:
            continue
        idx = ordine[a:a + n]
        voce = {"n": int(n), "u": (tr["along"][idx].mean(), tr["cross"][idx].mean()), "bivio": False}
        r = due_rami(phi[idx])
        if r is not None and r["gap"] >= GAP_MIN and r["sep"] >= SEP_MIN:
            ramo = (phi[idx] > r["taglio"]).astype(int)
            voce.update(bivio=True, rami=r, ramo_u=[(tr["along"][idx][ramo == b].mean(), tr["cross"][idx][ramo == b].mean())
                                                    for b in (0, 1)],
                        comune=int(ramo.mean() > 0.5))
            # ramo piu' comune per direzione di arrivo, casella di 30 minuti prima, velocita'
            for nome, cl in (("arrivo", np.digitize(tr["arr"][idx], BIN_ARRIVO)),
                             ("cella", chiave_cella(tr["lat_p"][idx], tr["lon_p"][idx], 0.05)),
                             ("velocita", np.digitize(tr["sog"][idx], BIN_SOG))):
                d = {}
                for v in np.unique(cl):
                    sel = cl == v
                    if sel.sum() >= 5:
                        d[int(v)] = int(ramo[sel].mean() > 0.5)
                voce[nome] = d
        tab[int(chiave)] = voce
    return tab


def valuta(tab, va, passo):
    g = chiave_gruppo(va, passo)
    phi = np.degrees(np.arctan2(va["cross"], va["along"]))
    cl = {"arrivo": np.digitize(va["arr"], BIN_ARRIVO), "cella": chiave_cella(va["lat_p"], va["lon_p"], 0.05),
          "velocita": np.digitize(va["sog"], BIN_SOG)}
    nomi = ["va dritta", "media", "ramo piu' comune", "ramo giusto", "ramo da arrivo", "ramo da cella", "ramo da velocita"]
    U = {k: np.full((len(g), 2), np.nan) for k in nomi}
    nel, biv, giusto = np.zeros(len(g), bool), np.zeros(len(g), bool), np.full(len(g), -1)
    scelto = {k: np.full(len(g), -1) for k in ("ramo piu' comune", "ramo da arrivo", "ramo da cella", "ramo da velocita")}
    for i, k in enumerate(g):
        v = tab.get(int(k))
        U["va dritta"][i] = (1.0, 0.0)
        if v is None:
            for n in nomi[1:]:
                U[n][i] = (1.0, 0.0)
            continue
        nel[i] = True
        for n in nomi[1:]:
            U[n][i] = v["u"]
        if not v["bivio"]:
            continue
        biv[i] = True
        giusto[i] = int(phi[i] > v["rami"]["taglio"])
        U["ramo giusto"][i] = v["ramo_u"][giusto[i]]
        b = v["comune"]
        scelto["ramo piu' comune"][i] = b
        U["ramo piu' comune"][i] = v["ramo_u"][b]
        for n, cn in (("ramo da arrivo", "arrivo"), ("ramo da cella", "cella"), ("ramo da velocita", "velocita")):
            bb = v[cn].get(int(cl[cn][i]), b)
            scelto[n][i] = bb
            U[n][i] = v["ramo_u"][bb]
    c, L = va["cog"], va["L"]
    err = {}
    for n in nomi:
        a, x = U[n][:, 0] * L, U[n][:, 1] * L
        pN, pE = a * np.cos(c) - x * np.sin(c), a * np.sin(c) + x * np.cos(c)
        err[n] = np.hypot(pN - va["N"], pE - va["E"])
    return err, nel, biv, giusto, scelto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-finestre", type=int, default=0, help="0 = tutte")
    ap.add_argument("--passi", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--out", default=str(QUI / "biforcazioni.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    t0 = time.time()
    raw_tr, m_tr = carica(V3 / "sequences.npz", args.max_finestre, rng)
    raw_va, m_va = carica(V3 / "sequences_validation.npz", args.max_finestre // 4 if args.max_finestre else 0, rng)
    print(f"finestre: training {len(m_tr):,}, validazione {len(m_va):,} ({time.time() - t0:.0f} s)", flush=True)
    ris = {}
    for H in (6, 12):
        tr, va = campioni(raw_tr, m_tr, H), campioni(raw_va, m_va, H)
        print(f"\n=== {H} passi ({H * 5} min): punti in movimento training {len(tr['L']):,}, validazione {len(va['L']):,}",
              flush=True)
        for passo in args.passi:
            tc = time.time()
            tab = costruisci(tr, passo)
            biv_tab = {k: v for k, v in tab.items() if v["bivio"]}
            n_tr_biv = sum(v["n"] for v in biv_tab.values())
            err, nel, biv, giusto, scelto = valuta(tab, va, passo)
            print(f"-- caselle {passo} gradi x 16 direzioni: {len(tab):,} gruppi con >= {N_MIN} punti, "
                  f"{len(biv_tab):,} bivi ({len(biv_tab) / max(len(tab), 1):.1%}); punti di training nei bivi "
                  f"{n_tr_biv / len(tr['L']):.1%} ({time.time() - tc:.0f} s)", flush=True)
            print(f"   validazione: nei gruppi {nel.mean():.1%} dei punti, nei bivi {biv.mean():.1%}; "
                  f"errore 'media' dei punti nei bivi = {err['media'][biv].sum() / err['media'][nel].sum():.1%} "
                  f"dell'errore totale nei gruppi", flush=True)
            r = {"gruppi": len(tab), "bivi": len(biv_tab), "quota_training_bivi": n_tr_biv / len(tr["L"]),
                 "quota_val_gruppi": float(nel.mean()), "quota_val_bivi": float(biv.mean()), "errori": {}}
            print(f"   {'previsione':18s} {'bivi: mediana':>14s} {'media':>8s} {'p90':>8s} | {'tutti: mediana':>15s} {'media':>8s}"
                  f" | ramo indovinato", flush=True)
            for n, e in err.items():
                acc = ""
                if n in scelto:
                    acc = f"{np.mean(scelto[n][biv] == giusto[biv]):.0%}"
                elif n == "ramo giusto":
                    acc = "100%"
                q = {"bivi_mediana": float(np.median(e[biv])) if biv.any() else None,
                     "bivi_media": float(e[biv].mean()) if biv.any() else None,
                     "bivi_p90": float(np.percentile(e[biv], 90)) if biv.any() else None,
                     "tutti_mediana": float(np.median(e[nel])), "tutti_media": float(e[nel].mean()), "indovinato": acc}
                r["errori"][n] = q
                print(f"   {n:18s} {q['bivi_mediana'] or 0:12.0f} m {q['bivi_media'] or 0:6.0f} m {q['bivi_p90'] or 0:6.0f} m | "
                      f"{q['tutti_mediana']:13.0f} m {q['tutti_media']:6.0f} m | {acc}", flush=True)
            if passo == args.passi[0]:
                top = sorted(biv_tab.items(), key=lambda kv: -kv[1]["n"])[:12]
                r["piu_grandi"] = []
                print("   bivi piu' grandi (centro della casella, direzione, rami in gradi e quota del primo):", flush=True)
                for k, v in top:
                    sett, cella = k % 16, k // 16
                    iy, ix = cella // 1000000 - 100000, cella % 1000000 - 100000
                    lat, lon = (iy + 0.5) * passo, (ix + 0.5) * passo
                    rr = v["rami"]
                    r["piu_grandi"].append({"lat": lat, "lon": lon, "direzione": sett * 22.5 + 11.25, "n": v["n"],
                                            "ramo1": rr["m1"], "ramo2": rr["m2"], "quota1": rr["p1"]})
                    print(f"     {lat:.3f} N {lon:.3f} E, rotta ~{sett * 22.5 + 11.25:5.1f} gradi, {v['n']:5d} punti: "
                          f"{rr['m1']:+6.1f} ({rr['p1']:.0%}) / {rr['m2']:+6.1f} ({1 - rr['p1']:.0%})", flush=True)
            ris[f"H{H}_{passo}"] = r
    Path(args.out).write_text(json.dumps(ris, indent=1))
    print(f"\nfatto in {time.time() - t0:.0f} s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
