"""Bivi (resoconto §10.13) con i campi AIS in piu': il tipo di nave, la destinazione, il ROT... dicono
quale ramo prendera' la nave?

Stessa misura di storico_8_9_novembre/biforcazioni.py (stessi gruppi casella x direzione, stessi bivi,
stesse previsioni), con piu' modi di scegliere il ramo. Per ogni chiave: fra le navi di training del
bivio con lo stesso valore della chiave (almeno 5), il ramo piu' comune; altrimenti il ramo piu'
comune del bivio.
  tipo, categoria         tipo di nave (Cargo, Fishing, ...) e la sua categoria (sequenze_extra.py)
  lunghezza, pescaggio    a fasce
  destinazione            testo della destinazione al punto di partenza
  rot, prua               ROT e prua meno COG al punto di partenza, a fasce (la nave sta gia' girando?)
  stato                   stato di navigazione al punto di partenza
  dest>tipo               destinazione se c'e' (con almeno 5 navi), altrimenti tipo
  tipo+dest, rot+prua     combinazioni

  python esperimenti/bivi_campi.py [--passi 0.05 0.1]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
REPO = QUI.parent
sys.path.insert(0, str(QUI / "storico_8_9_novembre"))
import biforcazioni as bf  # noqa: E402

EXTRA = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"
FASCE = {"lunghezza": [15, 30, 60, 100, 150, 200, 250], "pescaggio": [3, 5, 7, 9, 11, 13],
         "rot": [-10, -3, -0.5, 0.5, 3, 10], "prua": [-15, -5, -1.5, 1.5, 5, 15]}
MIN_VOTI = 5


def campioni(raw, m, H, ex):
    """Come bf.campioni, piu' l'indice della sequenza e i campi in piu' al punto di partenza."""
    T = m.shape[1]
    pezzi = []
    for t0 in range(bf.PASSATO, T - H):
        ok = m[:, t0 - bf.PASSATO:t0 + H + 1].all(1)
        sog0 = raw["SOG"][:, t0]
        ok &= (sog0 >= 2.0) & (np.median(raw["SOG"][:, t0:t0 + H + 1], 1) >= 2.0)
        Ts = raw["delta_t"][:, t0 + 1:t0 + H + 1].sum(1)
        ok &= (Ts > 0.8 * H * 300) & (Ts < 1.25 * H * 300)
        i = np.flatnonzero(ok)
        c = np.arctan2(raw["COG_sin"][i, t0], raw["COG_cos"][i, t0])
        N, E = raw["dN"][i, t0 + 1:t0 + H + 1].sum(1), raw["dE"][i, t0 + 1:t0 + H + 1].sum(1)
        pN, pE = raw["dN"][i, t0 - bf.PASSATO + 1:t0 + 1].sum(1), raw["dE"][i, t0 - bf.PASSATO + 1:t0 + 1].sum(1)
        L = sog0[i] * bf.NODO * Ts[i]
        prua = ex["prua"][i, t0]
        pezzi.append({
            "lat": raw["Latitude"][i, t0], "lon": raw["Longitude"][i, t0],
            "lat_p": raw["Latitude"][i, t0 - bf.PASSATO], "lon_p": raw["Longitude"][i, t0 - bf.PASSATO],
            "cog": c, "sog": sog0[i], "L": L, "N": N, "E": E,
            "along": (N * np.cos(c) + E * np.sin(c)) / L, "cross": (-N * np.sin(c) + E * np.cos(c)) / L,
            "arr": bf.angolo(np.degrees(np.arctan2(pE, pN) - c)),
            "tipo": ex["tipo"][i], "categoria": ex["categoria"][i], "lunghezza": ex["lunghezza"][i],
            "pescaggio": ex["pescaggio"][i, t0], "destinazione": ex["destinazione"][i, t0],
            "rot": ex["rot"][i, t0], "prua": bf.angolo(prua - np.degrees(c)), "stato": ex["stato"][i, t0]})
    return {k: np.concatenate([p[k] for p in pezzi]) for k in pezzi[0]}


def classi(c):
    """Valore della chiave per ogni punto (intero; -9 = non noto)."""
    def fascia(v, nome):
        return np.where(np.isfinite(v), np.digitize(np.nan_to_num(v), FASCE[nome]), -9)
    k = {"arrivo": np.digitize(c["arr"], bf.BIN_ARRIVO), "cella": bf.chiave_cella(c["lat_p"], c["lon_p"], 0.05),
         "velocita": np.digitize(c["sog"], bf.BIN_SOG),
         "tipo": np.where(c["tipo"] >= 0, c["tipo"], -9), "categoria": c["categoria"].astype(np.int64),
         "lunghezza": fascia(c["lunghezza"], "lunghezza"), "pescaggio": fascia(c["pescaggio"], "pescaggio"),
         "destinazione": np.where(c["destinazione"] >= 0, c["destinazione"], -9),
         "rot": fascia(c["rot"], "rot"), "prua": fascia(c["prua"], "prua"),
         "stato": np.where(c["stato"] >= 0, c["stato"], -9)}
    k = {n: v.astype(np.int64) for n, v in k.items()}
    k["tipo+dest"] = k["tipo"] * 1_000_000 + k["destinazione"]
    k["rot+prua"] = k["rot"] * 100 + k["prua"]
    k["tipo+lunghezza"] = k["tipo"] * 100 + k["lunghezza"]
    return k


CHIAVI = ["arrivo", "cella", "velocita", "tipo", "categoria", "lunghezza", "pescaggio", "destinazione",
          "rot", "prua", "stato", "tipo+dest", "rot+prua", "tipo+lunghezza"]


def costruisci(tr, ktr, passo):
    g = bf.chiave_gruppo(tr, passo)
    phi = np.degrees(np.arctan2(tr["cross"], tr["along"]))
    ordine = np.argsort(g, kind="stable")
    u, inizio, conta = np.unique(g[ordine], return_index=True, return_counts=True)
    tab = {}
    for chiave, a, n in zip(u, inizio, conta):
        if n < bf.N_MIN:
            continue
        idx = ordine[a:a + n]
        voce = {"n": int(n), "u": (tr["along"][idx].mean(), tr["cross"][idx].mean()), "bivio": False}
        r = bf.due_rami(phi[idx])
        if r is not None and r["gap"] >= bf.GAP_MIN and r["sep"] >= bf.SEP_MIN:
            ramo = (phi[idx] > r["taglio"]).astype(int)
            voce.update(bivio=True, rami=r, comune=int(ramo.mean() > 0.5),
                        ramo_u=[(tr["along"][idx][ramo == b].mean(), tr["cross"][idx][ramo == b].mean()) for b in (0, 1)])
            for nome in CHIAVI:
                cl = ktr[nome][idx]
                v, inv = np.unique(cl, return_inverse=True)
                nn = np.bincount(inv)
                quota = np.bincount(inv, ramo) / nn
                voce[nome] = {int(a): int(q > 0.5) for a, q, c in zip(v, quota, nn) if c >= MIN_VOTI and a != -9}
        tab[int(chiave)] = voce
    return tab


def valuta(tab, va, kva, passo):
    g = bf.chiave_gruppo(va, passo)
    phi = np.degrees(np.arctan2(va["cross"], va["along"]))
    nomi = ["va dritta", "media", "ramo piu' comune", "ramo giusto"] + [f"ramo da {c}" for c in CHIAVI] + ["ramo da dest>tipo"]
    U = {k: np.tile([1.0, 0.0], (len(g), 1)) for k in nomi}
    nel, biv, giusto = np.zeros(len(g), bool), np.zeros(len(g), bool), np.full(len(g), -1)
    scelto = {k: np.full(len(g), -1) for k in nomi[2:] if k != "ramo giusto"}
    coperto = {k: np.zeros(len(g), bool) for k in scelto}
    for i, k in enumerate(g):
        v = tab.get(int(k))
        if v is None:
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
        for c in CHIAVI:
            d = v[c].get(int(kva[c][i]))
            coperto[f"ramo da {c}"][i] = d is not None
            bb = b if d is None else d
            scelto[f"ramo da {c}"][i] = bb
            U[f"ramo da {c}"][i] = v["ramo_u"][bb]
        d = v["destinazione"].get(int(kva["destinazione"][i]))
        if d is None:
            d = v["tipo"].get(int(kva["tipo"][i]))
        coperto["ramo da dest>tipo"][i] = d is not None
        bb = b if d is None else d
        scelto["ramo da dest>tipo"][i] = bb
        U["ramo da dest>tipo"][i] = v["ramo_u"][bb]
    c, L = va["cog"], va["L"]
    err = {}
    for n in nomi:
        a, x = U[n][:, 0] * L, U[n][:, 1] * L
        pN, pE = a * np.cos(c) - x * np.sin(c), a * np.sin(c) + x * np.cos(c)
        err[n] = np.hypot(pN - va["N"], pE - va["E"])
    return err, nel, biv, giusto, scelto, coperto


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passi", type=float, nargs="+", default=[0.05, 0.1])
    ap.add_argument("--out", default=str(QUI / "risultati" / "bivi_campi.json"))
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    raw_tr, m_tr = bf.carica(bf.V3 / "sequences.npz", 0, rng)
    raw_va, m_va = bf.carica(bf.V3 / "sequences_validation.npz", 0, rng)
    ex_tr = dict(np.load(EXTRA / "sequenze_extra_training.npz"))
    ex_va = dict(np.load(EXTRA / "sequenze_extra_validation.npz"))
    assert len(ex_tr["tipo"]) == len(m_tr) and len(ex_va["tipo"]) == len(m_va)
    print(f"finestre: training {len(m_tr):,}, validazione {len(m_va):,} ({time.time() - t0:.0f} s)", flush=True)
    ris = {}
    for H in (6, 12):
        tr, va = campioni(raw_tr, m_tr, H, ex_tr), campioni(raw_va, m_va, H, ex_va)
        ktr, kva = classi(tr), classi(va)
        print(f"\n=== {H} passi ({H * 5} min): punti in movimento training {len(tr['L']):,}, validazione {len(va['L']):,}",
              flush=True)
        for passo in args.passi:
            tab = costruisci(tr, ktr, passo)
            err, nel, biv, giusto, scelto, coperto = valuta(tab, va, kva, passo)
            nb = sum(v["bivio"] for v in tab.values())
            print(f"-- caselle {passo} gradi: {len(tab):,} gruppi, {nb:,} bivi; validazione nei bivi {biv.mean():.1%}, "
                  f"errore 'media' nei bivi = {err['media'][biv].sum() / err['media'][nel].sum():.1%} del totale", flush=True)
            print(f"   {'previsione':24s} {'bivi: mediana':>13s} {'media':>8s} | {'tutti: media':>12s} | ramo indovinato "
                  f"(dove la chiave ha voti)", flush=True)
            r = {"gruppi": len(tab), "bivi": int(nb), "quota_val_bivi": float(biv.mean()), "errori": {}}
            for n, e in err.items():
                acc = cop = None
                if n in scelto:
                    acc = float(np.mean(scelto[n][biv] == giusto[biv]))
                    cop = float(coperto[n][biv].mean()) if n != "ramo piu' comune" else 1.0
                    sel = biv & coperto[n]
                    acc_cop = float(np.mean(scelto[n][sel] == giusto[sel])) if sel.any() else None
                elif n == "ramo giusto":
                    acc, cop, acc_cop = 1.0, 1.0, 1.0
                else:
                    acc_cop = None
                q = {"bivi_mediana": float(np.median(e[biv])), "bivi_media": float(e[biv].mean()),
                     "tutti_media": float(e[nel].mean()), "indovinato": acc, "coperti": cop, "indovinato_coperti": acc_cop}
                r["errori"][n] = q
                extra = "" if acc is None else (f"{acc:.1%}" + ("" if cop in (None, 1.0) else
                                                                f"  (coperti {cop:.0%}: {acc_cop:.1%})"))
                print(f"   {n:24s} {q['bivi_mediana']:11.0f} m {q['bivi_media']:6.0f} m | {q['tutti_media']:10.0f} m | {extra}",
                      flush=True)
            ris[f"H{H}_{passo}"] = r
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(ris, indent=1))
    print(f"\nfatto in {time.time() - t0:.0f} s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
