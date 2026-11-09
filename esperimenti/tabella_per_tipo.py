"""Tabella corrente per tipo di nave: aiuta la previsione rispetto alla tabella unica della v9c?

La tabella corrente (resoconto §10.8–10.9) dice di quanto gira in media una nave in una casella
(0,02 / 0,05 / 0,1 gradi) andando in una direzione (32 settori). Qui la stessa tabella si costruisce
separata per gruppo di navi (per esempio: pescherecci, merci e cisterne, passeggeri, altre); dove la
casella del gruppo non ha abbastanza punti si usa la tabella unica.

Previsione senza rete, come la base della v9c con fiducia 1 (esperimento_v9.py, VRNNCellCorrente):
a ogni passo la nave gira dello spostamento medio della casella (pesato per la velocita': niente
sotto 1 nodo, tutto sopra 2), cambia la COG del giro medio della COG e avanza di SOG * tempo vero.

Prova: sequenze di validazione della v3, partenze ai punti 10 e 19, navi in movimento (SOG >= 2 alla
partenza e mediana >= 2 nell'ora dopo), errori a 6 e 12 passi; anche per categoria di nave.

  python esperimenti/tabella_per_tipo.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
REPO = QUI.parent
sys.path.insert(0, str(QUI / "storico_8_9_novembre"))
import regola_corrente as rc  # noqa: E402

EXTRA = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"
TAB_V9C = REPO / "training" / "checkpoints" / "300s_v9c_36" / "tabella_corrente.npz"
PAR = {"settori": 32, "griglie": [0.02, 0.05, 0.1], "k_attenua": 10.0, "n_min": 5,
       "sog_min": 1.0, "spostamento_min_m": 30.0, "sog_giro": [1.0, 2.0]}
CATEGORIE = ["sconosciuto", "pesca", "merci", "cisterna", "passeggeri", "diporto", "servizio", "altro"]
# gruppi: categoria -> gruppo
GRUPPI = {
    "4 gruppi": {"nomi": ["altre", "pesca", "merci e cisterne", "passeggeri"],
                 "di": {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 0, 6: 0, 7: 0}},
    "8 categorie": {"nomi": CATEGORIE, "di": {i: i for i in range(8)}},
    "pesca o no": {"nomi": ["altre", "pesca"], "di": {i: int(i == 1) for i in range(8)}},
    # dopo la v10 (§10.20): tabella per gruppo solo dove aiuta, per gli altri gruppi ("escluse") la tabella unica
    "solo merci, cisterne e passeggeri": {"nomi": ["altre", "pesca", "merci e cisterne", "passeggeri"],
                                          "di": {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 0, 6: 0, 7: 0}, "escluse": [0, 1]},
    "solo merci, cisterne, passeggeri e diporto": {"nomi": ["altre", "merci e cisterne", "passeggeri", "diporto"],
                                                   "di": {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 3, 6: 0, 7: 0},
                                                   "escluse": [0]},
}


def togli_gruppi(tab, escluse):
    """Toglie dalla tabella per gruppo le chiavi dei gruppi esclusi: per loro si passa alla tabella unica."""
    livelli = []
    for lv in tab["livelli"]:
        tieni = ~np.isin(lv["chiavi"] % 16, escluse)
        livelli.append({k: (v[tieni] if k != "passo" else v) for k, v in lv.items()})
    return {"S": tab["S"], "livelli": livelli}


FASCE_LUNGHEZZA = [30.0, 120.0]          # piccole / medie / grandi (non note: con le medie)


def dati_training():
    conf = json.loads((rc.V3 / "config.json").read_text())
    stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos")
    return rc.carica_raw(rc.V3 / "sequences.npz", fo, stats, campi)


def costruisci(raw, m, gruppo_seq, par=PAR):
    """Come esperimento_v9.costruisci_tabella, con il gruppo nella chiave (gruppo_seq: (N,) o None)."""
    ok = m[:, :-1] & m[:, 1:]
    g = lambda f, a, b: raw[f][:, a:b][ok]
    lat, lon, sog = g("Latitude", 0, -1), g("Longitude", 0, -1), g("SOG", 0, -1)
    cog = np.arctan2(g("COG_sin", 0, -1), g("COG_cos", 0, -1))
    cog1 = np.arctan2(g("COG_sin", 1, None), g("COG_cos", 1, None))
    dn, de = g("dN", 1, None), g("dE", 1, None)
    grp = (np.zeros(ok.shape, np.int64) if gruppo_seq is None
           else np.repeat(gruppo_seq.astype(np.int64)[:, None], ok.shape[1], 1))[ok]
    t = (sog >= par["sog_min"]) & (np.hypot(dn, de) >= par["spostamento_min_m"])
    lat, lon, cog, cog1 = (a[t].astype(np.float64) for a in (lat, lon, cog, cog1))
    disp = np.arctan2(de[t], dn[t]).astype(np.float64)
    grp = grp[t]
    S = par["settori"]
    sett = rc.settore(cog, S)
    livelli = []
    for p in par["griglie"]:
        k = rc.chiavi(lat, lon, p, sett, S) * 16 + grp
        u, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        giro = {nome: np.arctan2(np.bincount(inv, np.sin(ang)), np.bincount(inv, np.cos(ang)))
                for nome, ang in (("sp", disp - cog), ("cog", cog1 - cog))}
        ok2 = n >= par["n_min"]
        a = n[ok2] / (n[ok2] + par["k_attenua"])
        livelli.append({"passo": p, "chiavi": u[ok2], "d": giro["sp"][ok2] * a, "dc": giro["cog"][ok2] * a,
                        "n": n[ok2]})
    return {"S": S, "livelli": livelli}


def verso_unica(gruppi, unica, K):
    """Caselle del gruppo con pochi punti tirate verso la tabella unica invece che verso "va dritta":
    d = d_unica + w * (d_gruppo - d_unica), w = n / (n + K), allo stesso livello (§10.20).
    Ogni casella del gruppo ha la sua casella unica (che ha almeno gli stessi punti)."""
    ang = lambda x: np.angle(np.exp(1j * x))
    livelli = []
    for lg, lu in zip(gruppi["livelli"], unica["livelli"]):
        ku = lg["chiavi"] // 16 * 16          # la tabella unica ha gruppo 0 nella chiave
        j = np.searchsorted(lu["chiavi"], ku)
        assert np.array_equal(lu["chiavi"][j], ku)
        w = lg["n"] / (lg["n"] + K)
        livelli.append(dict(lg, d=lu["d"][j] + w * ang(lg["d"] - lu["d"][j]),
                            dc=lu["dc"][j] + w * ang(lg["dc"] - lu["dc"][j])))
    return {"S": gruppi["S"], "livelli": livelli}


def cerca(ordine, lat, lon, cog, grp):
    """ordine: lista di (tabella, livello) da provare dal primo; grp per punto (0 per la tabella unica)."""
    d, dc = np.zeros(len(lat)), np.zeros(len(lat))
    fatto = np.zeros(len(lat), bool)
    for tab, i, unica in ordine:
        lv = tab["livelli"][i]
        if len(lv["chiavi"]) == 0:
            continue
        k = rc.chiavi(lat, lon, lv["passo"], rc.settore(cog, tab["S"]), tab["S"]) * 16 + (0 if unica else grp)
        j = np.clip(np.searchsorted(lv["chiavi"], k), 0, len(lv["chiavi"]) - 1)
        trov = (lv["chiavi"][j] == k) & ~fatto
        d[trov], dc[trov] = lv["d"][j[trov]], lv["dc"][j[trov]]
        fatto |= trov
    return d, dc


def prevedi(ordine, lat0, lon0, sog0, cog0, dt, grp, par=PAR):
    N, H = dt.shape
    lat, lon, cog = lat0.astype(np.float64).copy(), lon0.astype(np.float64).copy(), cog0.astype(np.float64).copy()
    v = np.maximum(sog0, 0) * rc.NODO
    a, b = par["sog_giro"]
    w = np.clip((sog0 - a) / (b - a), 0, 1)
    pn, pe = np.zeros(N), np.zeros(N)
    out = np.zeros((N, H, 2))
    for s in range(H):
        d, dc = cerca(ordine, lat, lon, cog, grp) if ordine else (0.0, 0.0)
        rotta = cog + w * d
        passo = v * dt[:, s]
        dn, de = passo * np.cos(rotta), passo * np.sin(rotta)
        pn += dn
        pe += de
        lat = lat + np.degrees(dn / rc.R)
        lon = lon + np.degrees(de / (rc.R * np.cos(np.radians(lat))))
        cog = cog + w * dc
        out[:, s, 0], out[:, s, 1] = pn, pe
    return out


def controlla_unica(unica):
    """La tabella unica rifatta qui deve essere quella salvata con la v9c."""
    z = np.load(TAB_V9C)
    for i, lv in enumerate(unica["livelli"]):
        k = z[f"chiavi_{i}"]
        assert np.array_equal(lv["chiavi"] // 16, k), f"livello {i}: chiavi diverse"
        assert np.allclose(lv["d"], z[f"delta_{i}"], atol=1e-5) and np.allclose(lv["dc"], z[f"delta_cog_{i}"], atol=1e-5)
    print("tabella unica = tabella_corrente.npz della v9c 36", flush=True)


def main():
    t_inizio = time.time()
    raw, m = dati_training()
    ex_tr = np.load(EXTRA / "sequenze_extra_training.npz")
    ex_va = np.load(EXTRA / "sequenze_extra_validation.npz")
    cat_tr, cat_va = ex_tr["categoria"].astype(np.int64), ex_va["categoria"].astype(np.int64)
    lun_tr, lun_va = ex_tr["lunghezza"], ex_va["lunghezza"]
    print(f"training {len(m):,} sequenze ({time.time() - t_inizio:.0f} s)", flush=True)
    unica = costruisci(raw, m, None)
    controlla_unica(unica)
    gr_tr, gr_va, tab = {}, {}, {}
    for nome, gdef in GRUPPI.items():
        mp = np.array([gdef["di"][i] for i in range(8)])
        gr_tr[nome], gr_va[nome] = mp[cat_tr], mp[cat_va]
    fl = lambda L: np.where(np.isfinite(L), np.digitize(np.nan_to_num(L, nan=50.0), FASCE_LUNGHEZZA), 1)
    gr_tr["3 lunghezze"], gr_va["3 lunghezze"] = fl(lun_tr), fl(lun_va)
    gr_tr["4 gruppi x 3 lunghezze"] = gr_tr["4 gruppi"] * 3 + gr_tr["3 lunghezze"]
    gr_va["4 gruppi x 3 lunghezze"] = gr_va["4 gruppi"] * 3 + gr_va["3 lunghezze"]
    for nome in gr_tr:
        tab[nome] = costruisci(raw, m, gr_tr[nome])
        if GRUPPI.get(nome, {}).get("escluse"):
            tab[nome] = togli_gruppi(tab[nome], GRUPPI[nome]["escluse"])
        print(f"  tabella {nome}: " + ", ".join(f"{lv['passo']}: {len(lv['chiavi']):,}" for lv in tab[nome]["livelli"]),
              flush=True)
    del raw, m

    conf = json.loads((rc.V3 / "config.json").read_text())
    stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
    rv, mv = rc.carica_raw(rc.V3 / "sequences_validation.npz", fo, stats, campi)
    H = 12
    blocchi = []
    for t0 in (10, 19):
        ok = mv[:, t0:t0 + H + 1].all(1) & (rv["SOG"][:, t0] >= 2) & (np.median(rv["SOG"][:, t0:t0 + H + 1], 1) >= 2)
        i = np.flatnonzero(ok)
        blocchi.append((t0, i))
    seq = np.concatenate([i for _, i in blocchi])
    t0s = np.concatenate([np.full(len(i), t0) for t0, i in blocchi])
    sl = lambda f, a, b: np.stack([rv[f][s, t + a:t + b] for s, t in zip(seq, t0s)]) if b > a else None
    dt = np.stack([rv["delta_t"][s, t + 1:t + H + 1] for s, t in zip(seq, t0s)]).astype(np.float64)
    dN = np.stack([rv["dN"][s, t + 1:t + H + 1] for s, t in zip(seq, t0s)])
    dE = np.stack([rv["dE"][s, t + 1:t + H + 1] for s, t in zip(seq, t0s)])
    vera = np.stack([np.cumsum(dN, 1), np.cumsum(dE, 1)], -1)
    at0 = lambda f: rv[f][seq, t0s].astype(np.float64)
    cog0 = np.arctan2(at0("COG_sin"), at0("COG_cos"))
    args = (at0("Latitude"), at0("Longitude"), at0("SOG"), cog0, dt)
    ultimo = np.arctan2(dE[:, -1], dN[:, -1])
    gira = np.abs(np.angle(np.exp(1j * (ultimo - cog0)))) > np.radians(30)
    cat = cat_va[seq]
    print(f"\nprova: {len(seq):,} partenze di validazione in movimento, {gira.sum():,} dove la nave gira (> 30 gradi)",
          flush=True)

    varianti = {"va dritta": None, "tabella unica (v9c)": [(unica, i, True) for i in range(3)]}
    for nome in gr_tr:
        varianti[f"{nome}, poi unica"] = [(tab[nome], i, False) for i in range(3)] + [(unica, i, True) for i in range(3)]
        varianti[f"{nome}, alternata"] = [x for i in range(3) for x in ((tab[nome], i, False), (unica, i, True))]
    ris = {"n": int(len(seq)), "n_gira": int(gira.sum()), "varianti": {}}
    print(f"{'previsione':38s} {'30 min':>8s} {'1 h':>8s} {'1 h media':>10s} {'1 h p90':>9s} {'1 h gira':>9s} | 1 h mediana per categoria",
          flush=True)
    for nome, ordine in varianti.items():
        gnome = next((g for g in gr_va if nome.startswith(g + ",")), None)
        grp = gr_va[gnome][seq] if gnome else np.zeros(len(seq), np.int64)
        P = prevedi(ordine, *args, grp)
        E = np.hypot(P[..., 0] - vera[..., 0], P[..., 1] - vera[..., 1])
        q = {"30min": float(np.median(E[:, 5])), "1h": float(np.median(E[:, 11])), "1h_media": float(E[:, 11].mean()),
             "1h_p90": float(np.percentile(E[:, 11], 90)), "1h_gira": float(np.median(E[gira, 11])),
             "per_categoria": {CATEGORIE[c]: float(np.median(E[cat == c, 11])) for c in range(8) if (cat == c).sum() >= 200}}
        ris["varianti"][nome] = q
        pc = " ".join(f"{k[:5]} {v:5.0f}" for k, v in q["per_categoria"].items())
        print(f"{nome:38s} {q['30min']:6.0f} m {q['1h']:6.0f} m {q['1h_media']:8.0f} m {q['1h_p90']:7.0f} m "
              f"{q['1h_gira']:7.0f} m | {pc}", flush=True)
    ris["partenze_per_categoria"] = {CATEGORIE[c]: int((cat == c).sum()) for c in range(8)}
    out = QUI / "risultati" / "tabella_per_tipo.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"\npartenze per categoria: {ris['partenze_per_categoria']}\nfatto in {time.time() - t_inizio:.0f} s -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
