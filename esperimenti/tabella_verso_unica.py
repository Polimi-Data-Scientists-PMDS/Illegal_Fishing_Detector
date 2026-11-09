"""Tabella per gruppo "tirata verso la tabella unica" (§10.20): toglie le svolte sbagliate grandi?

La v10 (tabella corrente per 4 gruppi di navi) prevede meglio in media, ma in circa un punto su mille
da' a punti normali un ELBO disastroso: in caselle con poche navi del gruppo la svolta media del gruppo
e' grande e sbagliata (mediana 20 gradi contro 4 della tabella unica, la nave vera gira di 8).
Il rilevatore prende la soglia "estrema" dal quantile 1e-3 dell'ELBO, che cosi' scende, e perde salti.

Qui, senza rete, sulla validazione:
- coda: a ogni passo di una nave in movimento (SOG >= 2), errore del passo dopo con la base della v9c
  (rotta + svolta della tabella, SOG * tempo vero) per ogni tabella; quanti passi sbagliano di piu'
  di 300 / 1000 m in piu' rispetto alla tabella unica, e il p99,9 dell'errore;
- media: errore mediano a 30 minuti e a 1 ora come in tabella_per_tipo.py.

  python esperimenti/tabella_verso_unica.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import tabella_per_tipo as tp  # noqa: E402

rc = tp.rc


def main():
    t_inizio = time.time()
    raw, m = tp.dati_training()
    ex_tr = np.load(tp.EXTRA / "sequenze_extra_training.npz")
    ex_va = np.load(tp.EXTRA / "sequenze_extra_validation.npz")
    G = tp.GRUPPI["4 gruppi"]
    mp = np.array([G["di"][i] for i in range(8)])
    g_tr, g_va = mp[ex_tr["categoria"].astype(np.int64)], mp[ex_va["categoria"].astype(np.int64)]
    cat_va = ex_va["categoria"].astype(np.int64)
    unica = tp.costruisci(raw, m, None)
    gruppi = tp.costruisci(raw, m, g_tr)
    del raw, m
    tabelle = {"tabella unica (v9c)": None, "4 gruppi (v10)": gruppi,
               "4 gruppi, pesca e altre con l'unica (v10b)": tp.togli_gruppi(gruppi, [0, 1])}
    for K in (10, 30, 100):
        tabelle[f"4 gruppi verso l'unica, K {K}"] = tp.verso_unica(gruppi, unica, K)
    for K in (10, 30):
        tabelle[f"v10b verso l'unica, K {K}"] = tp.verso_unica(tp.togli_gruppi(gruppi, [0, 1]), unica, K)
    ordini = {n: ([(t, i, False) for i in range(3)] if t else []) + [(unica, i, True) for i in range(3)]
              for n, t in tabelle.items()}
    print(f"tabelle pronte ({time.time() - t_inizio:.0f} s)", flush=True)

    conf = json.loads((rc.V3 / "config.json").read_text())
    stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
    rv, mv = rc.carica_raw(rc.V3 / "sequences_validation.npz", fo, stats, campi)

    # coda: un passo
    ok = mv[:, :-1] & mv[:, 1:] & (rv["SOG"][:, :-1] >= 2)
    js, jt = np.nonzero(ok)
    at = lambda f, k=0: rv[f][js, jt + k].astype(np.float64)
    lat, lon, sog = at("Latitude"), at("Longitude"), at("SOG")
    cog = np.arctan2(at("COG_sin"), at("COG_cos"))
    dt, dN, dE = at("delta_t", 1), at("dN", 1), at("dE", 1)
    grp = g_va[js]
    a_, b_ = tp.PAR["sog_giro"]
    w = np.clip((sog - a_) / (b_ - a_), 0, 1)
    passo = np.maximum(sog, 0) * rc.NODO * dt
    E1 = {}
    for nome, ordine in ordini.items():
        d, _ = tp.cerca(ordine, lat, lon, cog, grp)
        r = cog + w * d
        E1[nome] = np.hypot(passo * np.cos(r) - dN, passo * np.sin(r) - dE)
    print(f"\ncoda: {len(js):,} passi di validazione in movimento")
    print(f"{'tabella':44s} {'p99':>7s} {'p99,9':>7s} | passi peggio dell'unica di: {'>300 m':>8s} {'>1000 m':>8s} | "
          f"meglio di: {'>300 m':>8s} {'>1000 m':>8s}")
    ris = {"coda": {}, "media": {}}
    u = E1["tabella unica (v9c)"]
    for nome, e in E1.items():
        q = {"p99": float(np.percentile(e, 99)), "p999": float(np.percentile(e, 99.9)),
             "peggio_300": int((e - u > 300).sum()), "peggio_1000": int((e - u > 1000).sum()),
             "meglio_300": int((u - e > 300).sum()), "meglio_1000": int((u - e > 1000).sum()),
             "peggio_1000_per_categoria": {tp.CATEGORIE[c]: int(((e - u > 1000) & (cat_va[js] == c)).sum())
                                           for c in range(8)}}
        ris["coda"][nome] = q
        print(f"{nome:44s} {q['p99']:5.0f} m {q['p999']:5.0f} m | {'':27s} {q['peggio_300']:8d} {q['peggio_1000']:8d} | "
              f"{'':10s} {q['meglio_300']:8d} {q['meglio_1000']:8d} | peggio >1000 m: "
              + " ".join(f"{k[:5]} {v}" for k, v in q["peggio_1000_per_categoria"].items() if v), flush=True)

    # media: 30 min e 1 h come tabella_per_tipo
    H = 12
    blocchi = []
    for t0 in (10, 19):
        ok = mv[:, t0:t0 + H + 1].all(1) & (rv["SOG"][:, t0] >= 2) & (np.median(rv["SOG"][:, t0:t0 + H + 1], 1) >= 2)
        blocchi.append((t0, np.flatnonzero(ok)))
    seq = np.concatenate([i for _, i in blocchi])
    t0s = np.concatenate([np.full(len(i), t0) for t0, i in blocchi])
    st = lambda f: np.stack([rv[f][s, t + 1:t + H + 1] for s, t in zip(seq, t0s)])
    dt, dN, dE = st("delta_t").astype(np.float64), st("dN"), st("dE")
    vera = np.stack([np.cumsum(dN, 1), np.cumsum(dE, 1)], -1)
    at0 = lambda f: rv[f][seq, t0s].astype(np.float64)
    args = (at0("Latitude"), at0("Longitude"), at0("SOG"), np.arctan2(at0("COG_sin"), at0("COG_cos")), dt)
    cat = cat_va[seq]
    print(f"\nmedia: {len(seq):,} partenze")
    for nome, ordine in ordini.items():
        P = tp.prevedi(ordine, *args, g_va[seq])
        E = np.hypot(P[..., 0] - vera[..., 0], P[..., 1] - vera[..., 1])
        q = {"30min": float(np.median(E[:, 5])), "1h": float(np.median(E[:, 11])),
             "per_categoria_1h": {tp.CATEGORIE[c]: float(np.median(E[cat == c, 11])) for c in range(8) if (cat == c).sum() >= 200}}
        ris["media"][nome] = q
        pc = " ".join(f"{k[:5]} {v:5.0f}" for k, v in q["per_categoria_1h"].items())
        print(f"{nome:44s} 30 min {q['30min']:5.0f} m  1 h {q['1h']:5.0f} m | {pc}", flush=True)
    out = QUI / "risultati" / "tabella_verso_unica.json"
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"\nfatto in {time.time() - t_inizio:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
