"""Traiettorie: modelli a 300 s e a 30 s alle stesse ore, sulle stesse navi (campione 1 su 6).

Tratti dai blocchi di validazione a 300 s del campione (navi in navigazione, senza buchi oltre
1 h e senza salti impossibili): 20 punti di storia (circa 100 minuti), poi 24 punti (2 ore).
L'ora di partenza t0 e' il 20esimo punto. Le posizioni vere da indovinare sono i punti a 300 s
dopo t0 (5 min, 15 min, 30 min, 1 h, 2 h).
  - modello a 300 s: storia = i 20 punti, previsione di 24 passi;
  - modello a 30 s: storia = i 200 punti a 30 s che finiscono a t0, previsione di 300 passi
    (i punti a 300 s sono un sottoinsieme di quelli a 30 s: stessi istanti);
  - regola "va dritta": dall'ultimo punto, con l'ora vera.
Ogni previsione e' una traiettoria con le sue ore: con "tempo previsto" le ore vengono dai
delta_t previsti dal modello, con "tempo vero" (solo v5) dai ping veri. La posizione all'ora
del punto vero si prende interpolando la traiettoria prevista.

  python traiettorie_cadenze.py 300s_v3:best 300s_v5:best 30s_campione6_v5:best
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import orizzonti as oz  # noqa: E402  (percorsi del repository, til, inf)
import orizzonti_varianti as ov  # noqa: E402
from orizzonti import CHECKPOINT_BASE, avanza_dritto, haversine_m, inf, til  # noqa: E402

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
CAMPIONE = REPO / "dataset_dnmk" / "dataset_pulito"
N_ST, N_FU = 20, 24
H30, F30 = 200, 300           # 300 passi a 30 s: con buchi e ping piu' radi coprono le 2 h
PASSI = [1, 3, 6, 12, 24]
MAX_TRATTI, K, LOTTO = 1500, 16, 64
COLONNE = ["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"]


def leggi(cartella):
    out = []
    for f in sorted((CAMPIONE / cartella / "validation").glob("block_*.csv")):
        d = pd.read_csv(f, usecols=COLONNE, parse_dates=["Timestamp"])
        out.append({m: g.sort_values("Timestamp").reset_index(drop=True) for m, g in d.groupby("MMSI", sort=False)})
    return out


def tratti(b300, b30, rng, max_tratti):
    fo8, max_dt = til.FEATURE_ORDER, til.MAX_DELTA_T_SECONDS
    L = N_ST + N_FU
    cand = []
    for b, (navi300, navi30) in enumerate(zip(b300, b30)):
        for m, g in navi300.items():
            if m not in navi30:
                continue
            dt = g["Timestamp"].diff().dt.total_seconds().fillna(0.0).to_numpy()
            tagli = [0] + np.flatnonzero(dt > max_dt).tolist() + [len(g)]
            for a, e in zip(tagli[:-1], tagli[1:]):
                for i0 in range(a, e - L + 1, L):
                    cand.append((b, m, i0))
    rng.shuffle(cand)
    out = []
    for b, m, i0 in cand:
        t = b300[b][m].iloc[i0:i0 + N_ST + N_FU].reset_index(drop=True)
        sog = t["SOG"].to_numpy(float)
        if np.median(sog) < 2.0 or sog[N_ST - 1] < 2.0 or til.maschera_punti_impossibili(t).any():
            continue
        g30 = b30[b][m]
        t0 = t["Timestamp"].iloc[N_ST - 1]
        j = int(np.searchsorted(g30["Timestamp"].to_numpy(), np.datetime64(t0), side="right"))
        if j < H30 or j + F30 > len(g30):
            continue
        s30 = g30.iloc[j - H30:j + F30].reset_index(drop=True)
        if (s30["Timestamp"].iloc[H30 - 1] != t0
                or (s30["Timestamp"].iloc[H30 - 1] - s30["Timestamp"].iloc[0]).total_seconds() > 3 * 3600
                or s30["Timestamp"].iloc[-1] < t["Timestamp"].iloc[-1]
                or til.maschera_punti_impossibili(s30).any()):
            continue
        x300, m300, e300 = til.window_to_raw_sequence(t, N_ST + N_FU, fo8, max_dt, drop_moored=False)
        x30, m30, e30 = til.window_to_raw_sequence(s30, H30 + F30, fo8, max_dt, drop_moored=False)
        if e300 != "ok" or e30 != "ok" or m300.min() < 1 or m30.min() < 1:
            continue
        out.append({"t300": t, "t30": s30, "x300": x300, "x30": x30})
        if len(out) >= max_tratti:
            break
    return out


def previsione(model, conf, stats, x, n_st, n_fu, tempi_veri):
    fo8 = til.FEATURE_ORDER
    fo = list(conf["feature_order"])
    idx = [fo8.index(f) for f in fo]
    xn = inf.normalize_sequences(x[..., idx], stats, fo)
    f = ov.proietta_tutte(model, K, n_st, n_fu, False, tempi_veri=tempi_veri)
    p = np.concatenate([np.asarray(f(til.tf.constant(xn[s:s + LOTTO]))) for s in range(0, len(xn), LOTTO)], 1)
    p = inf.denormalizza(p, stats, fo)                          # (K, N, n_fu, D)
    ult = x[:, n_st - 1][:, idx]
    pos = [inf.posizioni_previste(ult, p[k], fo) for k in range(K)]
    lat, lon = np.stack([q[0] for q in pos]).mean(0), np.stack([q[1] for q in pos]).mean(0)
    if tempi_veri:
        ore = np.cumsum(x[:, n_st:n_st + n_fu, fo8.index("delta_t")], 1)
    else:
        ore = np.cumsum(np.maximum(p[..., fo.index("delta_t")], 0.0), 2).mean(0)
    return lat, lon, ore


def a_ora(lat, lon, ore, bersaglio):
    """Posizione prevista all'ora bersaglio (secondi da t0), interpolando (prima del primo passo:
    fra l'ultimo punto, ora 0, e il primo passo; dopo l'ultimo: l'ultimo passo)."""
    return (np.array([np.interp(bersaglio[i], ore[i], lat[i]) for i in range(len(lat))]),
            np.array([np.interp(bersaglio[i], ore[i], lon[i]) for i in range(len(lon))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modelli", nargs="+")
    ap.add_argument("--max-tratti", type=int, default=MAX_TRATTI)
    ap.add_argument("--out", default="traiettorie_cadenze.json")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    til.tf.random.set_seed(0)
    b300, b30 = leggi("300s_campione6"), leggi("30s_campione6")
    tr = tratti(b300, b30, rng, a.max_tratti)
    print(f"{len(tr)} tratti in {time.time() - t0:.0f} s", flush=True)
    t300 = [d["t300"] for d in tr]
    lat = np.stack([t["Latitude"].to_numpy(float) for t in t300])
    lon = np.stack([t["Longitude"].to_numpy(float) for t in t300])
    tau = np.stack([(t["Timestamp"] - t["Timestamp"].iloc[N_ST - 1]).dt.total_seconds().to_numpy() for t in t300])
    sog = np.stack([t["SOG"].to_numpy(float) for t in t300])
    cog = np.radians(np.stack([t["COG"].to_numpy(float) for t in t300]))
    u = N_ST - 1
    x300, x30 = np.stack([d["x300"] for d in tr]), np.stack([d["x30"] for d in tr])
    # i punti a 30 s precedono t0 con lo stesso punto: controllo
    j = til.FEATURE_ORDER.index("Latitude")
    assert np.allclose(x30[:, H30 - 1, j], lat[:, u], atol=1e-5)
    ris = {"n_tratti": len(tr), "passi_300s": PASSI, "minuti_mediani": {}, "regola": {}, "modelli": {}}
    regola = {}
    for k in PASSI:
        la, lo = avanza_dritto(lat[:, u], lon[:, u], sog[:, u], np.sin(cog[:, u]), np.cos(cog[:, u]), tau[:, u + k])
        regola[k] = haversine_m(lat[:, u + k], lon[:, u + k], la, lo)
        ris["minuti_mediani"][k] = float(np.median(tau[:, u + k]) / 60)
        ris["regola"][k] = oz.descr(regola[k])
    print("errore in metri (mediana / p90 / quota di casi meglio della regola) a:  "
          + "  ".join(f"{ris['minuti_mediani'][k]:.0f} min" for k in PASSI))
    print(f"  {'regola va dritta':34s}" + "".join(f"{np.median(regola[k]):7.0f} {np.percentile(regola[k], 90):6.0f}      "
                                              for k in PASSI), flush=True)
    for spec in a.modelli:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        a30 = conf.get("cadence_sec") == 30
        modi = [False] + ([True] if conf.get("base_generativa") == "dritta_tempo" else [])
        for tv in modi:
            ts = time.time()
            if a30:
                la_p, lo_p, ore = previsione(model, conf, stats, x30, H30, F30, tv)
            else:
                la_p, lo_p, ore = previsione(model, conf, stats, x300, N_ST, N_FU, tv)
            nome = f"{spec} ({'tempo vero' if tv else 'tempo previsto'})"
            r, celle = {}, []
            for k in PASSI:
                pla, plo = a_ora(la_p, lo_p, ore, tau[:, u + k])
                e = haversine_m(lat[:, u + k], lon[:, u + k], pla, plo)
                r[k] = dict(oz.descr(e), meglio=float(np.mean(e < regola[k])))
                celle.append(f"{np.median(e):7.0f} {np.percentile(e, 90):6.0f} {np.mean(e < regola[k]):4.0%}")
            ris["modelli"][nome] = r
            print(f"  {nome:34s}" + "".join(celle) + f"   ({time.time() - ts:.0f} s)", flush=True)
    ris["secondi"] = round(time.time() - t0, 1)
    (QUI / a.out).write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"fatto in {ris['secondi']} s")


if __name__ == "__main__":
    main()
