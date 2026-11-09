"""Errore della previsione per orizzonte: modello contro la regola "va dritta".

Tratti veri di 96 punti consecutivi (8 ore a 300 s, nessun buco oltre un'ora, nessun punto
impossibile) di navi in navigazione (SOG >= 2 nell'ultimo punto osservato e mediana >= 2),
da tutti i blocchi di validazione (navi mai viste in training). Al massimo 3000, a caso.
Il modello legge i primi 20 punti con la sua memoria (come verifica_inferenza.py) e
prevede 76 passi rimettendo in ingresso le proprie previsioni (inferenza_locale.proietta).
Errore (km) fra posizione prevista e vera dopo k passi, per alcuni k:
  - modello "per passo": k-esimo passo previsto contro k-esimo punto vero (come la verifica);
  - modello "a tempo": posizione prevista interpolata al tempo vero del k-esimo punto, col
    delta_t che il modello stesso prevede (la regola usa il tempo vero, cosi' e' alla pari);
  - regola "va dritta": SOG e COG dell'ultimo punto, per il tempo vero;
  - regola "ferma": l'ultimo punto (cioe' quanto si e' spostata la nave).
Con 20 punti di storia la finestra del training (32 punti) finisce dopo 12 passi: oltre,
il modello va avanti piu' a lungo di quanto abbia mai fatto in training.
Divisione per rotta: differenza fra COG vero nel punto previsto e COG dell'ultimo punto.
Non scrive niente nel repository.

Uso: python orizzonti.py [300s_v3:best 300s_v2:best]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, avanza_dritto, haversine_m  # noqa: E402
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402

N_ST, N_FU = 20, 76
ORIZZ = [1, 3, 6, 12, 18, 24, 36, 48, 60, 76]
COLONNE = ["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"]
MAX_TRATTI, SEED, K, LOTTO = 3000, 0, 16, 256


def tratti_lunghi(files, rng):
    """Pezzi di traccia (fra due buchi oltre un'ora) tagliati in tratti di N_ST+N_FU punti, senza sovrapposizioni."""
    L = N_ST + N_FU
    out = []
    for f in files:
        d = pd.read_csv(f, usecols=COLONNE, parse_dates=["Timestamp"])
        for _, g in d.groupby("MMSI", sort=False):
            g = g.sort_values("Timestamp").reset_index(drop=True)
            dt = g["Timestamp"].diff().dt.total_seconds().fillna(0.0).to_numpy()
            tagli = [0] + np.flatnonzero(dt > til.MAX_DELTA_T_SECONDS).tolist() + [len(g)]
            for a, b in zip(tagli[:-1], tagli[1:]):
                for i0 in range(a, b - L + 1, L):
                    t = g.iloc[i0:i0 + L].reset_index(drop=True)
                    sog = t["SOG"].to_numpy(dtype=float)
                    if np.median(sog) < 2.0 or sog[N_ST - 1] < 2.0:
                        continue
                    if til.maschera_punti_impossibili(t).any():
                        continue
                    out.append(t)
    n_tutti = len(out)
    if len(out) > MAX_TRATTI:
        out = [out[i] for i in np.sort(rng.choice(len(out), MAX_TRATTI, replace=False))]
    return out, n_tutti


def descr(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "mediana": float(np.median(v)), "media": float(v.mean()),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def main():
    t0 = time.time()
    modelli = sys.argv[1:] or ["300s_v3:best", "300s_v2:best"]
    til.tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    tr, n_tutti = tratti_lunghi(files, rng)
    print(f"{n_tutti} tratti di {N_ST + N_FU} punti in navigazione nei {len(files)} blocchi di validazione; "
          f"ne uso {len(tr)}", flush=True)

    raw = []
    for t in tr:
        x, m, esito = til.window_to_raw_sequence(t.iloc[:T], T, fo8, max_dt, drop_moored=False)
        assert esito == "ok" and m.min() == 1, esito
        raw.append(x)
    raw = np.stack(raw)
    lat = np.stack([t["Latitude"].to_numpy(float) for t in tr])
    lon = np.stack([t["Longitude"].to_numpy(float) for t in tr])
    cog = np.stack([t["COG"].to_numpy(float) for t in tr])
    tau = np.stack([(t["Timestamp"] - t["Timestamp"].iloc[N_ST - 1]).dt.total_seconds().to_numpy() for t in tr])
    u = N_ST - 1
    ult = raw[:, u]
    iS, iCs, iCc = fo8.index("SOG"), fo8.index("COG_sin"), fo8.index("COG_cos")
    assert np.allclose(ult[:, fo8.index("Latitude")], lat[:, u], atol=1e-4)

    ris = {"n_tratti": len(tr), "n_tratti_disponibili": n_tutti, "n_storia": N_ST, "orizzonti_passi": ORIZZ,
           "regole": {}, "modelli": {}}
    for k in ORIZZ:
        j = u + k
        la_r, lo_r = avanza_dritto(lat[:, u], lon[:, u], ult[:, iS], ult[:, iCs], ult[:, iCc], tau[:, j])
        d_cog = np.abs(cog[:, j] - cog[:, u]) % 360
        d_cog = np.minimum(d_cog, 360 - d_cog)
        ris["regole"][k] = {"minuti_mediani": float(np.median(tau[:, j]) / 60),
                            "dritta": haversine_m(lat[:, j], lon[:, j], la_r, lo_r) / 1000,
                            "ferma": haversine_m(lat[:, j], lon[:, j], lat[:, u], lon[:, u]) / 1000,
                            "rotta_uguale": d_cog <= 15, "rotta_cambiata": d_cog >= 45}

    for spec in modelli:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(f) for f in fo]
        x = inf.normalize_sequences(raw[..., idx], stats, fo)
        proietta = inf.funzioni_inferenza(model, K)["proietta"]
        ts = time.time()
        p = np.concatenate([np.asarray(proietta(x[s:s + LOTTO], N_ST, N_FU, True))
                            for s in range(0, len(x), LOTTO)], 0)
        pf = inf.denormalizza(p, stats, fo)
        la_f, lo_f = inf.posizioni_previste(ult[:, idx], pf, fo)
        t_pred = np.cumsum(np.maximum(pf[:, :, fo.index("delta_t")], 0.0), 1)
        print(f"\n=== {spec}: proiezione di {N_FU} passi in {time.time() - ts:.0f} s; delta_t previsto mediano "
              f"{np.median(pf[:, :, fo.index('delta_t')]):.0f} s (vero {np.median(np.diff(tau, axis=1)):.0f} s)",
              flush=True)
        r_mod = {}
        for k in ORIZZ:
            j = u + k
            per_passo = haversine_m(lat[:, j], lon[:, j], la_f[:, k - 1], lo_f[:, k - 1]) / 1000
            la_t = np.full(len(tr), np.nan)
            lo_t = np.full(len(tr), np.nan)
            for i in range(len(tr)):
                if tau[i, j] <= t_pred[i, -1]:
                    tt = np.concatenate([[0.0], t_pred[i]])
                    la_t[i] = np.interp(tau[i, j], tt, np.concatenate([[lat[i, u]], la_f[i]]))
                    lo_t[i] = np.interp(tau[i, j], tt, np.concatenate([[lon[i, u]], lo_f[i]]))
            a_tempo = haversine_m(lat[:, j], lon[:, j], la_t, lo_t) / 1000
            rg = ris["regole"][k]
            r_mod[k] = {"per_passo": per_passo, "a_tempo": a_tempo,
                        "meglio_della_dritta": float(np.mean(per_passo < rg["dritta"])),
                        "meglio_della_dritta_a_tempo": float(np.nanmean(np.where(np.isfinite(a_tempo),
                                                                                  a_tempo < rg["dritta"], np.nan)))}
        ris["modelli"][spec] = r_mod

        print(f"  errore in km: mediana / media / 10% dei casi piu' difficili (p90); "
              f"'*' = oltre la finestra del training (passi > {T - N_ST})")
        print(f"  {'passi':>6s} {'min':>5s} | {'modello per passo':>21s} | {'modello a tempo':>21s} | "
              f"{'regola va dritta':>21s} | {'ferma':>6s} | {'modello meglio':>14s}")
        for k in ORIZZ:
            rg, rm = ris["regole"][k], r_mod[k]
            f3 = lambda v: "{mediana:6.2f} {media:6.2f} {p90:6.1f}".format(**descr(v))
            print(f"  {k:5d}{'*' if k > T - N_ST else ' '} {rg['minuti_mediani']:5.0f} | {f3(rm['per_passo']):>21s} | "
                  f"{f3(rm['a_tempo']):>21s} | {f3(rg['dritta']):>21s} | {np.median(rg['ferma']):6.1f} | "
                  f"{rm['meglio_della_dritta']:13.0%}")
        print("  mediane per rotta (COG vero nel punto previsto contro COG dell'ultimo punto):")
        print(f"  {'passi':>6s} | {'rotta uguale (<=15 gradi)':>34s} | {'rotta cambiata (>=45 gradi)':>34s}")
        for k in ORIZZ:
            rg, rm = ris["regole"][k], r_mod[k]
            celle = []
            for g in ("rotta_uguale", "rotta_cambiata"):
                s = rg[g]
                celle.append(f"n {s.sum():4d}: modello {np.median(rm['per_passo'][s]):5.2f} dritta "
                             f"{np.median(rg['dritta'][s]):5.2f}" if s.any() else "-")
            print(f"  {k:5d}  | {celle[0]:>34s} | {celle[1]:>34s}")

    # JSON: solo i riassunti
    out = {"n_tratti": ris["n_tratti"], "n_tratti_disponibili": n_tutti, "n_storia": N_ST, "orizzonti": {}}
    for k in ORIZZ:
        rg = ris["regole"][k]
        o = {"minuti_mediani": rg["minuti_mediani"], "dritta": descr(rg["dritta"]), "ferma": descr(rg["ferma"]),
             "n_rotta_uguale": int(rg["rotta_uguale"].sum()), "n_rotta_cambiata": int(rg["rotta_cambiata"].sum()),
             "dritta_rotta_uguale": descr(rg["dritta"][rg["rotta_uguale"]]),
             "dritta_rotta_cambiata": descr(rg["dritta"][rg["rotta_cambiata"]])}
        for spec, r_mod in ris["modelli"].items():
            rm = r_mod[k]
            o[spec] = {"per_passo": descr(rm["per_passo"]), "a_tempo": descr(rm["a_tempo"]),
                       "meglio_della_dritta": rm["meglio_della_dritta"],
                       "meglio_della_dritta_a_tempo": rm["meglio_della_dritta_a_tempo"],
                       "rotta_uguale": descr(rm["per_passo"][rg["rotta_uguale"]]),
                       "rotta_cambiata": descr(rm["per_passo"][rg["rotta_cambiata"]])}
        out["orizzonti"][k] = o
    out["secondi"] = round(time.time() - t0, 1)
    dest = Path(__file__).with_name("orizzonti.json")
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nfatto in {out['secondi']} s; risultati in {dest}")


if __name__ == "__main__":
    main()
