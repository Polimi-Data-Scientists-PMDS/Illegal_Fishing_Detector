"""Controllo veloce delle traiettorie (500 tratti di orizzonti.py, previsione a 1, 3, 6, 12 passi).
Uso: python rapido_traiettorie.py 300s_v4:2 300s_v3:2 300s_v3:best
Modi: A = media di 16 traiettorie estratte a caso (oggi), B = latente uguale alla media (1 traiettoria),
C (solo v5) = come A ma con l'ora vera dei ping futuri, come la regola.
"""
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import orizzonti as oz  # noqa: E402
oz.MAX_TRATTI = 500
import orizzonti_varianti as ov  # noqa: E402
from orizzonti import CHECKPOINT_BASE, DATASET_BASE, avanza_dritto, haversine_m, inf, til  # noqa: E402

PASSI = [1, 3, 6, 12]


def main():
    t0 = time.time()
    til.tf.random.set_seed(0)
    rng = np.random.default_rng(0)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    tr, _ = oz.tratti_lunghi(files, rng)
    raw = np.stack([til.window_to_raw_sequence(t.iloc[:T], T, fo8, max_dt, drop_moored=False)[0] for t in tr])
    lat = np.stack([t["Latitude"].to_numpy(float) for t in tr])
    lon = np.stack([t["Longitude"].to_numpy(float) for t in tr])
    cog = np.stack([t["COG"].to_numpy(float) for t in tr])
    tau = np.stack([(t["Timestamp"] - t["Timestamp"].iloc[oz.N_ST - 1]).dt.total_seconds().to_numpy() for t in tr])
    u = oz.N_ST - 1
    ult = raw[:, u]
    iS, iCs, iCc = fo8.index("SOG"), fo8.index("COG_sin"), fo8.index("COG_cos")
    regola, dritte = {}, {}
    for k in PASSI:
        j = u + k
        la_r, lo_r = avanza_dritto(lat[:, u], lon[:, u], ult[:, iS], ult[:, iCs], ult[:, iCc], tau[:, j])
        regola[k] = haversine_m(lat[:, j], lon[:, j], la_r, lo_r)
        d = np.abs(cog[:, j] - cog[:, u]) % 360
        dritte[k] = np.minimum(d, 360 - d) <= 15
    print(f"{len(tr)} tratti in {time.time() - t0:.0f} s")
    print("errore in metri: mediana / p90 / quota in cui batte la regola; ultima colonna: spostamento "
          "previsto / vero a 12 passi sulle navi dritte")
    print(f"  {'regola va dritta':24s}" + "".join(f"{np.median(regola[k]):8.0f} {np.percentile(regola[k], 90):7.0f}      "
                                                for k in PASSI))
    for spec in sys.argv[1:]:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(f) for f in fo]
        x = inf.normalize_sequences(raw[..., idx], stats, fo)
        ult_m = ult[:, idx]
        modi = [("A", 16, False, False), ("B", 1, True, False)]
        if conf.get("base_generativa") == "dritta_tempo":
            modi.append(("C", 16, False, True))
        for nome, K, media_z, tv in modi:
            f = ov.proietta_tutte(model, K, oz.N_ST, max(PASSI), media_z, tempi_veri=tv)
            p = inf.denormalizza(np.asarray(f(til.tf.constant(x))), stats, fo)
            pos = [inf.posizioni_previste(ult_m, p[k], fo) for k in range(K)]
            la_p = np.stack([q[0] for q in pos]).mean(0)
            lo_p = np.stack([q[1] for q in pos]).mean(0)
            celle = []
            for k in PASSI:
                j = u + k
                e = haversine_m(lat[:, j], lon[:, j], la_p[:, k - 1], lo_p[:, k - 1])
                celle.append(f"{np.median(e):8.0f} {np.percentile(e, 90):7.0f} {np.mean(e < regola[k]):4.0%}")
            s = dritte[12]
            j = u + 12
            _, _, ra = ov.lungo_e_lato(lat[s, u], lon[s, u], lat[s, j], lon[s, j], la_p[s, 11], lo_p[s, 11])
            print(f"  {spec + ' ' + nome:24s}" + "".join(celle) + f"   {np.median(ra):4.2f}", flush=True)
    print(f"fatto in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
