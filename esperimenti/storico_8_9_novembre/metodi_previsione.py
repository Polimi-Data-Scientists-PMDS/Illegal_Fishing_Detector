"""Proposta A: come scegliere la previsione dalle K traiettorie estratte.

Tratti di orizzonti.py (96 punti a 300 s, 20 di storia, 76 di previsione), al massimo 1000.
Metodi (le K = 16 traiettorie sono le stesse per tutti):
  media            media delle K (come oggi in inferenza_locale.proietta)
  medoide          la traiettoria intera piu' vicina alle altre (somma delle distanze su tutti i passi)
  medoide_passo    a ogni passo, il punto piu' vicino agli altri punti dello stesso passo
  mediana          a ogni passo, mediana di latitudine e longitudine
  latente_medio    1 traiettoria con il latente uguale alla media del prior
Errore per passo (k-esimo passo previsto contro k-esimo punto vero), contro la regola "va dritta"
con l'ora vera. Sulle navi dritte (rotta cambiata al massimo di 15 gradi) anche quanta strada fa
la previsione rispetto a quella vera (1 = giusta) e l'errore di lato.

  python metodi_previsione.py 300s_v3:best 300s_v5:best
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import orizzonti as oz  # noqa: E402
oz.MAX_TRATTI = 1000
import orizzonti_varianti as ov  # noqa: E402
from orizzonti import CHECKPOINT_BASE, DATASET_BASE, avanza_dritto, haversine_m, inf, til  # noqa: E402

PASSI = [1, 3, 6, 12, 24, 48, 76]
K, LOTTO = 16, 128
R = 6371000.0


def dist_piana(la1, lo1, la2, lo2):
    k = np.cos(np.radians(0.5 * (la1 + la2)))
    return np.hypot(np.radians(la1 - la2) * R, np.radians(lo1 - lo2) * R * k)


def scegli(la, lo):
    """la, lo (K, N, n) -> dict metodo -> (lat, lon) (N, n)."""
    out = {"media": (la.mean(0), lo.mean(0)),
           "mediana": (np.median(la, 0), np.median(lo, 0))}
    D = dist_piana(la[:, None], lo[:, None], la[None], lo[None])     # (K, K, N, n)
    tot_passo = D.sum(1)                                              # (K, N, n)
    j = tot_passo.argmin(0)                                           # (N, n)
    out["medoide_passo"] = (np.take_along_axis(la, j[None], 0)[0], np.take_along_axis(lo, j[None], 0)[0])
    jt = tot_passo.sum(2).argmin(0)                                   # (N,)
    out["medoide"] = (la[jt, np.arange(la.shape[1])], lo[jt, np.arange(la.shape[1])])
    return out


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
    print(f"{len(tr)} tratti in {time.time() - t0:.0f} s", flush=True)
    ris = {"n_tratti": len(tr), "passi": PASSI, "regola": {k: oz.descr(regola[k]) for k in PASSI}, "modelli": {}}
    intest = "".join(f"{k:>16d}" for k in PASSI)
    print(f"errore mediano in metri / quota di casi meglio della regola, per passi (5 min l'uno):\n  {'':26s}{intest}")
    print(f"  {'regola va dritta':26s}" + "".join(f"{np.median(regola[k]):10.0f}      " for k in PASSI), flush=True)
    for spec in sys.argv[1:]:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(f) for f in fo]
        x = inf.normalize_sequences(raw[..., idx], stats, fo)
        ult_m = ult[:, idx]
        ts = time.time()

        def gira(Kx, media_z):
            f = ov.proietta_tutte(model, Kx, oz.N_ST, oz.N_FU, media_z)
            p = np.concatenate([np.asarray(f(til.tf.constant(x[s:s + LOTTO]))) for s in range(0, len(x), LOTTO)], 1)
            p = inf.denormalizza(p, stats, fo)
            pos = [inf.posizioni_previste(ult_m, p[k], fo) for k in range(Kx)]
            return np.stack([q[0] for q in pos]), np.stack([q[1] for q in pos])

        la, lo = gira(K, False)
        metodi = scegli(la, lo)
        la1, lo1 = gira(1, True)
        metodi["latente_medio"] = (la1[0], lo1[0])
        print(f"  {spec}: proiezioni in {time.time() - ts:.0f} s", flush=True)
        rm = {}
        for nome, (pla, plo) in metodi.items():
            r, celle = {}, []
            for k in PASSI:
                j = u + k
                e = haversine_m(lat[:, j], lon[:, j], pla[:, k - 1], plo[:, k - 1])
                s = dritte[k]
                lungo, lato, ra = ov.lungo_e_lato(lat[s, u], lon[s, u], lat[s, j], lon[s, j], pla[s, k - 1], plo[s, k - 1])
                r[k] = dict(oz.descr(e), meglio=float(np.mean(e < regola[k])),
                            dritte_strada=float(np.median(ra)), dritte_lato_m=float(np.median(np.abs(lato))),
                            n_dritte=int(s.sum()))
                celle.append(f"{np.median(e):10.0f} {np.mean(e < regola[k]):4.0%} ")
            rm[nome] = r
            print(f"    {nome:24s}" + "".join(celle), flush=True)
        print(f"    navi dritte a 12 / 48 passi: strada fatta (1 = giusta) e errore di lato mediano")
        for nome, r in rm.items():
            print(f"      {nome:22s} {r[12]['dritte_strada']:5.2f} {r[12]['dritte_lato_m']:7.0f} m   "
                  f"{r[48]['dritte_strada']:5.2f} {r[48]['dritte_lato_m']:7.0f} m")
        ris["modelli"][spec] = rm
    ris["secondi"] = round(time.time() - t0, 1)
    (QUI / "metodi_previsione.json").write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"fatto in {ris['secondi']} s")


if __name__ == "__main__":
    main()
