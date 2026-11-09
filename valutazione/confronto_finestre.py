"""MARCS — finestre consecutive contro finestra scorrevole, su tracce vere.

Con le finestre consecutive (punti 0-31, 32-63, 64-95...) la memoria del modello riparte
da zero a ogni taglio: i primi punti di ogni finestra hanno poca storia e non danno
allarmi. Con la finestra scorrevole ogni punto e' giudicato dalla finestra che finisce
su di lui, con 31 punti di storia (inferenza_locale.finestre_scorrevoli).

Prova: tratti di 96 punti consecutivi (3 finestre, 8 ore a 300 s) di navi in movimento,
dai blocchi di validazione che le soglie non hanno visto. In ogni tratto si inserisce
un'anomalia (le stesse di test_anomalie.py: salto di 3 km, SOG incoerente, giri lenti,
virata di 90 gradi) che parte:
  - dal punto 32, proprio sul taglio fra la prima e la seconda finestra consecutiva;
  - dal punto 48, a meta' della seconda finestra.
Ogni tratto passa da inferenza_locale.rileva_anomalie_traccia, una volta per modo, con
le soglie calcolate nello stesso modo (soglie_da_validazione) sui primi 4 blocchi.
Si misurano: anomalie trovate (un punto anomalo dall'inizio dell'anomalia in poi),
ritardo (punti fra l'inizio dell'anomalia e il primo punto anomalo), falsi allarmi sui
tratti non toccati, punti sospetti.

Uso:
    python valutazione/confronto_finestre.py                       # modello v3 migliore
    python valutazione/confronto_finestre.py --modelli 300s_v2:best --max-tratti 100
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, sequenze_grezze  # noqa: E402
from test_anomalie import inserisci  # noqa: E402

LUNGHEZZA = 96                   # punti per tratto: 3 finestre consecutive
INIZI = [32, 48]                 # sul taglio fra due finestre, a meta' finestra
TIPI = ["salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
MODI = {"consecutive": False, "scorrevole": True}
COLONNE = ["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"]


def tratti_di_prova(til, files, max_tratti, rng):
    """Un tratto di LUNGHEZZA punti per pezzo di traccia (fra due buchi di piu' di un'ora),
    dall'inizio del pezzo, se la nave si muove (SOG >= 2 prima di ogni inizio e mediana
    >= 2) e nel tratto non ci sono punti impossibili. Ne tiene al massimo max_tratti, a caso."""
    tratti = []
    for f in files:
        d = pd.read_csv(f, usecols=COLONNE, parse_dates=["Timestamp"])
        for _, g in d.groupby("MMSI", sort=False):
            g = g.sort_values("Timestamp").reset_index(drop=True)
            dt = g["Timestamp"].diff().dt.total_seconds().fillna(0.0).to_numpy()
            tagli = [0] + np.flatnonzero(dt > til.MAX_DELTA_T_SECONDS).tolist() + [len(g)]
            for a, b in zip(tagli[:-1], tagli[1:]):
                if b - a < LUNGHEZZA:
                    continue
                t = g.iloc[a:a + LUNGHEZZA].reset_index(drop=True)
                sog = t["SOG"].to_numpy()
                if np.median(sog) < 2.0 or any(sog[i0 - 1] < 2.0 for i0 in INIZI):
                    continue
                if til.maschera_punti_impossibili(t).any():
                    continue
                tratti.append(t)
    if len(tratti) > max_tratti:
        tratti = [tratti[i] for i in np.sort(rng.choice(len(tratti), max_tratti, replace=False))]
    return tratti


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadenza", type=int, default=300)
    ap.add_argument("--modelli", nargs="+", default=None, help="cartella:pesi (default <cadenza>s_v3:best)")
    ap.add_argument("--blocchi-soglie", type=int, default=4, help="i primi N blocchi di validazione fanno le soglie")
    ap.add_argument("--max-soglie", type=int, default=None, help="finestre per le soglie (default: tutte)")
    ap.add_argument("--max-tratti", type=int, default=300)
    ap.add_argument("--campioni", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "valutazione" / "risultati"))
    args = ap.parse_args()
    if args.modelli is None:
        args.modelli = [f"{args.cadenza}s_v3:best"]

    t0 = time.time()
    out_dir = Path(args.out) / f"{args.cadenza}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO / "valutazione" / "risultati" / f"{args.cadenza}s"     # sequenze in cache, come gli altri script
    cache_dir.mkdir(parents=True, exist_ok=True)
    import train_in_locale as til
    import inferenza_locale as inf
    til.tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS

    files = sorted(str(p.resolve()) for p in (DATASET_BASE / f"{args.cadenza}s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, cache_dir, T, max_dt)
    mask = mask.astype(np.float32)
    cal = (blocco < args.blocchi_soglie) & ~gruppi_sequenze(til, raw8, mask)["ormeggiate"]
    tratti = tratti_di_prova(til, files[args.blocchi_soglie:], args.max_tratti, rng)
    print(f"[DATI] soglie da {int(cal.sum())} finestre non ormeggiate dei primi {args.blocchi_soglie} blocchi; "
          f"prova su {len(tratti)} tratti di {LUNGHEZZA} punti in movimento dagli altri blocchi")
    prove = {"nessuna": {None: tratti}}
    for tipo in TIPI:
        prove[tipo] = {i0: [inserisci(t, tipo, i0) for t in tratti] for i0 in INIZI}

    ris = {"lunghezza_tratto": LUNGHEZZA, "inizi": INIZI, "n_tratti": len(tratti), "campioni_K": args.campioni,
           "epsilon": inf.CONTRARIO_EPSILON, "file_prova": files[args.blocchi_soglie:], "modelli": {}}
    for spec in args.modelli:
        cartella, pesi = spec.split(":")
        ck = CHECKPOINT_BASE / cartella
        if not (ck / "normalization_stats.json").exists():
            print(f"[SALTO] {spec}: checkpoint non trovato in {ck}")
            continue
        model, conf, stats = inf.carica_modello(str(ck), pesi)
        fo = list(conf["feature_order"])
        x_cal = inf.normalize_sequences(raw8[cal][..., [fo8.index(f) for f in fo]], stats, fo)
        r_mod = {}
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "calibrazione.npz"
            np.savez(npz, x=x_cal, mask=mask[cal])
            for modo, scorrevole in MODI.items():
                ts = time.time()
                soglie = inf.soglie_da_validazione(model, conf, stats, str(npz), max_seq=args.max_soglie,
                                                   campioni=args.campioni, seed=args.seed, scorrevole=scorrevole)
                print(f"\n=== {spec} | {modo}: soglie da {soglie['n_punti']} punti in {time.time() - ts:.0f} s "
                      f"(globale {soglie['globale']:.2f}, estrema {soglie['estrema']:.2f}, "
                      f"{len(soglie['celle'])} celle)")
                r = {"soglia_globale": soglie["globale"], "soglia_estrema": soglie["estrema"],
                     "celle": len(soglie["celle"]), "n_punti_soglie": soglie["n_punti"]}
                ts = time.time()
                for tipo, per_inizio in prove.items():
                    for i0, lista in per_inizio.items():
                        trovate, ritardi, sospetti, anomali = [], [], [], []
                        for df in lista:
                            o = inf.rileva_anomalie_traccia(df, model, conf, stats, soglie,
                                                            campioni=args.campioni, scorrevole=scorrevole)
                            a = o["anomalia"].to_numpy()
                            sospetti.append(o["sospetto"].to_numpy().mean())
                            anomali.append(a.mean())
                            if i0 is None:
                                trovate.append(a.any())
                            else:
                                dopo = np.flatnonzero(a[i0:])
                                trovate.append(len(dopo) > 0)
                                if len(dopo):
                                    ritardi.append(int(dopo[0]))
                        chiave = tipo if i0 is None else f"{tipo}@{i0}"
                        r[chiave] = {"trovate": float(np.mean(trovate)),
                                     "ritardo_mediano_punti": float(np.median(ritardi)) if ritardi else None,
                                     "quota_punti_sospetti": float(np.mean(sospetti)),
                                     "quota_punti_anomali": float(np.mean(anomali))}
                print(f"    rilevamento su {len(tratti) * (1 + len(TIPI) * len(INIZI))} tratti in "
                      f"{time.time() - ts:.0f} s")
                r_mod[modo] = r
        ris["modelli"][spec] = r_mod

        print(f"\n{spec}: tratti con un'anomalia dall'inizio in poi (ritardo mediano in punti); "
              f"'nessuna' = falsi allarmi su tutto il tratto")
        print(f"  {'prova':28s} " + " ".join(f"{m:>22s}" for m in MODI))
        for chiave in ["nessuna"] + [f"{t}@{i0}" for t in TIPI for i0 in INIZI]:
            celle = []
            for m in MODI:
                d = r_mod[m][chiave]
                rit = "" if d["ritardo_mediano_punti"] is None else f" ({d['ritardo_mediano_punti']:.0f})"
                celle.append(f"{d['trovate']:.1%}{rit}")
            print(f"  {chiave:28s} " + " ".join(f"{c:>22s}" for c in celle))
        print(f"  {'punti sospetti (nessuna)':28s} "
              + " ".join(f"{r_mod[m]['nessuna']['quota_punti_sospetti']:>22.1%}" for m in MODI))

    ris["secondi"] = round(time.time() - t0, 1)
    with open(out_dir / "confronto_finestre.json", "w") as f:
        json.dump(ris, f, indent=2, ensure_ascii=False)
    print(f"\n[FATTO] {ris['secondi']} s — risultati in {out_dir / 'confronto_finestre.json'}")


if __name__ == "__main__":
    main()
