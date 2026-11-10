"""MARCS — rilevamento anomalie da terminale: tracce AIS in un CSV -> lo stesso CSV punto per punto.

    python inferenza/rileva_anomalie.py --csv TRACCE.csv --out ANOMALIE.csv
    # esempio sui dati di validazione, una nave sola:
    python inferenza/rileva_anomalie.py \\
        --csv dataset_dnmk/dataset_pulito/300s/validation/block_2024-05-01_to_2024-05-12_clean_300s.csv \\
        --mmsi 211113790 --out anomalie_211113790.csv

Ingresso: CSV con le colonne MMSI, Timestamp, Latitude, Longitude, SOG, COG, come quelli puliti della pipeline
dei dati (dataset_dnmk/dataset_pulito/<cadenza>s): punti alla cadenza del modello (300 s per il modello
del repository), che la pipeline ottiene ricampionando i dati grezzi.

Per ogni nave: inferenza_locale.rileva_anomalie_traccia, cioe' ogni punto giudicato con la sua storia
(finestra scorrevole), punto sospetto se il punteggio sta sotto la soglia della sua cella, anomalia se:
tanti sospetti vicini (a contrario), un punto estremo (non dopo un buco nel segnale), un punto fuori rotta
(lontano da dove il modello aspettava la nave 30 minuti prima) o un salto impossibile.

Uscita: le righe del CSV (ordinate per nave e ora) con in piu' le colonne
    esito_finestra       "ok", "ormeggiata" (non valutata) o "salto" (punto impossibile, tolto dal modello);
    storia               punti di storia con cui il punto e' giudicato (31 al massimo);
    punteggio, soglia    punteggio del punto (piu' basso = piu' strano) e soglia della sua cella;
    sospetto, estremo, fermo, punteggio_orizzonte, fuori_rotta, buco_segnale, salto_impossibile;
    anomalia             il risultato: True = punto anomalo;
e a schermo un riassunto per nave. Le soglie vengono da soglie.json nella cartella del modello
(inferenza_locale.soglie_del_modello: per il modello del repository ci sono gia').

Il rilevamento estrae dei campioni a caso dal modello: con lo stesso --seme (seme di TensorFlow, fissato
per ogni nave) i risultati di una nave sono sempre gli stessi, da sola o insieme ad altre.
"""

import argparse
import os
import sys
import time
import warnings

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inferenza_locale as inf  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLONNE = ["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="tracce AIS (colonne MMSI, Timestamp, Latitude, Longitude, SOG, COG)")
    ap.add_argument("--out", required=True, help="CSV di uscita, punto per punto")
    ap.add_argument("--modello", default="300s", help="cartella in training/checkpoints (o percorso); default 300s")
    ap.add_argument("--pesi", default="best", help="best o numero dell'epoca")
    ap.add_argument("--mmsi", type=int, nargs="+", help="solo queste navi")
    ap.add_argument("--seme", type=int, default=0, help="seme di TensorFlow, fissato per ogni nave")
    a = ap.parse_args(argv)
    inf.tf.get_logger().setLevel("ERROR")
    warnings.filterwarnings("ignore", category=UserWarning, module="keras")

    cartella = os.path.join(REPO, "training", "checkpoints", a.modello)
    df = pd.read_csv(a.csv)
    manca = [c for c in COLONNE if c not in df.columns]
    if manca:
        sys.exit(f"[ERRORE] nel CSV mancano le colonne {manca}")
    if a.mmsi:
        df = df[df.MMSI.isin(a.mmsi)]
        if df.empty:
            sys.exit(f"[ERRORE] nessuna delle navi {a.mmsi} nel CSV")
    model, conf, stats = inf.carica_modello(cartella, a.pesi)
    soglie = inf.soglie_del_modello(model, conf, stats, cartella, a.pesi)

    t0 = time.time()
    navi = df.MMSI.unique()
    print(f"{len(navi)} navi, {len(df)} punti")
    risultati = []
    for k, mmsi in enumerate(navi, 1):
        inf.tf.random.set_seed(a.seme)
        r = inf.rileva_anomalie_traccia(df[df.MMSI == mmsi], model, conf, stats, soglie)
        risultati.append(r)
        print(f"  [{k}/{len(navi)}] MMSI {mmsi}: {len(r)} punti, {int((r.esito_finestra == 'ok').sum())} valutati, "
              f"{int(r.anomalia.sum())} anomali ({int(r.fuori_rotta.sum())} fuori rotta, "
              f"{int(r.salto_impossibile.sum())} salti impossibili), {int(r.buco_segnale.sum())} dopo un buco nel "
              "segnale", flush=True)
    out = pd.concat(risultati, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"-> {a.out}: {int(out.anomalia.sum())} punti anomali su {len(out)} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
