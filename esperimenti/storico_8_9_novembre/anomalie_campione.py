"""Anomalie inserite (valutazione/test_anomalie.py) sulle stesse navi del campione a 30 s,
a 30 s o a 300 s, con gli stessi minuti:
  300 s: finestre di 32 punti, anomalia dal punto 16, riscaldamento 3, a contrario su 24 punti
  30 s : finestre di 320 punti, anomalia dal punto 160, riscaldamento 30, a contrario su 240 punti
(80 minuti, 15 minuti, 2 ore). Soglie dai primi 4 blocchi, prova sugli altri 2, come test_anomalie.
Lo stesso numero di punti per le soglie (20.000 sequenze da 32 = 2.000 da 320).

  python anomalie_campione.py --cadenza 30 --modelli 30s_campione6_v5:best
  python anomalie_campione.py --cadenza 300 --modelli 300s_v5:best 300s_v3:best
Risultati in scratchpad/anomalie_campione/<cadenza>s/test_anomalie.json.

--contrario-decimato (per il 30 s): l'a contrario guarda solo un punto ogni 10 (circa uno ogni
5 minuti, come a 300 s) su 24 punti. A 30 s i punti vicini sono molto simili fra loro (se uno e'
sospetto lo sono anche i successivi) e l'a contrario, che li tratta come indipendenti, scambia
queste file per anomalie. Il punto estremo guarda sempre tutti i punti (a 30 s il quantile
alla pari col 1e-3 del 300 s e' 1e-4: 10 volte piu' punti nelle stesse ore).
Risultati in scratchpad/anomalie_campione_decimato/30s/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402
import test_anomalie as ta  # noqa: E402

DATI = QUI / "dati_campione"          # <cadenza>s/validation -> campione nel clone


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadenza", type=int, choices=[30, 300], required=True)
    ap.add_argument("--modelli", nargs="+", required=True)
    ap.add_argument("--max-prova", type=int, default=1000)
    ap.add_argument("--max-normali", type=int, default=2000)
    ap.add_argument("--campioni", type=int, default=8)
    ap.add_argument("--contrario-decimato", action="store_true")
    a = ap.parse_args()
    for cad, cartella in ((30, "30s_campione6"), (300, "300s_campione6")):
        d = DATI / f"{cad}s"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "validation").exists():
            (d / "validation").symlink_to(REPO / "dataset_dnmk" / "dataset_pulito" / cartella / "validation")
    f = 10 if a.cadenza == 30 else 1
    til.cfg.seq_len = 32 * f
    ta.INIZIO = 16 * f
    ta.inserisci.__defaults__ = (16 * f,)
    inf.PASSI_RISCALDAMENTO = 3 * f
    inf.MAX_SEQUENCE_LENGTH = 24 * f
    ta.DATASET_BASE = DATI
    out = QUI / "anomalie_campione"
    if a.contrario_decimato:
        originale = ta.contrario_matrice
        inf.MAX_SEQUENCE_LENGTH = 24

        def contrario_decimato(inf_, S, epsilon, p=None):
            S = np.asarray(S)
            A = np.zeros(S.shape, dtype=np.float64)
            A[:, ::f] = originale(inf_, S[:, ::f], epsilon, p)
            return A
        ta.contrario_matrice = contrario_decimato
        out = QUI / "anomalie_campione_decimato"
        print(f"[A CONTRARIO DECIMATO] un punto ogni {f}, su {inf.MAX_SEQUENCE_LENGTH} punti", flush=True)
    print(f"[CADENZA {a.cadenza} s] seq_len {til.cfg.seq_len}, anomalia dal punto {ta.INIZIO}, "
          f"riscaldamento {inf.PASSI_RISCALDAMENTO}, a contrario su {inf.MAX_SEQUENCE_LENGTH} punti", flush=True)
    sys.argv = ["test_anomalie.py", "--cadenza", str(a.cadenza), "--modelli", *a.modelli,
                "--max-soglie", str(20000 // f), "--max-prova", str(a.max_prova),
                "--max-normali", str(a.max_normali), "--campioni", str(a.campioni), "--batch", str(256 // f),
                "--out", str(out)]
    ta.main()


if __name__ == "__main__":
    main()
