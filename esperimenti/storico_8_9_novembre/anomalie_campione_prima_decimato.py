"""Anomalie inserite (valutazione/test_anomalie.py) sulle stesse navi del campione a 30 s,
a 30 s o a 300 s, con gli stessi minuti:
  300 s: finestre di 32 punti, anomalia dal punto 16, riscaldamento 3, a contrario su 24 punti
  30 s : finestre di 320 punti, anomalia dal punto 160, riscaldamento 30, a contrario su 240 punti
(80 minuti, 15 minuti, 2 ore). Soglie dai primi 4 blocchi, prova sugli altri 2, come test_anomalie.
Lo stesso numero di punti per le soglie (20.000 sequenze da 32 = 2.000 da 320).

  python anomalie_campione.py --cadenza 30 --modelli 30s_campione6_v5:best
  python anomalie_campione.py --cadenza 300 --modelli 300s_v5:best 300s_v3:best
Risultati in scratchpad/anomalie_campione/<cadenza>s/test_anomalie.json.
"""
import argparse
import sys
from pathlib import Path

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
    print(f"[CADENZA {a.cadenza} s] seq_len {til.cfg.seq_len}, anomalia dal punto {ta.INIZIO}, "
          f"riscaldamento {inf.PASSI_RISCALDAMENTO}, a contrario su {inf.MAX_SEQUENCE_LENGTH} punti", flush=True)
    sys.argv = ["test_anomalie.py", "--cadenza", str(a.cadenza), "--modelli", *a.modelli,
                "--max-soglie", str(20000 // f), "--max-prova", str(a.max_prova),
                "--max-normali", str(a.max_normali), "--campioni", str(a.campioni), "--batch", str(256 // f),
                "--out", str(QUI / "anomalie_campione")]
    ta.main()


if __name__ == "__main__":
    main()
