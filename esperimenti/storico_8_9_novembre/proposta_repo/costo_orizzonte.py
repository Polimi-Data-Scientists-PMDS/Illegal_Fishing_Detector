"""Tempo di rileva_anomalie_traccia (codice proposto, v9c 36) su una traccia di 288 punti (24 h a 300 s),
senza orizzonte e con l'orizzonte a 8 e 16 traiettorie. Prima chiamata a parte (TF traccia i grafi)."""
import sys
import time
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import inferenza_locale as inf  # noqa: E402
sys.path.insert(1, str(Path.home() / "codici" / "Illegal_Fishing_Detector" / "test"))
from test_marcs import traccia  # noqa: E402
CK = Path.home() / "codici" / "Illegal_Fishing_Detector" / "training" / "checkpoints"
model, conf, stats = inf.carica_modello(str(CK / "300s_v9c_36"), "best")
df = traccia(288, sog=10)
base = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": -1e9, "n_punti": 0, "celle": {},
        "estrema": -1e9, "scorrevole": True}
so = lambda K: {"minuti": 30, "passi": 6, "traiettorie": K, "sog_cancello": 2.0, "quantile": 5e-4,
                "origine_min": 3, "soglia": -100.0}
for nome, soglie in (("senza orizzonte", base), ("orizzonte 8", dict(base, orizzonte=so(8))),
                     ("orizzonte 16", dict(base, orizzonte=so(16)))):
    inf.rileva_anomalie_traccia(df, model, conf, stats, soglie); inf.rileva_anomalie_traccia(df, model, conf, stats, soglie)   # riscaldamento
    t = time.time()
    for _ in range(3):
        inf.rileva_anomalie_traccia(df, model, conf, stats, soglie)
    print(f"{nome:16s} {(time.time() - t) / 3:5.1f} s per 288 punti")
