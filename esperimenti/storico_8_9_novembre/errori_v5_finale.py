"""Errori di previsione della v5 (weights_best, epoca 38) sulle stesse finestre dei log di v6 e v9c:
12.000 sequenze di validazione estratte con seme 0, finestre in navigazione, partenza al punto 19."""
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import esperimento_v6 as e6  # noqa: E402

til, tf = e6.til, e6.tf
dv = np.load(e6.V3 / "sequences_validation.npz")
xv, mv = dv["x"], dv["mask"]
iv = np.sort(np.random.default_rng(0).choice(len(xv), 12000, replace=False))
conf = e6.leggi(e6.V5)
m = til.build_model_from_config(conf, weights_path=str(e6.V5 / "weights" / "weights_best.weights.h5"), random_seed=None)
tr = e6.TrainerPassi(m, tf.keras.optimizers.Adam(1e-5), lam=1.0)
e6.stampa_errori(e6.riassunto_errori(*e6.errori_orizzonte(tr, xv[iv], mv[iv])), "v5 epoca 38: ")
