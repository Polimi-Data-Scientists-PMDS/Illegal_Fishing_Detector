"""I test del notebook di test/test_marcs.py (TestNotebook) sul notebook e sugli script della proposta,
con in piu' la v5 e la v9c nella prova con tf_keras (Colab): oltre all'impronta del test, un'impronta
della base del generativo (fiducia appresa e fiducia 1) per vedere che tabella e fiducia funzionano
uguali con Keras 3 (locale) e tf_keras (Colab).

    python prova_notebook.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(QUI))
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402
sys.path.insert(1, str(REPO / "test"))
import test_marcs as tm  # noqa: E402
assert Path(tm.til.__file__).parent == QUI

tm.NB_PATH = QUI / "MARCS_colab.ipynb"
tm.SCRIPT = [open(QUI / f, encoding="utf-8").read() for f in ("train_in_locale.py", "inferenza_locale.py")]
tm.COSTANTI = tm.COSTANTI + ["ORIZZONTE_MINUTI", "ORIZZONTE_TRAIETTORIE", "SOG_CANCELLO_ORIZZONTE",
                             "QUANTILE_ORIZZONTE", "BUCO_SEGNALE_S", "SOG_FERMO_CONTRARIO",
                             "FEATURE_ORIZZONTE"]

IMPRONTA_BASE = r'''
def impronta_base(model, D, T=32):
    """Medie del generativo con la base del modello: fiducia appresa e, per la v9c, fiducia 1."""
    cell = model.cell
    tf = sys.modules["tensorflow"]
    rng = np.random.default_rng(1)
    x = tf.constant(rng.normal(0, 0.5, (3, T, D)), tf.float32)
    (h, c), lat = cell.get_initial_state(3)
    out = []
    for t in range(1, T):
        xpe = cell.data_feat_extractor(x[:, t - 1])
        r, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
        pr = cell.prior(r)
        q = cell.approx_posterior(r, cell.data_feat_extractor(x[:, t]), prior_mu=pr.loc)
        lat = cell.latent_feat_extractor(q.loc)
        out.append(cell.generativa(lat, r, x[:, t - 1], x[:, t]).mean().numpy())
        if getattr(cell, "usa_fiducia", False):
            out.append(cell.generativa(lat, r, x[:, t - 1], x[:, t], fiducia=1.0).mean().numpy())
    return np.stack(out).ravel()
'''
ESEGUI = tm.ESEGUI_NOTEBOOK.replace(
    '    ris["impronte"][nome] = impronta(model, conf["data_dim"]).tolist()\n',
    '    ris["impronte"][nome] = impronta(model, conf["data_dim"]).tolist()\n'
    '    ris.setdefault("base", {})[nome] = impronta_base(model, conf["data_dim"]).tolist()\n')
assert ESEGUI != tm.ESEGUI_NOTEBOOK
ESEGUI = IMPRONTA_BASE + ESEGUI


class TestNotebookProposta(tm.TestNotebook):
    def test_notebook_con_tf_keras_come_su_colab(self):
        modelli = [[n, str(d), p] for n, d, p in (("v3", tm.V3_DIR, "best"), ("v5", tm.REPO / "training" / "checkpoints" / "300s_v5", "best"),
                                                 ("v9c", tm.REPO / "training" / "checkpoints" / "300s_v9c_36", "best"))
                   if (Path(d) / "weights" / "weights_best.weights.h5").exists()]
        env = dict(os.environ, TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="3")
        tmp = tempfile.mkdtemp()
        p = subprocess.run([sys.executable, "-c", ESEGUI, str(tm.NB_PATH), json.dumps(modelli), tmp],
                           capture_output=True, text=True, env=env, cwd=str(tm.REPO), timeout=900)
        righe = [l for l in p.stdout.splitlines() if l.startswith("RISULTATO ")]
        self.assertTrue(righe, f"il notebook non e' arrivato in fondo:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
        ris = json.loads(righe[-1][len("RISULTATO "):])
        self.assertIn("tf_keras", ris["keras"])
        ns = {}
        exec(tm.IMPRONTA + IMPRONTA_BASE, ns)
        for nome, cartella, pesi in modelli:
            model, conf, _ = inf.carica_modello(cartella, pesi)
            for chiave, f in (("impronte", ns["impronta"]), ("base", ns["impronta_base"])):
                locale = f(model, conf["data_dim"])
                with self.subTest(modello=nome, impronta=chiave, verso="pesi locali caricati su Colab"):
                    self.assertTrue(np.allclose(np.array(ris[chiave][nome]), locale, rtol=1e-4, atol=1e-4))
            tab = None
            if conf.get("base_corrente"):
                tab = til.leggi_tabella_corrente(os.path.join(cartella, conf["base_corrente"]["file"]))
            m2 = til.build_model_from_config(conf, tabella_corrente=tab)
            inf.carica_pesi(m2, os.path.join(tmp, nome + ".weights.h5"))
            with self.subTest(modello=nome, verso="pesi salvati su Colab caricati in locale"):
                self.assertTrue(np.allclose(ns["impronta_base"](m2, conf["data_dim"]),
                                            ns["impronta_base"](model, conf["data_dim"]), rtol=1e-6, atol=1e-6))
        print("modelli provati con tf_keras:", [m[0] for m in modelli])


if __name__ == "__main__":
    s = unittest.defaultTestLoader.loadTestsFromTestCase(TestNotebookProposta)
    unittest.TextTestRunner(verbosity=2).run(s)
