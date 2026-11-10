"""Test del notebook Colab (training/colab/MARCS_colab.ipynb, scritto da training/colab/genera_notebook.py):
celle valide, funzioni e costanti uguali ai file .py, e celle che girano con tf_keras come su Colab
(training di un'epoca su sequenze finte; con il modello del repository gli stessi numeri dello script locale,
che usa Keras 3).

    python -m unittest test_notebook        # dalla cartella test
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from comuni import FO, MODELLO_DIR, NB_PATH, REPO, c_e_il_modello, inf, stats_finte, til, traccia

# i file da cui genera_notebook.py prende i blocchi del notebook
SCRIPT = [(REPO / p).read_text(encoding="utf-8") for p in (
    "training/solo_training_locale/dati.py", "training/solo_training_locale/tabella_corrente.py",
    "training/solo_training_locale/modello.py", "training/solo_training_locale/allenamento.py",
    "training/solo_training_locale/train_in_locale.py", "inferenza/inferenza_locale.py")]
# costanti che devono esserci nel notebook (oltre a queste si confrontano tutte quelle in maiuscolo in comune)
COSTANTI = ["MODEL_TAG", "CADENCE_SEC", "MAX_DELTA_T_SECONDS", "MOORED_RADIUS_M", "MOORED_SOG_MAX",
            "EARTH_RADIUS_M", "NODO_MS", "V_MAX_IMPLICITA_NODI", "FEATURE_ORDER", "SIGMA_FLOOR_PHYS",
            "PARAMETRI_TABELLA", "FINESTRE_SCORREVOLI", "PASSI_RISCALDAMENTO", "STORIA_MIN_SOGLIE",
            "QUANTILE_SOSPETTO", "CELLA_GRADI", "MIN_PUNTI_CELLA", "CONTRARIO_EPSILON", "QUANTILE_ESTREMO",
            "SOG_FERMO_CONTRARIO", "ORIZZONTE_MINUTI", "ORIZZONTE_TRAIETTORIE", "SOG_CANCELLO_ORIZZONTE",
            "QUANTILE_ORIZZONTE", "BUCO_SEGNALE_S", "FEATURE_ORIZZONTE", "MAX_SEQUENCE_LENGTH"]
# percorsi: su Colab sono su Drive, in locale nel repository
PERCORSI = {"REPO_DIR", "DATASET_BASE", "CHECKPOINT_BASE"}


def celle_codice():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def senza_magie(src):
    """Il codice di una cella senza le righe ! e % di Colab."""
    return "\n".join(r for r in src.splitlines() if not r.lstrip().startswith(("!", "%")))


def definizioni(sources):
    """{nome: sorgente} delle funzioni e classi di primo livello."""
    out = {}
    for src in sources:
        righe = src.splitlines()
        for nodo in ast.parse(src).body:
            if isinstance(nodo, (ast.FunctionDef, ast.ClassDef)):
                inizio = min([d.lineno for d in nodo.decorator_list] + [nodo.lineno])
                out[nodo.name] = "\n".join(righe[inizio - 1:nodo.end_lineno])
    return out


def costanti(sources):
    """{nome: sorgente del valore} delle assegnazioni di primo livello con il nome in maiuscolo."""
    out = {}
    for src in sources:
        for nodo in ast.parse(src).body:
            if (isinstance(nodo, ast.Assign) and len(nodo.targets) == 1 and isinstance(nodo.targets[0], ast.Name)
                    and nodo.targets[0].id.isupper()):
                out[nodo.targets[0].id] = ast.get_source_segment(src, nodo.value)
    return out


# Impronta deterministica del modello: medie e sigma del generativo passo per passo (con il latente medio)
# e medie con la base, con la fiducia appresa e con fiducia 1 (come in previsione).
IMPRONTA = r'''
import sys
import numpy as np
def impronta(model, D, T=32):
    cell = model.cell
    tf = sys.modules["tensorflow"]
    x = tf.constant(np.random.default_rng(0).normal(0, 0.5, (2, T, D)), tf.float32)
    (h, c), lat = cell.get_initial_state(2)
    out = []
    for t in range(1, T):
        xpe = cell.data_feat_extractor(x[:, t - 1])
        r, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
        pr = cell.prior(r)
        q = cell.approx_posterior(r, cell.data_feat_extractor(x[:, t]), prior_mu=pr.loc)
        lat = cell.latent_feat_extractor(q.loc)
        g = cell.generative(lat, r)
        out += [g.loc.numpy(), g.scale.numpy(),
                cell.generativa(lat, r, x[:, t - 1], x[:, t]).mean().numpy(),
                cell.generativa(lat, r, x[:, t - 1], x[:, t], fiducia=1.0).mean().numpy()]
    return np.stack(out).ravel()
'''

# Eseguito in un processo a parte con TF_USE_LEGACY_KERAS=1, come su Colab. argv: notebook, cartella delle
# sequenze finte, cartella di lavoro, cartella del modello del repository (o "").
ESEGUI_NOTEBOOK = IMPRONTA + r'''
import contextlib, io, json, os, types
os.environ["TF_USE_LEGACY_KERAS"] = "1"
try:                                   # su Colab seaborn c'e'; qui basta un segnaposto
    import seaborn
except ImportError:
    sys.modules["seaborn"] = types.SimpleNamespace(set_style=lambda *a, **k: None)
nb_path, seq, lavoro, modello_dir = sys.argv[1:5]
nb = json.load(open(nb_path, encoding="utf-8"))
salta = ["!pip install", "stato = main(", "carica_modello(MODELLO_DIR"]
ns = {"__name__": "__notebook__"}
eseguite = 0
for c in nb["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown" and src.startswith("## Esempi su dati veri"):
        break
    if c["cell_type"] != "code" or any(s in src for s in salta):
        continue
    src = src.replace("from google.colab import drive\n", "").replace("drive.mount('/content/drive')\n", "")
    src = src.replace('DRIVE_BASE      = "/content/drive/MyDrive/marcs"', f'DRIVE_BASE      = "{lavoro}"')
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(src, "<notebook>", "exec"), ns)
    eseguite += 1
ris = {"eseguite": eseguite, "keras": ns["tf"].keras.__name__}

# training di un'epoca con la cella "Esecuzione del training" (main) su sequenze finte
with contextlib.redirect_stdout(io.StringIO()):
    ns["main"](["--sequenze", seq, "--cartella", "prova", "--epoche", "1", "--batch", "16"])
cartella = os.path.join(ns["CHECKPOINT_BASE"], "prova")
ris["training"] = sorted(os.listdir(cartella))
model, conf, stats = ns["carica_modello"](cartella, "best")
fin = ns["finestre_da_traccia"](ns["pd"].DataFrame({
    "MMSI": 1, "Timestamp": ns["pd"].date_range("2024-03-20", periods=40, freq="300s"),
    "Latitude": np.linspace(55.5, 55.6, 40), "Longitude": 11.0, "SOG": 10.0, "COG": 0.0}), conf, stats)
o = ns["punteggi_a_lotti"](model, fin["x"], fin["mask"], 4)
ris["elbo_finito"] = bool(np.isfinite(o["elbo"][fin["mask"][:, 1:] > 0]).all())

# modello del repository: impronta con tf_keras e pesi salvati nel formato di tf_keras
if modello_dir:
    model, conf, stats = ns["carica_modello"](modello_dir, "best")
    ris["impronta"] = impronta(model, conf["data_dim"]).tolist()
    model.save_weights(os.path.join(lavoro, "pesi_tf_keras.weights.h5"))
print("RISULTATO " + json.dumps(ris))
'''


class TestNotebook(unittest.TestCase):
    def test_celle_python_valido(self):
        for i, src in enumerate(celle_codice()):
            with self.subTest(cella=i):
                ast.parse(senza_magie(src))

    def test_funzioni_uguali_agli_script(self):
        nb = definizioni([senza_magie(s) for s in celle_codice()])
        sc = definizioni(SCRIPT)
        mancanti = sorted(set(sc) - set(nb))
        self.assertEqual(mancanti, [], f"funzioni degli script che mancano nel notebook: {mancanti}")
        for nome in sc:
            with self.subTest(funzione=nome):
                self.assertEqual(nb[nome], sc[nome], f"{nome} diversa fra notebook e script")

    def test_costanti_uguali_agli_script(self):
        nb = costanti([senza_magie(s) for s in celle_codice()])
        sc = costanti(SCRIPT)
        self.assertEqual(sorted(set(COSTANTI) - set(nb)), [], "costanti che mancano nel notebook")
        for nome in sorted((set(nb) & set(sc)) - PERCORSI):
            with self.subTest(costante=nome):
                self.assertEqual(nb[nome], sc[nome])

    def test_il_notebook_e_quello_generato(self):
        """Il notebook nel repository e' quello che genera_notebook.py scrive dai .py di oggi."""
        prima = NB_PATH.read_bytes()
        p = subprocess.run([sys.executable, str(REPO / "training" / "colab" / "genera_notebook.py")],
                           capture_output=True, text=True, cwd=str(REPO), timeout=120)
        dopo = NB_PATH.read_bytes()
        if dopo != prima:
            NB_PATH.write_bytes(prima)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
        self.assertTrue(dopo == prima, "il notebook non e' aggiornato: rilancia training/colab/genera_notebook.py")

    def test_notebook_con_tf_keras_come_su_colab(self):
        """Con tf_keras (Colab) le celle girano, main allena un'epoca e, con i pesi del modello del
        repository, il modello da' gli stessi numeri dello script locale (Keras 3), nei due versi."""
        stats = stats_finte()
        xs, ms = [], []
        for k in range(48):
            x, m, _ = til.window_to_raw_sequence(traccia(32, sog=4 + k % 9, cog=(37 * k) % 360, lat0=55 + k / 50),
                                                 32, FO, 3600, False)
            xs.append(x)
            ms.append(m)
        x, m = til.normalize_sequences(np.stack(xs), stats, FO), np.stack(ms)
        env = dict(os.environ, TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="3")
        with tempfile.TemporaryDirectory() as tmp:
            seq, lavoro = os.path.join(tmp, "seq"), os.path.join(tmp, "drive")
            os.makedirs(seq)
            os.makedirs(lavoro)
            np.savez(os.path.join(seq, "sequences.npz"), x=x[:32], mask=m[:32])
            np.savez(os.path.join(seq, "sequences_validation.npz"), x=x[32:], mask=m[32:])
            with open(os.path.join(seq, "normalization_stats.json"), "w") as f:
                json.dump(stats, f)
            modello = str(MODELLO_DIR) if c_e_il_modello() else ""
            p = subprocess.run([sys.executable, "-c", ESEGUI_NOTEBOOK, str(NB_PATH), seq, lavoro, modello],
                               capture_output=True, text=True, env=env, cwd=str(REPO), timeout=1800)
            righe = [r for r in p.stdout.splitlines() if r.startswith("RISULTATO ")]
            self.assertTrue(righe, f"il notebook non e' arrivato in fondo:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
            ris = json.loads(righe[-1][len("RISULTATO "):])
            self.assertIn("tf_keras", ris["keras"])
            for f in ("config.json", "last_epoch.json", "normalization_stats.json", "tabella_corrente.npz",
                      "training_log.csv", "weights"):
                self.assertIn(f, ris["training"])
            self.assertTrue(ris["elbo_finito"])
            if not modello:
                self.skipTest("manca il modello del repository: niente confronto con lo script locale")
            ns = {}
            exec(IMPRONTA, ns)
            model, conf, _ = inf.carica_modello(str(MODELLO_DIR), "best")
            locale = ns["impronta"](model, conf["data_dim"])
            with self.subTest(verso="pesi locali (Keras 3) caricati su Colab (tf_keras)"):
                self.assertTrue(np.allclose(np.array(ris["impronta"]), locale, rtol=1e-4, atol=1e-4))
            with self.subTest(verso="pesi salvati su Colab (tf_keras) caricati in locale"):
                m2 = til.build_model_from_config(conf, tabella_corrente=til.leggi_tabella_corrente(
                    os.path.join(MODELLO_DIR, conf["base_corrente"]["file"])))
                inf.carica_pesi(m2, os.path.join(lavoro, "pesi_tf_keras.weights.h5"))
                self.assertTrue(np.allclose(ns["impronta"](m2, conf["data_dim"]), locale, rtol=1e-6, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
