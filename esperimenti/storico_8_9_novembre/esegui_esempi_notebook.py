"""Esegue il notebook Colab in locale come su Colab (tf_keras), con i dati e i checkpoint del clone:
tutte le celle tranne pip/Drive e le celle che lanciano il training; esempi compresi.
I grafici vanno in file PNG (backend Agg) invece che a schermo."""
import json
import os
import sys
import time
import types

os.environ["TF_USE_LEGACY_KERAS"] = "1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn  # noqa: F401
except ImportError:                      # su Colab c'e'; qui basta un segnaposto
    sys.modules["seaborn"] = types.SimpleNamespace(set_style=lambda *a, **k: None)

REPO = "/Users/wax/codici/Illegal_Fishing_Detector"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad/esempi_notebook"
os.makedirs(OUT, exist_ok=True)
os.chdir(REPO)

n_fig = [0]


def show(*a, **k):
    n_fig[0] += 1
    p = os.path.join(OUT, f"figura_{n_fig[0]:02d}.png")
    plt.savefig(p, dpi=90, bbox_inches="tight")
    plt.close("all")
    print(f"[figura salvata: {p}]")


plt.show = show

nb = json.load(open(f"{REPO}/training/colab/MARCS_colab.ipynb", encoding="utf-8"))
salta = ["!pip install", "last_epoch_file = os.path.join", "Sequenze e statistiche gia' presenti",
         "model_conf = model_config_dict(cfg", "build_model_from_config(model_conf", "state = train_from_npy("]
ns = {"__name__": "__main__", "display": print}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if any(s in src for s in salta):
        print(f"--- cella {i}: saltata (training)")
        continue
    src = src.replace("from google.colab import drive\n", "").replace("drive.mount('/content/drive')\n", "")
    src = src.replace('DATASET_BASE    = f"{DRIVE_BASE}/dataset/dataset_pulito"',
                      f'DATASET_BASE    = "{REPO}/dataset_dnmk/dataset_pulito"')
    src = src.replace('CHECKPOINT_BASE = f"{DRIVE_BASE}/checkpoints"', f'CHECKPOINT_BASE = "{REPO}/training/checkpoints"')
    print(f"--- cella {i}")
    t0 = time.time()
    exec(compile(src, f"<cella {i}>", "exec"), ns)
    if time.time() - t0 > 5:
        print(f"    ({time.time() - t0:.0f} s)")
print("\nNOTEBOOK ESEGUITO FINO IN FONDO")
