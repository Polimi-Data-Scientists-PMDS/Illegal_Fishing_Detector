import os, sys, json, tempfile, types
os.environ["TF_USE_LEGACY_KERAS"] = "1"
sys.modules["seaborn"] = types.SimpleNamespace(set_style=lambda *a, **k: None)
import h5py
nb = json.load(open("training/colab/MARCS_colab.ipynb"))
ns = {}
tmp = tempfile.mkdtemp()
for c in nb["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown" and src.startswith("## Esempi su dati veri"): break
    if c["cell_type"] != "code" or any(s in src for s in ["!pip install", "last_epoch_file = os.path.join", "for nome, cartella in", "Sequenze e statistiche gia' presenti", "model_conf = model_config_dict(cfg", "build_model_from_config(model_conf", "state = train_from_npy(", "carica_modello(CHECKPOINT_DIR", "_ = tf.keras.layers.LSTMCell(4)" if len(sys.argv) > 1 else "@@@"]): continue
    src = src.replace("from google.colab import drive\n", "").replace("drive.mount('/content/drive')\n", "").replace('DRIVE_BASE      = "/content/drive/MyDrive/marcs"', f'DRIVE_BASE      = "{tmp}"')
    exec(compile(src, "<nb>", "exec"), ns)
conf = ns["load_model_config"]("training/checkpoints/300s")
m = ns["build_model_from_config"](conf)
print([v.name for v in m.weights if "lstm" in v.name])
wp = os.path.join(tmp, "x.weights.h5"); m.save_weights(wp)
f = h5py.File(wp); names = []
f.visititems(lambda n, o: names.append(n))
print([n for n in names if n.count("/") <= 2])
try:
    m.load_weights("training/checkpoints/300s/weights/weights_epoch040.weights.h5"); print("CARICATO OK")
except Exception as e:
    print("ERRORE", str(e)[:300])
g = h5py.File("training/checkpoints/300s/weights/weights_epoch040.weights.h5")
a, b = [], []
f.visititems(lambda n, o: a.append((n, o.shape)) if isinstance(o, h5py.Dataset) else None)
g.visititems(lambda n, o: b.append((n, o.shape)) if isinstance(o, h5py.Dataset) else None)
print(len(a), len(b))
A = {n.replace("layers/vrnn_cell/", "cell/", 1): s for n, s in a}
B = dict(b)
print("uguali dopo il cambio di prefisso:", A == B)
for n in sorted(set(A) ^ set(B))[:20]: print("diverso", n, A.get(n), B.get(n))
print(dict(f.attrs), dict(g.attrs))
