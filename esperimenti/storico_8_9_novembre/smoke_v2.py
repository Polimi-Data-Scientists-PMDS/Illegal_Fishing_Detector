"""Prova rapida della pipeline v2 su un blocco piccolo (non tocca i checkpoint veri)."""
import importlib.util, os, sys, tempfile, time, json
import numpy as np

REPO = "/Users/wax/codici/Illegal_Fishing_Detector"
spec = importlib.util.spec_from_file_location("til", f"{REPO}/training/solo_training_locale/train_in_locale.py")
til = importlib.util.module_from_spec(spec); spec.loader.exec_module(til)
import tensorflow as tf

src = f"{REPO}/dataset_dnmk/dataset_pulito/300s/validation/block_2024-11-01_to_2024-11-10_clean_300s.csv"
tmp = tempfile.mkdtemp()
os.symlink(src, os.path.join(tmp, os.path.basename(src)))
t0 = time.time()
x_raw, m, counts = til.build_sequences_from_csvs(tmp, seq_len=32, feature_order=til.FEATURE_ORDER,
                                                  max_delta_t_seconds=3600, chunksize=500_000)
print("build s", round(time.time() - t0, 1), counts)
FO = til.FEATURE_ORDER
# controlli sulle feature grezze
iN, iE, idt, isog = FO.index("dN"), FO.index("dE"), FO.index("delta_t"), FO.index("SOG")
assert np.all(x_raw[:, 0, iN] == 0) and np.all(x_raw[:, 0, iE] == 0) and np.all(x_raw[:, 0, idt] == 0)
pad = m == 0
assert np.all(x_raw[..., iN][pad] == 0) and np.all(x_raw[..., idt][pad] == 0)
v = (m[:, 1:] > 0)
spd = np.sqrt(x_raw[:, 1:, iN] ** 2 + x_raw[:, 1:, iE] ** 2) / np.maximum(x_raw[:, 1:, idt], 1)  # m/s
sog = x_raw[:, 1:, isog] * 0.514444
mov = v & (sog > 2)
print("velocita' da spostamenti vs SOG (navi > 4 nodi): mediana rapporto",
      round(float(np.median(spd[mov] / sog[mov])), 3))
stats = til.compute_stats_from_sequences(x_raw, m, FO)
x = til.normalize_sequences(x_raw, stats, FO)
conf = til.model_config_dict(til.cfg, stats, FO)
print("pavimenti normalizzati:", [round(a, 5) for a in conf["generative_sigma_min"]])
model = til.build_model_from_config(conf, random_seed=1)
opt = tf.keras.optimizers.Adam(1e-4)
tr = til.VRNNTrainer(model, opt, til.VRNNLossModule(), grad_clip_norm=5.0)
for i in range(20):
    met = tr.train_step(x[i * 32:(i + 1) * 32], m[i * 32:(i + 1) * 32])
print("loss dopo 20 passi", float(met["loss"]))
print("validazione", til.evaluate_npy(tr, x[:2000], m[:2000], 512))
# il generativo rispetta il pavimento
cell = model.cell
h = tf.zeros([4, conf["rnn_hidden_size"]]); z = tf.zeros([4, conf["encoded_latent_size"]])
d = cell.generative(z, h)
assert np.all(d.scale.numpy() >= np.array(conf["generative_sigma_min"], np.float32) - 1e-7)
# salva / ricarica
wp = os.path.join(tmp, "w.weights.h5"); model.save_weights(wp)
m2 = til.build_model_from_config(conf, weights_path=wp)
a = [w.numpy() for w in model.weights]; b = [w.numpy() for w in m2.weights]
assert all(np.allclose(p, q) for p, q in zip(a, b))
# carica anche il v1 con la sua configurazione
c1 = til.load_model_config(f"{REPO}/training/checkpoints/300s")
assert c1["model_tag"] == "v1"
til.build_model_from_config(c1, weights_path=f"{REPO}/training/checkpoints/300s/weights/weights_epoch040.weights.h5")
print("SMOKE OK", round(time.time() - t0, 1), "s")
