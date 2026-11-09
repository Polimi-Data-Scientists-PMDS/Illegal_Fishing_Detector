"""Quali sequenze di validazione fanno esplodere la loss all'epoca 15 (val 2829)?
Loss per passo = -log p(x|z) + KL, come eval_step. Confronta epoche 14, 15, 40."""
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

REPO = "/Users/wax/codici/Illegal_Fishing_Detector"
sys.path.insert(0, f"{REPO}/training/solo_training_locale")
import inferenza_locale as inf  # noqa: E402

CK = f"{REPO}/training/checkpoints/300s_v2"
d = np.load(f"{CK}/sequences_validation.npz")
print({k: d[k].shape for k in d.files})
x, m = d["x"].astype(np.float32), d["mask"].astype(np.float32)
raw = d["x_raw"] if "x_raw" in d.files else None

risultati = {}
for ep in [14, 15, 40]:
    model, conf, stats = inf.carica_modello(CK, ep)
    fo = conf["feature_order"]
    per_seq = np.zeros(len(x))
    per_passo = np.zeros((len(x), x.shape[1] - 1), dtype=np.float32)
    for s in range(0, len(x), 512):
        out = model(x[s:s + 512], seq_mask=m[s:s + 512], training=False)
        lp = out["log_p_x_given_z"].numpy()
        kl = out["kl"].numpy()
        vm = m[s:s + 512, 1:]
        per_passo[s:s + 512] = (-lp + kl) * vm
    per_seq = per_passo.sum(1)
    tot = per_passo.sum() / m[:, 1:].sum()
    risultati[ep] = per_passo
    ordine = np.argsort(-per_passo.max(1))
    print(f"\n=== epoca {ep}: loss media {tot:.3f}; passi con loss > 1000: {(per_passo > 1000).sum()}, > 100: {(per_passo > 100).sum()}")
    for i in ordine[:8]:
        t = int(per_passo[i].argmax()) + 1
        print(f"  seq {i}: passo {t} loss {per_passo[i].max():.1f} | somma seq {per_seq[i]:.1f}")
    # contributo dei 10 passi peggiori alla somma totale
    flat = np.sort(per_passo.ravel())[::-1]
    print(f"  la somma dei 10 passi peggiori vale {flat[:10].sum():.0f}; la somma totale {flat.sum():.0f}"
          f" su {int(m[:, 1:].sum())} passi")

# dettaglio delle sequenze peggiori all'epoca 15: feature denormalizzate attorno al passo
p15 = risultati[15]
fo = conf["feature_order"]
for i in np.argsort(-p15.max(1))[:3]:
    t = int(p15[i].argmax()) + 1
    xr = inf.denormalizza(x[i], stats, fo)
    print(f"\nseq {i}, passo {t} (ep14 {risultati[14][i, t-1]:.1f}, ep15 {p15[i, t-1]:.1f}, ep40 {risultati[40][i, t-1]:.1f})")
    print("   " + "  ".join(f"{f:>9}" for f in fo))
    for k in range(max(t - 3, 0), min(t + 2, x.shape[1])):
        print(f"{k:2d} " + "  ".join(f"{v:9.4f}" for v in xr[k]) + ("   <--" if k == t else ""))
