"""Punteggio (ELBO del passo) in funzione dei punti di storia, sulle finestre piene di validazione."""
import sys, numpy as np
sys.path.insert(0, "/Users/wax/codici/Illegal_Fishing_Detector/training/solo_training_locale")
import inferenza_locale as inf
spec = sys.argv[1] if len(sys.argv) > 1 else "300s_v2"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
ck = f"/Users/wax/codici/Illegal_Fishing_Detector/training/checkpoints/{spec}"
model, conf, stats = inf.carica_modello(ck, "best")
d = np.load(f"{ck}/sequences_validation.npz")
x, m = d["x"], d["mask"]
pieni = np.flatnonzero(m.min(1) > 0)
idx = np.sort(np.random.default_rng(0).choice(pieni, min(n, len(pieni)), replace=False))
out = inf.punteggi_a_lotti(model, x[idx], m[idx].astype(np.float32), 8)
e = out["elbo"]                       # (n, 31): colonna j = punto con j+1 punti di storia
q31 = np.quantile(e[:, -1], 0.1)
print(f"{spec}: {len(idx)} finestre piene; soglia (10%) dall'ultimo punto, storia 31: {q31:.2f}")
print("storia  mediana  10%   quota sotto la soglia di storia 31")
for j in range(31):
    print(f"{j+1:6d} {np.median(e[:, j]):8.2f} {np.quantile(e[:, j], 0.1):6.2f}   {np.mean(e[:, j] < q31):6.1%}")
