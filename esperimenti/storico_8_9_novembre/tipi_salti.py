import json, numpy as np
D = "training/checkpoints/300s_v2"
st = json.load(open(f"{D}/normalization_stats.json"))
F = ["Latitude","Longitude","dN","dE","SOG","COG_sin","COG_cos","delta_t"]
z = np.load(f"{D}/sequences.npz"); x, m = z["x"], z["mask"]
raw = {f: x[..., j]*st[f]["std"]+st[f]["mean"] for j, f in enumerate(F)}
dn, de, dt = raw["dN"], raw["dE"], raw["delta_t"]
v = np.sqrt(dn**2+de**2)/np.maximum(dt, 1)*3600/1852
valid = m > 0; valid[:, 0] = False
v[~valid] = 0
print("delta_t passi validi: min", dt[valid].min(), "quantile 0.001", np.quantile(dt[valid], 0.001))
big = v > 50
s, t = np.nonzero(big)
print("passi > 50 nodi:", big.sum(), "| delta_t di questi: min", dt[big].min(), "mediana", np.median(dt[big]))
# andata e ritorno: passo t e t+1 entrambi > 50 e la posizione t+1 torna vicino a t-1 (velocita' t-1 -> t+1 <= 50)
spike = ritorno_mancato = bordo = 0
for a, b in zip(s, t):
    if b + 1 >= 32 or m[a, b+1] == 0:
        bordo += 1; continue
    if big[a, b+1]:
        d2 = np.hypot(dn[a, b]+dn[a, b+1], de[a, b]+de[a, b+1])
        if d2/(dt[a, b]+dt[a, b+1])*3600/1852 <= 50:
            spike += 1; continue
    if b >= 2 and big[a, b-1]:
        continue  # e' il ritorno di uno spike gia' contato
    ritorno_mancato += 1
print(f"punti andata-e-ritorno (spike) {spike} | salti a senso unico {ritorno_mancato} | all'ultimo punto della finestra {bordo}")
