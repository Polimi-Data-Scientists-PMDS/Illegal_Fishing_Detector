"""Prova del modulo di inferenza sul modello v1 con una nave vera."""
import sys, time
import numpy as np, pandas as pd
REPO = "/Users/wax/codici/Illegal_Fishing_Detector"
sys.path.insert(0, f"{REPO}/training/solo_training_locale")
import inferenza_locale as inf

t0 = time.time()
model, conf, stats = inf.carica_modello(f"{REPO}/training/checkpoints/300s", "best")
fo = conf["feature_order"]
df = pd.read_csv(f"{REPO}/dataset_dnmk/dataset_pulito/300s/validation/block_2024-11-01_to_2024-11-10_clean_300s.csv", nrows=400_000)
# navi con piu' punti in movimento
g = df[df.SOG > 3].groupby("MMSI").size().sort_values(ascending=False)
mmsi = g.index[:6].tolist()
print("navi", mmsi)
nave = df[df.MMSI == mmsi[0]]
fin = inf.finestre_da_traccia(nave, conf, stats)
print("finestre", fin["x"].shape, set(fin["esiti"]))
out = inf.punteggi_a_lotti(model, fin["x"], fin["mask"], campioni=8)
print({k: v.shape for k, v in out.items()})
print("elbo mediana", np.nanmedian(out["elbo"]))
# proiezione: n=1 e n=12
ctx = nave.iloc[:20]
p1 = inf.predict_nth_future_point(ctx, model, stats, fo, 1, conf)
p12 = inf.predict_nth_future_point(ctx, model, stats, fo, 12, conf)
print("p1", inf.denormalizza(p1[None], stats, fo)[0].round(4))
print("vero 21", nave.iloc[20][["Latitude", "Longitude", "SOG", "COG"]].tolist())
ris = inf.evaluate_prediction_accuracy(df[df.MMSI.isin(mmsi)], model, stats, fo, 300, 1, 20, conf, max_finestre=30, campioni=8, plot=False)
# soglie da tutte le finestre delle 6 navi
P, LA, LO = [], [], []
for m in mmsi:
    f = inf.finestre_da_traccia(df[df.MMSI == m], conf, stats)
    ok = [k for k, e in enumerate(f["esiti"]) if e == "ok"]
    o = inf.punteggi_a_lotti(model, f["x"][ok], f["mask"][ok], 8)
    raw = f["raw"][ok]
    v = f["mask"][ok][:, 1:] > 0
    P.append(o["elbo"][v]); LA.append(raw[:, 1:, fo.index("Latitude")][v]); LO.append(raw[:, 1:, fo.index("Longitude")][v])
soglie = inf.calcola_soglie(np.concatenate(P), np.concatenate(LA), np.concatenate(LO), min_punti=20)
print("soglia globale", soglie["globale"], "celle", len(soglie["celle"]))
r = inf.rileva_anomalie_traccia(nave, model, conf, stats, soglie, campioni=8)
print(r[["esito_finestra", "punteggio", "soglia", "sospetto", "anomalia"]].describe(include="all").T[["count", "mean", "freq"]])
print("sospetti", int(r.sospetto.sum()), "anomali", int(r.anomalia.sum()), "su", len(r))
fut = nave.iloc[20:21].copy()
print("punto vero anomalo?", inf.detect_anomaly_future_prediction(ctx, fut, model, stats, fo, conf=conf, soglie=soglie))
fut2 = fut.copy(); fut2["Latitude"] += 0.05; fut2["SOG"] = 40.0
print("punto spostato 5 km anomalo?", inf.detect_anomaly_future_prediction(ctx, fut2, model, stats, fo, conf=conf, soglie=soglie))
print("contrario", inf.contrario_detection([0]*10 + [1]*6 + [0]*10))
print("OK", round(time.time() - t0, 1), "s")
