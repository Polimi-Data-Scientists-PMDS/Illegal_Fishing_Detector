import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "/Users/wax/codici/Illegal_Fishing_Detector/test")
import test_marcs as tm
til, inf = tm.til, tm.inf
stats = tm.stats_finte()
conf = til.model_config_dict(til.cfg, stats, til.FEATURE_ORDER)
model = til.build_model_from_config(conf, random_seed=5)
df = tm.traccia(100)
df.loc[60:, "Timestamp"] += pd.Timedelta(hours=3)
fin = inf.finestre_scorrevoli(df, conf, stats)
print(fin["x"].shape, fin["punto"][:5], fin["storia"][[0, 1, 31, 32, 59, 60, 61, 99]])
# uguaglianza con window_to_raw_sequence
T = 32; fo = til.FEATURE_ORDER
d = fin["df"]; tagli = [0, 60, 100]
err = 0
for k, (i, st) in enumerate(zip(fin["punto"], fin["storia"])):
    w = d.iloc[i - st:i + 1]
    x, m, e = til.window_to_raw_sequence(w, T, fo, 3600, drop_moored=False)
    err = max(err, np.abs(x - fin["raw"][k]).max(), np.abs(m - fin["mask"][k]).max())
print("differenza massima con window_to_raw_sequence:", err)
soglie = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": 1e9, "n_punti": 0, "celle": {}, "estrema": -1e9}
t = time.time(); r = inf.rileva_anomalie_traccia(df, model, conf, stats, soglie, campioni=4); print("scorrevole", round(time.time() - t, 2), "s")
r0 = inf.rileva_anomalie_traccia(df, model, conf, stats, soglie, campioni=4, scorrevole=False)
print("sospetti scorrevole (dove no):", np.flatnonzero(~r.sospetto.to_numpy()).tolist())
print("sospetti consecutive (dove no):", np.flatnonzero(~r0.sospetto.to_numpy()).tolist())
print(r[["storia", "punteggio", "esito_finestra"]].iloc[[0, 1, 4, 31, 32, 33, 60, 64, 99]])
