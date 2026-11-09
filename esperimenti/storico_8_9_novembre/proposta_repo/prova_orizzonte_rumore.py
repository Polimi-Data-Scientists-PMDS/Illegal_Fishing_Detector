"""Quanto variano i risultati del punteggio a orizzonte proposto solo per il caso (K = 8 traiettorie)?
Due ripetizioni con semi diversi: correlazione dei ranghi fra le due e quote trovate, ognuna con la sua
soglia e con la soglia dell'altra; in piu' i punteggi vecchi con la soglia nuova e viceversa."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
SCRATCH = QUI.parent
CK = Path.home() / "codici" / "Illegal_Fishing_Detector" / "training" / "checkpoints"
spec = importlib.util.spec_from_file_location("inferenza_locale", QUI / "inferenza_locale.py")
sys.path.insert(0, str(QUI))
inf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inf)
import train_in_locale as til  # noqa: E402
tf = til.tf
cartella, seme = sys.argv[1], int(sys.argv[2])
model, conf, stats = inf.carica_modello(str(CK / cartella), "best")
fo = list(conf["feature_order"])
z = np.load(QUI / f"orizzonte_dati_seme{seme}.npz")
vec = np.load(SCRATCH / "rilevatore_dati" / (f"{cartella}_best" + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
H = inf.passi_orizzonte(conf)
T = 32
orig = np.arange(inf.PASSI_RISCALDAMENTO, T - H)
norm = lambda r: inf.normalize_sequences(r, stats, fo)
G = lambda sog: np.pad(sog[:, :-H] >= 2.0, ((0, 0), (H, 0)))


K = int(sys.argv[3]) if len(sys.argv) > 3 else 8


def P_su_T(r, m):
    P = inf.punteggi_orizzonte(model, conf, stats, norm(r), m, np.broadcast_to(orig, (len(r), len(orig))), K)
    out = np.full((len(r), T), np.nan)
    out[:, orig + H] = P
    return out


rip = []
for s in (1, 2, 3):
    inf._ROLLOUT_ORIZZONTE.clear()          # la funzione TF tiene il seme di quando e' stata tracciata
    tf.random.set_seed(s)
    d = {"cal": P_su_T(z["cal_x"], z["cal_m"])}
    for n in ("giri_lenti", "deviazione_90"):
        d[n] = P_su_T(z[f"{n}_x"], np.ones((1000, T), np.float32))
    d["norm"] = P_su_T(z["norm_x"], z["norm_m"])
    v = np.isfinite(d["cal"]) & G(vec["sog_cal"])
    d["t"] = np.quantile(d["cal"][v], 5e-4)
    rip.append(d)
v = np.isfinite(vec["P_cal"]) & G(vec["sog_cal"])
vecchio = {n: vec[f"P_{n}"] for n in ("giri_lenti", "deviazione_90", "norm")}
vecchio["t"] = np.quantile(vec["P_cal"][v], 5e-4)
mov = z["mov"]


def quote(d, t):
    r = []
    for n in ("giri_lenti", "deviazione_90", "norm"):
        with np.errstate(invalid="ignore"):
            f = np.isfinite(d[n]) & (d[n] < t) & G(vec[f"sog_{n}"])
        r.append(f[mov].any(1).mean() if n == "norm" else f[:, 16:].any(1).mean())
    return " ".join(f"{x:6.1%}" for x in r)


print("                         soglia     giri  virate  falsi mov")
print(f"K = {K}")
for nome, d in [("vecchio", vecchio)] + [(f"nuovo seme {i + 1}", d) for i, d in enumerate(rip)]:
    print(f"{nome:14s} sua soglia {d['t']:9.2f}  {quote(d, d['t'])}")
print(f"vecchio con la soglia del nuovo seme 1: {quote(vecchio, rip[0]['t'])}")
print(f"nuovo seme 1 con la soglia vecchia:     {quote(rip[0], vecchio['t'])}")
for n in ("giri_lenti", "deviazione_90", "norm"):
    a, b = rip[0][n], rip[1][n]
    ok = np.isfinite(a) & np.isfinite(b)
    rk = lambda u: np.argsort(np.argsort(u))
    print(f"{n:14s} correlazione dei ranghi fra due ripetizioni del nuovo: {np.corrcoef(rk(a[ok]), rk(b[ok]))[0, 1]:.3f}")
