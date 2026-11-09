"""Diagnosi del modello a 30 s in proiezione: velocita' e intervallo previsti passo per passo,
errore al primo passo contro la regola (stessi tratti di traiettorie_cadenze)."""
import sys
import numpy as np
import traiettorie_cadenze as tc
from traiettorie_cadenze import inf, til, ov, CHECKPOINT_BASE, avanza_dritto, haversine_m

spec = sys.argv[1] if len(sys.argv) > 1 else "30s_campione6_v5:1"
rng = np.random.default_rng(0); til.tf.random.set_seed(0)
tr = tc.tratti(tc.leggi("300s_campione6"), tc.leggi("30s_campione6"), rng, 64)
x30 = np.stack([d["x30"] for d in tr])
fo8 = til.FEATURE_ORDER
model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / spec.split(":")[0]), spec.split(":")[1])
fo = list(conf["feature_order"]); idx = [fo8.index(f) for f in fo]
xn = inf.normalize_sequences(x30[..., idx], stats, fo)
H, F = tc.H30, tc.F30
for tv in (False, True):
    f = ov.proietta_tutte(model, 4, H, F, False, tempi_veri=tv)
    p = inf.denormalizza(np.asarray(f(til.tf.constant(xn))), stats, fo)   # (4, N, F, D)
    sog, dt = p[..., fo.index("SOG")], p[..., fo.index("delta_t")]
    sp = np.hypot(p[..., fo.index("dN")], p[..., fo.index("dE")])
    print(f"tempi veri={tv}")
    for s in [0, 1, 2, 5, 10, 20, 50, 100, 200, 299]:
        print(f"  passo {s+1:3d}: SOG mediana {np.median(sog[:, :, s]):7.2f} (vera {np.median(x30[:, H + s, fo8.index('SOG')]):5.2f})"
              f"  dt mediano {np.median(dt[:, :, s]):7.1f} (vero {np.median(x30[:, H + s, fo8.index('delta_t')]):5.1f})"
              f"  spostamento mediano {np.median(sp[:, :, s]):8.1f} m  p90 {np.percentile(sp[:, :, s], 90):9.1f}")
    ult = x30[:, H - 1]
    la, lo = inf.posizioni_previste(ult[:, idx], p[0], fo)
    e1 = haversine_m(x30[:, H, 0], x30[:, H, 1], la[:, 0], lo[:, 0])
    lr, lor = avanza_dritto(ult[:, 0], ult[:, 1], ult[:, 4], ult[:, 5], ult[:, 6], x30[:, H, 7])
    er = haversine_m(x30[:, H, 0], x30[:, H, 1], lr, lor)
    print(f"  errore al primo passo (circa 30 s): modello {np.median(e1):.1f} m, regola {np.median(er):.1f} m")
