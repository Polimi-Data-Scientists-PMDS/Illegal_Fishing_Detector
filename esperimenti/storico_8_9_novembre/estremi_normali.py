"""Come sono fatti i punti 'estremi' (ELBO sotto il quantile 1e-3) delle sequenze normali in movimento."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402

seme = int(sys.argv[1]) if len(sys.argv) > 1 else 0
z = np.load(rf.DATI / ("300s_v9c_best.npz" if seme == 0 else f"300s_v9c_best_seme{seme}.npz"))
d = rf.prepara(seed=seme)
fo = rf.til.FEATURE_ORDER
r = d.raw8[d.i_norm]
assert np.allclose(r[..., fo.index("Latitude")], z["lat_norm"], equal_nan=True)
mov = z["mov"]
with np.errstate(invalid="ignore"):
    E = z["S_norm"] & (z["s_norm"] < float(z["t_estr"])) & mov[:, None]
ii, tt = np.nonzero(E)
R = 6371000.0
la, lo = r[..., fo.index("Latitude")], r[..., fo.index("Longitude")]
dt = r[..., fo.index("delta_t")]
sog = r[..., fo.index("SOG")]
cog = np.degrees(np.arctan2(r[..., fo.index("COG_sin")], r[..., fo.index("COG_cos")]))
cats = {"intervallo > 15 min": 0, "velocita' implicita lontana dalla SOG (>2x o >5 nodi di differenza)": 0,
        "SOG cambia > 5 nodi": 0, "rotta cambia > 60 gradi": 0, "altro": 0}
righe = []
for i, t in zip(ii, tt):
    dist = R * np.hypot(np.radians(la[i, t] - la[i, t - 1]),
                        np.radians(lo[i, t] - lo[i, t - 1]) * np.cos(np.radians(la[i, t])))
    v_imp = dist / max(dt[i, t], 1) / 0.514444
    sm = 0.5 * (sog[i, t] + sog[i, t - 1])
    dcog = abs((cog[i, t] - cog[i, t - 1] + 180) % 360 - 180)
    if dt[i, t] > 900:
        k = "intervallo > 15 min"
    elif abs(v_imp - sm) > 5 or (sm > 1 and (v_imp > 2 * sm or v_imp < 0.5 * sm)):
        k = "velocita' implicita lontana dalla SOG (>2x o >5 nodi di differenza)"
    elif abs(sog[i, t] - sog[i, t - 1]) > 5:
        k = "SOG cambia > 5 nodi"
    elif dcog > 60:
        k = "rotta cambia > 60 gradi"
    else:
        k = "altro"
    cats[k] += 1
    righe.append(f"  dt {dt[i, t]:6.0f} s  dist {dist:7.0f} m  v.impl {v_imp:5.1f}  SOG {sog[i, t - 1]:4.1f}->{sog[i, t]:4.1f}  "
                 f"rotta {cog[i, t - 1]:6.1f}->{cog[i, t]:6.1f}  ELBO {z['s_norm'][i, t]:7.1f}  [{k}]")
print(f"seme {seme}: {len(ii)} punti estremi su {E.any(1).sum()} sequenze normali in movimento")
for k, v in cats.items():
    print(f"  {k}: {v} ({v / max(len(ii), 1):.0%})")
print("\n".join(righe[:25]))
