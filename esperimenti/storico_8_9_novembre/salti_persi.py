"""Salti di 3 km verso nord non trovati: dipende dalla rotta della nave (salto lungo la rotta o di lato)?"""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402
import conferma_cancello as cc  # noqa: E402

fo = rf.til.FEATURE_ORDER
for seme in (0, 1):
    d = rf.prepara(seed=seme)
    z = np.load(rf.DATI / ("300s_v9c_best" + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
    A = cc.rileva(z, 2, 5e-4)["salto"][:, rf.INIZIO:].any(1)
    r = d.serie["nessuna"]
    cog = np.degrees(np.arctan2(r[:, rf.INIZIO - 1, fo.index("COG_sin")], r[:, rf.INIZIO - 1, fo.index("COG_cos")])) % 360
    sog = r[:, rf.INIZIO - 1, fo.index("SOG")]
    dt = d.serie["salto"][:, rf.INIZIO, fo.index("delta_t")]
    rel = np.minimum(cog, 360 - cog)        # 0 = la nave va verso nord (salto in avanti), 180 = verso sud
    print(f"seme {seme}: salti trovati {A.mean():.1%}")
    for a_, b_, nome in ((0, 30, "nave verso nord (salto in avanti)"), (30, 60, "30-60 gradi"), (60, 120, "di lato"),
                         (120, 150, "120-150"), (150, 181, "nave verso sud (salto all'indietro)")):
        m = (rel >= a_) & (rel < b_)
        print(f"  {nome:38s} n={m.sum():4d} trovati {A[m].mean():6.1%}")
    for a_, b_ in ((2, 7), (7, 12), (12, 99)):
        m = (sog >= a_) & (sog < b_) & (rel < 30)
        print(f"  verso nord, SOG {a_}-{b_}: n={m.sum():3d} trovati {A[m].mean():6.1%}")
    print(f"  intervallo del punto col salto > 15 min: {np.mean(dt > 900):.1%} (trovati {A[dt > 900].mean() if (dt > 900).any() else float('nan'):.0%})")
