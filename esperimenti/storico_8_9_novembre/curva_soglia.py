"""Quanto si trova e quanti falsi allarmi al variare della soglia dell'orizzonte (cancello SOG >= 2),
media dei 4 semi, v9c; con i buchi nel segnale contati come anomalia (oggi) o a parte."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402
import conferma_cancello as cc  # noqa: E402

inf, ta = rf.inf, rf.ta
fo = rf.til.FEATURE_ORDER
INI = rf.INIZIO
QS = (2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 2e-3)
tab = {}
for seme in (0, 1, 2, 3):
    d = rf.prepara(seed=seme)
    dt = {an: d.serie[an][..., fo.index("delta_t")] for an in ta.ANOMALIE}
    dt["norm"] = d.raw8[d.i_norm][..., fo.index("delta_t")]
    z = np.load(rf.DATI / ((sys.argv[1] if len(sys.argv) > 1 else "300s_v9c_best") + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
    mov, lente = z["mov"], z["lente"]
    eps, t_estr = float(z["epsilon"]), float(z["t_estr"])
    base = {}
    for n in list(ta.ANOMALIE) + ["norm"]:
        S, s, so = z[f"S_{n}"], z[f"s_{n}"], z[f"sog_{n}"]
        prima = np.concatenate([so[:, :1], so[:, :-1]], 1)
        C = S & ~((so < inf.SOG_FERMO_CONTRARIO) & (prima < inf.SOG_FERMO_CONTRARIO))
        with np.errstate(invalid="ignore"):
            E = S & (s < t_estr)
        base[n] = {"oggi": z[f"A_{n}"], "buchi": (ta.contrario_matrice(inf, C, eps) > 0) | (E & (dt[n] <= 900))}
    for q in QS + (0,):
        Ao = cc.rileva(z, 2, q) if q else {n: z[f"A_{n}"] for n in base}
        for modo in ("oggi", "buchi"):
            A = {n: base[n][modo] | (Ao[n] & ~z[f"A_{n}"]) for n in base}
            v = [A[x][:, INI:].any(1).mean() for x in cc.an_] + [A["norm"][mov].any(1).mean(), A["norm"][lente].any(1).mean()]
            tab.setdefault((modo, q), []).append(v)
print(f"{sys.argv[1] if len(sys.argv) > 1 else '300s_v9c_best'}, media di 4 campioni   (salto, velocita, giri, virate | falsi movimento, lente)")
for modo, nome in (("oggi", "buchi contati come anomalia"), ("buchi", "buchi nel segnale a parte")):
    print(f"  {nome}")
    for q in (0,) + QS:
        v = np.mean(tab[(modo, q)], 0)
        lo, hi = np.min(tab[(modo, q)], 0)[4], np.max(tab[(modo, q)], 0)[4]
        et = "senza orizzonte" if q == 0 else f"orizzonte q={q:g}"
        print(f"    {et:20s}" + " ".join(f"{x:7.1%}" for x in v[:4]) + f"   {v[4]:5.1%} ({lo:.1%}-{hi:.1%})  {v[5]:5.1%}")
