"""Punti estremi subito dopo un buco nel segnale (> 15 min) contati a parte ('buco AIS') invece che
come anomalia di movimento. Semi 0-3, v9c e v5; con e senza orizzonte (cancello SOG >= 2, q 5e-4)."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402
import conferma_cancello as cc  # noqa: E402

inf, ta = rf.inf, rf.ta
fo = rf.til.FEATURE_ORDER
an_ = cc.an_
INI = rf.INIZIO
BUCO = 900.0
medie = {}
for seme in (0, 1, 2, 3):
    d = rf.prepara(seed=seme)
    dt = {an: d.serie[an][..., fo.index("delta_t")] for an in ta.ANOMALIE}
    dt["norm"] = d.raw8[d.i_norm][..., fo.index("delta_t")]
    dt["calm"] = d.serie_cal[..., fo.index("delta_t")]
    for mod in (sys.argv[1:] or ["300s_v9c_best", "300s_v5_best"]):
        z = np.load(rf.DATI / (mod + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
        mov, lente = z["mov"], z["lente"]
        eps, t_estr = float(z["epsilon"]), float(z["t_estr"])
        Ao = cc.rileva(z, 2, 5e-4)
        ris = {}
        for n in list(ta.ANOMALIE) + ["norm", "calm"]:
            S, s, so = z[f"S_{n}"], z[f"s_{n}"], z[f"sog_{n}"]
            prima = np.concatenate([so[:, :1], so[:, :-1]], 1)
            C = S & ~((so < inf.SOG_FERMO_CONTRARIO) & (prima < inf.SOG_FERMO_CONTRARIO))
            with np.errstate(invalid="ignore"):
                E = S & (s < t_estr)
            contr = ta.contrario_matrice(inf, C, eps) > 0
            oggi_b = contr | (E & (dt[n] <= BUCO))
            orizz = Ao[n] & ~z[f"A_{n}"]                 # solo la parte dell'orizzonte
            ris[n] = {"oggi": z[f"A_{n}"], "oggi+orizz": Ao[n], "buchi a parte": oggi_b,
                      "buchi a parte+orizz": oggi_b | orizz, "buco": E & (dt[n] > BUCO)}
        print(f"\n=== {mod} seme {seme}   (salto, velocita, giri, virate | falsi movimento, lente)")
        for k in ("oggi", "oggi+orizz", "buchi a parte", "buchi a parte+orizz"):
            v = [ris[x][k][:, INI:].any(1).mean() for x in an_] + [ris["norm"][k][mov].any(1).mean(),
                                                                   ris["norm"][k][lente].any(1).mean()]
            medie.setdefault((mod, k), []).append(v)
            print(f"  {k:24s}" + " ".join(f"{x:7.1%}" for x in v[:4]) + f"   {v[4]:5.1%}  {v[5]:5.1%}")
        print(f"  sequenze normali in movimento con un 'buco AIS' segnalato: {ris['norm']['buco'][mov].any(1).mean():.1%}")
print("\n=== media dei 4 semi")
for (mod, k), vv in medie.items():
    v = np.mean(vv, 0)
    print(f"  {mod:14s} {k:24s}" + " ".join(f"{x:7.1%}" for x in v[:4]) + f"   {v[4]:5.1%}  {v[5]:5.1%}")
