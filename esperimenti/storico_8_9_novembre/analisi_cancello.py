"""Orizzonte solo dove la nave alla partenza va almeno a g nodi: quanti falsi allarmi e quante
anomalie si perdono. Dai punteggi salvati da rilevatore_fuso.py (semi 0 e 1)."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402

an_ = ["salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
INI = rf.INIZIO
for nome in sys.argv[1:]:
    z = np.load(rf.DATI / f"{nome}.npz")
    H = int(z["H"])
    mov, lente = z["mov"], z["lente"]
    quota = lambda A: A[:, INI:].any(1).mean()
    tutta = lambda A: A.any(1).mean()
    nomi = list(rf.ta.ANOMALIE) + ["norm", "calm", "cal"]
    sog = {n: z[f"sog_{n}"] for n in nomi}
    lat = {n: z[f"lat_{n}"] for n in nomi}
    lon = {n: z[f"lon_{n}"] for n in nomi}
    A0 = {n: z[f"A_{n}"] for n in rf.ta.ANOMALIE + ["norm", "calm"]}
    # da dove vengono i falsi allarmi dell'orizzonte (globale q 1e-3) sulle normali in movimento
    ok = np.isfinite(z["P_cal"])
    t = np.quantile(z["P_cal"][ok], 1e-3)
    with np.errstate(invalid="ignore"):
        F = np.isfinite(z["P_norm"]) & (z["P_norm"] < t)
    r_, c_ = np.nonzero(F & mov[:, None])
    s0 = sog["norm"][r_, c_ - H]
    print(f"\n=== {nome}: punti di allarme dell'orizzonte (q 1e-3) sulle normali in movimento: {len(r_)}; "
          f"SOG alla partenza <2: {np.mean(s0 < 2):.0%}, 2-4: {np.mean((s0 >= 2) & (s0 < 4)):.0%}, "
          f"4-7: {np.mean((s0 >= 4) & (s0 < 7)):.0%}, >=7: {np.mean(s0 >= 7):.0%}")
    for tipo, passo, k in (("globale", None, None), ("zona", 0.3, 1000), ("zona", 0.5, 1000)):
        if tipo == "globale":
            Q = {n: z[f"P_{n}"] for n in nomi}
        else:
            pz = rf.PerZona(z["P_cal"], lat["cal"], lon["cal"], H, passo=passo, k=k)
            Q = {n: pz.normalizza(z[f"P_{n}"], lat[n], lon[n]) for n in nomi}
        for g in (0, 2, 3, 4, 6):
            # cancello: conta solo i punti con SOG alla partenza >= g; soglia dal quantile dei punti che passano
            G = {}
            for n in nomi:
                gs = np.zeros_like(Q[n], dtype=bool)
                gs[:, H:] = sog[n][:, :-H] >= g
                G[n] = gs
            v = np.isfinite(Q["cal"]) & G["cal"]
            for q in (1e-3, 7e-4, 5e-4):
                tq = np.quantile(Q["cal"][v], q)
                with np.errstate(invalid="ignore"):
                    A = {n: (np.isfinite(Q[n]) & (Q[n] < tq) & G[n]) | A0[n] for n in A0}
                print(f"  {tipo:7s} {str(passo or ''):4s} SOG>={g} q={q:<7g}" + " ".join(f"{quota(A[x]):7.1%}" for x in an_)
                      + f"  f.mov {tutta(A['norm'][mov]):5.1%}  f.lente {tutta(A['norm'][lente]):5.1%}")
