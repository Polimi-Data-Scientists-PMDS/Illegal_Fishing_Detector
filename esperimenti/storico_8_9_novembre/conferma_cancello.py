"""Rilevatore scelto (fissato prima di vedere i semi 2 e 3): oggi + orizzonte 30 min globale,
contando solo i punti con SOG alla partenza >= 2 nodi; soglia = quantile 5e-4 dei punti di
calibrazione che passano il cancello. Confronto con oggi e con l'orizzonte senza cancello."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402

an_ = ["salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
INI = rf.INIZIO


def rileva(z, g, q):
    H = int(z["H"])
    nomi = list(rf.ta.ANOMALIE) + ["norm", "calm"]
    G = lambda n: np.pad(z[f"sog_{n}"][:, :-H] >= g, ((0, 0), (H, 0)))
    v = np.isfinite(z["P_cal"]) & G("cal")
    t = np.quantile(z["P_cal"][v], q)
    out = {}
    for n in nomi:
        with np.errstate(invalid="ignore"):
            out[n] = (np.isfinite(z[f"P_{n}"]) & (z[f"P_{n}"] < t) & G(n)) | z[f"A_{n}"]
    return out


def riga(nome, A, z):
    mov, lente = z["mov"], z["lente"]
    q = lambda X: X[:, INI:].any(1).mean()
    print(f"  {nome:34s}" + " ".join(f"{q(A[x]):7.1%}" for x in an_)
          + f"   {A['norm'][mov].any(1).mean():5.1%}  {A['norm'][lente].any(1).mean():5.1%}")


somma = {}
for nome in sys.argv[1:]:
    z = np.load(rf.DATI / f"{nome}.npz")
    print(f"\n=== {nome}   (salto, velocita, giri, virate | falsi movimento, lente)")
    A0 = {n: z[f"A_{n}"] for n in list(rf.ta.ANOMALIE) + ["norm", "calm"]}
    riga("oggi", A0, z)
    for g, q in ((0, 1e-3), (0, 5e-4), (2, 1e-3), (2, 5e-4)):
        riga(f"orizzonte SOG>={g} q={q:g}", rileva(z, g, q), z)
    A = rileva(z, 2, 5e-4)
    sog = z["sog_prova"][:, INI - 1]
    for a_, b_ in ((2, 7), (7, 10), (10, 99)):
        m = (sog >= a_) & (sog < b_)
        print(f"    SOG {a_}-{b_} n={m.sum():4d} " + " ".join(f"{A[x][m][:, INI:].any(1).mean():7.1%}" for x in an_))
