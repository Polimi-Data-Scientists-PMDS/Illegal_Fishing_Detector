"""Falsi allarmi del rilevamento di oggi sulle normali in movimento: punto estremo o a contrario,
e a che velocita' e' la nave nel punto estremo."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402

for nome in sys.argv[1:]:
    z = np.load(rf.DATI / f"{nome}.npz")
    mov = z["mov"]
    with np.errstate(invalid="ignore"):
        E = z["S_norm"] & (z["s_norm"] < float(z["t_estr"]))
    A = z["A_norm"]
    seq_A, seq_E = A[mov].any(1), E[mov].any(1)
    seq_C = (A & ~E)[mov].any(1)
    r_, c_ = np.nonzero(E & mov[:, None])
    so = z["sog_norm"][r_, c_]
    so_p = z["sog_norm"][r_, c_ - 1]
    # anomalie: quanti salti presi solo dal punto estremo, e con SOG del punto < 1
    with np.errstate(invalid="ignore"):
        Es = z["S_salto"] & (z["s_salto"] < float(z["t_estr"]))
    print(f"{nome}: falsi in movimento {seq_A.mean():.1%} = estremo {seq_E.mean():.1%}, a contrario {seq_C.mean():.1%}; "
          f"punti estremi {len(so)}: SOG < 1 (lui e il prima) {np.mean((so < 1) & (so_p < 1)):.0%}, SOG < 2 {np.mean(so < 2):.0%}; "
          f"salti presi dal punto estremo {Es[:, rf.INIZIO:].any(1).mean():.1%}")
