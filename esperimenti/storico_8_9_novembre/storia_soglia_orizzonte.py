"""Scelta aperta del §10.12: la soglia dell'orizzonte da tutte le origini con almeno 3 punti di storia
(come oggi) o solo da quelle con tanta storia, come sulle tracce lunghe con la finestra scorrevole (origine
al punto 25 della finestra)? Sui punteggi gia' salvati da rilevatore_fuso.py (stesse sequenze, 4 semi).

    python storia_soglia_orizzonte.py 300s_v9c_36_best
"""
import sys
import numpy as np

nome = sys.argv[1] if len(sys.argv) > 1 else "300s_v9c_36_best"
Q, INIZIO = 5e-4, 16
an = ["salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
print(f"{nome}: quantile {Q:g}, cancello SOG >= 2 all'origine")
print(f"{'seme':5s} {'origini':10s} {'n punti':>9s} {'soglia':>8s} | " + " ".join(f"{a[:8]:>8s}" for a in an)
      + f" {'nessuna':>8s} {'norm mov':>8s} {'calm':>8s}")
for seme in ("", "_seme1", "_seme2", "_seme3"):
    z = np.load(f"rilevatore_dati/{nome}{seme}.npz")
    H = int(z["H"])
    T = z["P_cal"].shape[1]

    def valutati(P, sog, omin=3, omax=None):
        """punti (N, T) con origine fra omin e omax e SOG >= 2 all'origine"""
        V = np.zeros(P.shape, bool)
        o = np.arange(omin, (omax if omax is not None else T - H - 1) + 1)
        V[:, o + H] = np.isfinite(P[:, o + H]) & (sog[:, o] >= 2.0)
        return V

    for etichetta, omin, omax in (("3-25", 3, None), ("3-15", 3, 15), ("16-25", 16, None), ("solo 25", 25, None)):
        V = valutati(z["P_cal"], z["sog_cal"], omin, omax)
        t = float(np.quantile(z["P_cal"][V], Q))

        def quota(P, sog, da=0, sel=None):
            Vp = valutati(P, sog)
            with np.errstate(invalid="ignore"):
                F = Vp & (P < t)
            F = F[sel] if sel is not None else F
            return F[:, da:].any(1).mean()
        righe = [quota(z[f"P_{a}"], z[f"sog_{a}"], INIZIO) for a in an]
        righe += [quota(z["P_nessuna"], z["sog_nessuna"], INIZIO), quota(z["P_norm"], z["sog_norm"], 0, z["mov"]),
                  quota(z["P_calm"], z["sog_calm"])]
        print(f"{seme or '0':5s} {etichetta:10s} {int(V.sum()):9d} {t:8.1f} | " + " ".join(f"{r:8.1%}" for r in righe))
