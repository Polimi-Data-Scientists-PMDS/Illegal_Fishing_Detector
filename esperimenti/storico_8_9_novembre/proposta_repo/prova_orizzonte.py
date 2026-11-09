"""Il punteggio a orizzonte del codice proposto (punteggi_orizzonte, soglia_orizzonte) da' gli stessi
risultati di quello degli script di prova (rilevatore_fuso.py, punteggi salvati in rilevatore_dati/)?

  python prova_orizzonte.py dati SEME               # script di prova: salva le sequenze del campione
  python prova_orizzonte.py nuovo CARTELLA SEME     # codice proposto: punteggi e confronto

Le estrazioni a caso sono diverse (K = 8 traiettorie), quindi si confrontano: la soglia (quantile
5e-4 dei punti di calibrazione che passano il cancello), la correlazione dei punteggi punto per punto
e le quote trovate dall'orizzonte con il cancello (giri lenti, virate, falsi sulle normali in movimento).
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
SCRATCH = QUI.parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
CK = REPO / "training" / "checkpoints"
NOMI = ["giri_lenti", "deviazione_90"]


def dati(seme):
    sys.path.insert(0, str(SCRATCH))
    import rilevatore_fuso as rf
    d = rf.prepara(seme)
    out = {"cal_x": d.raw8[d.i_cal], "cal_m": d.mask[d.i_cal], "norm_x": d.raw8[d.i_norm],
           "norm_m": d.mask[d.i_norm], "mov": d.gruppi["movimento"][d.i_norm]}
    for an in NOMI:
        out[f"{an}_x"] = d.serie[an]
    np.savez_compressed(QUI / f"orizzonte_dati_seme{seme}.npz", **out)
    print("salvato", {k: v.shape for k, v in out.items()})


def nuovo(cartella, seme):
    spec = importlib.util.spec_from_file_location("inferenza_locale", QUI / "inferenza_locale.py")
    sys.path.insert(0, str(QUI))
    inf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inf)
    import train_in_locale as til
    assert Path(til.__file__).parent == QUI, til.__file__
    tf = til.tf
    model, conf, stats = inf.carica_modello(str(CK / cartella), "best")
    fo = list(conf["feature_order"])
    assert fo == list(til.FEATURE_ORDER)
    z = np.load(QUI / f"orizzonte_dati_seme{seme}.npz")
    vecchio = np.load(SCRATCH / "rilevatore_dati" / (f"{cartella}_best" + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
    H = inf.passi_orizzonte(conf)
    assert H == int(vecchio["H"])
    T = z["cal_x"].shape[1]
    origini = np.arange(inf.PASSI_RISCALDAMENTO, T - H)
    tf.random.set_seed(0)
    norm = lambda r: inf.normalize_sequences(r, stats, fo)

    def P_su_T(r, m):
        P = inf.punteggi_orizzonte(model, conf, stats, norm(r), m, np.broadcast_to(origini, (len(r), len(origini))))
        out = np.full((len(r), T), np.nan)
        out[:, origini + H] = P
        return out

    ts = time.time()
    so = inf.soglia_orizzonte(model, conf, stats, norm(z["cal_x"]), z["cal_m"])
    print(f"soglia nuova {so['soglia']:.4f} su {so['n_punti']} punti ({time.time() - ts:.0f} s)")
    G = lambda sog: np.pad(sog[:, :-H] >= inf.SOG_CANCELLO_ORIZZONTE, ((0, 0), (H, 0)))
    v = np.isfinite(vecchio["P_cal"]) & G(vecchio["sog_cal"])
    t_old = np.quantile(vecchio["P_cal"][v], inf.QUANTILE_ORIZZONTE)
    print(f"soglia vecchia {t_old:.4f} su {v.sum()} punti")
    pieni = lambda r: np.ones(r.shape[:2], np.float32)
    nuovi = {an: P_su_T(z[f"{an}_x"], pieni(z[f"{an}_x"])) for an in NOMI}
    nuovi["norm"] = P_su_T(z["norm_x"], z["norm_m"])
    mov = z["mov"]
    print(f"punteggi calcolati in {time.time() - ts:.0f} s")
    for n in NOMI + ["norm"]:
        a, b = nuovi[n], vecchio[f"P_{n}"]
        ok = np.isfinite(a) & np.isfinite(b)
        ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
        rho = np.corrcoef(ra, rb)[0, 1]
        sog = vecchio[f"sog_{n}"]
        with np.errstate(invalid="ignore"):
            fa = np.isfinite(a) & (a < so["soglia"]) & G(sog)
            fb = np.isfinite(b) & (b < t_old) & G(sog)
        if n == "norm":
            qa, qb = fa[mov].any(1).mean(), fb[mov].any(1).mean()
        else:
            qa, qb = fa[:, 16:].any(1).mean(), fb[:, 16:].any(1).mean()
        print(f"{n:14s} punti {ok.sum():6d}  correlazione dei ranghi {rho:.3f}  trovate dall'orizzonte con "
              f"cancello: nuovo {qa:6.1%}  vecchio {qb:6.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "dati":
        dati(int(sys.argv[2]))
    else:
        nuovo(sys.argv[2], int(sys.argv[3]))
