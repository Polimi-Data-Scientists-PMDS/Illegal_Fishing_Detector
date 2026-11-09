"""La v9c caricata dal codice proposto (proposta_repo/) da' gli stessi numeri di quella degli
script di prova (esperimento_v9.carica_v9)?

Due processi separati (i due codici hanno moduli con lo stesso nome):
  python prova_equivalenza.py vecchio CARTELLA   # script di prova -> equivalenza_vecchio.npz
  python prova_equivalenza.py nuovo CARTELLA     # codice proposto -> confronto

Senza estrazioni a caso (latente = media del posterior o del prior), quindi i numeri devono essere
uguali: per 500 sequenze di validazione e ogni passo, media e log p del generativo con la fiducia
appresa, media con la fiducia fissa 1 (previsione) e i valori della fiducia; poi 6 passi previsti
dal punto 19 (latente = media del prior, fiducia di previsione).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
SCRATCH = QUI.parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
CK = REPO / "training" / "checkpoints"


def misura(model, x, m, forza):
    """forza(cell, valore) -> contesto che fissa la fiducia (None = appresa) e ritorna una
    funzione gen(le, ro, xp, xt) per quel modo."""
    tf = sys.modules["tensorflow"]
    cell = model.cell
    xb = tf.constant(x, tf.float32)
    st = cell.get_initial_state(batch_size=xb.shape[0])
    (h, c), lat = st
    gm, gl, g1, fid = [], [], [], []
    stati = {}
    for t in range(1, xb.shape[1]):
        xp, xt = xb[:, t - 1], xb[:, t]
        ro, (h, c) = cell.rnn_cell(tf.concat([cell.data_feat_extractor(xp), lat], -1), states=[h, c])
        prior = cell.prior(ro)
        q = cell.approx_posterior(ro, cell.data_feat_extractor(xt), prior_mu=prior.loc)
        le = cell.latent_feat_extractor(q.loc)
        g = forza(cell, None)(le, ro, xp, xt)
        gm.append(g.mean().numpy()); gl.append(g.log_prob(xt).numpy())
        g1.append(forza(cell, 1.0)(le, ro, xp, xt).mean().numpy())
        fid.append((1.0 + cell.fiducia(tf.concat([le, ro], -1))).numpy())
        lat = le
        if t == 19:
            stati = (h, c, lat)
    # 6 passi previsti dal punto 19 con la fiducia di previsione e il tempo previsto
    h, c, lat = stati
    xp = xb[:, 19]
    prev = []
    for _ in range(6):
        ro, (h, c) = cell.rnn_cell(tf.concat([cell.data_feat_extractor(xp), lat], -1), states=[h, c])
        lp = cell.latent_feat_extractor(cell.prior(ro).loc)
        xp = forza(cell, "previsione")(lp, ro, xp, None).mean()
        lat = lp
        prev.append(xp.numpy())
    S = lambda l: np.stack(l, 1)
    return {"media": S(gm), "logp": S(gl), "media_f1": S(g1), "fiducia": S(fid), "previsione": S(prev)}


def dati():
    d = np.load(CK / "300s_v3" / "sequences_validation.npz")
    idx = np.sort(np.random.default_rng(5).choice(len(d["x"]), 500, replace=False))
    return d["x"][idx], d["mask"][idx]


def vecchio(cartella):
    sys.path.insert(0, str(SCRATCH))
    import esperimento_v9 as e9
    model, conf = e9.carica_v9(cartella, "best")
    cell = model.cell

    def forza(cell, v):
        def gen(le, ro, xp, xt):
            f = cell._fid_previsione if v == "previsione" else v
            object.__setattr__(cell, "_fid_forza", f)
            try:
                return cell.generativa(le, ro, xp, xt)
            finally:
                object.__setattr__(cell, "_fid_forza", None)
        return gen
    x, m = dati()
    out = misura(model, x, m, forza)
    np.savez(QUI / "equivalenza_vecchio.npz", **out)
    print("salvato", {k: v.shape for k, v in out.items()})


def nuovo(cartella):
    spec = importlib.util.spec_from_file_location("inferenza_locale", QUI / "inferenza_locale.py")
    sys.path.insert(0, str(QUI))
    inf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inf)
    import train_in_locale as til
    assert Path(til.__file__).parent == QUI, til.__file__
    model, conf, stats = inf.carica_modello(str(CK / cartella), "best")

    def forza(cell, v):
        f = cell.fiducia_previsione if v == "previsione" else v
        return lambda le, ro, xp, xt: cell.generativa(le, ro, xp, xt, fiducia=f)
    x, m = dati()
    out = misura(model, x, m, forza)
    ref = np.load(QUI / "equivalenza_vecchio.npz")
    ok = m[:, 1:] > 0
    for k in out:
        a, b = out[k], ref[k]
        if k == "previsione":
            diff = np.abs(a - b).max()
        else:
            diff = np.abs(a - b)[ok].max()
        print(f"{k:10s} differenza massima {diff:.3e}  (scala {np.abs(b).max():.2e})")
    # la fiducia fissa 1 deve dare una base diversa da quella appresa (altrimenti la prova non vede niente)
    print(f"media appresa vs fiducia 1: differenza massima {np.abs(out['media'] - out['media_f1'])[ok].max():.3e}")
    print(f"fiducia appresa: mediana {np.median(out['fiducia'][ok], 0)}")


if __name__ == "__main__":
    {"vecchio": vecchio, "nuovo": nuovo}[sys.argv[1]](sys.argv[2])
