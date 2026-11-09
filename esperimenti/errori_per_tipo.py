"""Errori di previsione della v9c 36 (e della regola "va dritta") per tipo di nave.

Stessa misura degli errori nel training della v9c (esperimento_v6.errori_orizzonte: partenza al
punto 19, 12 passi, latente medio, tempi veri, finestre in navigazione), ma su tutta la
validazione e divisa per categoria di nave (sequenze_extra.py). Serve a vedere dove il modello
sbaglia di piu' e quindi se un trattamento per tipo di nave puo' valere la pena.

  python esperimenti/errori_per_tipo.py [--modello 300s_v9c_36] [--pesi best]
Con un modello v10 (esperimento_v10.py, colonne del tipo di nave in ingresso) si usano le sue
funzioni: stesse finestre, stessa misura.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
REPO = QUI.parent
sys.path.insert(0, str(QUI / "storico_8_9_novembre"))
sys.path.insert(0, str(QUI))
import esperimento_v9 as e9  # noqa: E402
from sequenze_extra import CATEGORIE  # noqa: E402

e6, tf = e9.e6, e9.tf
EXTRA = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modello", default="300s_v9c_36")
    ap.add_argument("--pesi", default="best")
    ap.add_argument("--t0", type=int, nargs="+", default=[19])
    a = ap.parse_args()
    t_inizio = time.time()
    v10 = "colonne_extra" in json.loads((e6.CK / a.modello / "config.json").read_text())
    if v10:
        import esperimento_v10 as e10
        model, conf = e10.carica_v10(a.modello, a.pesi)
        tr = e10.TrainerV10(model, tf.keras.optimizers.Adam(1e-5), lam=1.0)
        exv = e10.extra_split("validation")
    else:
        model, conf = e9.carica_v9(a.modello, a.pesi)
        tr = e9.TrainerRolloutPieno(model, tf.keras.optimizers.Adam(1e-5), lam=1.0)
    dv = np.load(e6.V3 / "sequences_validation.npz")
    xv, mv = dv["x"], dv["mask"]
    ex = np.load(EXTRA / "sequenze_extra_validation.npz")
    cat, lun = ex["categoria"], ex["lunghezza"]
    cell = model.cell
    std, mu = cell.base_std.numpy(), cell.base_media.numpy()
    i_sog = cell.base_indici["SOG"]
    ris = {"modello": a.modello, "pesi": a.pesi}
    for t0 in a.t0:
        H = tr.passi
        sog = xv[:, :, i_sog] * std[i_sog] + mu[i_sog]
        ok = (mv[:, t0:t0 + H + 1].min(1) > 0) & (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
        tf.random.set_seed(0)
        if v10:
            Em, Er, ok10 = e10.errori_v10(tr, xv, exv, mv, t0=t0)
            assert (ok10 == ok).all()
        else:
            Em, Er = e6.errori_orizzonte(tr, xv, mv, t0=t0)
        assert len(Em) == ok.sum()
        c, L = cat[ok], lun[ok]
        print(f"\npartenza {t0}: {len(Em):,} finestre in navigazione ({time.time() - t_inizio:.0f} s)", flush=True)
        print(f"  {'categoria':12s} {'finestre':>8s} | {'30 min modello':>14s} {'regola':>7s} | {'1 h modello':>11s} "
              f"{'regola':>7s} {'p90 modello':>11s} | modello meglio a 1 h", flush=True)
        r = {}

        def riga(nome, sel):
            n = int(sel.sum())
            if n < 100:
                return
            q = {"n": n, "modello_6": float(np.median(Em[sel, 5])), "regola_6": float(np.median(Er[sel, 5])),
                 "modello_12": float(np.median(Em[sel, 11])), "regola_12": float(np.median(Er[sel, 11])),
                 "modello_p90_12": float(np.percentile(Em[sel, 11], 90)),
                 "meglio_12": float(np.mean(Em[sel, 11] < Er[sel, 11]))}
            r[nome] = q
            print(f"  {nome:12s} {n:8d} | {q['modello_6']:12.0f} m {q['regola_6']:5.0f} m | {q['modello_12']:9.0f} m "
                  f"{q['regola_12']:5.0f} m {q['modello_p90_12']:9.0f} m | {q['meglio_12']:.0%}", flush=True)

        riga("tutte", np.ones(len(c), bool))
        for k, nome in enumerate(CATEGORIE):
            riga(nome, c == k)
        with np.errstate(invalid="ignore"):
            for nome, a_, b_ in (("< 30 m", 0, 30), ("30-120 m", 30, 120), (">= 120 m", 120, 1e9)):
                riga(nome, (L >= a_) & (L < b_))
        riga("lungh. ignota", ~np.isfinite(L))
        ris[f"t0_{t0}"] = r
    nome = a.modello if a.pesi == "best" else f"{a.modello}_{a.pesi}"
    out = QUI / "risultati" / f"errori_per_tipo_{nome}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"\nfatto in {time.time() - t_inizio:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
