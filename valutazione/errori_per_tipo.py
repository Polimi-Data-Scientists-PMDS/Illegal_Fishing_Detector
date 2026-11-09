"""MARCS — errori di previsione di un modello (e della regola "va dritta") per tipo e lunghezza di nave.

Stessa misura degli errori che il training stampa a ogni epoca (allenamento.errori_previsione):
partenza al punto 19 (storia di 20 punti), 12 passi da 5 minuti (1 ora), latente medio, ore vere dei
ping, solo le finestre in navigazione (SOG >= 2 nodi alla partenza e mediana >= 2 dopo). Qui pero' su
tutta la validazione (non 12.000 sequenze) e divisa per categoria e lunghezza della nave, per vedere
dove il modello sbaglia di piu'. Esempio di riga: "pesca 7741 | 528 m 495 m | 1807 m 1903 m" vuol dire
che sui pescherecci il modello a 30 minuti sbaglia di 528 m (mediana) contro i 495 m di "va dritta".

Dati: le sequenze di validazione di 300s_v3 (le stesse di tutti i modelli dalla v3 alla v10c) e le
colonne della nave di dataset_dnmk/dataset_pulito/300s_extra (sequenze_extra_validation.npz, stesso
ordine; dataset_dnmk/locale/sequenze_extra.py). Funziona con tutti i modelli con la base (v4 in poi);
ai modelli v10 si passano anche le colonne della nave.

Uso (dalla radice del repo):
    python valutazione/errori_per_tipo.py --modello 300s_v9c_36
    python valutazione/errori_per_tipo.py --modello 300s_v9c_zero --pesi 40 --t0 19 10
Uscita: valutazione/risultati/300s/errori_per_tipo_<modello>[_<pesi>].json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
from allenamento import Allenatore, errori_previsione  # noqa: E402
from dati import CARTELLA_COLONNE_NAVE, CATEGORIE, leggi_colonne_nave  # noqa: E402
from inferenza_locale import carica_modello  # noqa: E402
from modello import colonne_nave_config  # noqa: E402
import tensorflow as tf  # noqa: E402

CHECKPOINT_BASE = REPO / "training" / "checkpoints"
LUNGHEZZE = (("< 30 m", 0, 30), ("30-120 m", 30, 120), (">= 120 m", 120, 1e9))


def errori(model, conf, x, m, colonne, t0):
    """Errori in metri (finestre, 12 passi) del modello e della regola, e le finestre usate."""
    pp = conf.get("perdita_passi") or {}
    allenatore = Allenatore(model, tf.keras.optimizers.Adam(1e-5), lam=1.0,
                            origini=pp.get("origini", (11, 19)), passi=pp.get("passi", 12))
    tf.random.set_seed(0)
    return errori_previsione(allenatore, x, m, colonne, t0=t0)


def tabella(Em, Er, categoria, lunghezza, min_finestre=100):
    """Mediane a 30 minuti e a 1 ora, 90-esimo percentile a 1 ora e quota di finestre in cui il modello
    batte la regola, per tutte le navi, per categoria e per lunghezza (gruppi con almeno min_finestre)."""
    righe = {}

    def riga(nome, sel):
        n = int(sel.sum())
        if n < min_finestre:
            return
        righe[nome] = {"n": n, "modello_6": float(np.median(Em[sel, 5])), "regola_6": float(np.median(Er[sel, 5])),
                       "modello_12": float(np.median(Em[sel, 11])), "regola_12": float(np.median(Er[sel, 11])),
                       "modello_p90_12": float(np.percentile(Em[sel, 11], 90)),
                       "meglio_12": float(np.mean(Em[sel, 11] < Er[sel, 11]))}

    riga("tutte", np.ones(len(categoria), bool))
    for k, nome in enumerate(CATEGORIE):
        riga(nome, categoria == k)
    with np.errstate(invalid="ignore"):
        for nome, a, b in LUNGHEZZE:
            riga(nome, (lunghezza >= a) & (lunghezza < b))
    riga("lungh. ignota", ~np.isfinite(lunghezza))
    return righe


def stampa(righe, t0):
    print(f"\npartenza al punto {t0}:")
    print(f"  {'categoria':13s} {'finestre':>8s} | {'30 min modello':>14s} {'regola':>7s} | {'1 h modello':>11s} "
          f"{'regola':>7s} {'p90 modello':>11s} | modello meglio a 1 h", flush=True)
    for nome, q in righe.items():
        print(f"  {nome:13s} {q['n']:8d} | {q['modello_6']:12.0f} m {q['regola_6']:5.0f} m | {q['modello_12']:9.0f} m "
              f"{q['regola_12']:5.0f} m {q['modello_p90_12']:9.0f} m | {q['meglio_12']:.0%}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modello", default="300s_v9c_36", help="cartella in training/checkpoints")
    ap.add_argument("--pesi", default="best", help="best o numero dell'epoca")
    ap.add_argument("--sequenze", default="300s_v3", help="cartella con sequences_validation.npz")
    ap.add_argument("--t0", type=int, nargs="+", default=[19], help="punti di partenza della previsione")
    ap.add_argument("--out", default=str(REPO / "valutazione" / "risultati" / "300s"))
    a = ap.parse_args()
    t_inizio = time.time()
    model, conf, _ = carica_modello(str(CHECKPOINT_BASE / a.modello), a.pesi)
    if model.cell.tipo_base is None:
        raise SystemExit("il modello non ha la base (v1-v3): la misura in metri serve la v4 in poi")
    dv = np.load(CHECKPOINT_BASE / a.sequenze / "sequences_validation.npz")
    x, m = dv["x"], dv["mask"]
    ex = np.load(Path(CARTELLA_COLONNE_NAVE.format(cadenza=300)) / "sequenze_extra_validation.npz")
    categoria, lunghezza = ex["categoria"], ex["lunghezza"]
    assert len(categoria) == len(x), "le colonne della nave valgono per le sequenze di 300s_v3"
    colonne = leggi_colonne_nave("validation") if colonne_nave_config(conf) else None
    ris = {"modello": a.modello, "pesi": a.pesi, "sequenze": a.sequenze}
    for t0 in a.t0:
        Em, Er, ok = errori(model, conf, x, m, colonne, t0)
        righe = tabella(Em, Er, categoria[ok], lunghezza[ok])
        stampa(righe, t0)
        ris[f"t0_{t0}"] = righe
    out = Path(a.out) / f"errori_per_tipo_{a.modello}{'' if a.pesi == 'best' else '_' + str(a.pesi)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"\nfatto in {time.time() - t_inizio:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
