"""MARCS — training in locale del modello (VRNN con la base "va dritta", la tabella corrente e la fiducia).

    python training/solo_training_locale/train_in_locale.py

Allena il modello da zero: sequenze dai CSV, tabella corrente, poi fino a 100 epoche con il learning rate
che si dimezza dopo 3 epoche senza miglioramento in validazione e lo stop dopo 6. E' la ricetta del modello
del repository in training/checkpoints/300s (circa 10 ore su un Mac con CPU, 5-7 minuti per epoca).

Opzioni:
  --cartella NOME       dove salvare il modello, in training/checkpoints (default <cadenza>s_nuovo, per non
                        toccare il modello del repository in <cadenza>s); anche un percorso
  --cadenza N           cadenza dei dati in secondi (default 300): CSV in dataset_dnmk/dataset_pulito/<N>s
  --sequenze CARTELLA   sequenze gia' fatte (sequences.npz, sequences_validation.npz, normalization_stats.json)
                        in un'altra cartella di training/checkpoints (o un percorso); senza: si costruiscono
                        dai CSV la prima volta nella cartella del modello e poi si riusano
  training: --epoche --lr --pazienza --lr-pazienza --lr-min --batch --seme --max-sequenze

Esempi:
  # da zero, con le sequenze del modello del repository (se ci sono in training/checkpoints/300s)
  python training/solo_training_locale/train_in_locale.py --sequenze 300s
  # prova veloce che tutto giri (pochi dati, 1 epoca)
  python training/solo_training_locale/train_in_locale.py --sequenze 300s --max-sequenze 2000 --epoche 1 --cartella prova

Se nella cartella c'e' gia' last_epoch.json il training riprende da li' (stessi pesi, learning rate e stato
dello stop anticipato; i momenti di Adam ripartono da zero). Con --epoche piu' alto si continua un training
finito.

Il codice e' diviso cosi' (stessa cartella):
  dati.py              dai CSV alle sequenze, normalizzazione
  tabella_corrente.py  la tabella "dove girano le navi"
  modello.py           la VRNN con la base, la tabella e la fiducia
  allenamento.py       perdita (ELBO + perdita a piu' passi), validazione, ciclo delle epoche
  train_in_locale.py   questo file: configurazione, preparazione e avvio
L'inferenza (punteggi, soglie, rilevamento) e' in inferenza/inferenza_locale.py.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tensorflow as tf  # noqa: E402

from allenamento import Allenatore, allena  # noqa: E402,F401
from dati import (  # noqa: E402,F401  (anche per chi importa train_in_locale: test, valutazione)
    EARTH_RADIUS_M, FEATURE_ORDER, FEATURES_FROM_PREVIOUS, MAX_DELTA_T_SECONDS, MOORED_RADIUS_M, MOORED_SOG_MAX,
    NODO_MS, V_MAX_IMPLICITA_NODI, build_features_for_chunk, build_sequences_from_csvs, compute_stats_from_sequences,
    is_moored, maschera_punti_impossibili, normalize_sequences, prepare_npz, punti_impossibili,
    velocita_fra_punti_nodi, window_to_raw_sequence,
)
from modello import (  # noqa: E402,F401
    SIGMA_FLOOR_PHYS, VRNN, VRNNCell, build_model_from_config, conta_parametri, load_model_config,
    modello_da_cartella, sigma_floor_normalized, tfd,
)
from tabella_corrente import costruisci_tabella, leggi_tabella_corrente, salva_tabella_corrente  # noqa: E402,F401

# ============================================================
# CONFIGURAZIONE
# ============================================================
CADENCE_SEC = 300   # cadenza dei dati di default (30 / 60 / ... / 300 s); da terminale --cadenza
MODEL_TAG = "marcs_vrnn"   # nome del modello (scritto in config.json)

# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_BASE    = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_pulito")
CHECKPOINT_BASE = os.path.join(REPO_DIR, "training", "checkpoints")


# === [notebook: Config] ===
@dataclass
class Config:
    """Iperparametri del modello del repository."""
    # rete (come GeoTrackNet)
    data_dim: int = len(FEATURE_ORDER)
    seq_len: int = 32                  # punti per sequenza: 32 x 5 min = 2 h 40 min
    latent_size: int = 32
    rnn_hidden_size: int = 64
    fcnet_hidden_sizes: tuple = (64, 64)
    encoded_data_size: int = 32
    encoded_latent_size: int = 32
    latent_sigma_min: float = 1e-4     # prior / posterior (il generativo usa SIGMA_FLOOR_PHYS)
    # perdita (vedi allenamento.py)
    beta: float = 1.0                  # peso della KL nell'ELBO
    lambda_passi: float = 1.0          # peso della perdita a piu' passi
    origini: tuple = (11, 19)          # punti da cui parte la previsione a piu' passi
    passi: int = 12                    # passi previsti (12 x 5 min = 1 h)
    scala_m: float = 1000.0            # log(1 + errore / scala_m)
    # training
    learning_rate: float = 1e-4
    batch_size: int = 32
    grad_clip_norm: float = 5.0        # clipping sulla norma GLOBALE (tf.clip_by_global_norm)
    epochs: int = 100                  # massimo: c'e' lo stop anticipato
    early_stop_patience: int = 6       # epoche senza miglioramento in validazione -> stop
    lr_patience: int = 3               # epoche senza miglioramento -> learning rate / 2
    lr_min: float = 1e-5
    val_batch_size: int = 512
    n_errori: int = 12000              # sequenze di validazione per gli errori di previsione a ogni epoca
    print_every: int = 1000
    seed: int = 42
    chunksize: int = 5_000_000


cfg = Config()


# === [notebook: configurazione salvata col modello] ===
def model_config_dict(cfg, stats, tabella, cadenza=None):
    """Tutto quello che serve per ricostruire e usare il modello, salvato in config.json."""
    fo = list(FEATURE_ORDER)
    return {
        "model_tag": MODEL_TAG, "cadence_sec": cadenza or CADENCE_SEC,
        "feature_order": fo, "data_dim": len(fo),
        "seq_len": cfg.seq_len, "latent_size": cfg.latent_size,
        "rnn_hidden_size": cfg.rnn_hidden_size, "fcnet_hidden_sizes": list(cfg.fcnet_hidden_sizes),
        "encoded_data_size": cfg.encoded_data_size, "encoded_latent_size": cfg.encoded_latent_size,
        "generative_class": "normal", "latent_sigma_min": cfg.latent_sigma_min,
        "sigma_floor_phys": {f: SIGMA_FLOOR_PHYS[f] for f in fo},
        "generative_sigma_min": sigma_floor_normalized(stats, fo),
        "moored_radius_m": MOORED_RADIUS_M, "moored_sog_max": MOORED_SOG_MAX,
        "max_delta_t_seconds": MAX_DELTA_T_SECONDS, "v_max_implicita_nodi": V_MAX_IMPLICITA_NODI,
        "learning_rate": cfg.learning_rate, "batch_size": cfg.batch_size, "beta": cfg.beta,
        "grad_clip_norm": cfg.grad_clip_norm, "grad_clip": "globale",
        "epochs": cfg.epochs, "early_stop_patience": cfg.early_stop_patience,
        "lr_patience": cfg.lr_patience, "lr_min": cfg.lr_min, "seed": cfg.seed,
        # media di base del generativo ("va dritta" con l'ora vera): le statistiche servono alla cella
        "base_generativa": "dritta_tempo",
        "base_stats": {f: {"mean": stats[f]["mean"], "std": stats[f]["std"]} for f in fo},
        "base_corrente": {"file": "tabella_corrente.npz", **tabella["parametri"],
                          "fiducia": True, "fiducia_previsione": 1.0},
        "perdita_passi": {"lambda": cfg.lambda_passi, "origini": list(cfg.origini), "passi": cfg.passi,
                          "scala_m": cfg.scala_m, "latente": "media", "tempo_vero": True},
    }


# ============================================================
# PREPARAZIONE
# ============================================================
# === [notebook: preparazione di sequenze e tabella] ===
def sequenze(cartella_seq, cadenza, cfg):
    """Sequenze normalizzate di training e validazione e statistiche. Si costruiscono dai CSV la prima
    volta (sequences.npz, sequences_validation.npz, normalization_stats.json nella cartella), poi si
    riusano."""
    f_tr, f_va = os.path.join(cartella_seq, "sequences.npz"), os.path.join(cartella_seq, "sequences_validation.npz")
    f_st = os.path.join(cartella_seq, "normalization_stats.json")
    csv_tr = f"{DATASET_BASE}/{cadenza}s/training"
    csv_va = f"{DATASET_BASE}/{cadenza}s/validation"
    if not (os.path.exists(f_tr) and os.path.exists(f_st)):
        print("[DATI] costruzione delle sequenze di training dai CSV...", flush=True)
        os.makedirs(cartella_seq, exist_ok=True)
        stats, conti = prepare_npz(csv_tr, f_tr, None, cfg.seq_len, FEATURE_ORDER, MAX_DELTA_T_SECONDS,
                                   cfg.chunksize, drop_moored=True, v_max_kn=V_MAX_IMPLICITA_NODI)
        with open(f_st, "w") as f:
            json.dump(stats, f, indent=2)
        with open(os.path.join(cartella_seq, "dataset_info_training.json"), "w") as f:
            json.dump(conti, f, indent=2)
    with open(f_st) as f:
        stats = json.load(f)
    if not os.path.exists(f_va):
        print("[DATI] costruzione delle sequenze di validazione dai CSV...", flush=True)
        _, conti = prepare_npz(csv_va, f_va, stats, cfg.seq_len, FEATURE_ORDER, MAX_DELTA_T_SECONDS,
                               cfg.chunksize, drop_moored=True, v_max_kn=V_MAX_IMPLICITA_NODI)
        with open(os.path.join(cartella_seq, "dataset_info_validation.json"), "w") as f:
            json.dump(conti, f, indent=2)
    d, dv = np.load(f_tr), np.load(f_va)
    return (d["x"], d["mask"]), (dv["x"], dv["mask"]), stats, {"training": f_tr, "validazione": f_va}


def tabella_da_sequenze(x, m, stats):
    """Tabella corrente dalle sequenze di training (denormalizzate con le statistiche)."""
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos")
    raw = {f: x[..., FEATURE_ORDER.index(f)] * stats[f]["std"] + stats[f]["mean"] for f in campi}
    return costruisci_tabella(raw, m > 0)


# === [notebook: opzioni da terminale] ===
def leggi_argomenti(argv=None):
    ap = argparse.ArgumentParser(description="MARCS: training del modello",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--cartella", help="cartella del modello in training/checkpoints (default <cadenza>s_nuovo)")
    ap.add_argument("--cadenza", type=int, default=CADENCE_SEC)
    ap.add_argument("--sequenze", help="cartella in training/checkpoints (o percorso) con sequenze e statistiche "
                                       "gia' fatte")
    ap.add_argument("--epoche", dest="epochs", type=int)
    ap.add_argument("--lr", dest="learning_rate", type=float)
    ap.add_argument("--pazienza", dest="early_stop_patience", type=int)
    ap.add_argument("--lr-pazienza", dest="lr_patience", type=int)
    ap.add_argument("--lr-min", dest="lr_min", type=float)
    ap.add_argument("--batch", dest="batch_size", type=int)
    ap.add_argument("--seme", dest="seed", type=int)
    ap.add_argument("--max-sequenze", type=int, help="solo le prime N sequenze di training e di validazione (prove)")
    return ap.parse_args(argv)


def config_da_argomenti(a):
    """Config di default con le opzioni date da terminale sopra."""
    valori = {k: getattr(a, k) for k in ("epochs", "learning_rate", "early_stop_patience", "lr_patience",
                                         "lr_min", "batch_size", "seed") if getattr(a, k) is not None}
    return Config(**valori)


# ============================================================
# MAIN
# ============================================================
# === [notebook: main] ===
def commit_del_codice():
    """Commit git del repository quando parte il training (per sapere con che codice e' stato fatto il
    modello), con " + modifiche" se il codice in training/ non e' quello del commit. None fuori da git."""
    try:
        c = subprocess.run(["git", "-C", REPO_DIR, "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=10)
        if c.returncode != 0:
            return None
        s = subprocess.run(["git", "-C", REPO_DIR, "status", "--porcelain", "--untracked-files=no", "--",
                            "training/solo_training_locale"], capture_output=True, text=True, timeout=10)
        return c.stdout.strip() + (" + modifiche" if s.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


def main(argv=None):
    a = leggi_argomenti(argv)
    cfg = config_da_argomenti(a)
    cartella = os.path.join(CHECKPOINT_BASE, a.cartella or f"{a.cadenza}s_nuovo")
    os.makedirs(cartella, exist_ok=True)
    riprendi = os.path.exists(os.path.join(cartella, "last_epoch.json"))
    print("=" * 70)
    print(f"MARCS — training {MODEL_TAG} -> {cartella}")
    print(f"training: da zero, seme {cfg.seed}, lr {cfg.learning_rate}, fino a {cfg.epochs} epoche, "
          f"stop dopo {cfg.early_stop_patience}, LR/2 dopo {cfg.lr_patience}, batch {cfg.batch_size}"
          + (" | RIPRENDO" if riprendi else ""))
    print("=" * 70, flush=True)

    # 1) dati
    t0 = time.time()
    (x, m), (xv, mv), stats, file_seq = sequenze(
        os.path.join(CHECKPOINT_BASE, a.sequenze) if a.sequenze else cartella, a.cadenza, cfg)
    if a.max_sequenze:
        x, m, xv, mv = x[:a.max_sequenze], m[:a.max_sequenze], xv[:a.max_sequenze], mv[:a.max_sequenze]
    print(f"[DATI] training {len(x):,} sequenze, validazione {len(xv):,} ({time.time() - t0:.0f} s)", flush=True)

    # 2) tabella corrente (fissa: si costruisce una volta e si salva col modello)
    f_tab = os.path.join(cartella, "tabella_corrente.npz")
    if not os.path.exists(f_tab):
        t0 = time.time()
        salva_tabella_corrente(tabella_da_sequenze(x, m, stats), f_tab)
        print(f"[TABELLA] costruita in {time.time() - t0:.0f} s", flush=True)
    tab = leggi_tabella_corrente(f_tab)
    print("[TABELLA] caselle per griglia: " + ", ".join(f"{lv['passo']}: {len(lv['chiavi']):,}"
                                                        for lv in tab["livelli"]), flush=True)

    # 3) modello: da zero o dall'ultima epoca salvata
    conf = model_config_dict(cfg, stats, tab, a.cadenza)
    tf.keras.utils.set_random_seed(cfg.seed)
    model = build_model_from_config(conf, random_seed=None, tabella_corrente=tab)
    if riprendi:
        with open(os.path.join(cartella, "last_epoch.json")) as f:
            ultima = json.load(f)["last_epoch"]
        model.load_weights(os.path.join(cartella, "weights", f"weights_epoch{ultima:03d}.weights.h5"))
    print(f"[MODELLO] pesi: {conta_parametri(model)}", flush=True)

    # 4) file accanto ai pesi; dati_usati.json: sequenze, comando e commit del codice (a ogni ripresa si
    # aggiunge una riga in "riprese")
    with open(os.path.join(cartella, "config.json"), "w") as f:
        json.dump(conf, f, indent=2)
    with open(os.path.join(cartella, "normalization_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    rel = lambda p: os.path.relpath(p, REPO_DIR)  # noqa: E731  (percorsi relativi al repository)
    lancio = {"comando": "python training/solo_training_locale/train_in_locale.py " + " ".join(
                  sys.argv[1:] if argv is None else argv),
              "codice": {"commit": commit_del_codice(),
                         "cartella": rel(os.path.dirname(os.path.abspath(__file__)))
                         if "__file__" in globals() else "notebook"},
              "data": f"{datetime.datetime.now():%Y-%m-%d %H:%M}"}
    f_dati = os.path.join(cartella, "dati_usati.json")
    if riprendi and os.path.exists(f_dati):
        with open(f_dati) as f:
            dati_usati = json.load(f)
        dati_usati.setdefault("riprese", []).append(dict(lancio, epoche=cfg.epochs))
    else:
        dati_usati = {"training": rel(file_seq["training"]), "validazione": rel(file_seq["validazione"]),
                      "max_sequenze": a.max_sequenze, **lancio, "config": asdict(cfg)}
    with open(f_dati, "w") as f:
        json.dump(dati_usati, f, indent=2, default=str)
    print("[CONFIG] pavimento sigma del generativo (unita' normalizzate):")
    for f_, v_ in zip(FEATURE_ORDER, conf["generative_sigma_min"]):
        print(f"  {f_}: {v_:.5f}  (= {SIGMA_FLOOR_PHYS[f_]} in unita' fisiche)")

    # 5) training
    allenatore = Allenatore(model, tf.keras.optimizers.Adam(cfg.learning_rate), beta=cfg.beta,
                            lam=cfg.lambda_passi, origini=cfg.origini, passi=cfg.passi, scala_m=cfg.scala_m,
                            grad_clip_norm=cfg.grad_clip_norm)
    t0 = time.time()
    stato = allena(allenatore, cartella, (x, m), (xv, mv), cfg.epochs, cfg.early_stop_patience,
                   cfg.lr_patience, cfg.lr_min, cfg.batch_size, cfg.n_errori, stampa_ogni=cfg.print_every)
    print(f"\nTraining completato in {(time.time() - t0) / 60:.1f} minuti; migliore epoca {stato['best_epoch']} "
          f"-> {os.path.join(cartella, 'weights', 'weights_best.weights.h5')}", flush=True)
    return stato


if __name__ == "__main__":
    main()
