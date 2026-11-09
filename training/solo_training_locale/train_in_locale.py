"""MARCS — training in locale. Si lancia da qui per ogni versione del modello.

    python training/solo_training_locale/train_in_locale.py --variante v9c --sequenze 300s_v3 --cartella 300s_v9c_zero

Le versioni del modello sono varianti dello stesso codice (VARIANTI qui sotto): ognuna accende dei pezzi.
Le opzioni da terminale scelgono la variante e, se serve, cambiano un pezzo alla volta:

  --variante NOME       v3, v4, v5, v6, v9, v9c, v10, v10b, v10c (tabella in VARIANTI)
  --cartella NOME       dove salvare il modello, in training/checkpoints (default <cadenza>s_<variante>)
  --da CARTELLA         fine-tuning: parte dai pesi di quel modello (i pezzi nuovi partono spenti,
                        quindi all'inizio il modello e' quello di partenza); senza: da zero, seme --seme
  --sequenze CARTELLA   sequenze gia' fatte (sequences*.npz e statistiche) di un altro modello, per
                        esempio 300s_v3; senza: si costruiscono dai CSV nella cartella del modello
  pezzi:    --base {nessuna,dritta,dritta_tempo}  --tabella / --no-tabella  --fiducia / --no-fiducia
            --colonne-nave / --no-colonne-nave  --gruppi-tabella NOMI...  --verso-unica K
            --lambda-passi L
  training: --epoche --lr --pazienza --lr-pazienza --lr-min --batch --seme --max-sequenze

Esempi (le ricette usate per i modelli in training/checkpoints sono in documentazione.md):
  # v9c (la variante di default) da zero, sulle sequenze della v3
  python training/solo_training_locale/train_in_locale.py --variante v9c --sequenze 300s_v3 --cartella 300s_v9c_zero
  # v10c da zero (servono le colonne della nave, allineate alle sequenze della v3)
  python training/solo_training_locale/train_in_locale.py --variante v10c --sequenze 300s_v3 --cartella 300s_v10c_zero
  # v10c come fine-tuning della v9c 36 (come e' stata fatta la prima volta)
  python training/solo_training_locale/train_in_locale.py --variante v10c --da 300s_v9c_36 --sequenze 300s_v3 \
      --lr 5e-5 --epoche 12 --pazienza 3 --lr-pazienza 2 --cartella 300s_v10c
  # prova veloce che tutto giri (pochi dati, 1 epoca)
  python training/solo_training_locale/train_in_locale.py --variante v10c --sequenze 300s_v3 --max-sequenze 2000 \
      --epoche 1 --cartella prova_v10c

Se nella cartella c'e' gia' last_epoch.json il training riprende da li'.

Il codice e' diviso cosi' (stessa cartella):
  dati.py              dai CSV alle sequenze, normalizzazione, colonne della nave
  tabella_corrente.py  la tabella "dove girano le navi" (base del modello dalla v9)
  modello.py           la VRNN con la base, la tabella, la fiducia e la nave
  allenamento.py       perdita (ELBO + perdita a piu' passi), validazione, ciclo delle epoche
  train_in_locale.py   questo file: configurazione, varianti, preparazione e avvio
  inferenza_locale.py  punteggi, soglie e rilevamento delle anomalie
"""

import argparse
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
from dati import (  # noqa: E402,F401  (anche per chi importa train_in_locale: inferenza, test, valutazione)
    CARTELLA_COLONNE_NAVE, CATEGORIE, EARTH_RADIUS_M, FEATURE_ORDER, FEATURE_ORDER_V1, FEATURES_FROM_PREVIOUS, GRUPPI_NAVE,
    GRUPPO_DI_CATEGORIA, MAX_DELTA_T_SECONDS, MOORED_RADIUS_M, MOORED_SOG_MAX, NODO_MS, NOMI_COLONNE_NAVE,
    V_MAX_IMPLICITA_NODI, build_features_for_chunk, build_sequences_from_csvs, categoria_da_tipo_ais, colonne_nave,
    colonne_nave_da_ais, compute_stats_from_sequences, con_colonne_nave, is_moored, leggi_colonne_nave, leggi_navi,
    maschera_punti_impossibili, normalize_sequences, prepare_npz, punti_impossibili, velocita_fra_punti_nodi,
    window_to_raw_sequence,
)
from modello import (  # noqa: E402,F401
    CONFIG_V1, SIGMA_FLOOR_PHYS, VRNN, VRNNCell, build_model_from_config, colonne_nave_config, conta_parametri,
    copia_pesi, larghezza_ingresso, load_model_config, modello_da_cartella, sigma_floor_normalized, tfd,
)
from tabella_corrente import costruisci_tabella, leggi_tabella_corrente, salva_tabella_corrente  # noqa: E402,F401

# ============================================================
# CONFIGURAZIONE
# ============================================================
CADENCE_SEC = 300   # cadenza dei dati di default (30 / 60 / ... / 300 s); da terminale --cadenza

# Variante di default (--variante). I modelli v1 (codice iniziale, commit 367e550: 6 feature, senza filtro
# ormeggio) e v2 (la v3 senza il filtro dei salti impossibili) non si rifanno con questo codice; i loro pesi
# restano in training/checkpoints (300s, 300s_v2) e si caricano ancora (modello_da_cartella, inferenza).
MODEL_TAG = "v9c"

# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_BASE    = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_pulito")
CHECKPOINT_BASE = os.path.join(REPO_DIR, "training", "checkpoints")
CSV_INPUT_DIR = f"{DATASET_BASE}/{CADENCE_SEC}s/training"
CSV_VALID_DIR = f"{DATASET_BASE}/{CADENCE_SEC}s/validation"


# === [notebook: Config] ===
@dataclass
class Config:
    """Iperparametri. I valori di default sono quelli del codice iniziale con i fix v2-v3 (rete uguale,
    nessun pezzo nuovo acceso); le VARIANTI accendono i pezzi."""
    # rete (uguale al codice iniziale, GeoTrackNet)
    data_dim: int = len(FEATURE_ORDER)
    seq_len: int = 32                  # punti per sequenza: 32 x 5 min = 2 h 40 min
    latent_size: int = 32
    rnn_hidden_size: int = 64
    fcnet_hidden_sizes: tuple = (64, 64)
    encoded_data_size: int = 32
    encoded_latent_size: int = 32
    generative_class: str = "normal"
    latent_sigma_min: float = 1e-4     # prior / posterior (il generativo usa SIGMA_FLOOR_PHYS)
    # pezzi del modello (vedi modello.py)
    base_generativa: str = None        # None (v1-v3), "dritta" (v4), "dritta_tempo" (v5 in poi)
    tabella_corrente: bool = False     # v9: la base segue la tabella corrente
    fiducia: bool = False              # v9c: la rete decide quanto fidarsi della tabella
    colonne_nave: bool = False         # v10: tipo e lunghezza della nave in ingresso
    gruppi_tabella: tuple = None       # v10: gruppi (GRUPPI_NAVE) con tabella propria; None = tabella unica
    verso_unica: float = None          # v10c: K, caselle del gruppo con pochi punti verso la tabella unica
    nascosti_nave: int = 32            # neuroni dell'MLP della nave
    # perdita (vedi allenamento.py)
    beta: float = 1.0                  # peso della KL nell'ELBO
    lambda_passi: float = 0.0          # v6 in poi: 1.0, perdita a piu' passi
    origini: tuple = (11, 19)          # punti da cui parte la previsione a piu' passi
    passi: int = 12                    # passi previsti (12 x 5 min = 1 h)
    scala_m: float = 1000.0            # log(1 + errore / scala_m)
    # training
    learning_rate: float = 1e-4
    batch_size: int = 32
    grad_clip_norm: float = 5.0        # v2: clipping GLOBALE (tf.clip_by_global_norm)
    epochs: int = 40                   # massimo: c'e' lo stop anticipato
    early_stop_patience: int = 6       # epoche senza miglioramento in validazione -> stop
    lr_patience: int = 3               # epoche senza miglioramento -> learning rate / 2
    lr_min: float = 1e-5
    val_batch_size: int = 512
    n_errori: int = 12000              # sequenze di validazione per gli errori di previsione a ogni epoca
    print_every: int = 1000
    seed: int = 42
    chunksize: int = 5_000_000


cfg = Config()


# === [notebook: varianti del modello] ===
# Ogni versione e' la precedente con un pezzo in piu' (perche' e quanto aiuta: documentazione.md).
VARIANTI = {
    "v3":   dict(),                                                          # rete del codice iniziale + fix v2-v3
    "v4":   dict(base_generativa="dritta"),                                  # parte da "va dritta"
    "v5":   dict(base_generativa="dritta_tempo"),                            # ... con l'ora vera del ping
    "v6":   dict(base_generativa="dritta_tempo", lambda_passi=1.0),          # + perdita a piu' passi
    "v9":   dict(base_generativa="dritta_tempo", tabella_corrente=True, lambda_passi=1.0),   # segue la tabella
    "v9c":  dict(base_generativa="dritta_tempo", tabella_corrente=True, fiducia=True, lambda_passi=1.0),
    "v10":  dict(base_generativa="dritta_tempo", tabella_corrente=True, fiducia=True, lambda_passi=1.0,
                 colonne_nave=True, gruppi_tabella=tuple(GRUPPI_NAVE)),                   # + nave, tabella per gruppo
    "v10b": dict(base_generativa="dritta_tempo", tabella_corrente=True, fiducia=True, lambda_passi=1.0,
                 colonne_nave=True, gruppi_tabella=("merci e cisterne", "passeggeri")),   # gruppi solo dove aiuta
    "v10c": dict(base_generativa="dritta_tempo", tabella_corrente=True, fiducia=True, lambda_passi=1.0,
                 colonne_nave=True, gruppi_tabella=("merci e cisterne", "passeggeri"), verso_unica=10.0),
}


def controlla_config(c):
    """Combinazioni che non hanno senso: errore chiaro prima di partire."""
    if c.tabella_corrente and c.base_generativa is None:
        raise ValueError("--tabella serve una base (--base dritta_tempo)")
    if c.fiducia and not c.tabella_corrente:
        raise ValueError("--fiducia serve la tabella (--tabella)")
    if c.gruppi_tabella and not (c.tabella_corrente and c.colonne_nave):
        raise ValueError("--gruppi-tabella serve la tabella e le colonne della nave (il gruppo e' la prima)")
    if c.gruppi_tabella and set(c.gruppi_tabella) - set(GRUPPI_NAVE):
        raise ValueError(f"gruppi sconosciuti: {sorted(set(c.gruppi_tabella) - set(GRUPPI_NAVE))}; ci sono {GRUPPI_NAVE}")
    if c.verso_unica and not c.gruppi_tabella:
        raise ValueError("--verso-unica serve la tabella per gruppo (--gruppi-tabella)")
    if c.lambda_passi > 0 and c.base_generativa is None:
        raise ValueError("la perdita a piu' passi serve una base (--base dritta_tempo)")


# === [notebook: configurazione salvata col modello] ===
def model_config_dict(cfg, stats, feature_order, tag=None, cadenza=None):
    """Tutto quello che serve per ricostruire e usare il modello, salvato in config.json."""
    return {
        "model_tag": tag or MODEL_TAG, "cadence_sec": cadenza or CADENCE_SEC,
        "feature_order": list(feature_order), "data_dim": len(feature_order),
        "seq_len": cfg.seq_len, "latent_size": cfg.latent_size,
        "rnn_hidden_size": cfg.rnn_hidden_size, "fcnet_hidden_sizes": list(cfg.fcnet_hidden_sizes),
        "encoded_data_size": cfg.encoded_data_size, "encoded_latent_size": cfg.encoded_latent_size,
        "generative_class": cfg.generative_class, "latent_sigma_min": cfg.latent_sigma_min,
        "sigma_floor_phys": {f: SIGMA_FLOOR_PHYS[f] for f in feature_order},
        "generative_sigma_min": sigma_floor_normalized(stats, feature_order),
        "moored_radius_m": MOORED_RADIUS_M, "moored_sog_max": MOORED_SOG_MAX,
        "max_delta_t_seconds": MAX_DELTA_T_SECONDS, "v_max_implicita_nodi": V_MAX_IMPLICITA_NODI,
        "learning_rate": cfg.learning_rate, "batch_size": cfg.batch_size, "beta": cfg.beta,
        "grad_clip_norm": cfg.grad_clip_norm, "grad_clip": "globale",
        "epochs": cfg.epochs, "early_stop_patience": cfg.early_stop_patience,
        "lr_patience": cfg.lr_patience, "lr_min": cfg.lr_min, "seed": cfg.seed,
        # v4: media di base del generativo; le statistiche servono alla cella per calcolarla
        "base_generativa": cfg.base_generativa,
        "base_stats": ({f: {"mean": stats[f]["mean"], "std": stats[f]["std"]} for f in feature_order}
                       if cfg.base_generativa else None),
    }


def config_completa(cfg, stats, feature_order, tag, cadenza, tabella=None, extra=None):
    """model_config_dict con i pezzi nuovi: tabella corrente, colonne della nave, perdita a piu' passi."""
    conf = model_config_dict(cfg, stats, feature_order, tag, cadenza)
    if cfg.tabella_corrente:
        conf["base_corrente"] = {
            "file": "tabella_corrente.npz", **tabella["parametri"],
            "fiducia": cfg.fiducia, "fiducia_previsione": 1.0 if cfg.fiducia else None,
            "gruppi": list(GRUPPI_NAVE) if cfg.gruppi_tabella else None,
            "gruppi_con_tabella": list(cfg.gruppi_tabella) if cfg.gruppi_tabella else None,
            "gruppi_senza_tabella": ([g for g in GRUPPI_NAVE if g not in cfg.gruppi_tabella]
                                     if cfg.gruppi_tabella else None),
            "verso_unica_K": cfg.verso_unica,
            "ordine": ("casella del gruppo (0,02 -> 0,1), poi casella di tutte le navi" if cfg.gruppi_tabella
                       else "casella di tutte le navi (0,02 -> 0,1)")}
    if cfg.colonne_nave:
        conf["colonne_nave"] = {"nomi": NOMI_COLONNE_NAVE, "categorie": CATEGORIE,
                                "gruppo_di_categoria": dict(zip(CATEGORIE, GRUPPO_DI_CATEGORIA.tolist())),
                                "nascosti": cfg.nascosti_nave,
                                "lunghezza": "log(1+L)/log(401), L tagliata a 400 m"}
    if cfg.lambda_passi > 0:
        conf["perdita_passi"] = {"lambda": cfg.lambda_passi, "origini": list(cfg.origini), "passi": cfg.passi,
                                 "scala_m": cfg.scala_m, "latente": "media", "tempo_vero": True}
    conf.update(extra or {})
    return conf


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


def tabella_da_sequenze(x, m, stats, cfg, colonne=None):
    """Tabella corrente dalle sequenze di training (denormalizzate con le statistiche)."""
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos")
    raw = {f: x[..., FEATURE_ORDER.index(f)] * stats[f]["std"] + stats[f]["mean"] for f in campi}
    gruppo = None if not cfg.gruppi_tabella else colonne[:, 0].astype(np.int64)
    return costruisci_tabella(raw, m > 0, gruppo, GRUPPI_NAVE if gruppo is not None else None,
                                 list(cfg.gruppi_tabella) if cfg.gruppi_tabella else None, cfg.verso_unica)


# === [notebook: opzioni da terminale] ===
def leggi_argomenti(argv=None):
    ap = argparse.ArgumentParser(description="MARCS: training di una variante del modello",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--variante", default=MODEL_TAG, choices=sorted(VARIANTI))
    ap.add_argument("--cartella", help="cartella del modello in training/checkpoints (default <cadenza>s_<variante>)")
    ap.add_argument("--cadenza", type=int, default=CADENCE_SEC)
    ap.add_argument("--sequenze", help="cartella in training/checkpoints (o percorso) con sequenze e statistiche "
                                       "gia' fatte")
    ap.add_argument("--da", help="fine-tuning: cartella del modello di partenza")
    ap.add_argument("--pesi-da", default="best", help="pesi del modello di partenza: best o numero dell'epoca")
    ap.add_argument("--base", choices=["nessuna", "dritta", "dritta_tempo"])
    ap.add_argument("--tabella", dest="tabella_corrente", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fiducia", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--colonne-nave", dest="colonne_nave", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--gruppi-tabella", dest="gruppi_tabella", nargs="*",
                    help=f"gruppi con tabella propria, fra {GRUPPI_NAVE} (nessuno = tabella unica)")
    ap.add_argument("--verso-unica", dest="verso_unica", type=float, help="K (0 = no)")
    ap.add_argument("--lambda-passi", dest="lambda_passi", type=float)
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
    """Config della variante, con le opzioni date da terminale sopra."""
    valori = dict(VARIANTI[a.variante])
    if a.base is not None:
        valori["base_generativa"] = None if a.base == "nessuna" else a.base
    for k in ("tabella_corrente", "fiducia", "colonne_nave", "lambda_passi", "epochs", "learning_rate",
              "early_stop_patience", "lr_patience", "lr_min", "batch_size", "seed"):
        if getattr(a, k) is not None:
            valori[k] = getattr(a, k)
    if a.gruppi_tabella is not None:
        valori["gruppi_tabella"] = tuple(a.gruppi_tabella) or None
    if a.verso_unica is not None:
        valori["verso_unica"] = a.verso_unica or None
    c = Config(**valori)
    controlla_config(c)
    return c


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
    nome = a.cartella or f"{a.cadenza}s_{a.variante}"
    cartella = os.path.join(CHECKPOINT_BASE, nome)
    os.makedirs(cartella, exist_ok=True)
    riprendi = os.path.exists(os.path.join(cartella, "last_epoch.json"))
    print("=" * 70)
    print(f"MARCS — training {a.variante} -> {cartella}")
    print("pezzi: " + ", ".join(f"{k}={getattr(cfg, k)}" for k in (
        "base_generativa", "tabella_corrente", "fiducia", "colonne_nave", "gruppi_tabella", "verso_unica",
        "lambda_passi")))
    print(f"training: {'fine-tuning da ' + a.da if a.da else 'da zero, seme ' + str(cfg.seed)}, lr {cfg.learning_rate}, "
          f"fino a {cfg.epochs} epoche, stop dopo {cfg.early_stop_patience}, LR/2 dopo {cfg.lr_patience}, batch {cfg.batch_size}"
          + (" | RIPRENDO" if riprendi else ""))
    print("=" * 70, flush=True)

    # 1) dati
    t0 = time.time()
    (x, m), (xv, mv), stats, file_seq = sequenze(
        os.path.join(CHECKPOINT_BASE, a.sequenze) if a.sequenze else cartella, a.cadenza, cfg)
    col = colv = None
    if cfg.colonne_nave:
        col, colv = leggi_colonne_nave("training", a.cadenza), leggi_colonne_nave("validation", a.cadenza)
        if len(col) != len(x) or len(colv) != len(xv):
            raise SystemExit(f"[ERRORE] colonne della nave ({len(col)}, {len(colv)}) e sequenze ({len(x)}, {len(xv)}) "
                             "non sono allineate: le colonne valgono per le sequenze di 300s_v3 (--sequenze 300s_v3)")
    if a.max_sequenze:
        x, m, xv, mv = x[:a.max_sequenze], m[:a.max_sequenze], xv[:a.max_sequenze], mv[:a.max_sequenze]
        col = None if col is None else col[:a.max_sequenze]
        colv = None if colv is None else colv[:a.max_sequenze]
    print(f"[DATI] training {len(x):,} sequenze, validazione {len(xv):,} ({time.time() - t0:.0f} s)", flush=True)

    # 2) tabella corrente (fissa: si costruisce una volta e si salva col modello)
    tab = None
    f_tab = os.path.join(cartella, "tabella_corrente.npz")
    if cfg.tabella_corrente:
        if not os.path.exists(f_tab):
            t0 = time.time()
            salva_tabella_corrente(tabella_da_sequenze(x, m, stats, cfg, col), f_tab)
            print(f"[TABELLA] costruita in {time.time() - t0:.0f} s", flush=True)
        tab = leggi_tabella_corrente(f_tab)
        for nome_t in ("gruppi", "unica"):
            if tab.get(nome_t):
                print(f"[TABELLA] {nome_t}: " + ", ".join(f"{lv['passo']}: {len(lv['chiavi']):,}"
                                                          for lv in tab[nome_t]["livelli"]), flush=True)

    # 3) modello: da zero, da un altro modello (fine-tuning) o dall'ultima epoca salvata
    extra = {"variante": a.variante, "fine_tuning_da": a.da,
             "pesi_di_partenza": None if not a.da else os.path.join(CHECKPOINT_BASE, a.da, "weights", "") + a.pesi_da}
    conf = config_completa(cfg, stats, FEATURE_ORDER, a.variante, a.cadenza, tab, extra)
    tf.keras.utils.set_random_seed(cfg.seed)
    model = build_model_from_config(conf, random_seed=None, tabella_corrente=tab)
    if riprendi:
        with open(os.path.join(cartella, "last_epoch.json")) as f:
            ultima = json.load(f)["last_epoch"]
        model.load_weights(os.path.join(cartella, "weights", f"weights_epoch{ultima:03d}.weights.h5"))
    elif a.da:
        partenza, conf_da = modello_da_cartella(os.path.join(CHECKPOINT_BASE, a.da), a.pesi_da)
        if conf_da.get("base_stats") and conf.get("base_stats") and any(
                abs(conf_da["base_stats"][f]["mean"] - stats[f]["mean"]) > 1e-9 for f in FEATURE_ORDER):
            raise SystemExit(f"[ERRORE] {a.da} ha statistiche di normalizzazione diverse da queste sequenze")
        copia_pesi(partenza, model)
        del partenza
    print(f"[MODELLO] pesi: {conta_parametri(model)}", flush=True)

    # 4) file accanto ai pesi
    with open(os.path.join(cartella, "config.json"), "w") as f:
        json.dump(conf, f, indent=2)
    with open(os.path.join(cartella, "normalization_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    rel = lambda p: os.path.relpath(p, REPO_DIR)  # noqa: E731  (percorsi relativi al repository)
    with open(os.path.join(cartella, "dati_usati.json"), "w") as f:
        json.dump({"training": rel(file_seq["training"]), "validazione": rel(file_seq["validazione"]),
                   "colonne_nave": rel(CARTELLA_COLONNE_NAVE.format(cadenza=a.cadenza)) if cfg.colonne_nave else None,
                   "max_sequenze": a.max_sequenze,
                   "comando": "python training/solo_training_locale/train_in_locale.py " + " ".join(
                       sys.argv[1:] if argv is None else argv),
                   "codice": {"commit": commit_del_codice(),
                              "cartella": rel(os.path.dirname(os.path.abspath(__file__)))
                              if "__file__" in globals() else "notebook"},
                   "config": asdict(cfg)}, f, indent=2, default=str)
    print("[CONFIG] pavimento sigma del generativo (unita' normalizzate):")
    for f_, v_ in zip(FEATURE_ORDER, conf["generative_sigma_min"]):
        print(f"  {f_}: {v_:.5f}  (= {SIGMA_FLOOR_PHYS[f_]} in unita' fisiche)")

    # 5) training
    allenatore = Allenatore(model, tf.keras.optimizers.Adam(cfg.learning_rate), beta=cfg.beta,
                            lam=cfg.lambda_passi, origini=cfg.origini, passi=cfg.passi, scala_m=cfg.scala_m,
                            grad_clip_norm=cfg.grad_clip_norm)
    t0 = time.time()
    stato = allena(allenatore, cartella, (x, m, col), (xv, mv, colv), cfg.epochs, cfg.early_stop_patience,
                   cfg.lr_patience, cfg.lr_min, cfg.batch_size, cfg.n_errori, stampa_ogni=cfg.print_every)
    print(f"\nTraining completato in {(time.time() - t0) / 60:.1f} minuti; migliore epoca {stato['best_epoch']} "
          f"-> {os.path.join(cartella, 'weights', 'weights_best.weights.h5')}", flush=True)
    return stato


if __name__ == "__main__":
    main()
