"""MARCS — Training in locale (pipeline CSV, no SQLite).

Versione locale di MARCS_colab.ipynb. Stesse funzioni dati + stesso modello
(i blocchi "# === [notebook: ...] ===" sono copiati uguali nelle celle del notebook).
Cambia solo: niente mount Drive, niente !pip install, path locali.
"""

import os
import gc
import glob
import json
import math
import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_probability as tfp

warnings.filterwarnings("ignore", category=UserWarning, module="keras")
tfd = tfp.distributions

print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices("GPU"))

# ============================================================
# CONFIGURAZIONE — modifica solo CADENCE_SEC.
# ============================================================
# Pipeline a CSV (no SQLite): legge direttamente i block_*_clean_<N>s.csv
# prodotti da dataset_dnmk/locale/merge_ais.py + resample.py.
# Ogni block_ e' gia' ordinato per (MMSI, Timestamp) e filtrato con MIN_POINTS=32.

CADENCE_SEC = 300   # 30 / 60 / 90 / 120 / 150 / 180 / 210 / 240 / 270 / 300

# Versione del modello: i checkpoint vanno in <cadenza>s_<MODEL_TAG>.
# Il modello v1 (6 feature, senza filtro ormeggio) resta in <cadenza>s, il v2
# (senza filtro dei salti impossibili) in <cadenza>s_v2.
MODEL_TAG = "v3"

# Filtro temporale: scarta delta_t > 1h sia nelle statistiche di normalizzazione
# sia nella costruzione sequenze. Tenerli coerenti: se metti dt grande nello
# std-calc e poi filtri a 3600 in build_sequences, le stats vengono dominate
# dai gap notturni / AIS spento e la feature delta_t collassa a ~0 dopo z-score.
MAX_DELTA_T_SECONDS = 3600

# Navi ormeggiate (fix v2): una finestra e' "ormeggiata" se tutti i punti stanno
# entro MOORED_RADIUS_M metri dalla posizione mediana e la SOG resta sempre sotto
# MOORED_SOG_MAX nodi. Queste finestre escono da training/statistiche/validazione.
# Le navi all'ancora girano attorno all'ancora per decine-centinaia di metri e restano.
# (Blocco di marzo: l'89% delle finestre lente sta entro 20 m con SOG 0, e sono porti.)
MOORED_RADIUS_M = 30.0
MOORED_SOG_MAX  = 0.5

# Salti impossibili (fix v3): errori AIS in cui un punto salta a centinaia di km e
# 5 minuti dopo la nave e' di nuovo dov'era. Se per arrivare a un punto e ripartire
# la nave avrebbe dovuto superare V_MAX_IMPLICITA_NODI (velocita' calcolata dalle
# posizioni, non quella dichiarata), il punto si toglie (punti_impossibili); se il
# salto resta (la nave non torna), nel training la finestra si scarta come per i buchi.
# 50 nodi come SOG_MAX della pulizia (dataset_dnmk/locale/clean_ais.py): fra 35 e 40
# nodi ci sono traghetti veloci veri (la SOG dichiarata coincide nel 96% dei passi),
# sopra 50 la SOG dichiarata non coincide quasi mai. Nel training v2 erano lo 0,018%
# dei passi, ma facevano i picchi di loss e gonfiavano la std di dN/dE (2,2-3 km
# invece di 1 km).
V_MAX_IMPLICITA_NODI = 50.0
NODO_MS = 1852.0 / 3600.0

EARTH_RADIUS_M = 6_371_000.0

# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASET_BASE    = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_pulito")
CHECKPOINT_BASE = os.path.join(REPO_DIR, "training", "checkpoints")

CSV_INPUT_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/training"
CSV_VALID_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/validation"
CHECKPOINT_DIR = f"{CHECKPOINT_BASE}/{CADENCE_SEC}s_{MODEL_TAG}"
WEIGHTS_DIR    = f"{CHECKPOINT_DIR}/weights"
STATS_PATH     = f"{CHECKPOINT_DIR}/normalization_stats.json"
CONFIG_PATH    = f"{CHECKPOINT_DIR}/config.json"
NPY_PATH       = f"{CHECKPOINT_DIR}/sequences.npz"
NPY_VALID_PATH = f"{CHECKPOINT_DIR}/sequences_validation.npz"
LOG_PATH       = f"{CHECKPOINT_DIR}/training_log.csv"

# v2: oltre alla posizione assoluta, lo spostamento dal punto prima (metri verso
# nord dN e verso est dE). La posizione assoluta normalizzata su tutta la Danimarca
# non vede errori di 1 km; lo spostamento in 5 minuti ha scala ~1 km.
FEATURE_ORDER  = ["Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t"]
FEATURE_ORDER_V1 = ["Latitude", "Longitude", "SOG", "COG_sin", "COG_cos", "delta_t"]

# Pavimento della deviazione standard del generativo, in unita' fisiche
# (metri per Lat/Lon/dN/dE, nodi per SOG, secondi per delta_t). Si converte in
# unita' normalizzate con le statistiche (sigma_floor_normalized).
SIGMA_FLOOR_PHYS = {
    "Latitude": 500.0, "Longitude": 500.0,   # "in che zona": scala ~1 km
    "dN": 10.0, "dE": 10.0,                  # movimento fine: rumore GPS
    "SOG": 0.1,                              # risoluzione del dato (1 decimale)
    "COG_sin": 0.01, "COG_cos": 0.01,
    "delta_t": 5.0,
}

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(WEIGHTS_DIR,    exist_ok=True)


# ============================================================
# Config modello
# ============================================================
# === [notebook: Config] ===
@dataclass
class Config:
    data_dim: int = len(FEATURE_ORDER)
    seq_len: int = 32
    batch_size: int = 32
    latent_size: int = 32
    rnn_hidden_size: int = 64
    fcnet_hidden_sizes: tuple = (64, 64)
    encoded_data_size: int = 32
    encoded_latent_size: int = 32
    generative_class: str = "normal"
    learning_rate: float = 1e-4
    beta: float = 1.0
    grad_clip_norm: float = 5.0        # v2: clipping GLOBALE (tf.clip_by_global_norm)
    epochs: int = 40                   # massimo: c'e' lo stop anticipato
    early_stop_patience: int = 6       # epoche senza miglioramento in validazione -> stop
    lr_patience: int = 3               # epoche senza miglioramento -> learning rate / 2
    lr_min: float = 1e-5
    val_batch_size: int = 512
    latent_sigma_min: float = 1e-4     # prior / posterior (il generativo usa SIGMA_FLOOR_PHYS)
    print_every: int = 50
    seed: int = 42
    chunksize: int = 5_000_000
    # v4/v5 (esperimenti): None come v1-v3; "dritta" = il generativo parte dalla regola "va dritta"
    # (VRNNCell.media_base) e la rete impara solo la correzione; "dritta_tempo" = come "dritta",
    # ma con il tempo vero del punto nuovo (VRNNCell.generativa)
    base_generativa: str = None


cfg = Config()
tf.random.set_seed(cfg.seed)
np.random.seed(cfg.seed)

# === [notebook: feature, ormeggio, statistiche] ===
DTYPE_MAP = {
    "MMSI": "int64", "Latitude": "float32",
    "Longitude": "float32", "SOG": "float32", "COG": "float32",
}


def build_features_for_chunk(df):
    df = df.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp", "Latitude", "Longitude"])
    if df.empty:
        return df
    sog = pd.to_numeric(df.get("SOG", 0), errors="coerce").fillna(0.0).astype("float32")
    df["SOG"] = sog
    cog = pd.to_numeric(df.get("COG", 0), errors="coerce").fillna(0.0).astype("float32") % 360
    rad = np.deg2rad(cog)
    df["COG_sin"] = np.sin(rad).astype("float32")
    df["COG_cos"] = np.cos(rad).astype("float32")
    df["delta_t"] = df["Timestamp"].diff().dt.total_seconds().fillna(0.0).astype("float32")
    # v2: spostamento dal punto prima, in metri (nord, est). Primo punto: 0, come delta_t.
    lat_r = np.deg2rad(pd.to_numeric(df["Latitude"],  errors="coerce").to_numpy(dtype="float64"))
    lon_r = np.deg2rad(pd.to_numeric(df["Longitude"], errors="coerce").to_numpy(dtype="float64"))
    lat_prev = np.concatenate([lat_r[:1], lat_r[:-1]])
    lon_prev = np.concatenate([lon_r[:1], lon_r[:-1]])
    df["dN"] = ((lat_r - lat_prev) * EARTH_RADIUS_M).astype("float32")
    df["dE"] = ((lon_r - lon_prev) * EARTH_RADIUS_M * np.cos(0.5 * (lat_r + lat_prev))).astype("float32")
    df["Latitude"]  = pd.to_numeric(df["Latitude"],  errors="coerce").astype("float32")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce").astype("float32")
    return df


def is_moored(lat_deg, lon_deg, sog_kn, radius_m=MOORED_RADIUS_M, sog_max=MOORED_SOG_MAX):
    """True se nella finestra la nave e' ormeggiata: tutti i punti entro radius_m
    metri dalla posizione mediana e SOG sempre sotto sog_max nodi."""
    lat = np.asarray(lat_deg, dtype="float64")
    lon = np.asarray(lon_deg, dtype="float64")
    sog = np.asarray(sog_kn,  dtype="float64")
    if lat.size == 0:
        return False
    lat0, lon0 = np.median(lat), np.median(lon)
    dn = np.deg2rad(lat - lat0) * EARTH_RADIUS_M
    de = np.deg2rad(lon - lon0) * EARTH_RADIUS_M * np.cos(np.deg2rad(lat0))
    return bool(np.sqrt(dn ** 2 + de ** 2).max() < radius_m and np.nanmax(sog) < sog_max)


def velocita_fra_punti_nodi(lat1, lon1, t1, lat2, lon2, t2):
    """Velocita' in nodi per andare dal punto 1 al punto 2 nel tempo fra i due (gradi,
    secondi; stessa approssimazione di dN/dE). Tempo minimo 1 s."""
    la1, lo1, la2, lo2 = (np.deg2rad(np.asarray(a, dtype="float64")) for a in (lat1, lon1, lat2, lon2))
    dn = (la2 - la1) * EARTH_RADIUS_M
    de = (lo2 - lo1) * EARTH_RADIUS_M * np.cos(0.5 * (la1 + la2))
    dt = np.maximum(np.asarray(t2, dtype="float64") - np.asarray(t1, dtype="float64"), 1.0)
    return np.hypot(dn, de) / dt / NODO_MS


def punti_impossibili(lat_deg, lon_deg, t_s, v_max_kn=V_MAX_IMPLICITA_NODI):
    """Punti di UNA nave, in ordine di tempo, da togliere perche' impossibili (True =
    da togliere). Un punto e' impossibile se per arrivarci e per ripartire la nave
    avrebbe dovuto superare v_max_kn nodi, mentre i suoi due vicini sono coerenti fra
    loro (errore AIS: un punto salta lontano e la nave torna dov'era). Il primo e
    l'ultimo punto hanno un vicino solo: basta il loro passo, se il passo dopo (o prima)
    e' normale. Si ripete finche' ne trova.
    Non si tocca: un salto senza ritorno (la nave resta di la') e due candidati vicini
    (es. due navi con lo stesso MMSI che si alternano), perche' non si sa quale togliere."""
    lat = np.asarray(lat_deg, dtype="float64")
    lon = np.asarray(lon_deg, dtype="float64")
    t = np.asarray(t_s, dtype="float64")
    togli = np.zeros(lat.size, dtype=bool)
    while True:
        idx = np.flatnonzero(~togli)
        n = idx.size
        if n < 3:
            break
        a, b = idx[:-1], idx[1:]
        veloce = velocita_fra_punti_nodi(lat[a], lon[a], t[a], lat[b], lon[b], t[b]) > v_max_kn
        a2, b2 = idx[:-2], idx[2:]
        senza = velocita_fra_punti_nodi(lat[a2], lon[a2], t[a2], lat[b2], lon[b2], t[b2]) <= v_max_kn
        cand = np.zeros(n, dtype=bool)
        cand[1:-1] = veloce[:-1] & veloce[1:] & senza
        cand[0] = veloce[0] & ~veloce[1]
        cand[-1] = veloce[-1] & ~veloce[-2]
        vicino = np.zeros(n, dtype=bool)
        vicino[1:] |= cand[:-1]
        vicino[:-1] |= cand[1:]
        cand &= ~vicino
        if not cand.any():
            break
        togli[idx[cand]] = True
    return togli


def maschera_punti_impossibili(df, v_max_kn=V_MAX_IMPLICITA_NODI):
    """punti_impossibili sulle colonne Latitude, Longitude, Timestamp di un DataFrame di
    UNA nave ordinato per tempo. v_max_kn None: nessun punto tolto."""
    if v_max_kn is None or len(df) < 3:
        return np.zeros(len(df), dtype=bool)
    ts = pd.to_datetime(df["Timestamp"])
    t_s = (ts - ts.iloc[0]).dt.total_seconds().to_numpy()
    return punti_impossibili(df["Latitude"].to_numpy(), df["Longitude"].to_numpy(), t_s, v_max_kn)


# Feature misurate dal punto prima: al primo punto della finestra valgono 0 per
# costruzione e restano fuori dalle statistiche.
FEATURES_FROM_PREVIOUS = ("dN", "dE", "delta_t")


def compute_stats_from_sequences(x_raw, mask, feature_order):
    """Media/std di ogni feature sui punti validi (mask=1) delle sequenze tenute.
    Per le feature misurate dal punto prima si escludono i primi punti (t=0)."""
    stats = {}
    valid = mask > 0
    valid_from_prev = valid.copy()
    valid_from_prev[:, 0] = False
    for j, f in enumerate(feature_order):
        sel = valid_from_prev if f in FEATURES_FROM_PREVIOUS else valid
        vals = x_raw[..., j][sel].astype("float64")
        vals = vals[np.isfinite(vals)]
        mean = float(vals.mean()) if vals.size else 0.0
        std = float(vals.std()) if vals.size else 1.0
        stats[f] = {"mean": mean, "std": max(std, 1e-6)}
    print("[STATS] Normalizzazione calcolata (sequenze tenute):")
    for f, v in stats.items():
        print(f"  {f}: mean={v['mean']:.6f}, std={v['std']:.6f}")
    return stats


def normalize_sequences(x_raw, stats, feature_order):
    """z-score feature per feature, con le statistiche del training."""
    x = np.empty_like(x_raw, dtype=np.float32)
    for j, f in enumerate(feature_order):
        x[..., j] = (x_raw[..., j] - stats[f]["mean"]) / max(stats[f]["std"], 1e-8)
    return x


def sigma_floor_normalized(stats, feature_order, floors_phys=None):
    """Converte SIGMA_FLOOR_PHYS (metri, nodi, secondi) in unita' normalizzate.
    Lat/Lon: le std sono in gradi, quindi metri -> gradi prima di dividere."""
    floors_phys = floors_phys or SIGMA_FLOOR_PHYS
    m_per_deg_lat = math.pi / 180.0 * EARTH_RADIUS_M
    out = []
    for f in feature_order:
        floor = float(floors_phys[f])
        if f == "Latitude":
            floor = floor / m_per_deg_lat
        elif f == "Longitude":
            lat0 = stats["Latitude"]["mean"]
            floor = floor / (m_per_deg_lat * math.cos(math.radians(lat0)))
        out.append(floor / max(stats[f]["std"], 1e-8))
    return out


def zscore_normalize_chunk(df, feature_cols, stats):
    if stats is None:
        return df
    df = df.copy()
    for c in feature_cols:
        if c not in df.columns:
            continue
        df[c] = ((df[c] - stats[c]["mean"]) / max(stats[c]["std"], 1e-8)).astype("float32")
    return df

# === [notebook: lettura dei block] ===
import glob


def list_block_files(csv_dir):
    """Tutti i block_*_clean_*.csv nella cartella, in ordine cronologico
    (i nomi 'block_YYYY-MM-DD_to_...' sono lex-sortabili)."""
    files = sorted(glob.glob(os.path.join(csv_dir, "block_*_clean_*.csv")))
    if not files:
        raise FileNotFoundError(
            f"Nessun block_*.csv trovato in {csv_dir} "
            "(esegui prima MARCS_dataset_colab.ipynb)"
        )
    return files


def iter_block_chunks(csv_dir, chunksize=500_000):
    """Yields (path, chunk_df) iterando i block_ in ordine, ognuno a chunks.
    Il chiamante sa quando cambia il block (cambio path) per resettare
    eventuali buffer cross-MMSI — i 6 block sono periodi separati e NON
    vanno mai ricuciti tra loro."""
    for path in list_block_files(csv_dir):
        for chunk in pd.read_csv(
            path,
            usecols=["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"],
            dtype=DTYPE_MAP,
            parse_dates=["Timestamp"],
            chunksize=chunksize,
        ):
            chunk = chunk.dropna(subset=["MMSI", "Timestamp"])
            if chunk.empty:
                continue
            yield path, chunk

# === [notebook: finestre e sequenze] ===
def window_to_raw_sequence(df, seq_len, feature_order, max_delta_t_seconds=None,
                           drop_moored=True, v_max_kn=None):
    """Una finestra (<= seq_len righe di UNA nave) -> (x_raw, mask, esito).
    esito: "ok", "vuota", "gap" (buco > max_delta_t_seconds), "salto", "ormeggiata".
    Righe di riempimento: copia dell'ultima riga con delta_t, dN, dE = 0 e mask 0.
    Usata uguale da training, validazione e inferenza.
    v3: con v_max_kn (training e validazione) prima si tolgono i punti impossibili
    (punti_impossibili) e, se resta un passo piu' veloce di v_max_kn nodi, la finestra
    si scarta ("salto"), come per i buchi. In inferenza v_max_kn resta None: i punti
    impossibili li toglie finestre_da_traccia sulla traccia intera."""
    df = build_features_for_chunk(df)
    if df.empty:
        return None, None, "vuota"
    togli = maschera_punti_impossibili(df, v_max_kn)
    if togli.any():
        df = build_features_for_chunk(df.loc[~togli])
    if max_delta_t_seconds is not None and len(df) > 1:
        if (df["delta_t"].iloc[1:] > max_delta_t_seconds).any():
            return None, None, "gap"
    if v_max_kn is not None and len(df) > 1:
        v = (np.hypot(df["dN"].to_numpy()[1:], df["dE"].to_numpy()[1:])
             / np.maximum(df["delta_t"].to_numpy()[1:], 1.0) / NODO_MS)
        if (v > v_max_kn).any():
            return None, None, "salto"
    if drop_moored and is_moored(df["Latitude"], df["Longitude"], df["SOG"]):
        return None, None, "ormeggiata"
    df = df.iloc[:seq_len]
    original_len = len(df)
    x = df[feature_order].to_numpy(dtype=np.float32)
    mask = np.ones(seq_len, dtype=np.float32)
    if original_len < seq_len:
        pad = np.repeat(x[-1:], seq_len - original_len, axis=0)
        for f in FEATURES_FROM_PREVIOUS:
            if f in feature_order:
                pad[:, feature_order.index(f)] = 0.0
        x = np.concatenate([x, pad], axis=0)
        mask[original_len:] = 0.0
    return x, mask, "ok"


def build_sequences_from_csvs(csv_dir, seq_len=32, feature_order=None,
                              max_delta_t_seconds=None, chunksize=500_000,
                              drop_moored=True, v_max_kn=None):
    """Costruisce sequenze GREZZE (non normalizzate) (N, seq_len, features) + mask
    leggendo i block_ CSV in streaming. Il buffer per MMSI vive solo dentro un
    block: al cambio block fa flush parziale e reset (block isolati per design).
    v2: le finestre ormeggiate vengono scartate (drop_moored) e la normalizzazione
    si fa dopo, con compute_stats_from_sequences / normalize_sequences.
    v3: con v_max_kn i punti impossibili escono e le finestre con un salto che resta
    vengono scartate (window_to_raw_sequence).
    Ritorna (x_raw, mask, conteggi degli esiti e dei punti impossibili tolti)."""
    if feature_order is None:
        feature_order = FEATURE_ORDER

    all_x = []
    all_m = []
    counts = {"ok": 0, "vuota": 0, "gap": 0, "salto": 0, "ormeggiata": 0}
    punti_tolti = 0
    ship_buffer = {}

    def add_sequence(df):
        nonlocal punti_tolti
        x, mask, esito = window_to_raw_sequence(df, seq_len, feature_order,
                                                max_delta_t_seconds, drop_moored, v_max_kn)
        counts[esito] += 1
        if esito != "ok":
            return
        punti_tolti += min(len(df), seq_len) - int(mask.sum())
        all_x.append(x)
        all_m.append(mask)

    def drain_ship(mmsi, flush_partial=False):
        dfs = ship_buffer[mmsi]
        if not dfs:
            return
        combined = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]
        while len(combined) >= seq_len:
            add_sequence(combined.iloc[:seq_len].copy())
            combined = combined.iloc[seq_len:].reset_index(drop=True)
        if flush_partial and len(combined) > 0:
            add_sequence(combined)
            ship_buffer[mmsi] = []
        else:
            ship_buffer[mmsi] = [combined] if len(combined) > 0 else []

    def flush_and_reset_buffer():
        for mmsi in list(ship_buffer.keys()):
            drain_ship(mmsi, flush_partial=True)
        ship_buffer.clear()

    prev_path   = None
    chunks_read = 0
    for path, chunk in iter_block_chunks(csv_dir, chunksize):
        if path != prev_path:
            # Cambio block: drain partial del block precedente e reset
            # (i 6 blocchi non vanno mai ricuciti tra loro).
            if prev_path is not None:
                flush_and_reset_buffer()
            prev_path = path
            print(f"\n[BUILD] {os.path.basename(path)}")

        for mmsi, group in chunk.groupby("MMSI", sort=False):
            mmsi = int(mmsi)
            if mmsi not in ship_buffer:
                ship_buffer[mmsi] = []
            ship_buffer[mmsi].append(
                group[["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"]].copy()
            )
            if sum(len(df) for df in ship_buffer[mmsi]) >= seq_len:
                drain_ship(mmsi)
        chunks_read += 1
        print(f"  chunk {chunks_read} letto — sequenze finora: {len(all_x)}", end="\r")
        del chunk
        gc.collect()

    flush_and_reset_buffer()

    if not all_x:
        raise RuntimeError("Nessuna sequenza prodotta — controlla input e filtri.")

    x_arr = np.stack(all_x, axis=0)
    m_arr = np.stack(all_m, axis=0)
    tot = sum(counts.values())
    print(f"\n[BUILD] finestre: {tot} | tenute {counts['ok']} | ormeggiate scartate "
          f"{counts['ormeggiata']} ({counts['ormeggiata'] / max(tot, 1):.1%}) | "
          f"con buchi > {max_delta_t_seconds}s scartate {counts['gap']}")
    if v_max_kn is not None:
        print(f"[BUILD] salti oltre {v_max_kn} nodi: punti impossibili tolti {punti_tolti} "
              f"(nelle finestre tenute) | finestre con un salto senza ritorno scartate {counts['salto']}")
    print(f"[BUILD] Shape: x={x_arr.shape}  mask={m_arr.shape}")
    return x_arr, m_arr, dict(counts, punti_impossibili_tolti=punti_tolti)


def prepare_npz(csv_dir, npy_path, stats, seq_len, feature_order,
                max_delta_t_seconds, chunksize, drop_moored=True, v_max_kn=None):
    """Sequenze grezze -> normalizzate con stats -> salvate in npz. Se stats e' None
    le statistiche si calcolano qui (solo per il training) e vengono ritornate."""
    x_raw, mask, counts = build_sequences_from_csvs(
        csv_dir, seq_len=seq_len, feature_order=feature_order,
        max_delta_t_seconds=max_delta_t_seconds, chunksize=chunksize,
        drop_moored=drop_moored, v_max_kn=v_max_kn)
    if stats is None:
        stats = compute_stats_from_sequences(x_raw, mask, feature_order)
    x = normalize_sequences(x_raw, stats, feature_order)
    del x_raw
    np.savez_compressed(npy_path, x=x, mask=mask)
    print(f"[NPY] Salvate {len(x)} sequenze in {npy_path}")
    return stats, counts

# === [notebook: training da npz] ===
def evaluate_npy(trainer, x, m, batch_size=512):
    """Loss media per passo valido su un insieme (validazione), senza training."""
    rec_sum = kl_sum = count = 0.0
    for s in range(0, len(x), batch_size):
        r, k, c = trainer.eval_step(x[s:s + batch_size], m[s:s + batch_size])
        rec_sum += float(r); kl_sum += float(k); count += float(c)
    count = max(count, 1e-8)
    return {"loss": (-rec_sum + kl_sum) / count, "recon_loss": -rec_sum / count, "kl_loss": kl_sum / count}


def train_from_npy(npy_path, trainer, epochs=10, batch_size=32,
                   print_every=50, checkpoint_dir=None, weights_dir=None, start_epoch=1, log_path=None,
                   valid_npy_path=None, val_batch_size=512, early_stop_patience=None,
                   lr_patience=None, lr_min=1e-5, resume_state=None):
    """Training per epoche. v2: se valid_npy_path c'e', a ogni epoca calcola la loss di
    validazione, salva weights_best quando migliora, dimezza il learning rate dopo
    lr_patience epoche senza miglioramento e si ferma dopo early_stop_patience."""
    data  = np.load(npy_path)
    all_x = data["x"]     # (N, seq_len, features)
    all_m = data["mask"]  # (N, seq_len)
    n_seq = len(all_x)
    print(f"[NPY] Caricate {n_seq} sequenze da {npy_path}\n")
    x_val = m_val = None
    if valid_npy_path and os.path.exists(valid_npy_path):
        dv = np.load(valid_npy_path)
        x_val, m_val = dv["x"], dv["mask"]
        print(f"[NPY] Validazione: {len(x_val)} sequenze da {valid_npy_path}\n")

    state = {"best_val_loss": None, "best_epoch": None, "epochs_no_improve": 0}
    if resume_state:
        state.update({k: resume_state[k] for k in state if k in resume_state})
        if resume_state.get("learning_rate"):
            trainer.optimizer.learning_rate.assign(resume_state["learning_rate"])

    rng = np.random.default_rng(seed=42 + start_epoch)

    for epoch in range(start_epoch, epochs + 1):
        trainer.reset_metrics()
        epoch_start  = time.time()
        window_start = time.time()
        global_step  = 0

        idx = rng.permutation(n_seq)
        all_x = all_x[idx]
        all_m = all_m[idx]

        for start in range(0, n_seq - batch_size + 1, batch_size):
            x_arr = all_x[start:start + batch_size]
            m_arr = all_m[start:start + batch_size]
            metrics = trainer.train_step(x_arr, m_arr)
            global_step += 1
            if global_step % print_every == 0:
                elapsed_window = time.time() - window_start
                elapsed_epoch  = time.time() - epoch_start
                step_per_sec   = print_every / elapsed_window
                print(
                    f"[Epoch {epoch:03d} | Step {global_step:05d}] "
                    f"loss={float(metrics['loss']):.4f}  "
                    f"recon={float(metrics['recon_loss']):.4f}  "
                    f"kl={float(metrics['kl_loss']):.4f}  "
                    f"| {step_per_sec:.1f} step/s  "
                    f"epoch {elapsed_epoch/60:.1f}min"
                )
                window_start = time.time()

        epoch_loss  = float(trainer.train_loss_tracker.result().numpy())
        epoch_recon = float(trainer.train_recon_tracker.result().numpy())
        epoch_kl    = float(trainer.train_kl_tracker.result().numpy())
        epoch_time  = (time.time() - epoch_start) / 60
        lr_now = float(trainer.optimizer.learning_rate.numpy())
        print(f"\nEpoch {epoch:03d} completata | loss={epoch_loss:.4f} | steps={global_step} | lr={lr_now:.2e}")

        val = None
        improved = False
        if x_val is not None:
            val = evaluate_npy(trainer, x_val, m_val, val_batch_size)
            improved = state["best_val_loss"] is None or val["loss"] < state["best_val_loss"]
            if improved:
                state.update(best_val_loss=val["loss"], best_epoch=epoch, epochs_no_improve=0)
            else:
                state["epochs_no_improve"] += 1
            print(f"           validazione loss={val['loss']:.4f} (recon {val['recon_loss']:.4f}, kl {val['kl_loss']:.4f})"
                  f" | migliore {state['best_val_loss']:.4f} all'epoca {state['best_epoch']}"
                  + ("  <- nuovo migliore" if improved else f"  ({state['epochs_no_improve']} senza miglioramento)"))
        print()

        if log_path:
            write_header = not os.path.exists(log_path)
            with open(log_path, "a") as f:
                if write_header:
                    f.write("epoch,loss,recon_loss,kl_loss,steps,epoch_time_min,timestamp,"
                            "val_loss,val_recon_loss,val_kl_loss,learning_rate\n")
                import datetime
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                v = val or {"loss": float("nan"), "recon_loss": float("nan"), "kl_loss": float("nan")}
                f.write(f"{epoch},{epoch_loss:.6f},{epoch_recon:.6f},{epoch_kl:.6f},{global_step},{epoch_time:.2f},{ts},"
                        f"{v['loss']:.6f},{v['recon_loss']:.6f},{v['kl_loss']:.6f},{lr_now:.3e}\n")

        # learning rate / 2 dopo lr_patience epoche senza miglioramento
        if (x_val is not None and lr_patience and state["epochs_no_improve"] > 0
                and state["epochs_no_improve"] % lr_patience == 0 and lr_now > lr_min):
            new_lr = max(lr_now / 2.0, lr_min)
            trainer.optimizer.learning_rate.assign(new_lr)
            print(f"[LR] {state['epochs_no_improve']} epoche senza miglioramento: learning rate {lr_now:.2e} -> {new_lr:.2e}\n")

        if checkpoint_dir:
            wdir = weights_dir or checkpoint_dir
            os.makedirs(wdir, exist_ok=True)
            weights_path = os.path.join(wdir, f"weights_epoch{epoch:03d}.weights.h5")
            trainer.model.save_weights(weights_path)
            if improved:
                trainer.model.save_weights(os.path.join(wdir, "weights_best.weights.h5"))
            with open(os.path.join(checkpoint_dir, "last_epoch.json"), "w") as f:
                json.dump({"last_epoch": epoch, "loss": epoch_loss,
                           "learning_rate": float(trainer.optimizer.learning_rate.numpy()), **state}, f)
            print(f"[CHECKPOINT] Pesi salvati: {weights_path}" + (" (+ weights_best)" if improved else "") + "\n")

        if x_val is not None and early_stop_patience and state["epochs_no_improve"] >= early_stop_patience:
            print(f"[STOP] {early_stop_patience} epoche senza miglioramento in validazione: "
                  f"mi fermo. Epoca migliore: {state['best_epoch']} (loss {state['best_val_loss']:.4f})\n")
            break
    return state

# === [notebook: MLP e distribuzioni] ===
def build_mlp(hidden_sizes, output_size, activation="relu", name=None):
    layers = []
    for h in hidden_sizes:
        layers.append(tf.keras.layers.Dense(h, activation=activation))
    layers.append(tf.keras.layers.Dense(output_size, activation=None))
    return tf.keras.Sequential(layers, name=name)


class ConditionalNormalDistribution(tf.keras.layers.Layer):
    def __init__(self, size, hidden_layer_sizes, sigma_min=1e-4,
                 raw_sigma_bias=0.25, activation="relu",
                 name="conditional_normal_distribution", **kwargs):
        super().__init__(name=name, **kwargs)
        self.size = size
        # v2: sigma_min puo' essere un numero o una lista (un pavimento per feature)
        self.sigma_min = tf.constant(sigma_min, dtype=tf.float32)
        self.raw_sigma_bias = raw_sigma_bias
        self.fcnet = build_mlp(hidden_layer_sizes, 2 * size, activation, f"{name}_fcnet")

    def condition(self, *tensor_list, base=None, **unused_kwargs):
        x = tf.concat(tensor_list, axis=-1)
        outs = self.fcnet(x)
        mu, raw_sigma = tf.split(outs, num_or_size_splits=2, axis=-1)
        if base is not None:          # v4: la rete da' la correzione rispetto alla media di base
            mu = mu + base
        sigma = tf.nn.softplus(raw_sigma + self.raw_sigma_bias)
        sigma = tf.maximum(sigma, self.sigma_min)
        return mu, sigma

    def call(self, *inputs, **kwargs):
        mu, sigma = self.condition(*inputs, **kwargs)
        return tfd.Normal(loc=mu, scale=sigma)


class ConditionalBernoulliDistribution(tf.keras.layers.Layer):
    def __init__(self, size, hidden_layer_sizes, activation="relu",
                 bias_init=0.0, name="conditional_bernoulli_distribution", **kwargs):
        super().__init__(name=name, **kwargs)
        self.size = size
        self.bias_init = bias_init
        self.fcnet = build_mlp(hidden_layer_sizes, size, activation, f"{name}_fcnet")

    def condition(self, *tensor_list):
        x = tf.concat(tensor_list, axis=-1)
        return self.fcnet(x) + self.bias_init

    def call(self, *inputs):
        return tfd.Bernoulli(logits=self.condition(*inputs), dtype=tf.float32)


class NormalApproximatePosterior(ConditionalNormalDistribution):
    def condition(self, *tensor_list, prior_mu, **kwargs):
        mu, sigma = super().condition(*tensor_list, **kwargs)
        return mu + prior_mu, sigma

# === [notebook: tabella corrente (v9)] ===
def leggi_tabella_corrente(percorso):
    """Tabella "corrente" salvata col modello v9 (tabella_corrente.npz). Per ogni livello di
    caselle (0,02 / 0,05 / 0,1 gradi): chiavi casella-settore ordinate, giro medio dello
    spostamento e giro medio della COG (radianti, gia' attenuati con n / (n + 10)). Le chiavi:
    ((floor(lat / passo) + 100000) * 1000000 + floor(lon / passo) + 100000) * settori + settore,
    settore = floor(COG / (360 / settori)). Esempio: nave diretta a 40 gradi in una casella dove
    le navi dirette fra 33,75 e 45 gradi girano in media di -8 gradi per passo."""
    z = np.load(percorso)
    passi = z["passi"].tolist()
    return {"S": int(z["S"]), "parametri": json.loads(str(z["parametri"])),
            "livelli": [(float(p), z[f"chiavi_{i}"], z[f"delta_{i}"], z[f"delta_cog_{i}"])
                        for i, p in enumerate(passi)]}


def salva_tabella_corrente(tab, percorso):
    """Scrive la tabella nel formato di leggi_tabella_corrente (npz, accanto ai pesi del modello)."""
    arr = {"S": np.array(tab["S"]), "passi": np.array([lv[0] for lv in tab["livelli"]]),
           "parametri": np.array(json.dumps(tab["parametri"]))}
    for i, (_, k, d, dc) in enumerate(tab["livelli"]):
        arr[f"chiavi_{i}"], arr[f"delta_{i}"], arr[f"delta_cog_{i}"] = k, d, dc
    np.savez(percorso, **arr)


class _TabellaCorrente:
    """Costanti TF della tabella (contenitore semplice: Keras non lo traccia)."""

    def __init__(self, tab):
        self.S = int(tab["S"])
        self.livelli = [(float(p), tf.constant(k, tf.int64), tf.constant(d, tf.float32), tf.constant(dc, tf.float32))
                        for p, k, d, dc in tab["livelli"]]
        self.sog_giro = tuple(float(v) for v in tab["parametri"].get("sog_giro", (1.0, 2.0)))

    def giri(self, lat, lon, cog):
        """(giro dello spostamento, giro della COG) della casella piu' fine trovata, 0 se nessuna."""
        S = self.S
        due_pi = 2.0 * math.pi
        sett = tf.math.floormod(tf.cast(tf.floor(tf.math.floormod(cog, due_pi) / (due_pi / S)), tf.int64), S)
        d = tf.zeros_like(lat)
        dc = tf.zeros_like(lat)
        fatto = tf.zeros_like(lat, dtype=tf.bool)
        for passo, chiavi, delta, delta_cog in self.livelli:
            if chiavi.shape[0] == 0:
                continue
            iy = tf.cast(tf.floor(lat / passo), tf.int64) + 100000
            ix = tf.cast(tf.floor(lon / passo), tf.int64) + 100000
            k = (iy * 1000000 + ix) * S + sett
            j = tf.minimum(tf.searchsorted(chiavi, k, out_type=tf.int64), chiavi.shape[0] - 1)
            trov = tf.logical_and(tf.equal(tf.gather(chiavi, j), k), tf.logical_not(fatto))
            d = tf.where(trov, tf.gather(delta, j), d)
            dc = tf.where(trov, tf.gather(delta_cog, j), dc)
            fatto = tf.logical_or(fatto, trov)
        return d, dc


# === [notebook: VRNNCell] ===
class VRNNCell(tf.keras.layers.Layer):
    def __init__(self, data_size, latent_size, rnn_hidden_size=None,
                 fcnet_hidden_sizes=None, encoded_data_size=None,
                 encoded_latent_size=None, sigma_min=1e-4, raw_sigma_bias=0.25,
                 generative_distribution="normal", generative_bias_init=0.0,
                 random_seed=None, generative_sigma_min=None, base_generativa=None,
                 base_stats=None, feature_order=None, tabella_corrente=None, fiducia_corrente=False,
                 fiducia_previsione=None, name="vrnn_cell", **kwargs):
        super().__init__(name=name, **kwargs)
        self.data_size = data_size
        # v4/v5: media di base del generativo (media_base, generativa). None: come v1-v3
        self.tipo_base = base_generativa
        if base_generativa is not None:
            if base_generativa not in ("dritta", "dritta_tempo"):
                raise ValueError(f"base_generativa sconosciuta: {base_generativa}")
            fo = list(feature_order)
            servono = ["SOG", "COG_sin", "COG_cos", "delta_t", "dN", "dE"]
            if any(f not in fo for f in servono) or base_stats is None:
                raise ValueError(f"base '{base_generativa}': servono le feature {servono} e le loro statistiche")
            self.base_indici = {f: fo.index(f) for f in fo}
            self.base_media = tf.constant([base_stats[f]["mean"] for f in fo], tf.float32)
            self.base_std = tf.constant([max(base_stats[f]["std"], 1e-8) for f in fo], tf.float32)
        # v9: la base gira come le navi passate nella stessa casella con la stessa direzione
        # (tabella "corrente", leggi_tabella_corrente). v9c: la rete decide punto per punto quanto
        # fidarsi della tabella (fiducia_corrente); in previsione la fiducia e' fissa
        # (fiducia_previsione, 1 = segue la tabella per intero). Vedi media_base_corrente e generativa.
        self.fiducia_previsione = None if fiducia_previsione is None else float(fiducia_previsione)
        object.__setattr__(self, "_corrente", None)      # costanti: Keras non le deve tracciare
        if tabella_corrente is not None:
            if base_generativa is None or not {"Latitude", "Longitude"} <= set(self.base_indici):
                raise ValueError("la base corrente serve con base_generativa e con Latitude e Longitude")
            object.__setattr__(self, "_corrente", _TabellaCorrente(tabella_corrente))
        self.usa_fiducia = bool(fiducia_corrente)
        if self.usa_fiducia:
            if tabella_corrente is None:
                raise ValueError("fiducia_corrente senza tabella_corrente")
            M = np.zeros((2, self.data_size), np.float32)
            for f in ("Latitude", "Longitude", "dN", "dE"):     # primo numero: posizione e spostamento
                M[0, self.base_indici[f]] = 1.0
            for f in ("COG_sin", "COG_cos"):                      # secondo: la COG
                M[1, self.base_indici[f]] = 1.0
            object.__setattr__(self, "_fid_M", tf.constant(M))
            object.__setattr__(self, "_fid_resto", tf.constant((1.0 - M.sum(0))[None, :]))
        self.latent_size = latent_size
        self.rnn_hidden_size = rnn_hidden_size or latent_size
        self.fcnet_hidden_sizes = fcnet_hidden_sizes or [latent_size]
        self.encoded_data_size = encoded_data_size or latent_size
        self.encoded_latent_size = encoded_latent_size or latent_size
        self.generative_distribution = generative_distribution
        self.random_seed = random_seed

        self.data_feat_extractor = build_mlp(self.fcnet_hidden_sizes, self.encoded_data_size, name="data_feat_extractor")
        self.latent_feat_extractor = build_mlp(self.fcnet_hidden_sizes, self.encoded_latent_size, name="latent_feat_extractor")
        self.prior = ConditionalNormalDistribution(self.latent_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="prior")
        self.approx_posterior = NormalApproximatePosterior(self.latent_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="approximate_posterior")

        if generative_distribution == "bernoulli":
            self.generative = ConditionalBernoulliDistribution(self.data_size, self.fcnet_hidden_sizes, bias_init=generative_bias_init, name="generative")
        else:
            # v2: pavimento per feature (generative_sigma_min); v1: lo stesso sigma_min dei latenti
            gen_sigma_min = sigma_min if generative_sigma_min is None else generative_sigma_min
            self.generative = ConditionalNormalDistribution(self.data_size, self.fcnet_hidden_sizes, gen_sigma_min, raw_sigma_bias, name="generative")

        self.rnn_cell = tf.keras.layers.LSTMCell(self.rnn_hidden_size)
        if self.usa_fiducia:
            # a zero: fiducia 1 dappertutto, cioe' la v9 senza fiducia
            self.fiducia = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros",
                                                 name="fiducia_corrente")

    def get_initial_state(self, batch_size, dtype=tf.float32):
        h0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        c0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        z0 = tf.zeros([batch_size, self.encoded_latent_size], dtype=dtype)
        return [h0, c0], z0

    def media_base(self, x_prev, dt=None):
        """v4: media di partenza del generativo dal punto prima, in unita' normalizzate (la
        regola "va dritta"): SOG, COG e delta_t uguali; dN e dE = SOG x tempo lungo la COG;
        Lat e Lon spostate di dN e dE. La rete aggiunge la correzione. None per i modelli
        senza base (v1-v3). Il tempo e' il delta_t del punto prima, oppure dt (secondi, uno per
        riga) se dato: v5, il tempo vero del punto nuovo (la colonna delta_t della base resta
        quella del punto prima). Esempio: 10 nodi verso est, 300 s -> dN 0, dE 1543 m."""
        if self.tipo_base is None:
            return None
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * NODO_MS * tf.maximum(tempo, 0.0)
        dn, de = d * raw[:, i["COG_cos"]], d * raw[:, i["COG_sin"]]
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        if "Latitude" in i and "Longitude" in i:
            m_grado = math.pi / 180.0 * EARTH_RADIUS_M
            lat = raw[:, i["Latitude"]]
            colonne[i["Latitude"]] = lat + dn / m_grado
            colonne[i["Longitude"]] = raw[:, i["Longitude"]] + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std

    def media_base_corrente(self, x_prev, dt=None):
        """v9: come media_base, ma la nave segue la "corrente" delle rotte: lo spostamento va lungo
        COG + giro medio dello spostamento della tabella e la COG nuova e' COG + giro medio della
        COG. I giri valgono solo per le navi in movimento: peso 0 sotto sog_giro[0] nodi, 1 sopra
        sog_giro[1], in mezzo lineare (sotto 0,5 nodi la COG AIS e' spesso il valore vecchio
        ripetuto). Con giri zero e' esattamente media_base. Esempio: nave a 10 nodi diretta a 40
        gradi, giro medio della casella -8 gradi: il punto nuovo va 1543 m lungo 32 gradi."""
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * NODO_MS * tf.maximum(tempo, 0.0)
        s, c = raw[:, i["COG_sin"]], raw[:, i["COG_cos"]]
        lat, lon = raw[:, i["Latitude"]], raw[:, i["Longitude"]]
        cog = tf.atan2(s, c)
        d_sp, d_cog = self._corrente.giri(lat, lon, cog)
        a, b = self._corrente.sog_giro
        w = tf.clip_by_value((raw[:, i["SOG"]] - a) / (b - a), 0.0, 1.0)
        rotta = cog + w * d_sp
        cog_nuova = cog + w * d_cog
        # come media_base (dn = d * COG_cos): la lunghezza del vettore COG resta, quindi in
        # previsione una COG incerta (vettore corto) accorcia il passo
        modulo = tf.sqrt(s * s + c * c)
        dn, de = d * modulo * tf.cos(rotta), d * modulo * tf.sin(rotta)
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        colonne[i["COG_sin"]], colonne[i["COG_cos"]] = modulo * tf.sin(cog_nuova), modulo * tf.cos(cog_nuova)
        m_grado = math.pi / 180.0 * EARTH_RADIUS_M
        colonne[i["Latitude"]] = lat + dn / m_grado
        colonne[i["Longitude"]] = lon + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std

    def _base(self, x_prev, dt, a):
        """Base del generativo: media_base (v4/v5), media_base_corrente (v9) o, nella v9c,
        base v5 + a * (base corrente - base v5) con a (B, 2): un numero per posizione e
        spostamento, uno per la COG (0 = va dritta, 1 = segue la tabella)."""
        if self._corrente is None:
            return self.media_base(x_prev, dt)
        b1 = self.media_base_corrente(x_prev, dt)
        if a is None:
            return b1
        b0 = self.media_base(x_prev, dt)
        return b0 + (tf.matmul(a, self._fid_M) + self._fid_resto) * (b1 - b0)

    def generativa(self, latent_encoded, rnn_out, x_prev, x_t=None, fiducia=None):
        """Distribuzione del punto nuovo con la base del modello (nessuna per v1-v3).
        v5 ("dritta_tempo"): la base usa il tempo vero del punto nuovo, che e' noto quando il
        punto arriva (colonna delta_t di x_t; delle altre colonne di x_t non si usa niente). Il
        delta_t stesso resta previsto senza saperlo. In previsione (x_t None) si usa il delta_t
        previsto dal modello. Esempio: punto prima a 10 nodi verso est, ping nuovo dopo 360 s
        invece di 300: la base mette il punto 1852 m piu' a est invece di 1543.
        v9c: fiducia None = quella appresa dalla rete (punteggi, training); un numero = fissa,
        per le previsioni (chi prevede passa self.fiducia_previsione)."""
        a = None
        if self.usa_fiducia:
            if fiducia is None:
                a = 1.0 + self.fiducia(tf.concat([latent_encoded, rnn_out], axis=-1))
            else:
                a = tf.zeros_like(rnn_out[:, :2]) + float(fiducia)
        if self.tipo_base != "dritta_tempo":
            return self.generative(latent_encoded, rnn_out, base=self._base(x_prev, None, a))
        j = self.base_indici["delta_t"]
        if x_t is None:
            prima = self.generative(latent_encoded, rnn_out, base=self._base(x_prev, None, a))
            norm = prima.mean()[:, j]
        else:
            norm = x_t[:, j]
        dt = norm * self.base_std[j] + self.base_media[j]
        return self.generative(latent_encoded, rnn_out, base=self._base(x_prev, dt, a))

    def call(self, inputs, state, training=False, return_value=None):
        x_prev, x_target, mask = inputs
        (h, c), prev_latent_encoded = state

        if len(mask.shape) == 1:
            mask = tf.expand_dims(mask, axis=-1)

        x_prev_encoded   = self.data_feat_extractor(x_prev)
        x_target_encoded = self.data_feat_extractor(x_target)

        rnn_inputs = tf.concat([x_prev_encoded, prev_latent_encoded], axis=-1)
        rnn_out, [new_h, new_c] = self.rnn_cell(rnn_inputs, states=[h, c], training=training)

        latent_dist_prior = self.prior(rnn_out)
        latent_dist_q = self.approx_posterior(rnn_out, x_target_encoded, prior_mu=latent_dist_prior.loc)

        latent_state       = latent_dist_q.sample(seed=self.random_seed)
        latent_encoded     = self.latent_feat_extractor(latent_state)
        latent_state_prior = latent_dist_prior.sample(seed=self.random_seed)
        latent_prior_encoded = self.latent_feat_extractor(latent_state_prior)

        log_q_z      = tf.reduce_sum(latent_dist_q.log_prob(latent_state), axis=-1)
        log_p_z      = tf.reduce_sum(latent_dist_prior.log_prob(latent_state), axis=-1)
        analytic_kl  = tf.reduce_sum(tfd.kl_divergence(latent_dist_q, latent_dist_prior), axis=-1)

        generative_dist       = self.generativa(latent_encoded, rnn_out, x_prev, x_target)
        log_p_x_given_z       = tf.reduce_sum(generative_dist.log_prob(x_target), axis=-1)
        generative_dist_prior = self.generativa(latent_prior_encoded, rnn_out, x_prev, x_target)

        latent_encoded_return = mask * latent_encoded + (1.0 - mask) * latent_prior_encoded
        new_state = ([new_h, new_c], latent_encoded_return)

        outputs = {
            "log_q_z": log_q_z, "log_p_z": log_p_z,
            "log_p_x_given_z": log_p_x_given_z, "kl": analytic_kl,
            "rnn_out": rnn_out, "state": new_state,
        }

        if return_value is not None:
            pred_post  = generative_dist.mean()
            pred_prior = generative_dist_prior.mean()
            outputs["return_value"] = mask * pred_post + (1.0 - mask) * pred_prior

        return outputs

    def sample_step(self, x_prev, state, training=False):
        (h, c), prev_latent_encoded = state
        x_prev_encoded = self.data_feat_extractor(x_prev)
        rnn_inputs = tf.concat([x_prev_encoded, prev_latent_encoded], axis=-1)
        rnn_out, [new_h, new_c] = self.rnn_cell(rnn_inputs, states=[h, c], training=training)
        latent_dist_prior    = self.prior(rnn_out)
        latent_state_prior   = latent_dist_prior.sample(seed=self.random_seed)
        latent_prior_encoded = self.latent_feat_extractor(latent_state_prior)
        generative_dist = self.generativa(latent_prior_encoded, rnn_out, x_prev, fiducia=self.fiducia_previsione)
        sample = generative_dist.sample(seed=self.random_seed)
        aux    = generative_dist.mean()
        return sample, aux, ([new_h, new_c], latent_prior_encoded)

# === [notebook: VRNN] ===
class VRNN(tf.keras.Model):
    def __init__(self, vrnn_cell, name="vrnn_model", **kwargs):
        super().__init__(name=name, **kwargs)
        self.cell = vrnn_cell

    def call(self, x, seq_mask=None, training=False, return_value=None):
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        batch_size = tf.shape(x)[0]
        seq_len    = tf.shape(x)[1]

        mask = tf.ones([batch_size, seq_len], dtype=tf.float32) if seq_mask is None else tf.cast(seq_mask, tf.float32)
        initial_state = self.cell.get_initial_state(batch_size=batch_size, dtype=x.dtype)

        ta_log_q_z    = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_log_p_z    = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_log_p_x_gz = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_kl         = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_preds      = tf.TensorArray(tf.float32, size=0, dynamic_size=True, clear_after_read=False)

        if return_value is not None:
            ta_preds = tf.TensorArray(x.dtype, size=seq_len - 1, dynamic_size=False, clear_after_read=False)

        def condition(t, *args):
            return t < seq_len

        def body(t, state, ta_lqz, ta_lpz, ta_lpxgz, ta_k, ta_p):
            out = self.cell(
                inputs=(x[:, t - 1, :], x[:, t, :], mask[:, t]),
                state=state, training=training, return_value=return_value,
            )
            ta_lqz   = ta_lqz.write(t - 1,   out["log_q_z"])
            ta_lpz   = ta_lpz.write(t - 1,   out["log_p_z"])
            ta_lpxgz = ta_lpxgz.write(t - 1, out["log_p_x_given_z"])
            ta_k     = ta_k.write(t - 1,     out["kl"])
            if return_value is not None:
                ta_p = ta_p.write(t - 1, out["return_value"])
            return t + 1, out["state"], ta_lqz, ta_lpz, ta_lpxgz, ta_k, ta_p

        _, _, ta_log_q_z, ta_log_p_z, ta_log_p_x_gz, ta_kl, ta_preds = tf.while_loop(
            condition, body,
            loop_vars=(tf.constant(1, tf.int32), initial_state,
                       ta_log_q_z, ta_log_p_z, ta_log_p_x_gz, ta_kl, ta_preds),
        )

        outputs = {
            "log_q_z":         tf.transpose(ta_log_q_z.stack()),
            "log_p_z":         tf.transpose(ta_log_p_z.stack()),
            "log_p_x_given_z": tf.transpose(ta_log_p_x_gz.stack()),
            "kl":              tf.transpose(ta_kl.stack()),
        }
        if return_value is not None:
            outputs["return_value"] = tf.transpose(ta_preds.stack())
        return outputs

    def sample_sequence(self, x0, seq_len):
        x_prev     = tf.convert_to_tensor(x0, dtype=tf.float32)
        batch_size = tf.shape(x_prev)[0]
        state      = self.cell.get_initial_state(batch_size=batch_size, dtype=x_prev.dtype)

        ta_samples = tf.TensorArray(x_prev.dtype, size=seq_len,     dynamic_size=False)
        ta_aux     = tf.TensorArray(x_prev.dtype, size=seq_len - 1, dynamic_size=False)
        ta_samples = ta_samples.write(0, x_prev)

        def cond(t, *_): return t < seq_len

        def body(t, xp, st, ta_s, ta_a):
            x_new, aux, new_st = self.cell.sample_step(xp, st, training=False)
            ta_s = ta_s.write(t,     x_new)
            ta_a = ta_a.write(t - 1, aux)
            return t + 1, x_new, new_st, ta_s, ta_a

        _, _, _, ta_samples, ta_aux = tf.while_loop(
            cond, body,
            loop_vars=(tf.constant(1, tf.int32), x_prev, state, ta_samples, ta_aux),
        )
        return tf.transpose(ta_samples.stack(), [1, 0, 2]), tf.transpose(ta_aux.stack(), [1, 0, 2])

# === [notebook: loss] ===
class VRNNLossModule:
    def __init__(self, beta=1.0, normalize_by_valid_steps=True):
        self.beta = beta
        self.normalize_by_valid_steps = normalize_by_valid_steps

    def __call__(self, model, x, mask=None, training=False):
        outputs = model(x, seq_mask=mask, training=training, return_value=None)
        log_p_x_given_z = outputs["log_p_x_given_z"]
        kl = outputs["kl"]

        valid_mask = tf.ones_like(log_p_x_given_z, dtype=tf.float32) if mask is None else tf.cast(mask[:, 1:], tf.float32)

        recon_sum   = tf.reduce_sum(log_p_x_given_z * valid_mask)
        kl_sum      = tf.reduce_sum(kl * valid_mask)
        valid_count = tf.reduce_sum(valid_mask) + 1e-8

        if self.normalize_by_valid_steps:
            recon_loss = -recon_sum / valid_count
            kl_loss    = kl_sum    / valid_count
        else:
            batch_size = tf.cast(tf.shape(x)[0], tf.float32)
            recon_loss = -recon_sum / batch_size
            kl_loss    = kl_sum    / batch_size

        total_loss = recon_loss + self.beta * kl_loss
        return total_loss, {
            "loss": total_loss, "recon_loss": recon_loss, "kl_loss": kl_loss,
            "avg_log_p_x_given_z": recon_sum / valid_count,
            "avg_kl": kl_sum / valid_count,
        }

# === [notebook: trainer] ===
class VRNNTrainer:
    def __init__(self, model, optimizer, loss_module, grad_clip_norm=None):
        self.model       = model
        self.optimizer   = optimizer
        self.loss_module = loss_module
        self.grad_clip_norm = grad_clip_norm

        self.train_loss_tracker  = tf.keras.metrics.Mean(name="train_loss")
        self.train_recon_tracker = tf.keras.metrics.Mean(name="train_recon")
        self.train_kl_tracker    = tf.keras.metrics.Mean(name="train_kl")

    @tf.function
    def train_step(self, x, mask=None):
        with tf.GradientTape() as tape:
            total_loss, metrics = self.loss_module(self.model, x, mask=mask, training=True)

        grads = tape.gradient(total_loss, self.model.trainable_variables)
        if self.grad_clip_norm is not None:
            # v2: clipping GLOBALE. Prima era tensore per tensore (tf.clip_by_norm su
            # ogni gradiente): la norma complessiva poteva comunque esplodere.
            grads, _ = tf.clip_by_global_norm(grads, self.grad_clip_norm)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

        self.train_loss_tracker.update_state(metrics["loss"])
        self.train_recon_tracker.update_state(metrics["recon_loss"])
        self.train_kl_tracker.update_state(metrics["kl_loss"])
        return metrics

    @tf.function(reduce_retracing=True)
    def eval_step(self, x, mask):
        """Somme per la loss di validazione: (somma log p(x|z), somma KL, passi validi)."""
        outputs = self.model(x, seq_mask=mask, training=False)
        vm = tf.cast(mask[:, 1:], tf.float32)
        return (tf.reduce_sum(outputs["log_p_x_given_z"] * vm),
                tf.reduce_sum(outputs["kl"] * vm), tf.reduce_sum(vm))

    def reset_metrics(self):
        self.train_loss_tracker.reset_state()
        self.train_recon_tracker.reset_state()
        self.train_kl_tracker.reset_state()

# === [notebook: configurazione salvata col modello] ===
# Il modello v1 non ha config.json: questi sono i suoi valori (6 feature, sigma_min
# 1e-4 ovunque, nessun filtro ormeggio, clipping tensore per tensore).
CONFIG_V1 = {
    "model_tag": "v1", "feature_order": FEATURE_ORDER_V1, "data_dim": 6, "seq_len": 32,
    "latent_size": 32, "rnn_hidden_size": 64, "fcnet_hidden_sizes": [64, 64],
    "encoded_data_size": 32, "encoded_latent_size": 32, "generative_class": "normal",
    "latent_sigma_min": 1e-4, "generative_sigma_min": 1e-4,
    "moored_radius_m": None, "moored_sog_max": None, "max_delta_t_seconds": 3600,
}


def model_config_dict(cfg, stats, feature_order):
    """Tutto quello che serve per ricostruire e usare il modello, salvato in config.json."""
    return {
        "model_tag": MODEL_TAG, "cadence_sec": CADENCE_SEC,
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


def load_model_config(checkpoint_dir):
    """config.json del checkpoint; se manca e' il modello v1."""
    path = os.path.join(checkpoint_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return dict(CONFIG_V1)


def build_model_from_config(conf, weights_path=None, random_seed=None, tabella_corrente=None):
    """Costruisce il VRNN dalla configurazione, crea le variabili con un forward pass
    finto (model.build non basta con il tf.while_loop) e carica i pesi se dati.
    v9/v9c (conf["base_corrente"]): serve la tabella salvata col modello
    (leggi_tabella_corrente(cartella / conf["base_corrente"]["file"]); carica_modello lo fa da sola)."""
    corrente = conf.get("base_corrente")
    if corrente and tabella_corrente is None:
        raise ValueError(f"modello con base corrente: passa tabella_corrente (file {corrente['file']} "
                         "nella cartella del checkpoint)")
    cell = VRNNCell(
        data_size=conf["data_dim"], latent_size=conf["latent_size"],
        generative_distribution=conf["generative_class"],
        rnn_hidden_size=conf["rnn_hidden_size"],
        fcnet_hidden_sizes=list(conf["fcnet_hidden_sizes"]),
        encoded_data_size=conf["encoded_data_size"],
        encoded_latent_size=conf["encoded_latent_size"],
        sigma_min=conf["latent_sigma_min"],
        generative_sigma_min=conf["generative_sigma_min"],
        random_seed=random_seed,
        base_generativa=conf.get("base_generativa"),      # v1-v3: assente -> None
        base_stats=conf.get("base_stats"),
        feature_order=conf.get("feature_order"),
        tabella_corrente=tabella_corrente if corrente else None,
        fiducia_corrente=bool(corrente and corrente.get("fiducia")),
        fiducia_previsione=corrente.get("fiducia_previsione") if corrente else None,
    )
    model = VRNN(cell)
    model(np.zeros((1, conf["seq_len"], conf["data_dim"]), dtype=np.float32), training=False)
    if weights_path:
        model.load_weights(weights_path)
    return model


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    print("\n" + "="*60)
    print("MARCS — VRNN Training (pipeline CSV, no SQLite)")
    print("="*60)
    print(f"Cadenza:    {CADENCE_SEC}s")
    print(f"Input:      {CSV_INPUT_DIR}")
    print(f"Checkpoint: {CHECKPOINT_DIR}")
    print(f"Epochs:     {cfg.epochs}  |  batch={cfg.batch_size}  |  seq_len={cfg.seq_len}")
    print("="*60 + "\n")

    # Sanity-check: la cartella di input esiste e contiene almeno un block?
    if not os.path.isdir(CSV_INPUT_DIR):
        raise SystemExit(
            f"[ERRORE] cartella {CSV_INPUT_DIR} non esiste.\n"
            f"  -> controlla CADENCE_SEC (={CADENCE_SEC}) e che merge+resample"
            " siano stati eseguiti per quella cadenza."
        )
    blocks = sorted(glob.glob(os.path.join(CSV_INPUT_DIR, "block_*_clean_*.csv")))
    if not blocks:
        raise SystemExit(
            f"[ERRORE] nessun block_*.csv in {CSV_INPUT_DIR}.\n"
            "  -> lancia prima dataset_dnmk/locale/merge_ais.py (+ resample.py se != 30s)."
        )
    print(f"Trovati {len(blocks)} block:")
    for b in blocks:
        size_gb = os.path.getsize(b) / (1024**3)
        print(f"  - {os.path.basename(b)}  ({size_gb:.2f} GB)")
    print()

    # Resume da last_epoch.json se esiste
    last_epoch_file = os.path.join(CHECKPOINT_DIR, "last_epoch.json")
    start_epoch = 1
    info = None
    if os.path.exists(last_epoch_file):
        with open(last_epoch_file) as f:
            info = json.load(f)
        start_epoch = info["last_epoch"] + 1
        print(f"[RESUME] Trovato checkpoint - riprendo dall'epoch {start_epoch}\n")

    # STEP 1/3: sequenze di training (grezze -> salti impossibili e ormeggio fuori ->
    # statistiche -> normalizzate) e di validazione (normalizzate con le statistiche del training).
    # Si costruiscono una volta sola, poi si riusano i .npz.
    if os.path.exists(NPY_PATH) and os.path.exists(STATS_PATH):
        print("[1/3] Sequenze e statistiche gia' presenti, le riuso\n")
        with open(STATS_PATH) as f:
            normalization_stats = json.load(f)
    else:
        print("[1/3] Costruzione sequenze di training...")
        t0 = time.time()
        normalization_stats, counts_tr = prepare_npz(
            CSV_INPUT_DIR, NPY_PATH, None, cfg.seq_len, FEATURE_ORDER,
            MAX_DELTA_T_SECONDS, cfg.chunksize, drop_moored=True,
            v_max_kn=V_MAX_IMPLICITA_NODI)
        with open(STATS_PATH, "w") as f:
            json.dump(normalization_stats, f, indent=2)
        with open(os.path.join(CHECKPOINT_DIR, "dataset_info_training.json"), "w") as f:
            json.dump(counts_tr, f, indent=2)
        print(f"[1/3] Completato in {(time.time()-t0)/60:.1f} minuti\n")
    if not os.path.exists(NPY_VALID_PATH) and os.path.isdir(CSV_VALID_DIR):
        print("[1/3] Costruzione sequenze di validazione...")
        t0 = time.time()
        _, counts_va = prepare_npz(
            CSV_VALID_DIR, NPY_VALID_PATH, normalization_stats, cfg.seq_len, FEATURE_ORDER,
            MAX_DELTA_T_SECONDS, cfg.chunksize, drop_moored=True,
            v_max_kn=V_MAX_IMPLICITA_NODI)
        with open(os.path.join(CHECKPOINT_DIR, "dataset_info_validation.json"), "w") as f:
            json.dump(counts_va, f, indent=2)
        print(f"[1/3] Completato in {(time.time()-t0)/60:.1f} minuti\n")

    # Configurazione salvata col modello (feature, pavimenti di sigma, filtro, iperparametri)
    model_conf = model_config_dict(cfg, normalization_stats, FEATURE_ORDER)
    with open(CONFIG_PATH, "w") as f:
        json.dump(model_conf, f, indent=2)
    print("[CONFIG] pavimento sigma del generativo (unita' normalizzate):")
    for f_, v_ in zip(FEATURE_ORDER, model_conf["generative_sigma_min"]):
        print(f"  {f_}: {v_:.5f}  (= {SIGMA_FLOOR_PHYS[f_]} in unita' fisiche)")
    print()

    # STEP 2/3: costruzione modello (+ load pesi se resume)
    print("[2/3] Costruzione modello...")
    model       = build_model_from_config(model_conf, random_seed=cfg.seed)
    optimizer   = tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate)
    loss_module = VRNNLossModule(beta=cfg.beta, normalize_by_valid_steps=True)
    trainer     = VRNNTrainer(model=model, optimizer=optimizer,
                              loss_module=loss_module, grad_clip_norm=cfg.grad_clip_norm)

    if start_epoch > 1:
        weights_path = os.path.join(WEIGHTS_DIR, f"weights_epoch{start_epoch-1:03d}.weights.h5")
        if os.path.exists(weights_path):
            model.load_weights(weights_path)
            print(f"[2/3] Pesi caricati da {weights_path}\n")
        else:
            print(f"[ATTENZIONE] Checkpoint non trovato: {weights_path}, riparto da zero\n")
            start_epoch = 1
            info = None
    else:
        print("[2/3] Modello costruito\n")

    # STEP 3/3: training da .npz, con validazione a ogni epoca
    print(f"[3/3] Inizio training dall'epoch {start_epoch}...\n")
    t_train = time.time()
    state = train_from_npy(
        npy_path=NPY_PATH,
        trainer=trainer,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        print_every=cfg.print_every,
        checkpoint_dir=CHECKPOINT_DIR,
        weights_dir=WEIGHTS_DIR,
        start_epoch=start_epoch,
        log_path=LOG_PATH,
        valid_npy_path=NPY_VALID_PATH,
        val_batch_size=cfg.val_batch_size,
        early_stop_patience=cfg.early_stop_patience,
        lr_patience=cfg.lr_patience,
        lr_min=cfg.lr_min,
        resume_state=info,
    )
    print(f"\nTraining completato in {(time.time()-t_train)/60:.1f} minuti")
    print(f"Epoca migliore in validazione: {state['best_epoch']} (loss {state['best_val_loss']}) "
          f"-> {os.path.join(WEIGHTS_DIR, 'weights_best.weights.h5')}")
