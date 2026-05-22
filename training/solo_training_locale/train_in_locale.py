"""MARCS — Training in locale (pipeline CSV, no SQLite).

Versione locale di MARCS_colab.ipynb. Stesse funzioni dati + stesso modello.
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

# Filtro temporale: scarta delta_t > 1h sia nelle statistiche di normalizzazione
# sia nella costruzione sequenze. Tenerli coerenti: se metti dt grande nello
# std-calc e poi filtri a 3600 in build_sequences, le stats vengono dominate
# dai gap notturni / AIS spento e la feature delta_t collassa a ~0 dopo z-score.
MAX_DELTA_T_SECONDS = 3600

DATASET_BASE    = "/Users/wax/Desktop/ais_model/dataset_dnmk/dataset_pulito"
CHECKPOINT_BASE = "/Users/wax/Desktop/ais_model/training/checkpoints"

CSV_INPUT_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/training"
CHECKPOINT_DIR = f"{CHECKPOINT_BASE}/{CADENCE_SEC}s"
WEIGHTS_DIR    = f"{CHECKPOINT_DIR}/weights"
STATS_PATH     = f"{CHECKPOINT_DIR}/normalization_stats.json"
NPY_PATH       = f"{CHECKPOINT_DIR}/sequences.npz"
LOG_PATH       = f"{CHECKPOINT_DIR}/training_log.csv"

FEATURE_ORDER  = ["Latitude", "Longitude", "SOG", "COG_sin", "COG_cos", "delta_t"]

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(WEIGHTS_DIR,    exist_ok=True)


# ============================================================
# Config modello
# ============================================================
# === [cella 9 del notebook] ===
@dataclass
class Config:
    data_dim: int = 6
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
    grad_clip_norm: float = 5.0
    epochs: int = 40
    print_every: int = 50
    seed: int = 42
    chunksize: int = 5_000_000


cfg = Config()
tf.random.set_seed(cfg.seed)
np.random.seed(cfg.seed)

# === [cella 11 del notebook] ===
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
    df["Latitude"]  = pd.to_numeric(df["Latitude"],  errors="coerce").astype("float32")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce").astype("float32")
    return df


def zscore_normalize_chunk(df, feature_cols, stats):
    if stats is None:
        return df
    df = df.copy()
    for c in feature_cols:
        if c not in df.columns:
            continue
        df[c] = ((df[c] - stats[c]["mean"]) / max(stats[c]["std"], 1e-8)).astype("float32")
    return df

# === [cella 12 del notebook] ===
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

# === [cella 13 del notebook] ===
def compute_stats_from_csvs(csv_dir, feature_order, chunksize=500_000,
                            max_delta_t_seconds=MAX_DELTA_T_SECONDS):
    """Calcola media/std di tutte le feature in streaming sui block_ CSV.
    Per delta_t mantiene continuita' SOLO dentro la stessa nave e dentro
    lo stesso block; il cambio block resetta prev_mmsi/prev_ts.

    Applica lo STESSO filtro max_delta_t_seconds di build_sequences_from_csvs:
    altrimenti std esplode per i gap notturni/AIS-spento e la normalizzazione
    z-score collassa delta_t a una costante."""
    sums    = {f: 0.0 for f in feature_order}
    sums_sq = {f: 0.0 for f in feature_order}
    counts  = {f: 0   for f in feature_order}

    prev_mmsi = None
    prev_ts   = None
    prev_path = None

    for path, chunk in iter_block_chunks(csv_dir, chunksize):
        if path != prev_path:
            prev_mmsi = None
            prev_ts   = None
            prev_path = path
            print(f"[STATS] {os.path.basename(path)}")

        for f in feature_order:
            if f == "delta_t":
                continue
            if f == "COG_sin":
                cog  = pd.to_numeric(chunk["COG"], errors="coerce").fillna(0.0)
                vals = np.sin(np.deg2rad(cog % 360.0)).astype("float64")
            elif f == "COG_cos":
                cog  = pd.to_numeric(chunk["COG"], errors="coerce").fillna(0.0)
                vals = np.cos(np.deg2rad(cog % 360.0)).astype("float64")
            else:
                vals = pd.to_numeric(chunk[f], errors="coerce").astype("float64")
            vals = vals[np.isfinite(vals)]
            sums[f]    += float(vals.sum())
            sums_sq[f] += float(np.square(vals).sum())
            counts[f]  += int(len(vals))

        if "delta_t" in feature_order:
            mmsis = chunk["MMSI"].values
            times = pd.to_datetime(chunk["Timestamp"]).values
            for i in range(len(chunk)):
                mmsi = int(mmsis[i])
                ts   = times[i]
                if prev_mmsi is not None and mmsi == prev_mmsi:
                    dt = (ts - prev_ts) / np.timedelta64(1, "s")
                    if np.isfinite(dt) and 0 <= dt <= max_delta_t_seconds:
                        sums["delta_t"]    += float(dt)
                        sums_sq["delta_t"] += float(dt) * float(dt)
                        counts["delta_t"]  += 1
                prev_mmsi = mmsi
                prev_ts   = ts

    stats = {}
    for f in feature_order:
        n    = max(counts[f], 1)
        mean = sums[f] / n
        var  = (sums_sq[f] / n) - mean ** 2
        std  = math.sqrt(max(var, 1e-12))
        stats[f] = {"mean": float(mean), "std": float(std)}
    print("[STATS] Normalizzazione calcolata:")
    for f, v in stats.items():
        print(f"  {f}: mean={v['mean']:.6f}, std={v['std']:.6f}")
    return stats

# === [cella 14 del notebook] ===
def build_sequences_from_csvs(csv_dir, normalization_stats, npy_path,
                              seq_len=32, feature_order=None,
                              max_delta_t_seconds=None, chunksize=500_000):
    """Costruisce sequenze (N, seq_len, features) + mask leggendo i block_
    CSV in streaming. Il buffer per MMSI vive solo dentro un block: al
    cambio block fa flush parziale e reset (block isolati per design)."""
    if feature_order is None:
        feature_order = FEATURE_ORDER

    all_x = []
    all_m = []
    ship_buffer = {}

    def add_sequence(df):
        df = build_features_for_chunk(df)
        if df.empty:
            return
        if max_delta_t_seconds is not None and len(df) > 1:
            if (df["delta_t"].iloc[1:] > max_delta_t_seconds).any():
                return
        df = zscore_normalize_chunk(df, feature_order, normalization_stats)
        original_len = len(df)
        if original_len < seq_len:
            pad_count = seq_len - original_len
            last_row  = df.iloc[-1:].copy()
            pads = pd.concat([last_row] * pad_count, ignore_index=True)
            if "delta_t" in pads.columns:
                pads["delta_t"] = np.float32(0.0)
            df   = pd.concat([df, pads], ignore_index=True)
            mask = np.concatenate([np.ones(original_len, dtype=np.float32),
                                   np.zeros(pad_count,   dtype=np.float32)])
        else:
            df   = df.iloc[:seq_len]
            mask = np.ones(seq_len, dtype=np.float32)
        all_x.append(df[feature_order].to_numpy(dtype=np.float32))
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
    np.savez_compressed(npy_path, x=x_arr, mask=m_arr)
    print(f"\n[NPY] Salvate {len(all_x)} sequenze in {npy_path}")
    print(f"[NPY] Shape: x={x_arr.shape}  mask={m_arr.shape}")
    return x_arr, m_arr

# === [cella 15 del notebook] ===
def train_from_npy(npy_path, trainer, epochs=10, batch_size=32,
                   print_every=50, checkpoint_dir=None, weights_dir=None, start_epoch=1, log_path=None):
    data  = np.load(npy_path)
    all_x = data["x"]     # (N, seq_len, features)
    all_m = data["mask"]  # (N, seq_len)
    n_seq = len(all_x)
    print(f"[NPY] Caricate {n_seq} sequenze da {npy_path}\n")

    rng = np.random.default_rng(seed=42)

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
        print(f"\nEpoch {epoch:03d} completata | loss={epoch_loss:.4f} | steps={global_step}\n")

        if log_path:
            write_header = not os.path.exists(log_path)
            with open(log_path, "a") as f:
                if write_header:
                    f.write("epoch,loss,recon_loss,kl_loss,steps,epoch_time_min,timestamp\n")
                import datetime
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"{epoch},{epoch_loss:.6f},{epoch_recon:.6f},{epoch_kl:.6f},{global_step},{epoch_time:.2f},{ts}\n")

        if checkpoint_dir:
            wdir = weights_dir or checkpoint_dir
            os.makedirs(wdir, exist_ok=True)
            weights_path = os.path.join(wdir, f"weights_epoch{epoch:03d}.weights.h5")
            trainer.model.save_weights(weights_path)
            with open(os.path.join(checkpoint_dir, "last_epoch.json"), "w") as f:
                json.dump({"last_epoch": epoch, "loss": epoch_loss}, f)
            print(f"[CHECKPOINT] Pesi salvati: {weights_path}\n")

# === [cella 18 del notebook] ===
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
        self.sigma_min = sigma_min
        self.raw_sigma_bias = raw_sigma_bias
        self.fcnet = build_mlp(hidden_layer_sizes, 2 * size, activation, f"{name}_fcnet")

    def condition(self, *tensor_list, **unused_kwargs):
        x = tf.concat(tensor_list, axis=-1)
        outs = self.fcnet(x)
        mu, raw_sigma = tf.split(outs, num_or_size_splits=2, axis=-1)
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
    def condition(self, *tensor_list, prior_mu):
        mu, sigma = super().condition(*tensor_list)
        return mu + prior_mu, sigma

# === [cella 19 del notebook] ===
class VRNNCell(tf.keras.layers.Layer):
    def __init__(self, data_size, latent_size, rnn_hidden_size=None,
                 fcnet_hidden_sizes=None, encoded_data_size=None,
                 encoded_latent_size=None, sigma_min=1e-4, raw_sigma_bias=0.25,
                 generative_distribution="normal", generative_bias_init=0.0,
                 random_seed=None, name="vrnn_cell", **kwargs):
        super().__init__(name=name, **kwargs)
        self.data_size = data_size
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
            self.generative = ConditionalNormalDistribution(self.data_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="generative")

        self.rnn_cell = tf.keras.layers.LSTMCell(self.rnn_hidden_size)

    def get_initial_state(self, batch_size, dtype=tf.float32):
        h0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        c0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        z0 = tf.zeros([batch_size, self.encoded_latent_size], dtype=dtype)
        return [h0, c0], z0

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

        generative_dist       = self.generative(latent_encoded, rnn_out)
        log_p_x_given_z       = tf.reduce_sum(generative_dist.log_prob(x_target), axis=-1)
        generative_dist_prior = self.generative(latent_prior_encoded, rnn_out)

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
        generative_dist = self.generative(latent_prior_encoded, rnn_out)
        sample = generative_dist.sample(seed=self.random_seed)
        aux    = generative_dist.mean()
        return sample, aux, ([new_h, new_c], latent_prior_encoded)

# === [cella 20 del notebook] ===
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

# === [cella 22 del notebook] ===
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

# === [cella 24 del notebook] ===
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
            grads = [tf.clip_by_norm(g, self.grad_clip_norm) if g is not None else None for g in grads]
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

        self.train_loss_tracker.update_state(metrics["loss"])
        self.train_recon_tracker.update_state(metrics["recon_loss"])
        self.train_kl_tracker.update_state(metrics["kl_loss"])
        return metrics

    def reset_metrics(self):
        self.train_loss_tracker.reset_state()
        self.train_recon_tracker.reset_state()
        self.train_kl_tracker.reset_state()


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
    if os.path.exists(last_epoch_file):
        with open(last_epoch_file) as f:
            info = json.load(f)
        start_epoch = info["last_epoch"] + 1
        print(f"[RESUME] Trovato checkpoint - riprendo dall'epoch {start_epoch}\n")

    # STEP 1/3: statistiche di normalizzazione
    if os.path.exists(STATS_PATH):
        print("[1/3] Carico statistiche da file...")
        with open(STATS_PATH) as f:
            normalization_stats = json.load(f)
        print("[1/3] Statistiche caricate\n")
    else:
        print("[1/3] Calcolo statistiche di normalizzazione dai block_ CSV...")
        t0 = time.time()
        normalization_stats = compute_stats_from_csvs(
            CSV_INPUT_DIR, FEATURE_ORDER,
            chunksize=cfg.chunksize,
            max_delta_t_seconds=MAX_DELTA_T_SECONDS,
        )
        with open(STATS_PATH, "w") as f:
            json.dump(normalization_stats, f, indent=2)
        print(f"[1/3] Completato in {time.time()-t0:.1f}s\n")

    # STEP 2/3: costruzione modello (+ load pesi se resume)
    print("[2/3] Costruzione modello...")
    vrnn_cell = VRNNCell(
        data_size=cfg.data_dim,
        latent_size=cfg.latent_size,
        generative_distribution=cfg.generative_class,
        rnn_hidden_size=cfg.rnn_hidden_size,
        fcnet_hidden_sizes=list(cfg.fcnet_hidden_sizes),
        encoded_data_size=cfg.encoded_data_size,
        encoded_latent_size=cfg.encoded_latent_size,
        random_seed=cfg.seed,
    )
    model       = VRNN(vrnn_cell)
    optimizer   = tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate)
    loss_module = VRNNLossModule(beta=cfg.beta, normalize_by_valid_steps=True)
    trainer     = VRNNTrainer(model=model, optimizer=optimizer,
                              loss_module=loss_module, grad_clip_norm=cfg.grad_clip_norm)

    if start_epoch > 1:
        weights_path = os.path.join(WEIGHTS_DIR, f"weights_epoch{start_epoch-1:03d}.weights.h5")
        if os.path.exists(weights_path):
            dummy = np.zeros((1, cfg.seq_len, cfg.data_dim), dtype=np.float32)
            model(dummy, training=False)
            model.load_weights(weights_path)
            print(f"[2/3] Pesi caricati da {weights_path}\n")
        else:
            print(f"[ATTENZIONE] Checkpoint non trovato: {weights_path}, riparto da zero\n")
            start_epoch = 1
    else:
        print("[2/3] Modello costruito\n")

    # STEP 2b: build sequenze .npz (una volta sola)
    if os.path.exists(NPY_PATH):
        print(f"[2b] Sequenze .npz gia' presenti, salto costruzione\n")
    else:
        print(f"[2b] Costruzione sequenze e salvataggio in .npz...")
        t0 = time.time()
        build_sequences_from_csvs(
            csv_dir=CSV_INPUT_DIR,
            normalization_stats=normalization_stats,
            npy_path=NPY_PATH,
            seq_len=cfg.seq_len,
            feature_order=FEATURE_ORDER,
            max_delta_t_seconds=MAX_DELTA_T_SECONDS,
            chunksize=cfg.chunksize,
        )
        print(f"[2b] Completato in {(time.time()-t0)/60:.1f} minuti\n")

    # STEP 3/3: training da .npz
    print(f"[3/3] Inizio training dall'epoch {start_epoch}...\n")
    t_train = time.time()
    train_from_npy(
        npy_path=NPY_PATH,
        trainer=trainer,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        print_every=cfg.print_every,
        checkpoint_dir=CHECKPOINT_DIR,
        weights_dir=WEIGHTS_DIR,
        start_epoch=start_epoch,
        log_path=LOG_PATH,
    )
    print(f"\nTraining completato in {(time.time()-t_train)/60:.1f} minuti")
