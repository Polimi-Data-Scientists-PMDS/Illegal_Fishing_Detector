"""MARCS — dati: dai CSV dei block alle sequenze del modello.

Passi (li usa train_in_locale.py; li usano uguali anche l'inferenza e la valutazione):
1. lettura dei block_*_clean_<N>s.csv (dataset_dnmk/locale/merge_ais.py + resample.py), nave per nave;
2. feature per punto (FEATURE_ORDER): posizione, spostamento dal punto prima in metri (dN, dE), SOG,
   COG come seno e coseno, secondi dal punto prima (delta_t);
3. finestre di seq_len = 32 punti consecutivi della stessa nave. Si scartano le finestre con un buco
   di piu' di un'ora, quelle di navi ormeggiate e quelle con un salto impossibile (oltre 50 nodi);
   i punti isolati impossibili si tolgono;
4. normalizzazione z-score con le statistiche delle sequenze di training (normalization_stats.json).
"""

import gc
import glob
import os

import numpy as np
import pandas as pd

# === [notebook: costanti dei dati] ===
# Filtro temporale: scarta delta_t > 1h sia nelle statistiche di normalizzazione
# sia nella costruzione sequenze. Tenerli coerenti: se metti dt grande nello
# std-calc e poi filtri a 3600 in build_sequences, le stats vengono dominate
# dai gap notturni / AIS spento e la feature delta_t collassa a ~0 dopo z-score.
MAX_DELTA_T_SECONDS = 3600

# Navi ormeggiate: una finestra e' "ormeggiata" se tutti i punti stanno
# entro MOORED_RADIUS_M metri dalla posizione mediana e la SOG resta sempre sotto
# MOORED_SOG_MAX nodi. Queste finestre escono da training/statistiche/validazione.
# Le navi all'ancora girano attorno all'ancora per decine-centinaia di metri e restano.
# (Blocco di marzo: l'89% delle finestre lente sta entro 20 m con SOG 0, e sono porti.)
MOORED_RADIUS_M = 30.0
MOORED_SOG_MAX  = 0.5

# Salti impossibili: errori AIS in cui un punto salta a centinaia di km e
# 5 minuti dopo la nave e' di nuovo dov'era. Se per arrivare a un punto e ripartire
# la nave avrebbe dovuto superare V_MAX_IMPLICITA_NODI (velocita' calcolata dalle
# posizioni, non quella dichiarata), il punto si toglie (punti_impossibili); se il
# salto resta (la nave non torna), nel training la finestra si scarta come per i buchi.
# 50 nodi come SOG_MAX della pulizia (dataset_dnmk/locale/clean_ais.py): fra 35 e 40
# nodi ci sono traghetti veloci veri (la SOG dichiarata coincide nel 96% dei passi),
# sopra 50 la SOG dichiarata non coincide quasi mai. Sono lo 0,018% dei passi, ma senza
# il filtro fanno i picchi di loss e gonfiano la std di dN/dE (2,2-3 km invece di 1 km).
V_MAX_IMPLICITA_NODI = 50.0
NODO_MS = 1852.0 / 3600.0

EARTH_RADIUS_M = 6_371_000.0

# Oltre alla posizione assoluta, lo spostamento dal punto prima (metri verso
# nord dN e verso est dE). La posizione assoluta normalizzata su tutta la Danimarca
# non vede errori di 1 km; lo spostamento in 5 minuti ha scala ~1 km.
FEATURE_ORDER  = ["Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t"]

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
    # spostamento dal punto prima, in metri (nord, est). Primo punto: 0, come delta_t.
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
    Con v_max_kn (training e validazione) prima si tolgono i punti impossibili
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
    Le finestre ormeggiate vengono scartate (drop_moored) e la normalizzazione
    si fa dopo, con compute_stats_from_sequences / normalize_sequences.
    Con v_max_kn i punti impossibili escono e le finestre con un salto che resta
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
