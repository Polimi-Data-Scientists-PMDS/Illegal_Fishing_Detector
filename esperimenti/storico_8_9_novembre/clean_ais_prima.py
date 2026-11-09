"""
AIS Dataset Cleaner — v2 (production-like)
==========================================
STEP 2 della pipeline MARCS.

Legge i CSV giornalieri INTEGRI da dataset_completo/, applica i filtri, DECIMA alla
cadenza base di 30s.

NOVITÀ: Elaborazione e salvataggio GIORNO PER GIORNO con Checkpointing.
Se lo script si interrompe, ripartirà ignorando i file già elaborati.
"""

import os
import sys
import glob
import hashlib
import numpy as np
import pandas as pd

# ── Percorsi ──────────────────────────────────────────────────────────────────
# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COMPLETO_DIR = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_completo")   # input (grezzi)
PULITO_DIR   = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_pulito")     # output (puliti)

COLS_KEEP = ["# Timestamp", "MMSI", "Latitude", "Longitude", "SOG", "COG", "Type of mobile"]

# ── Parametri ─────────────────────────────────────────────────────────────────
INTERVAL     = 30                       
VESSEL_TYPES = {"Class A", "Class B"}   
MIN_POINTS   = 10                       
VAL_FRACTION = 0.20                     

SOG_MAX  = 50.0                         
COG_NA   = 360.0                        
LAT_MIN, LAT_MAX = 50.0, 62.0           
LON_MIN, LON_MAX = 0.0, 20.0
# ──────────────────────────────────────────────────────────────────────────────

def is_validation(mmsi):
    h = int(hashlib.md5(str(int(mmsi)).encode()).hexdigest(), 16)
    return (h % 1000) < int(VAL_FRACTION * 1000)

def load_and_filter(src, interval_sec):
    print(f"\nCarico {os.path.basename(src)} (streaming a blocchi) ...")

    filtered_chunks = []
    chunk_size = 1_000_000  
    rows_orig = 0

    try:
        for chunk in pd.read_csv(src, usecols=COLS_KEEP, low_memory=False, chunksize=chunk_size):
            rows_orig += len(chunk)
            
            chunk.rename(columns={"# Timestamp": "Timestamp"}, inplace=True)
            chunk.dropna(subset=["Timestamp", "MMSI", "Latitude", "Longitude"], inplace=True)
            
            chunk["MMSI"] = chunk["MMSI"].astype(np.int64)
            chunk["SOG"]  = pd.to_numeric(chunk["SOG"], errors="coerce").fillna(0.0)
            chunk["COG"]  = pd.to_numeric(chunk["COG"], errors="coerce")
            chunk["Latitude"]  = pd.to_numeric(chunk["Latitude"],  errors="coerce")
            chunk["Longitude"] = pd.to_numeric(chunk["Longitude"], errors="coerce")

            chunk = chunk[chunk["Type of mobile"].isin(VESSEL_TYPES)].copy()
            chunk.drop(columns=["Type of mobile"], inplace=True)

            chunk = chunk[(chunk["SOG"] >= 0.0) & (chunk["SOG"] <= SOG_MAX)]
            chunk = chunk[chunk["COG"].notna() & (chunk["COG"] >= 0.0) & (chunk["COG"] < COG_NA)]
            chunk = chunk[chunk["Latitude"].between(LAT_MIN, LAT_MAX) & chunk["Longitude"].between(LON_MIN, LON_MAX)]
            chunk = chunk[~((chunk["Latitude"] == 0.0) & (chunk["Longitude"] == 0.0))]

            if not chunk.empty:
                filtered_chunks.append(chunk.copy())
                
    except OSError as e:
        print(f"  [ERRORE DI SISTEMA] Impossibile leggere il file (Timeout o disco disconnesso): {e}")
        print("  -> Salto questo file per proteggere la pipeline.")
        return pd.DataFrame()

    print(f"  Righe originali complessive: {rows_orig:>12,}")

    if not filtered_chunks:
        print("  Nessuna riga sopravvissuta ai filtri iniziali.")
        return pd.DataFrame()

    df = pd.concat(filtered_chunks, ignore_index=True)
    print(f"  Righe pre-decimazione:       {len(df):>12,}")
    
    # Parsing formattato (estremamente più veloce)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df.dropna(subset=["Timestamp"], inplace=True)

    df.sort_values(["MMSI", "Timestamp"], inplace=True, ignore_index=True)

    # Decimazione robusta in SECONDI
    mmsi_arr = df["MMSI"].values
    ts_arr   = df["Timestamp"].values.astype("datetime64[s]").astype(np.int64)
    n        = len(df)
    keep     = np.zeros(n, dtype=bool)
    
    if n:
        keep[0]   = True
        last_ts   = ts_arr[0]
        last_mmsi = mmsi_arr[0]
        for i in range(1, n):
            if mmsi_arr[i] != last_mmsi:
                keep[i] = True
                last_ts = ts_arr[i]
                last_mmsi = mmsi_arr[i]
            elif ts_arr[i] - last_ts >= interval_sec:
                keep[i] = True
                last_ts = ts_arr[i]
                
    df = df[keep].copy()

    print(f"  Dopo decimazione ({interval_sec}s):      {len(df):>12,}")
    return df

def apply_min_points(df):
    counts = df.groupby("MMSI").size()
    valid  = counts[counts >= MIN_POINTS].index
    return df[df["MMSI"].isin(valid)].copy()

def optimize_floats(df):
    df["Latitude"]  = df["Latitude"].round(6).astype(np.float32)
    df["Longitude"] = df["Longitude"].round(6).astype(np.float32)
    df["COG"]       = df["COG"].round(1).astype(np.float32)
    df["SOG"]       = df["SOG"].round(1).astype(np.float32)
    return df

def save_block(df, label, interval_sec):
    df = apply_min_points(df)
    df = optimize_floats(df)
    val_mask = df["MMSI"].map(is_validation)
    
    for split_name, sub in (("training", df[~val_mask]), ("validation", df[val_mask])):
        out_dir = os.path.join(PULITO_DIR, f"{interval_sec}s", split_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{label}_clean_{interval_sec}s.csv")
        
        sub.to_csv(out_path, index=False)
        navi = sub["MMSI"].nunique() if len(sub) else 0
        print(f"  [{split_name:10s}] Salvato: {len(sub):>10,} righe, {navi:>6,} navi -> {out_path.split('/')[-1]}")

def clean_folder(folder, interval_sec):
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not files:
        print(f"Nessun CSV in {folder}")
        return

    print(f"Trovati {len(files)} file in {folder}")
    
    # Elabora e salva un file alla volta
    for f in files:
        label = os.path.splitext(os.path.basename(f))[0]
        
        # --- LOGICA DI CHECKPOINTING (RESUME) ---
        # Controlliamo se il file di output per questo giorno esiste già nel training set
        check_path = os.path.join(PULITO_DIR, f"{interval_sec}s", "training", f"{label}_clean_{interval_sec}s.csv")
        if os.path.exists(check_path):
            print(f"\n[SKIP] File {label} già elaborato in precedenza. Salto...")
            continue
            
        # Se non esiste, elaboriamo il file
        df = load_and_filter(f, interval_sec)
        
        if not df.empty:
            save_block(df, label, interval_sec)
        else:
            print(f"  Nessun dato valido da salvare per {label}.")

    print(f"\n{'='*60}\nElaborazione completata. Output in: {os.path.join(PULITO_DIR, str(interval_sec)+'s')}/")

def clean_single(src, interval_sec):
    df    = load_and_filter(src, interval_sec)
    label = os.path.splitext(os.path.basename(src))[0]
    if not df.empty:
        save_block(df, label, interval_sec)

if __name__ == "__main__":
    interval = INTERVAL
    folder   = COMPLETO_DIR
    src      = None
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--folder":
            folder = args[i + 1]; i += 2
        elif args[i] == "--file":
            src = args[i + 1]; folder = None; i += 2
        elif args[i].lstrip("-").isdigit():
            interval = int(args[i]); i += 1
        else:
            i += 1
            
    if folder:
        clean_folder(folder, interval)
    else:
        clean_single(src, interval)