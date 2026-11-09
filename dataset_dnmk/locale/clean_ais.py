"""
AIS Dataset Cleaner — v2 (production-like)
==========================================
STEP 2 della pipeline MARCS.

Legge i CSV giornalieri INTEGRI da dataset_completo/, applica i filtri, DECIMA alla
cadenza base di 30s.

NOVITÀ: Elaborazione e salvataggio GIORNO PER GIORNO con Checkpointing.
Se lo script si interrompe, ripartirà ignorando i file già elaborati
(--rifai per rielaborarli, per esempio dopo aver cambiato i filtri).

Filtri: tipo di trasponditore (Class A/B), SOG fra 0 e --sog-max, COG valido, posizione
dentro l'area danese, decimazione a --intervallo secondi, poi (v3) i salti impossibili:
un punto in cui la nave, per arrivarci e ripartire, avrebbe dovuto superare --v-max nodi
(es. da Skagen allo Stretto di Dover e ritorno in 10 minuti) si toglie. Stessa funzione
del training (training/solo_training_locale/dati.py, punti_impossibili). Infine le navi con meno di
--min-punti punti nel giorno escono.

Uso (dalla radice del repo):
    python3 dataset_dnmk/locale/clean_ais.py                         # tutto con i valori di default
    python3 dataset_dnmk/locale/clean_ais.py --intervallo 30 --salti togli --v-max 50
    python3 dataset_dnmk/locale/clean_ais.py --salti no --rifai      # senza filtro dei salti, rifa' tutto
    python3 dataset_dnmk/locale/clean_ais.py --file dataset_dnmk/dataset_completo/aisdk-2024-03-20.csv
    python3 dataset_dnmk/locale/clean_ais.py --help                  # tutte le opzioni
I comandi di prima funzionano ancora (--folder DIR, --file F, cadenza come numero: "... 30").
"""

import os
import sys
import glob
import argparse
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

# Salti impossibili (v3): errori AIS in cui un punto salta a centinaia di km e la nave
# torna dov'era. Sopra V_MAX_IMPLICITA_NODI (velocita' calcolata dalle posizioni, non
# quella dichiarata) il punto si toglie. 50 nodi come SOG_MAX: fra 35 e 40 nodi ci sono
# traghetti veloci veri, sopra 50 la SOG dichiarata non coincide quasi mai.
# SALTI = "togli" oppure "no" (nessun filtro).
SALTI                = "togli"
V_MAX_IMPLICITA_NODI = 50.0
EARTH_RADIUS_M       = 6_371_000.0
NODO_MS              = 1852.0 / 3600.0
# ──────────────────────────────────────────────────────────────────────────────

def is_validation(mmsi):
    h = int(hashlib.md5(str(int(mmsi)).encode()).hexdigest(), 16)
    return (h % 1000) < int(VAL_FRACTION * 1000)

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


def togli_salti_impossibili(df, v_max_kn=V_MAX_IMPLICITA_NODI):
    """Toglie i punti impossibili (punti_impossibili) nave per nave. df ordinato per
    (MMSI, Timestamp). v_max_kn None: nessun filtro. Ritorna (df, punti tolti)."""
    if v_max_kn is None or len(df) < 3:
        return df, 0
    mmsi = df["MMSI"].to_numpy()
    t = df["Timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64).astype(np.float64)
    lat = df["Latitude"].to_numpy(dtype=np.float64)
    lon = df["Longitude"].to_numpy(dtype=np.float64)
    inizi = np.flatnonzero(np.r_[True, mmsi[1:] != mmsi[:-1]])
    fini = np.r_[inizi[1:], len(df)]
    veloce = (mmsi[1:] == mmsi[:-1]) & (
        velocita_fra_punti_nodi(lat[:-1], lon[:-1], t[:-1], lat[1:], lon[1:], t[1:]) > v_max_kn)
    togli = np.zeros(len(df), dtype=bool)
    # solo le navi con almeno un passo troppo veloce (poche): le altre non cambiano
    for a, b in zip(inizi, fini):
        if b - a >= 3 and veloce[a:b - 1].any():
            togli[a:b] = punti_impossibili(lat[a:b], lon[a:b], t[a:b], v_max_kn)
    return df[~togli].copy(), int(togli.sum())


def load_and_filter(src, interval_sec, sog_max=SOG_MAX, v_max_kn=V_MAX_IMPLICITA_NODI):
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

            chunk = chunk[(chunk["SOG"] >= 0.0) & (chunk["SOG"] <= sog_max)]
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
    df, tolti = togli_salti_impossibili(df, v_max_kn)
    if v_max_kn is not None:
        print(f"  Salti impossibili (> {v_max_kn:g} nodi): tolti {tolti:,} punti")
    return df

def apply_min_points(df, min_points=MIN_POINTS):
    counts = df.groupby("MMSI").size()
    valid  = counts[counts >= min_points].index
    return df[df["MMSI"].isin(valid)].copy()

def optimize_floats(df):
    df["Latitude"]  = df["Latitude"].round(6).astype(np.float32)
    df["Longitude"] = df["Longitude"].round(6).astype(np.float32)
    df["COG"]       = df["COG"].round(1).astype(np.float32)
    df["SOG"]       = df["SOG"].round(1).astype(np.float32)
    return df

def save_block(df, label, interval_sec, min_points=MIN_POINTS, pulito_dir=PULITO_DIR):
    df = apply_min_points(df, min_points)
    df = optimize_floats(df)
    # astype(bool): con zero righe map() da' una colonna di interi, e df[~maschera] sceglierebbe
    # colonne invece di righe (file scritto vuoto, senza nemmeno l'intestazione)
    val_mask = df["MMSI"].map(is_validation).astype(bool)
    
    for split_name, sub in (("training", df[~val_mask]), ("validation", df[val_mask])):
        out_dir = os.path.join(pulito_dir, f"{interval_sec}s", split_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"{label}_clean_{interval_sec}s.csv")
        
        sub.to_csv(out_path, index=False)
        navi = sub["MMSI"].nunique() if len(sub) else 0
        print(f"  [{split_name:10s}] Salvato: {len(sub):>10,} righe, {navi:>6,} navi -> {out_path.split('/')[-1]}")

def clean_folder(folder, interval_sec, pulito_dir=PULITO_DIR, sog_max=SOG_MAX,
                 v_max_kn=V_MAX_IMPLICITA_NODI, min_points=MIN_POINTS, rifai=False):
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
        check_path = os.path.join(pulito_dir, f"{interval_sec}s", "training", f"{label}_clean_{interval_sec}s.csv")
        if os.path.exists(check_path) and not rifai:
            print(f"\n[SKIP] File {label} già elaborato in precedenza. Salto...")
            continue
            
        # Se non esiste, elaboriamo il file
        df = load_and_filter(f, interval_sec, sog_max, v_max_kn)
        
        if not df.empty:
            save_block(df, label, interval_sec, min_points, pulito_dir)
        else:
            print(f"  Nessun dato valido da salvare per {label}.")

    print(f"\n{'='*60}\nElaborazione completata. Output in: {os.path.join(pulito_dir, str(interval_sec)+'s')}/")

def clean_single(src, interval_sec, pulito_dir=PULITO_DIR, sog_max=SOG_MAX,
                 v_max_kn=V_MAX_IMPLICITA_NODI, min_points=MIN_POINTS):
    df    = load_and_filter(src, interval_sec, sog_max, v_max_kn)
    label = os.path.splitext(os.path.basename(src))[0]
    if not df.empty:
        save_block(df, label, interval_sec, min_points, pulito_dir)


def parser_opzioni():
    """Opzioni da terminale (usate anche da download_ais.py --pulisci)."""
    ap = argparse.ArgumentParser(
        description="STEP 2 MARCS: pulizia dei CSV AIS giornalieri (filtri, decimazione, salti impossibili).")
    ap.add_argument("cadenza", nargs="?", type=int, default=None,
                    help="come --intervallo (forma vecchia: clean_ais.py 30)")
    ap.add_argument("--intervallo", type=int, default=None,
                    help=f"un punto ogni quanti secondi per nave (default {INTERVAL})")
    ap.add_argument("--cartella", "--folder", dest="cartella", default=COMPLETO_DIR,
                    help="cartella dei CSV giornalieri grezzi (default dataset_dnmk/dataset_completo)")
    ap.add_argument("--file", default=None, help="pulisce un solo CSV giornaliero invece della cartella")
    ap.add_argument("--pulito", default=PULITO_DIR,
                    help="cartella di uscita (default dataset_dnmk/dataset_pulito)")
    ap.add_argument("--salti", choices=["togli", "no"], default=SALTI,
                    help=f"salti impossibili: togli i punti oltre --v-max nodi andata e ritorno, o no (default {SALTI})")
    ap.add_argument("--v-max", type=float, default=V_MAX_IMPLICITA_NODI,
                    help=f"velocita' implicita massima in nodi per --salti togli (default {V_MAX_IMPLICITA_NODI:g})")
    ap.add_argument("--sog-max", type=float, default=SOG_MAX,
                    help=f"SOG dichiarata massima in nodi (default {SOG_MAX:g})")
    ap.add_argument("--min-punti", type=int, default=MIN_POINTS,
                    help=f"navi con meno punti nel giorno escono (default {MIN_POINTS})")
    ap.add_argument("--rifai", action="store_true",
                    help="rielabora anche i giorni gia' puliti (altrimenti si saltano)")
    return ap


def main(argv=None):
    a = parser_opzioni().parse_args(argv)
    if a.intervallo is not None and a.cadenza is not None and a.intervallo != a.cadenza:
        raise SystemExit(f"cadenza indicata due volte con valori diversi: {a.cadenza} e {a.intervallo}")
    interval = a.intervallo or a.cadenza or INTERVAL
    v_max = a.v_max if a.salti == "togli" else None
    print(f"Pulizia: intervallo {interval}s | SOG max {a.sog_max:g} nodi | salti impossibili "
          f"{'oltre ' + format(v_max, 'g') + ' nodi tolti' if v_max else 'non filtrati'} | "
          f"min {a.min_punti} punti per nave | uscita {a.pulito}")
    if a.file:
        clean_single(a.file, interval, a.pulito, a.sog_max, v_max, a.min_punti)
    else:
        clean_folder(a.cartella, interval, a.pulito, a.sog_max, v_max, a.min_punti, a.rifai)


if __name__ == "__main__":
    main()
