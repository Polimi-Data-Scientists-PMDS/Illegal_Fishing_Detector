"""
AIS Dataset Merger — MARCS Pipeline (STEP 2.5)
==============================================
Unisce i CSV giornalieri puliti in BLOCCHI CONTIGUI di giorni adiacenti
(gap <= MAX_GAP_DAYS giorni). Se trova un buco temporale maggiore chiude
il blocco corrente come checkpoint e ne apre uno nuovo.

Elabora training e validation separatamente. L'output di ogni blocco e'
ordinato per (MMSI, Timestamp) — quindi le tracce di ogni nave sono
contigue e cronologiche, sia in training che in validation.

MEMORIA — perche' NON usiamo pandas qui
---------------------------------------
Un blocco da 10-12 giorni a 30s puo' superare i 30M di righe e diversi
GB di DataFrame: non sta in RAM. La soluzione e' external sort:
deleghiamo l'ordinamento al comando `sort` di Unix che usa file
temporanei su disco e mantiene la memoria limitata a `SORT_MEM`.

Pipeline (tutto streaming su disco, RAM ~ pochi MB):
  1) Concat dei daily SENZA header in un singolo file temp.
  2) `sort -t, -k2,2n -k1,1` -> file ordinato per (MMSI, Timestamp).
     -S SORT_MEM limita la memoria, -T tmpdir tiene i file di lavoro
     nella stessa cartella temp (e non in /tmp).
  3) Single-pass su file ordinato: prepend header + filtro MIN_POINTS_BLOCK
     (scarta MMSI con meno di MIN_POINTS_BLOCK punti nel blocco — quelle
     navi non hanno abbastanza ping per formare una sequenza seq_len=32).
     Scrittura atomica via rename.

Input  : dataset_pulito/<N>s/{training,validation}/aisdk-YYYY-MM-DD_clean_<N>s.csv
Output : dataset_pulito/<N>s/{training,validation}/block_YYYY-MM-DD_to_YYYY-MM-DD_clean_<N>s.csv

Checkpoint: i blocchi gia' uniti (file di output esistente) vengono saltati
(--rifai per rifarli, per esempio dopo aver ripulito i giorni con altri filtri).

Uso (dalla radice del repo):
    python3 dataset_dnmk/locale/merge_ais.py                     # cadenza base 30s
    python3 dataset_dnmk/locale/merge_ais.py --intervallo 30 --min-punti 32 --max-buco-giorni 2
    python3 dataset_dnmk/locale/merge_ais.py --rifai             # rifa' anche i blocchi gia' uniti
    python3 dataset_dnmk/locale/merge_ais.py --help              # tutte le opzioni
Il comando di prima funziona ancora ("merge_ais.py 60").
"""

import os
import re
import sys
import argparse
import glob
import shutil
import subprocess
import tempfile
from datetime import datetime

# ── Percorsi e Parametri ──────────────────────────────────────────────────────
# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PULITO_DIR    = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_pulito")
INTERVAL      = 30
MAX_GAP_DAYS  = 2          # tolleranza 1 giorno mancante dentro un periodo

# Navi con meno di MIN_POINTS_BLOCK ping nel blocco vengono scartate:
# sotto seq_len=32 non producono nemmeno una sequenza non-paddata.
MIN_POINTS_BLOCK = 32

SPLITS        = ("training", "validation")

# Header di output. Deve coincidere con l'ordine colonne dei daily prodotti
# da clean_ais.py (Timestamp,MMSI,Latitude,Longitude,SOG,COG).
OUT_COLS      = ["Timestamp", "MMSI", "Latitude", "Longitude", "SOG", "COG"]

# Hint memoria al sort esterno. Sotto questa soglia sort lavora in RAM,
# sopra spilla automaticamente in file temp dentro `-T`.
SORT_MEM      = "256M"

COPY_BUF      = 4 * 1024 * 1024   # buffer per shutil.copyfileobj
DATE_RE       = re.compile(r"\d{4}-\d{2}-\d{2}")
# ──────────────────────────────────────────────────────────────────────────────


def date_from_filename(path):
    m = DATE_RE.search(os.path.basename(path))
    if not m:
        raise ValueError(f"Nessuna data valida nel nome file: {path}")
    return datetime.strptime(m.group(), "%Y-%m-%d").date()


def build_blocks(files, max_gap_days=MAX_GAP_DAYS):
    """Raggruppa i file (gia' ordinati per data) in blocchi di giorni con
    gap <= max_gap_days. Un buco maggiore chiude il blocco e ne apre uno nuovo."""
    blocks = []
    current = [files[0]]
    prev = date_from_filename(files[0])
    for f in files[1:]:
        d = date_from_filename(f)
        if (d - prev).days <= max_gap_days:
            current.append(f)
        else:
            blocks.append(current)
            current = [f]
        prev = d
    blocks.append(current)
    return blocks


def concat_no_headers(daily_files, out_path):
    """Concatena i daily togliendo la prima riga (header) di ognuno.
    I/O puro su disco: la RAM resta a livello del buffer di copia."""
    with open(out_path, "wb") as out:
        for daily in daily_files:
            with open(daily, "rb") as src:
                src.readline()  # scarta header
                shutil.copyfileobj(src, out, COPY_BUF)


def external_sort(in_path, out_path, tmpdir):
    """Sort esterno via comando Unix. Chiavi: MMSI numerico (col 2),
    Timestamp ISO come tiebreak (col 1). LC_ALL=C per byte-compare stabile."""
    env = os.environ.copy()
    env["LC_ALL"] = "C"
    subprocess.run(
        ["sort",
         "-t", ",",
         "-k2,2n", "-k1,1",
         "-S", SORT_MEM,
         "-T", tmpdir,
         "-o", out_path,
         in_path],
        check=True, env=env,
    )


def filter_min_points(in_path, out_path, header, min_points):
    """Single pass su file ordinato per (MMSI, Timestamp).
    Scrive header + righe degli MMSI con >= min_points punti; scarta gli altri.
    RAM = righe della nave corrente (qualche migliaio al massimo)."""
    kept_rows = kept_ships = dropped_ships = 0
    current_mmsi = None
    buffer = []

    def flush():
        nonlocal kept_rows, kept_ships, dropped_ships
        if not buffer:
            return
        if len(buffer) >= min_points:
            fout.writelines(buffer)
            kept_rows  += len(buffer)
            kept_ships += 1
        else:
            dropped_ships += 1

    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        fout.write((",".join(header) + "\n").encode())
        for line in fin:
            # MMSI = 2a colonna: cerca le prime due virgole.
            i = line.find(b",")
            j = line.find(b",", i + 1)
            mmsi = line[i + 1:j]
            if mmsi != current_mmsi:
                flush()
                buffer = [line]
                current_mmsi = mmsi
            else:
                buffer.append(line)
        flush()

    return kept_rows, kept_ships, dropped_ships


def merge_block(block_files, out_path, min_points=MIN_POINTS_BLOCK):
    """Unisce un singolo blocco. Scrittura atomica: il file finale appare
    solo a operazione conclusa (rename atomico su POSIX)."""
    tmpdir = tempfile.mkdtemp(prefix="merge_sort_", dir=os.path.dirname(out_path))
    concat_path = os.path.join(tmpdir, "concat.csv")
    sorted_path = os.path.join(tmpdir, "sorted.csv")
    out_tmp     = out_path + ".inprogress"

    try:
        print(f"      [concat] {len(block_files)} daily → concat.csv")
        concat_no_headers(block_files, concat_path)
        size_mb = os.path.getsize(concat_path) / (1024 * 1024)
        print(f"               concat = {size_mb:>8.1f} MB")

        print(f"      [sort]   external (max RAM {SORT_MEM}, tmp in {tmpdir})")
        external_sort(concat_path, sorted_path, tmpdir)
        # Libera disco appena possibile.
        os.remove(concat_path)

        print(f"      [filter] min {min_points} punti per nave + header → output")
        kept_rows, kept_ships, dropped_ships = filter_min_points(
            sorted_path, out_tmp, OUT_COLS, min_points,
        )
        os.remove(sorted_path)

        # Rename atomico: il file finale compare solo ora.
        os.replace(out_tmp, out_path)

        print(f"      [done]   {kept_rows:>10,} righe, {kept_ships:>6,} navi "
              f"(scartate {dropped_ships:,} navi < {min_points} ping)")
        return kept_rows
    finally:
        # Rimuovi eventuali residui se qualcosa e' fallito.
        if os.path.exists(out_tmp):
            try:
                os.remove(out_tmp)
            except OSError:
                pass
        shutil.rmtree(tmpdir, ignore_errors=True)


def merge_split(split, interval_sec, pulito_dir=PULITO_DIR, min_points=MIN_POINTS_BLOCK,
                max_gap_days=MAX_GAP_DAYS, rifai=False):
    folder = os.path.join(pulito_dir, f"{interval_sec}s", split)
    # Match SOLO i giornalieri (prefisso aisdk-), così i merged precedenti
    # non vengono mai riassorbiti se si rilancia lo script.
    pattern = os.path.join(folder, f"aisdk-*_clean_{interval_sec}s.csv")
    files = sorted(glob.glob(pattern))

    print(f"\n{'='*60}")
    print(f"Split: {split.upper()}  —  cadenza: {interval_sec}s")
    print(f"{'='*60}")

    if not files:
        print(f"[ATTENZIONE] Nessun file giornaliero in {folder}")
        return

    print(f"Trovati {len(files)} file giornalieri.")
    blocks = build_blocks(files, max_gap_days)
    print(f"Individuati {len(blocks)} blocco/i (gap massimo {max_gap_days} giorni).")

    for idx, block in enumerate(blocks, start=1):
        start = date_from_filename(block[0])
        end   = date_from_filename(block[-1])
        out_name = f"block_{start}_to_{end}_clean_{interval_sec}s.csv"
        out_path = os.path.join(folder, out_name)

        print(f"\n  [{idx}/{len(blocks)}] {start} → {end}  ({len(block)} giorni)")

        if os.path.exists(out_path) and not rifai:
            print(f"    [SKIP] esiste già: {out_name}")
            continue

        merge_block(block, out_path, min_points)
        print(f"    [OK] → {out_name}")


def parser_opzioni():
    ap = argparse.ArgumentParser(
        description="STEP 2.5 MARCS: unisce i giorni puliti in blocchi ordinati per (MMSI, Timestamp).")
    ap.add_argument("cadenza", nargs="?", type=int, default=None,
                    help="come --intervallo (forma posizionale: merge_ais.py 60)")
    ap.add_argument("--intervallo", type=int, default=None,
                    help=f"cadenza dei file da unire, in secondi (default {INTERVAL})")
    ap.add_argument("--pulito", default=PULITO_DIR,
                    help="cartella dei dati puliti (default dataset_dnmk/dataset_pulito)")
    ap.add_argument("--min-punti", type=int, default=MIN_POINTS_BLOCK,
                    help=f"navi con meno punti nel blocco escono (default {MIN_POINTS_BLOCK}, come seq_len)")
    ap.add_argument("--max-buco-giorni", type=int, default=MAX_GAP_DAYS,
                    help=f"due giorni con dati distanti al massimo tanti giorni stanno nello stesso blocco "
                         f"(default {MAX_GAP_DAYS}: si tollera un giorno mancante)")
    ap.add_argument("--rifai", action="store_true", help="rifa' anche i blocchi gia' uniti")
    return ap


def main(argv=None):
    a = parser_opzioni().parse_args(argv)
    if a.intervallo is not None and a.cadenza is not None and a.intervallo != a.cadenza:
        raise SystemExit(f"cadenza indicata due volte con valori diversi: {a.cadenza} e {a.intervallo}")
    interval = a.intervallo or a.cadenza or INTERVAL
    for split in SPLITS:
        merge_split(split, interval, a.pulito, a.min_punti, a.max_buco_giorni, a.rifai)
    print("\nMerge completato.")


if __name__ == "__main__":
    main()
