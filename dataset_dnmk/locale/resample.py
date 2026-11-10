"""
Resample AIS — STEP 3 della pipeline MARCS (vedi DOCUMENTAZIONE.md).
=====================================================================
Deriva le cadenze piu' grosse (60..300s) DAI BLOCK_*_30s prodotti da merge_ais.py,
per semplice DECIMAZIONE (niente ri-lettura dei grezzi).

Lavora in STREAMING line-by-line: l'input e' gia' ordinato per (MMSI, Timestamp)
dal merge, quindi si processa una nave alla volta tenendo in RAM solo i ping
della nave corrente. Niente pandas, niente external sort, niente caricamento
del blocco intero (che a 30s puo' superare 1 GB).

In un singolo pass per ogni file e per ogni cadenza:
  - decimazione: tieni 1 ping se (ts - last_ts_per_questa_nave) >= cadenza
  - filtro MIN_POINTS: scarta gli MMSI con < MIN_POINTS ping nella cadenza derivata

Lo split training/validation viene PRESERVATO: si leggono e riscrivono separatamente.

Input:  dataset_pulito/30s/{training,validation}/block_*_clean_30s.csv
Output: dataset_pulito/<N>s/{training,validation}/block_*_clean_<N>s.csv

I file gia' fatti si saltano (--rifai per rifarli, per esempio dopo un nuovo merge).

Uso (dalla radice del repo):
    python3 dataset_dnmk/locale/resample.py                       # cadenze di default (60..300s, fino a 5 min)
    python3 dataset_dnmk/locale/resample.py --cadenze 60 120 300  # cadenze scelte
    python3 dataset_dnmk/locale/resample.py --cadenze 300 --min-punti 32 --rifai
    python3 dataset_dnmk/locale/resample.py --help                # tutte le opzioni
Il comando di prima funziona ancora ("resample.py 60 120 300").
Il filtro dei salti impossibili non serve qui: si fa in clean_ais.py a 30s e la
decimazione non puo' crearne di nuovi (se nessun passo a 30s supera il limite, un
passo piu' lungo non puo' superarlo: e' la somma dei passi brevi).
"""

import os
import sys
import argparse
import glob
import calendar

# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PULITO_DIR = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_pulito")
BASE_SEC   = 30
INTERVALS  = [60, 90, 120, 150, 180, 210, 240, 270, 300]   # fino a 5 minuti

# Navi con meno di MIN_POINTS ping nella cadenza derivata vengono scartate.
# Allineato con merge_ais.MIN_POINTS_BLOCK: sotto seq_len=32 non producono
# nemmeno una sequenza non-paddata.
MIN_POINTS = 32

SPLITS     = ["training", "validation"]


def ts_to_epoch(s):
    """Parse veloce di 'YYYY-MM-DD HH:MM:SS' -> epoch seconds (UTC).
    Slicing manuale + calendar.timegm: ~10x piu' rapido di strptime, niente DST.
    Lavora su bytes (l'input arriva da open(..., 'rb'))."""
    return calendar.timegm((
        int(s[0:4]),   int(s[5:7]),   int(s[8:10]),
        int(s[11:13]), int(s[14:16]), int(s[17:19]),
        0, 0, 0,
    ))


def resample_file(in_path, out_path, interval_sec, min_points):
    """Streaming single-pass: decima a interval_sec per nave e applica MIN_POINTS.
    Assume input ordinato per (MMSI, Timestamp) — lo e' per costruzione (merge_ais)."""
    kept_rows = kept_ships = dropped_ships = 0
    current_mmsi = None
    last_ts      = None
    buffer       = []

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

    out_tmp = out_path + ".inprogress"
    try:
        with open(in_path, "rb") as fin, open(out_tmp, "wb") as fout:
            header = fin.readline()
            fout.write(header)

            for line in fin:
                # Timestamp (col 0) e MMSI (col 1): cerca le prime due virgole.
                i  = line.find(b",")
                j  = line.find(b",", i + 1)
                ts_str = line[:i]
                mmsi   = line[i + 1:j]
                ts     = ts_to_epoch(ts_str)

                if mmsi != current_mmsi:
                    # cambio nave: scarico la precedente e ricomincio
                    flush()
                    buffer       = [line]
                    current_mmsi = mmsi
                    last_ts      = ts
                elif ts - last_ts >= interval_sec:
                    buffer.append(line)
                    last_ts = ts
                # altrimenti: ping ravvicinato, decimato

            flush()
        os.replace(out_tmp, out_path)
    finally:
        if os.path.exists(out_tmp):
            try:
                os.remove(out_tmp)
            except OSError:
                pass

    return kept_rows, kept_ships, dropped_ships


def parser_opzioni():
    ap = argparse.ArgumentParser(
        description="STEP 3 MARCS: deriva le cadenze piu' grosse dai blocchi a 30s, per decimazione.")
    ap.add_argument("cadenze_vecchie", nargs="*", type=int, metavar="CADENZA",
                    help="come --cadenze (forma posizionale: resample.py 60 120 300)")
    ap.add_argument("--cadenze", nargs="+", type=int, default=None,
                    help=f"cadenze da produrre in secondi (default {' '.join(map(str, INTERVALS))})")
    ap.add_argument("--base", type=int, default=BASE_SEC,
                    help=f"cadenza dei blocchi di partenza (default {BASE_SEC})")
    ap.add_argument("--pulito", default=PULITO_DIR,
                    help="cartella dei dati puliti (default dataset_dnmk/dataset_pulito)")
    ap.add_argument("--min-punti", type=int, default=MIN_POINTS,
                    help=f"navi con meno punti nella cadenza nuova escono (default {MIN_POINTS}, come seq_len)")
    ap.add_argument("--rifai", action="store_true", help="rifa' anche i file gia' prodotti")
    return ap


def main(argv=None):
    a = parser_opzioni().parse_args(argv)
    intervals = (a.cadenze or []) + a.cadenze_vecchie or INTERVALS
    piccole = [c for c in intervals if c <= a.base]
    if piccole:
        raise SystemExit(f"cadenze {piccole} non piu' grosse della base {a.base}s: non si ottengono decimando")
    base_sec, pulito_dir, min_points = a.base, a.pulito, a.min_punti

    for split in SPLITS:
        base_dir = os.path.join(pulito_dir, f"{base_sec}s", split)
        # Solo i block_ del merge — i daily aisdk-* sono intermedi, vanno ignorati.
        files = sorted(glob.glob(os.path.join(base_dir, f"block_*_clean_{base_sec}s.csv")))
        if not files:
            print(f"[ATTENZIONE] Nessun block_ in {base_dir} (esegui prima merge_ais.py)")
            continue

        print(f"\n##### split: {split}  ({len(files)} block) #####")
        for interval in intervals:
            out_dir = os.path.join(pulito_dir, f"{interval}s", split)
            os.makedirs(out_dir, exist_ok=True)
            print(f"  === {interval}s ===")
            for f in files:
                label    = os.path.basename(f).replace(f"_clean_{base_sec}s.csv", "")
                out_path = os.path.join(out_dir, f"{label}_clean_{interval}s.csv")

                if os.path.exists(out_path) and not a.rifai:
                    print(f"    [SKIP] {label} -> {interval}s gia' esistente")
                    continue

                kept_rows, kept_ships, dropped_ships = resample_file(
                    f, out_path, interval, min_points,
                )
                print(f"    {label}: {kept_rows:>10,} righe, {kept_ships:>6,} navi "
                      f"(scartate {dropped_ships:,} < {min_points} ping)")

    print("\nFatto.")


if __name__ == "__main__":
    main()
