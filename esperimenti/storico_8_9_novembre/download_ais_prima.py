"""
AIS Data Downloader — Danish Maritime Authority
------------------------------------------------
Scarica i file AIS giornalieri da http://aisdata.ais.dk
per i periodi configurati, li estrae e opzionalmente li pulisce.

Uso:
    python3 download_ais.py              → scarica tutti i periodi configurati
    python3 download_ais.py --clean      → scarica + applica clean_ais.py
"""

import os
import sys
import zipfile
import urllib.request
from datetime import date, timedelta

# ── Periodi da scaricare ──────────────────────────────────────────────────────
# 2025 disponibile solo fino al 26 feb — i periodi successivi usano 2024
PERIODS = [
    ("2025-01-13", "2025-01-22"),   # Inverno: pesca profonda, rotte corte
    ("2024-03-20", "2024-03-31"),   # Fermo biologico merluzzo, cambio zone
    ("2024-05-01", "2024-05-12"),   # Riapertura, massima varietà rotte
    ("2024-07-10", "2024-07-20"),   # Picco estivo, alta densità
    ("2024-09-20", "2024-09-30"),   # Migrazione autunnale
    ("2024-11-01", "2024-11-10"),   # Pre-inverno, attività calante
]

# ── Configurazione ────────────────────────────────────────────────────────────
BASE_URL  = "http://aisdata.ais.dk"
# Cartella del repository (percorsi relativi: niente iCloud / Desktop)
REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_DIR   = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_completo")
# ─────────────────────────────────────────────────────────────────────────────


def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def download_day(d: date):
    filename = f"aisdk-{d.strftime('%Y-%m-%d')}.zip"
    year     = d.strftime("%Y")
    url      = f"{BASE_URL}/{year}/{filename}"
    zip_path = os.path.join(RAW_DIR, filename)
    csv_name = filename.replace(".zip", ".csv")
    csv_path = os.path.join(RAW_DIR, csv_name)

    # Salta se CSV già presente
    if os.path.exists(csv_path):
        print(f"  [skip] {csv_name} già presente")
        return csv_path

    # Scarica ZIP
    print(f"  [download] {url}")
    try:
        urllib.request.urlretrieve(url, zip_path)
    except Exception as e:
        print(f"  [errore] {e}")
        return None

    # Estrai CSV
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(RAW_DIR)

    # Rimuovi ZIP
    os.remove(zip_path)
    print(f"  [ok] {csv_name}")
    return csv_path


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    run_clean = "--clean" in sys.argv

    downloaded = []

    for start_str, end_str in PERIODS:
        start = date.fromisoformat(start_str)
        end   = date.fromisoformat(end_str)
        print(f"\nPeriodo: {start_str} → {end_str}")

        for d in daterange(start, end):
            path = download_day(d)
            if path:
                downloaded.append(path)

    print(f"\nDownload completato: {len(downloaded)} file in {RAW_DIR}")

    if run_clean:
        print("\nAvvio pulizia con clean_ais.py --folder ...")
        import subprocess
        script = os.path.join(os.path.dirname(__file__), "clean_ais.py")
        python = sys.executable
        subprocess.run([python, script, "--folder", RAW_DIR])


if __name__ == "__main__":
    main()
