"""
AIS Data Downloader — Danish Maritime Authority
------------------------------------------------
Scarica i file AIS giornalieri da http://aisdata.ais.dk
per i periodi configurati, li estrae e opzionalmente li pulisce.

Uso (dalla radice del repo):
    python3 dataset_dnmk/locale/download_ais.py                 → scarica tutti i periodi configurati (PERIODS)
    python3 dataset_dnmk/locale/download_ais.py --periodo 2024-03-20 2024-03-31
                                                                → solo quel periodo (--periodo si puo' ripetere)
    python3 dataset_dnmk/locale/download_ais.py --pulisci       → scarica + applica clean_ais.py (--clean: uguale)
    python3 dataset_dnmk/locale/download_ais.py --pulisci --salti togli --v-max 50 --intervallo 30
                                                                → le opzioni di clean_ais passano alla pulizia
    python3 dataset_dnmk/locale/download_ais.py --help          → tutte le opzioni
"""

import os
import sys
import argparse
import subprocess
import zipfile
import urllib.request
from datetime import date, timedelta

# ── Periodi da scaricare ──────────────────────────────────────────────────────
# Fino al 26/02/2025 i file stanno in una cartella per anno (/2025/aisdk-...zip),
# dal 27/02/2025 nella radice del sito (/aisdk-...zip): vedi url_giorno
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
ULTIMO_GIORNO_PER_ANNO = date(2025, 2, 26)
# ─────────────────────────────────────────────────────────────────────────────


def url_giorno(d: date) -> str:
    """URL del file DMA di un giorno: cartella per anno fino al 26/02/2025, poi radice."""
    filename = f"aisdk-{d.strftime('%Y-%m-%d')}.zip"
    if d <= ULTIMO_GIORNO_PER_ANNO:
        return f"{BASE_URL}/{d.strftime('%Y')}/{filename}"
    return f"{BASE_URL}/{filename}"


def daterange(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def download_day(d: date, raw_dir=RAW_DIR):
    filename = f"aisdk-{d.strftime('%Y-%m-%d')}.zip"
    url      = url_giorno(d)
    zip_path = os.path.join(raw_dir, filename)
    csv_name = filename.replace(".zip", ".csv")
    csv_path = os.path.join(raw_dir, csv_name)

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
        z.extractall(raw_dir)

    # Rimuovi ZIP
    os.remove(zip_path)
    print(f"  [ok] {csv_name}")
    return csv_path


def parser_opzioni():
    # allow_abbrev=False: un'opzione di clean_ais scritta per intero non deve essere
    # scambiata per l'abbreviazione di una di queste
    ap = argparse.ArgumentParser(
        allow_abbrev=False,
        description="STEP 1 MARCS: scarica i CSV AIS giornalieri della Danish Maritime Authority. "
                    "Le opzioni non elencate qui (es. --salti, --v-max, --intervallo) passano a "
                    "clean_ais.py quando c'e' --pulisci: vedi clean_ais.py --help.")
    ap.add_argument("--periodo", nargs=2, action="append", metavar=("INIZIO", "FINE"),
                    help="giorni da scaricare, AAAA-MM-GG AAAA-MM-GG inclusi; si puo' ripetere "
                         "(default: i periodi di PERIODS)")
    ap.add_argument("--grezzi", default=RAW_DIR,
                    help="cartella dei CSV grezzi (default dataset_dnmk/dataset_completo)")
    ap.add_argument("--pulisci", "--clean", dest="pulisci", action="store_true",
                    help="dopo il download lancia clean_ais.py sulla cartella dei grezzi")
    return ap


def periodi_da_opzioni(periodo):
    """[(inizio, fine)] come date; senza --periodo i PERIODS configurati."""
    out = []
    for inizio, fine in (periodo or PERIODS):
        a, b = date.fromisoformat(inizio), date.fromisoformat(fine)
        if b < a:
            raise SystemExit(f"periodo al contrario: {inizio} → {fine}")
        out.append((a, b))
    return out


def comando_pulizia(raw_dir, opzioni_pulizia):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clean_ais.py")
    return [sys.executable, script, "--cartella", raw_dir] + list(opzioni_pulizia)


def main(argv=None):
    a, opzioni_pulizia = parser_opzioni().parse_known_args(argv)
    if opzioni_pulizia and not a.pulisci:
        raise SystemExit(f"opzioni sconosciute {opzioni_pulizia}: quelle di clean_ais servono solo con --pulisci")
    if a.pulisci:
        # controlla subito le opzioni della pulizia, prima di ore di download
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import clean_ais
        clean_ais.parser_opzioni().parse_args(["--cartella", a.grezzi] + opzioni_pulizia)
    periodi = periodi_da_opzioni(a.periodo)
    os.makedirs(a.grezzi, exist_ok=True)

    downloaded = []

    for start, end in periodi:
        print(f"\nPeriodo: {start} → {end}")

        for d in daterange(start, end):
            path = download_day(d, a.grezzi)
            if path:
                downloaded.append(path)

    print(f"\nDownload completato: {len(downloaded)} file in {a.grezzi}")

    if a.pulisci:
        cmd = comando_pulizia(a.grezzi, opzioni_pulizia)
        print("\nAvvio pulizia:", " ".join(cmd[1:]))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
