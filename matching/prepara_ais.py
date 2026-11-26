"""
Prepara i file AIS della Danish Maritime Authority per l'abbinamento con il SAR.

Legge lo zip giornaliero della DMA senza estrarlo (il CSV estratto pesa circa 4 GB),
tiene i messaggi delle navi (Class A e Class B) dentro un'area e scrive un CSV
compresso con le sole colonne utili all'abbinamento.

Diversamente da dataset_dnmk/locale/clean_ais.py non decima a 30 s: una scena
Sentinel-1 dura circa 25 s, quindi per stimare dove era una nave in quell'istante
serve ogni messaggio.

Uso (dalla radice del repo):
    python3 matching/prepara_ais.py --giorno 2025-07-01                 # scarica, prepara, cancella lo zip
    python3 matching/prepara_ais.py --zip dataset_dnmk/dataset_completo/aisdk-2025-07-01.zip
    python3 matching/prepara_ais.py --giorno 2025-07-01 --bbox 6.5 52.5 15.5 57.5 --tieni-zip

Uscita: dataset_dnmk/ais_abbinamento/aisdk-AAAA-MM-GG.csv.gz con colonne
    timestamp (UTC, ISO 8601), mmsi, lat, lon, sog (nodi), cog (gradi), heading,
    tipo_nave, lunghezza (m)
Solo libreria standard.
"""

import argparse
import calendar
import csv
import gzip
import io
import os
import sys
import time
import urllib.request
import zipfile
from datetime import date

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_DIR, "dataset_dnmk", "locale"))
from download_ais import url_giorno  # noqa: E402

GREZZI_DIR = os.path.join(REPO_DIR, "dataset_dnmk", "dataset_completo")
USCITA_DIR = os.path.join(REPO_DIR, "dataset_dnmk", "ais_abbinamento")

# Area della regione "denmark" della pipeline SAR (sar/detector/config.yaml: 7-15 E, 53-57 N)
# con mezzo grado di margine, per avere anche le navi che entrano ed escono dall'area.
BBOX_DEFAULT = (6.5, 52.5, 15.5, 57.5)
TIPI_NAVE = {"Class A", "Class B"}

COLONNE_USCITA = ["timestamp", "mmsi", "lat", "lon", "sog", "cog", "heading", "tipo_nave", "lunghezza"]


def epoca_dma(s, cache={}):
    """'01/07/2025 05:40:12' (UTC) -> secondi dall'epoca. None se il formato non torna."""
    if len(s) != 19 or s[2] != "/" or s[5] != "/" or s[10] != " ":
        return None
    giorno = s[:10]
    base = cache.get(giorno)
    if base is None:
        try:
            base = calendar.timegm((int(s[6:10]), int(s[3:5]), int(s[0:2]), 0, 0, 0))
        except ValueError:
            return None
        cache[giorno] = base
    try:
        return base + int(s[11:13]) * 3600 + int(s[14:16]) * 60 + int(s[17:19])
    except ValueError:
        return None


def iso_utc(t):
    y, mo, d, h, mi, s = time.gmtime(t)[:6]
    return f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:02d}Z"


def nuovi_conti():
    return {"lette": 0, "tenute": 0, "tipo": 0, "fuori_area": 0, "non_valide": 0}


def prepara_righe(righe, conti, bbox=BBOX_DEFAULT):
    """Filtra le righe di un CSV DMA (dict) e rende le righe di uscita (liste); aggiorna conti."""
    ovest, sud, est, nord = bbox
    for r in righe:
        conti["lette"] += 1
        if conti["lette"] % 5_000_000 == 0:
            print(f"          {conti['lette']:,} righe lette, {conti['tenute']:,} tenute", flush=True)
        if r.get("Type of mobile") not in TIPI_NAVE:
            conti["tipo"] += 1
            continue
        try:
            lat = float(r["Latitude"])
            lon = float(r["Longitude"])
        except (TypeError, ValueError):
            conti["non_valide"] += 1
            continue
        if not (sud <= lat <= nord and ovest <= lon <= est):
            conti["fuori_area"] += 1
            continue
        t = epoca_dma(r.get("# Timestamp") or r.get("Timestamp") or "")
        mmsi = (r.get("MMSI") or "").strip()
        if t is None or not mmsi.isdigit():
            conti["non_valide"] += 1
            continue
        conti["tenute"] += 1
        yield [iso_utc(t), mmsi, f"{lat:.6f}", f"{lon:.6f}", (r.get("SOG") or "").strip(),
               (r.get("COG") or "").strip(), (r.get("Heading") or "").strip(),
               (r.get("Ship type") or "").strip(), (r.get("Length") or "").strip()]


def prepara_zip(zip_path, uscita, bbox=BBOX_DEFAULT):
    """Legge il CSV dentro lo zip DMA in streaming e scrive il CSV compresso filtrato."""
    os.makedirs(os.path.dirname(os.path.abspath(uscita)), exist_ok=True)
    parziale = uscita + ".partial"
    conti = nuovi_conti()
    with zipfile.ZipFile(zip_path) as z:
        nomi = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(nomi) != 1:
            raise SystemExit(f"{zip_path}: atteso un solo CSV, trovati {nomi}")
        with z.open(nomi[0]) as grezzo, gzip.open(parziale, "wt", newline="", compresslevel=3) as out:
            testo = io.TextIOWrapper(grezzo, encoding="utf-8", errors="replace", newline="")
            w = csv.writer(out)
            w.writerow(COLONNE_USCITA)
            w.writerows(prepara_righe(csv.DictReader(testo), conti, bbox))
    os.replace(parziale, uscita)
    return conti


def scarica(giorno, cartella=GREZZI_DIR):
    os.makedirs(cartella, exist_ok=True)
    zip_path = os.path.join(cartella, f"aisdk-{giorno.isoformat()}.zip")
    if not os.path.exists(zip_path):
        url = url_giorno(giorno)
        print(f"[download] {url}")
        urllib.request.urlretrieve(url, zip_path + ".partial")
        os.replace(zip_path + ".partial", zip_path)
    return zip_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepara i file AIS DMA per l'abbinamento con il SAR.")
    sorgente = ap.add_mutually_exclusive_group(required=True)
    sorgente.add_argument("--giorno", nargs="+", metavar="AAAA-MM-GG", help="giorni da scaricare e preparare")
    sorgente.add_argument("--zip", nargs="+", help="zip DMA gia' scaricati")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("OVEST", "SUD", "EST", "NORD"),
                    default=BBOX_DEFAULT, help=f"area tenuta (default {BBOX_DEFAULT})")
    ap.add_argument("--uscita", default=USCITA_DIR, help="cartella di uscita")
    ap.add_argument("--tieni-zip", action="store_true", help="non cancellare lo zip dopo la preparazione")
    a = ap.parse_args(argv)

    zips = a.zip or [scarica(date.fromisoformat(g)) for g in a.giorno]
    for zp in zips:
        nome = os.path.basename(zp).replace(".zip", ".csv.gz")
        uscita = os.path.join(a.uscita, nome)
        print(f"[prepara] {zp} -> {uscita}")
        conti = prepara_zip(zp, uscita, tuple(a.bbox))
        print("          " + ", ".join(f"{k} {v:,}" for k, v in conti.items()))
        if a.giorno and not a.tieni_zip:
            os.remove(zp)


if __name__ == "__main__":
    main()
