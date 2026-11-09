"""Colonne AIS in piu' per i punti che abbiamo gia' (dataset 300 s), senza rifare la pulizia.

La pulizia (clean_ais.py) tiene solo ora, MMSI, posizione, SOG e COG, ma tiene i ping con
la loro ora esatta: ogni punto dei blocchi a 300 s e' una riga dei file giornalieri della
DMA. Quindi le altre colonne si attaccano abbinando (MMSI, ora).

Colonne prese dai file DMA (26 colonne, controllate sul 22 gennaio 2025, resoconto §10.14):
  per punto: "Navigational status", "ROT", "Heading", "Draught", "Destination"
             (cambiano durante il viaggio: si tengono riga per riga)
  per nave:  "Ship type", "Length", "Width" e la classe del trasponditore ("Type of mobile":
             Class A / Class B). Per ogni giorno: il tipo piu' frequente fra i valori veri
             (non "Undefined"), la mediana di lunghezza e larghezza; poi su tutti i giorni il
             tipo con piu' righe e la mediana delle mediane.

ATTENZIONE: scarica i file giornalieri da http://aisdata.ais.dk (66 giorni, uno zip da circa
600 MB per giorno; ok dell'utente del 9 novembre 2026). Lo zip si legge senza estrarlo e si
cancella dopo l'uso (--tieni-zip per tenerlo). Ogni giorno scrive i suoi file: si puo'
interrompere e riprendere (i giorni gia' fatti si saltano) e lavorare in parallelo.

  python dataset_dnmk/locale/colonne_extra.py --giorni 2024-03-20      # un giorno solo, per controllare
  python dataset_dnmk/locale/colonne_extra.py --parallelo 4            # tutti i giorni dei 6 blocchi
  python dataset_dnmk/locale/colonne_extra.py --solo-navi              # solo l'ultimo passo (navi.csv)

Uscita (cartella nuova, i dati di prima non si toccano; fuori da git per il .gitignore):
  dataset_dnmk/dataset_pulito/300s_extra/colonne_per_giorno/<giorno>.csv.gz   righe abbinate
  dataset_dnmk/dataset_pulito/300s_extra/navi_per_giorno/<giorno>.csv         navi del giorno
  dataset_dnmk/dataset_pulito/300s_extra/navi.csv                             una riga per nave
"""

import argparse
import datetime as dt
import glob
import io
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PULITO = REPO / "dataset_dnmk" / "dataset_pulito"
SRC = PULITO / "300s"
DEST = PULITO / "300s_extra"
ZIPDIR = REPO / "dataset_dnmk" / "dataset_completo"       # come download_ais.py (fuori da git)
BASE_URL = "http://aisdata.ais.dk"

COL_PUNTO = ["Navigational status", "ROT", "Heading", "Draught", "Destination"]
COL_NAVE = ["Ship type", "Length", "Width"]
COL_BASE = ["# Timestamp", "Type of mobile", "MMSI"]
VESSEL_TYPES = {"Class A", "Class B"}
VUOTI = {"", "undefined", "unknown", "unknown value", "nan", "none", "not available"}


def vero(s):
    """True dove la stringa ha un valore vero (non vuota, non "Undefined" e simili)."""
    return ~s.str.strip().str.lower().isin(VUOTI)


def giorni_dei_blocchi():
    g = set()
    for f in glob.glob(str(SRC / "*" / "block_*_clean_300s.csv")):
        a, b = re.search(r"block_(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})", f).groups()
        d, fine = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
        while d <= fine:
            g.add(d)
            d += dt.timedelta(days=1)
    return sorted(g)


def chiavi_del_giorno(giorno):
    """(MMSI, Timestamp) dei punti a 300 s di quel giorno, training e validazione."""
    parti = []
    pref = f"{giorno:%Y-%m-%d}"
    for f in glob.glob(str(SRC / "*" / "block_*_clean_300s.csv")):
        a, b = re.search(r"block_(\d{4}-\d{2}-\d{2})_to_(\d{4}-\d{2}-\d{2})", f).groups()
        if not (a <= pref <= b):
            continue
        for ch in pd.read_csv(f, usecols=["Timestamp", "MMSI"], chunksize=2_000_000):
            ch = ch[ch["Timestamp"].str.startswith(pref)]
            parti.append(ch.assign(Timestamp=pd.to_datetime(ch["Timestamp"])))
    k = pd.concat(parti, ignore_index=True).drop_duplicates()
    k["MMSI"] = k["MMSI"].astype(np.int64)
    return k


def scarica(giorno):
    ZIPDIR.mkdir(parents=True, exist_ok=True)
    nome = f"aisdk-{giorno:%Y-%m-%d}.zip"
    dest = ZIPDIR / nome
    if not dest.exists():
        url = f"{BASE_URL}/{giorno.year}/{nome}"
        tmp = dest.with_suffix(".parziale")
        for prova in range(3):
            try:
                urllib.request.urlretrieve(url, tmp)
                break
            except OSError as e:
                print(f"  {giorno}: download fallito ({e}), riprovo", flush=True)
                time.sleep(10)
        else:
            raise RuntimeError(f"{giorno}: download fallito 3 volte")
        tmp.rename(dest)
    return dest


def elabora_giorno(giorno, tieni_zip=False):
    out = DEST / "colonne_per_giorno" / f"{giorno:%Y-%m-%d}.csv.gz"
    out_navi = DEST / "navi_per_giorno" / f"{giorno:%Y-%m-%d}.csv"
    if out.exists() and out_navi.exists():
        return f"{giorno}: gia' fatto"
    t0 = time.time()
    chiavi = chiavi_del_giorno(giorno)
    zp = scarica(giorno)
    t1 = time.time()
    abbinate, tipi, classi, misure = [], [], [], []
    mmsi_nostri = set(chiavi["MMSI"].unique())
    with zipfile.ZipFile(zp) as z:
        csv = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv) as fh:
            testa = pd.read_csv(io.TextIOWrapper(fh), nrows=0).columns.tolist()
        manca = [c for c in COL_BASE + COL_PUNTO + COL_NAVE if c not in testa]
        if manca:
            raise SystemExit(f"colonne mancanti {manca}; nel file ci sono: {testa}")
        with z.open(csv) as fh:
            for ch in pd.read_csv(io.TextIOWrapper(fh), usecols=COL_BASE + COL_PUNTO + COL_NAVE,
                                  dtype=str, keep_default_na=False, chunksize=1_000_000):
                ch = ch[ch["Type of mobile"].isin(VESSEL_TYPES) & ch["MMSI"].str.fullmatch(r"\d+")]
                m = ch["MMSI"].astype(np.int64)
                # per nave: tutti i messaggi (anche quelli tolti dalla pulizia)
                ok = vero(ch["Ship type"])
                tipi.append(ch[ok].groupby([m[ok], ch["Ship type"][ok]]).size())
                classi.append(ch.groupby([m, ch["Type of mobile"]]).size())
                for col in ("Length", "Width"):
                    v = pd.to_numeric(ch[col], errors="coerce")
                    ok = v > 0
                    misure.append(v[ok].groupby(m[ok]).agg(["sum", "count"]).assign(col=col))
                # per punto: solo le nostre navi, abbinate a (MMSI, ora)
                sel = m.isin(mmsi_nostri)
                c2 = ch[sel].copy()
                c2["MMSI"] = m[sel]
                c2["Timestamp"] = pd.to_datetime(c2["# Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
                abbinate.append(c2.merge(chiavi, on=["MMSI", "Timestamp"])[["MMSI", "Timestamp"] + COL_PUNTO])
    a = pd.concat(abbinate, ignore_index=True)
    # stesso ping ricevuto da piu' stazioni: si tiene la riga con piu' campi veri
    a["_pieni"] = sum(vero(a[c]).astype(int) for c in COL_PUNTO)
    a = (a.sort_values(["MMSI", "Timestamp", "_pieni"], ascending=[True, True, False])
          .drop_duplicates(["MMSI", "Timestamp"]).drop(columns="_pieni"))
    out.parent.mkdir(parents=True, exist_ok=True)
    a.to_csv(out, index=False)

    t = pd.concat(tipi).groupby(level=[0, 1]).sum()
    t.index.names = ["MMSI", "tipo"]
    t = t.rename("righe").reset_index().sort_values(["MMSI", "righe"], ascending=[True, False])
    c = pd.concat(classi).groupby(level=[0, 1]).sum()
    c.index.names = ["MMSI", "classe"]
    c = c.rename("n").reset_index().sort_values(["MMSI", "n"], ascending=[True, False]).drop_duplicates("MMSI")
    mis = pd.concat(misure)
    mis = mis.groupby([mis.index, "col"])[["sum", "count"]].sum()
    mis = (mis["sum"] / mis["count"]).unstack("col")      # media del giorno (un valore per nave)
    navi = c.set_index("MMSI")[["classe", "n"]].rename(columns={"n": "righe"})
    navi = navi.join(t.groupby("MMSI").agg(tipo=("tipo", "first"), righe_tipo=("righe", "first"),
                                            tipi_diversi=("tipo", "nunique")))
    navi = navi.join(mis.rename(columns={"Length": "lunghezza", "Width": "larghezza"}))
    out_navi.parent.mkdir(parents=True, exist_ok=True)
    navi.reset_index().to_csv(out_navi, index=False)
    if not tieni_zip:
        zp.unlink()
    return (f"{giorno}: {len(a):,} punti abbinati su {len(chiavi):,} ({len(a) / max(len(chiavi), 1):.1%}), "
            f"{len(navi):,} navi; download {t1 - t0:.0f} s, lettura {time.time() - t1:.0f} s")


def scrivi_navi():
    """navi.csv: una riga per nave su tutti i giorni scaricati."""
    parti = [pd.read_csv(f).assign(giorno=Path(f).stem)
             for f in sorted(glob.glob(str(DEST / "navi_per_giorno" / "*.csv")))]
    d = pd.concat(parti, ignore_index=True)
    tipo = (d.dropna(subset=["tipo"]).groupby(["MMSI", "tipo"])["righe_tipo"].sum()
              .reset_index().sort_values(["MMSI", "righe_tipo"], ascending=[True, False]))
    navi = d.groupby("MMSI").agg(righe=("righe", "sum"), giorni=("giorno", "nunique"),
                                 lunghezza=("lunghezza", "median"), larghezza=("larghezza", "median"))
    cl = (d.groupby(["MMSI", "classe"])["righe"].sum().reset_index()
            .sort_values(["MMSI", "righe"], ascending=[True, False]).drop_duplicates("MMSI").set_index("MMSI")["classe"])
    navi = navi.join(cl)
    navi = navi.join(tipo.drop_duplicates("MMSI").set_index("MMSI")["tipo"])
    navi = navi.join(tipo.groupby("MMSI")["tipo"].nunique().rename("tipi_diversi"))
    navi = navi.join(d.groupby("MMSI")["lunghezza"].agg(lambda v: v.max() - v.min()).rename("lunghezza_varia"))
    navi.reset_index().to_csv(DEST / "navi.csv", index=False)
    print(f"navi.csv: {len(navi):,} navi da {d['giorno'].nunique()} giorni; tipo noto {navi['tipo'].notna().mean():.1%}; "
          f"navi con piu' di un tipo dichiarato {(navi['tipi_diversi'] > 1).sum():,}", flush=True)
    print(navi["tipo"].fillna("(vuoto)").value_counts().head(15).to_string(), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--giorni", nargs="+", default=None)
    ap.add_argument("--parallelo", type=int, default=1)
    ap.add_argument("--tieni-zip", action="store_true")
    ap.add_argument("--solo-navi", action="store_true")
    a = ap.parse_args()
    if not a.solo_navi:
        giorni = [dt.date.fromisoformat(g) for g in a.giorni] if a.giorni else giorni_dei_blocchi()
        print(f"{len(giorni)} giorni, {a.parallelo} alla volta", flush=True)
        t0 = time.time()
        if a.parallelo > 1:
            with ProcessPoolExecutor(a.parallelo) as ex:
                fut = {ex.submit(elabora_giorno, g, a.tieni_zip): g for g in giorni}
                for f in as_completed(fut):
                    print(f.result(), f"[{time.time() - t0:.0f} s]", flush=True)
        else:
            for g in giorni:
                print(elabora_giorno(g, a.tieni_zip), f"[{time.time() - t0:.0f} s]", flush=True)
    if a.solo_navi or not a.giorni:
        scrivi_navi()
