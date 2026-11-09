"""Colonne AIS in piu' allineate alle sequenze della v3 (stesse sequenze di v4–v9c).

Mette insieme:
  sequenze_mmsi_{training,validation}.npz   MMSI e ora di ogni punto (sequenze_mmsi.py)
  colonne_per_giorno/*.csv.gz               colonne per punto abbinate a (MMSI, ora) (colonne_extra.py)
  navi.csv                                  una riga per nave (colonne_extra.py)

  python esperimenti/sequenze_extra.py

Uscita: dataset_dnmk/dataset_pulito/300s_extra/sequenze_extra_{training,validation}.npz, stesso
ordine delle sequenze di sequences.npz:
  per sequenza (N,):  tipo (codice in TIPI), categoria (codice in CATEGORIE), classe (0 ?, 1 A, 2 B),
                      lunghezza e larghezza (m, NaN se non note), tipi_diversi (tipi dichiarati)
  per punto (N, 32):  stato (codice in vocabolario "stati", -1 vuoto), rot (gradi al minuto come nel
                      file, NaN), prua (gradi, NaN; 511 = non disponibile), pescaggio (m, NaN),
                      destinazione (codice in vocabolario "destinazioni", -1 vuota), abbinato (bool)
e vocabolari.json con i codici.
"""

import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXTRA = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"
VUOTI = {"", "undefined", "unknown", "unknown value", "nan", "none", "not available"}

CATEGORIE = ["sconosciuto", "pesca", "merci", "cisterna", "passeggeri", "diporto", "servizio", "altro"]
CATEGORIA_DI = {
    "Fishing": "pesca", "Cargo": "merci", "Tanker": "cisterna", "Passenger": "passeggeri", "HSC": "passeggeri",
    "Pleasure": "diporto", "Sailing": "diporto",
    "Tug": "servizio", "Towing": "servizio", "Towing long/wide": "servizio", "Pilot": "servizio", "SAR": "servizio",
    "Dredging": "servizio", "Port tender": "servizio", "Law enforcement": "servizio", "Military": "servizio",
    "Anti-pollution": "servizio", "Diving": "servizio", "Medical": "servizio",
}


def vero(s):
    return ~s.str.strip().str.lower().isin(VUOTI)


def codici(s, ok, voc, tipo):
    """Codice di ogni valore vero nel vocabolario voc (che cresce), -1 dove il valore e' vuoto."""
    out = np.full(len(s), -1, tipo)
    out[ok.to_numpy()] = s[ok].map(lambda v: voc.setdefault(v, len(voc))).to_numpy()
    return out


def leggi_colonne():
    """Tutti i giorni in array compatti: chiave (MMSI, ora) e colonne codificate."""
    stati, dest = {}, {}
    parti = []
    for f in sorted(glob.glob(str(EXTRA / "colonne_per_giorno" / "*.csv.gz"))):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        p = {"mmsi": d["MMSI"].astype(np.int64).to_numpy(),
             "ts": pd.to_datetime(d["Timestamp"]).to_numpy().astype("datetime64[s]").astype(np.int64)}
        s = d["Navigational status"].str.strip()
        ok = vero(s)
        p["stato"] = codici(s, ok, stati, np.int16)
        p["rot"] = pd.to_numeric(d["ROT"], errors="coerce").to_numpy(np.float32)
        h = pd.to_numeric(d["Heading"], errors="coerce").to_numpy(np.float32)
        p["prua"] = np.where((h >= 0) & (h < 360), h, np.nan).astype(np.float32)
        dr = pd.to_numeric(d["Draught"], errors="coerce").to_numpy(np.float32)
        p["pescaggio"] = np.where(dr > 0, dr, np.nan).astype(np.float32)
        de = d["Destination"].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
        ok = vero(de)
        p["destinazione"] = codici(de, ok, dest, np.int32)
        parti.append(p)
    col = {k: np.concatenate([p[k] for p in parti]) for k in parti[0]}
    print(f"colonne: {len(col['mmsi']):,} punti da {len(parti)} giorni; {len(stati)} stati, {len(dest):,} destinazioni",
          flush=True)
    return col, stati, dest


def chiave(mmsi, ts, mappa_mmsi, t0):
    i = np.searchsorted(mappa_mmsi, mmsi)
    i = np.clip(i, 0, len(mappa_mmsi) - 1)
    trovato = mappa_mmsi[i] == mmsi
    return np.where(trovato, i.astype(np.int64) * (1 << 31) + (ts - t0), -1)


def main():
    t_inizio = time.time()
    col, stati, dest = leggi_colonne()
    navi = pd.read_csv(EXTRA / "navi.csv")
    tipi = sorted(navi["tipo"].dropna().unique().tolist())
    mappa_mmsi = np.unique(col["mmsi"])
    t0 = int(col["ts"].min()) - 1
    k_col = chiave(col["mmsi"], col["ts"], mappa_mmsi, t0)
    ordine = np.argsort(k_col, kind="stable")
    k_col = k_col[ordine]
    col = {k: v[ordine] for k, v in col.items()}
    n_idx = navi.set_index("MMSI")
    for split in ("training", "validation"):
        z = np.load(EXTRA / f"sequenze_mmsi_{split}.npz")
        mmsi, ts = z["mmsi"], z["ts"]
        N, T = ts.shape
        reale = ts >= 0
        mm = np.repeat(mmsi[:, None], T, 1)
        k = np.where(reale, chiave(mm.ravel(), ts.ravel(), mappa_mmsi, t0).reshape(N, T), -1)
        j = np.clip(np.searchsorted(k_col, k), 0, len(k_col) - 1)
        ab = reale & (k >= 0) & (k_col[j] == k)
        out = {"abbinato": ab}
        for nome, vuoto in (("stato", -1), ("rot", np.nan), ("prua", np.nan), ("pescaggio", np.nan), ("destinazione", -1)):
            v = col[nome][j]
            out[nome] = np.where(ab, v, vuoto).astype(v.dtype)
        r = n_idx.reindex(mmsi)
        tipo = r["tipo"]
        out["tipo"] = np.array([tipi.index(t) if isinstance(t, str) else -1 for t in tipo], np.int16)
        out["categoria"] = np.array([CATEGORIE.index(CATEGORIA_DI.get(t, "altro")) if isinstance(t, str) else 0
                                     for t in tipo], np.int8)
        out["classe"] = r["classe"].map({"Class A": 1, "Class B": 2}).fillna(0).to_numpy(np.int8)
        out["lunghezza"] = r["lunghezza"].to_numpy(np.float32)
        out["larghezza"] = r["larghezza"].to_numpy(np.float32)
        out["tipi_diversi"] = r["tipi_diversi"].fillna(0).to_numpy(np.int8)
        np.savez_compressed(EXTRA / f"sequenze_extra_{split}.npz", **out)
        print(f"\n{split}: {N:,} sequenze, punti veri {reale.sum():,}, abbinati {ab.sum() / reale.sum():.2%}", flush=True)
        print(f"  sequenze con tipo noto {np.mean(out['tipo'] >= 0):.1%}, con lunghezza {np.mean(np.isfinite(out['lunghezza'])):.1%}",
              flush=True)
        print("  punti veri con: stato {:.1%}, ROT {:.1%}, prua {:.1%}, pescaggio {:.1%}, destinazione {:.1%}".format(
            *(np.mean(c[reale]) for c in (out["stato"] >= 0, np.isfinite(out["rot"]), np.isfinite(out["prua"]),
                                          np.isfinite(out["pescaggio"]), out["destinazione"] >= 0))), flush=True)
        cat, n = np.unique(out["categoria"], return_counts=True)
        print("  sequenze per categoria:", {CATEGORIE[c]: f"{x / N:.1%}" for c, x in zip(cat, n)}, flush=True)
    voc = {"categorie": CATEGORIE, "categoria_di": CATEGORIA_DI, "tipi": tipi,
           "stati": sorted(stati, key=stati.get), "destinazioni": sorted(dest, key=dest.get)}
    (EXTRA / "vocabolari.json").write_text(json.dumps(voc, ensure_ascii=False, indent=0))
    print(f"\nfatto in {time.time() - t_inizio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
