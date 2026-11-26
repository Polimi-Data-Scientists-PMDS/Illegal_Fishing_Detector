"""
Dai rilevamenti SAR abbinati alle anomalie MARCS.

Per ogni rilevamento abbinato a un MMSI (abbinamenti.csv di abbina.py):
  1. prende la traccia AIS della nave intorno al passaggio del satellite (dai file di
     prepara_ais.py), da --ore-prima prima a --ore-dopo dopo;
  2. la prepara come i dati del training di MARCS (dataset_dnmk/locale): SOG fra 0 e 50 nodi,
     COG valida, decimazione a 30 s e poi a 300 s. I salti impossibili NON si tolgono:
     li toglie e li segnala MARCS (esito "salto", un'anomalia);
  3. la passa a MARCS (inferenza_locale.rileva_anomalie_traccia), con il modello del repository;
  4. riassume il risultato per rilevamento: anomalie su tutta la traccia ed entro
     --ore-vicino dal passaggio, punto piu' strano, buco AIS piu' lungo a cavallo del passaggio.

Serve l'ambiente di MARCS (TensorFlow): vedi README.md, "Installazione".

Uso (dalla radice del repo):
    venv_marcs/bin/python matching/anomalie_rilevamenti.py \\
        --abbinamenti matching/risultati/20250701/abbinamenti.csv \\
        --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz \\
        --uscita matching/risultati/20250701

Uscite nella cartella --uscita:
  tracce_300s.csv         le tracce passate a MARCS (una per rilevamento, colonna detect_id)
  anomalie_punti.csv      l'uscita di MARCS punto per punto, con detect_id
  anomalie_rilevamenti.csv  abbinamenti.csv con le colonne del riassunto
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "inferenza"))
sys.path.insert(0, os.path.join(REPO, "dataset_dnmk", "locale"))

import clean_ais  # noqa: E402  (stessi filtri del training)

STATI_DEFAULT = ("abbinata",)
COLONNE_MARCS = ["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"]
MIN_PUNTI = 3


# ── tracce ─────────────────────────────────────────────────────────────────────

def finestre(abbinamenti, stati, ore_prima, ore_dopo):
    """Una finestra di tempo per rilevamento abbinato: detect_id, MMSI, tempo_scena, t0, t1."""
    a = abbinamenti[abbinamenti["stato"].isin(stati) & abbinamenti["mmsi"].notna()].copy()
    a["MMSI"] = a["mmsi"].astype(np.int64)
    a["tempo_scena"] = pd.to_datetime(a["tempo_scena"], utc=True).dt.tz_localize(None)
    a["t0"] = a["tempo_scena"] - pd.Timedelta(hours=ore_prima)
    a["t1"] = a["tempo_scena"] + pd.Timedelta(hours=ore_dopo)
    return a[["detect_id", "MMSI", "tempo_scena", "t0", "t1"]].reset_index(drop=True)


def leggi_messaggi(paths, fin, lotto=2_000_000):
    """Messaggi AIS dentro le finestre, con detect_id (una nave in due scene: due tracce)."""
    mmsi = set(fin["MMSI"])
    pezzi = []
    for p in paths:
        for c in pd.read_csv(p, usecols=["timestamp", "mmsi", "lat", "lon", "sog", "cog"],
                             dtype={"mmsi": np.int64}, chunksize=lotto):
            c = c[c["mmsi"].isin(mmsi)]
            if c.empty:
                continue
            c = c.rename(columns={"mmsi": "MMSI", "timestamp": "Timestamp", "lat": "Latitude",
                                  "lon": "Longitude", "sog": "SOG", "cog": "COG"})
            c["Timestamp"] = pd.to_datetime(c["Timestamp"], utc=True).dt.tz_localize(None)
            c = c.merge(fin[["detect_id", "MMSI", "t0", "t1"]], on="MMSI")
            pezzi.append(c[(c["Timestamp"] >= c["t0"]) & (c["Timestamp"] <= c["t1"])].drop(columns=["t0", "t1"]))
    if not pezzi:
        return pd.DataFrame(columns=["detect_id"] + COLONNE_MARCS)
    return pd.concat(pezzi, ignore_index=True)


def decima(df, secondi):
    """Come la pipeline dei dati: per ogni traccia tiene il primo punto e poi un punto ogni
    volta che sono passati almeno `secondi` dall'ultimo tenuto. df ordinato per traccia e ora."""
    chiave = df["detect_id"].to_numpy()
    t = df["Timestamp"].to_numpy().astype("datetime64[s]").astype(np.int64)
    tieni = np.zeros(len(df), dtype=bool)
    ultimo_t, ultima_chiave = None, None
    for i in range(len(df)):
        if chiave[i] != ultima_chiave or t[i] - ultimo_t >= secondi:
            tieni[i] = True
            ultimo_t, ultima_chiave = t[i], chiave[i]
    return df[tieni]


def prepara_tracce(msg):
    """Filtri e decimazioni del training (clean_ais.py + resample.py), salti impossibili esclusi."""
    df = msg.copy()
    df["SOG"] = pd.to_numeric(df["SOG"], errors="coerce").fillna(0.0)
    df["COG"] = pd.to_numeric(df["COG"], errors="coerce")
    df = df[(df["SOG"] >= 0.0) & (df["SOG"] <= clean_ais.SOG_MAX)]
    df = df[df["COG"].notna() & (df["COG"] >= 0.0) & (df["COG"] < clean_ais.COG_NA)]
    df = df[~((df["Latitude"] == 0.0) & (df["Longitude"] == 0.0))]
    df = df.sort_values(["detect_id", "Timestamp"], kind="stable").drop_duplicates(["detect_id", "Timestamp"])
    df = decima(decima(df, clean_ais.INTERVAL), 300)
    return df.reset_index(drop=True)


def buco_ais_al_passaggio(msg, fin):
    """Per ogni rilevamento: il buco piu' lungo fra due messaggi AIS che contiene l'istante del
    passaggio, in minuti (senza messaggi prima o dopo: fino al bordo della finestra)."""
    out = {}
    per_det = dict(tuple(msg.groupby("detect_id")))
    for r in fin.itertuples():
        m = per_det.get(r.detect_id)
        if m is None or m.empty:
            out[r.detect_id] = np.nan
            continue
        t = np.sort(m["Timestamp"].to_numpy())
        ts = np.datetime64(r.tempo_scena)
        prima = t[t <= ts]
        dopo = t[t >= ts]
        a = prima[-1] if len(prima) else np.datetime64(r.t0)
        b = dopo[0] if len(dopo) else np.datetime64(r.t1)
        out[r.detect_id] = round(float((b - a) / np.timedelta64(1, "s")) / 60, 1)
    return out


# ── riassunto ─────────────────────────────────────────────────────────────────

def riassumi(punti, fin, ore_vicino, buchi):
    righe = []
    per_det = dict(tuple(punti.groupby("detect_id"))) if len(punti) else {}
    for r in fin.itertuples():
        p = per_det.get(r.detect_id)
        base = {"detect_id": r.detect_id, "buco_ais_al_passaggio_min": buchi.get(r.detect_id, np.nan)}
        if p is None or p.empty:
            righe.append({**base, "esito_marcs": "traccia_corta"})
            continue
        t = pd.to_datetime(p["Timestamp"])
        vicino = (t - r.tempo_scena).abs() <= pd.Timedelta(hours=ore_vicino)
        valutati = p["esito_finestra"] == "ok"
        margine = (p["punteggio"] - p["soglia"]).where(valutati)
        k = margine.idxmin() if margine.notna().any() else None
        righe.append({
            **base,
            "esito_marcs": "valutata" if valutati.any() else "non_valutata",
            "punti_traccia": len(p),
            "punti_valutati": int(valutati.sum()),
            "punti_ormeggiata": int((p["esito_finestra"] == "ormeggiata").sum()),
            "anomalie_traccia": int(p["anomalia"].sum()),
            "anomalie_vicino_passaggio": int((p["anomalia"] & vicino).sum()),
            "fuori_rotta": int(p["fuori_rotta"].sum()),
            "salti_impossibili": int(p["salto_impossibile"].sum()),
            "buchi_segnale": int(p["buco_segnale"].sum()),
            "punto_piu_strano": str(p.loc[k, "Timestamp"]) if k is not None else "",
            "punteggio_meno_soglia_min": round(float(margine.min()), 3) if k is not None else np.nan,
        })
    return pd.DataFrame(righe)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Anomalie MARCS per i rilevamenti SAR abbinati all'AIS.")
    ap.add_argument("--abbinamenti", required=True, help="abbinamenti.csv di abbina.py")
    ap.add_argument("--ais", required=True, nargs="+", help="AIS di prepara_ais.py (.csv.gz)")
    ap.add_argument("--uscita", required=True)
    ap.add_argument("--stati", nargs="+", default=list(STATI_DEFAULT),
                    help="stati dell'abbinamento da valutare (default: abbinata; aggiungere ambigua se si vuole)")
    ap.add_argument("--ore-prima", type=float, default=3.0, help="traccia prima del passaggio (default 3 h)")
    ap.add_argument("--ore-dopo", type=float, default=3.0, help="traccia dopo il passaggio (default 3 h)")
    ap.add_argument("--ore-vicino", type=float, default=1.0,
                    help="anomalie 'vicino al passaggio' entro questo tempo (default 1 h)")
    ap.add_argument("--modello", default="300s")
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--max-rilevamenti", type=int, default=None, help="solo i primi N (prove)")
    a = ap.parse_args(argv)

    import inferenza_locale as inf  # TensorFlow: solo qui, cosi' --help e' immediato
    inf.tf.get_logger().setLevel("ERROR")
    warnings.filterwarnings("ignore", category=UserWarning, module="keras")

    abbinamenti = pd.read_csv(a.abbinamenti, dtype={"mmsi": "string", "detect_id": "string"})
    fin = finestre(abbinamenti, a.stati, a.ore_prima, a.ore_dopo)
    if a.max_rilevamenti:
        fin = fin.head(a.max_rilevamenti)
    print(f"{len(fin)} rilevamenti da valutare (stati {a.stati})")
    t0 = time.time()
    msg = leggi_messaggi(a.ais, fin)
    tracce = prepara_tracce(msg)
    buchi = buco_ais_al_passaggio(msg, fin)
    os.makedirs(a.uscita, exist_ok=True)
    tracce.to_csv(os.path.join(a.uscita, "tracce_300s.csv"), index=False)
    print(f"tracce: {len(msg):,} messaggi -> {len(tracce):,} punti a 300 s ({time.time() - t0:.0f} s)")

    cartella = os.path.join(REPO, "training", "checkpoints", a.modello)
    model, conf, stats = inf.carica_modello(cartella)
    soglie = inf.soglie_del_modello(model, conf, stats, cartella)
    risultati = []
    gruppi = list(tracce.groupby("detect_id", sort=False))
    for k, (det, tr) in enumerate(gruppi, 1):
        if len(tr) < MIN_PUNTI:
            continue
        inf.tf.random.set_seed(a.seme)
        r = inf.rileva_anomalie_traccia(tr[COLONNE_MARCS], model, conf, stats, soglie)
        r.insert(0, "detect_id", det)
        risultati.append(r)
        if k % 25 == 0 or k == len(gruppi):
            print(f"  [{k}/{len(gruppi)}] {time.time() - t0:.0f} s", flush=True)
    punti = pd.concat(risultati, ignore_index=True) if risultati else pd.DataFrame(columns=["detect_id"])
    punti.to_csv(os.path.join(a.uscita, "anomalie_punti.csv"), index=False)

    riassunto = riassumi(punti, fin, a.ore_vicino, buchi)
    out = abbinamenti.merge(riassunto, on="detect_id", how="left")
    out.to_csv(os.path.join(a.uscita, "anomalie_rilevamenti.csv"), index=False)
    valutate = riassunto[riassunto["esito_marcs"] == "valutata"]
    print(f"-> {a.uscita}: {len(valutate)} tracce valutate, "
          f"{int((valutate['anomalie_traccia'] > 0).sum())} con almeno un'anomalia, "
          f"{int((valutate['anomalie_vicino_passaggio'] > 0).sum())} con anomalie entro {a.ore_vicino:g} h "
          f"dal passaggio ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
