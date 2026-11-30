"""
Previsioni MARCS (VRNN) per le tracce dei rilevamenti SAR abbinati all'AIS.

anomalie_rilevamenti.py salva solo i punteggi punto per punto. Questo script prende le stesse
tracce (tracce_300s.csv, una per rilevamento) e le fa girare nel modello come il visore
(visore/crea_visore.py, gira_modello): da un punto ogni 2 la previsione delle 2 ore dopo, con la
traiettoria centrale, 6 traiettorie del ventaglio e gli errori a 30 min / 1 h / 2 h contro la
regola "va dritta". Su alcune tracce aggiunge i test del visore: la stessa traccia con un'anomalia
inserita a meta' (salto 3 km, velocita' falsa, giri lenti, virata di 90 gradi).

L'uscita e' un JSON nel formato del visore (stesse chiavi di `const D` in visore_inferenza.html),
con in piu' "detect_id" in ogni traccia: demo_ui/prepara_dati_demo.py --previsioni lo usa per
collegare le previsioni ai rilevamenti.

Serve l'ambiente di MARCS (TensorFlow): vedi README.md, "Installazione".

Uso (dalla radice del repo):
    venv_marcs/bin/python matching/previsioni_rilevamenti.py \\
        --tracce matching/risultati/20250701/tracce_300s.csv \\
        --uscita matching/risultati/20250701/previsioni_marcs.json
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "visore"))

MIN_PUNTI = 24          # almeno 2 h di traccia a 300 s: la previsione parte con 16 punti di storia
SOG_MIN_TEST = 3.0      # i test si inseriscono su navi in moto (mediana SOG in nodi)


def scenario(cv, df, tipo, i0, t_base):
    """Uno scenario come in crea_visore.main: dati per il modello e voce per la pagina."""
    ts = (df["Timestamp"] - t_base).dt.total_seconds().to_numpy()
    dt = np.diff(ts, prepend=ts[0])
    sc = {"df": df, "i0": i0, "ts": ts, "gap_ok": dt <= cv.til.MAX_DELTA_T_SECONDS,
          "lat": df["Latitude"].to_numpy(float), "lon": df["Longitude"].to_numpy(float),
          "sog": df["SOG"].to_numpy(float), "cog": df["COG"].to_numpy(float), "tipo": tipo}
    voce = {"i0": i0, "t": [int(round(v)) for v in ts],
            "lat": np.round(sc["lat"], 5).tolist(), "lon": np.round(sc["lon"], 5).tolist(),
            "sog": np.round(sc["sog"], 1).tolist(), "cog": np.round(sc["cog"]).astype(int).tolist(),
            "modelli": {}}
    return sc, voce


def scegli_test(tracce, n):
    """Le n tracce piu' lunghe di navi in moto, senza salti impossibili: li' l'anomalia inserita si vede."""
    adatte = []
    for det, t in tracce:
        sog = float(np.median(t["SOG"].to_numpy(dtype=float)))
        if sog >= SOG_MIN_TEST:
            adatte.append((len(t), sog, det))
    adatte.sort(reverse=True)
    return {det for _, _, det in adatte[:n]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Previsioni MARCS per i rilevamenti SAR abbinati.")
    ap.add_argument("--tracce", required=True, help="tracce_300s.csv di anomalie_rilevamenti.py")
    ap.add_argument("--uscita", required=True, help="file JSON da scrivere")
    ap.add_argument("--modello", default="300s", help="cartella in training/checkpoints[:pesi]")
    ap.add_argument("--campioni", type=int, default=16, help="campioni del latente (almeno 6)")
    ap.add_argument("--lotto", type=int, default=128)
    ap.add_argument("--test", type=int, default=10,
                    help="su quante tracce inserire le anomalie di prova (default 10, 0 = nessuna)")
    ap.add_argument("--seme", type=int, default=0)
    ap.add_argument("--max-rilevamenti", type=int, default=None, help="solo i primi N (prove)")
    a = ap.parse_args(argv)

    import crea_visore as cv  # TensorFlow: solo qui, cosi' --help e' immediato
    cv.inf.tf.get_logger().setLevel("ERROR")
    warnings.filterwarnings("ignore", category=UserWarning, module="keras")
    if a.campioni < cv.N_VENTAGLIO:
        ap.error(f"--campioni almeno {cv.N_VENTAGLIO}")

    t0 = time.time()
    df = pd.read_csv(a.tracce, parse_dates=["Timestamp"], dtype={"detect_id": "string"})
    tracce = []
    for det, t in df.groupby("detect_id", sort=False):
        t = t.sort_values("Timestamp").drop_duplicates("Timestamp").reset_index(drop=True)
        if len(t) >= MIN_PUNTI:
            tracce.append((str(det), t[cv.COLONNE]))
    if a.max_rilevamenti:
        tracce = tracce[:a.max_rilevamenti]
    con_test = scegli_test(tracce, a.test)
    print(f"{len(tracce)} tracce con almeno {MIN_PUNTI} punti, {len(con_test)} con i test")

    scenari, voci = [], []
    for k, (det, t) in enumerate(tracce):
        sog_med = float(np.median(t["SOG"].to_numpy(dtype=float)))
        t_base = t["Timestamp"].iloc[0]
        voce = {"detect_id": det, "mmsi": int(t["MMSI"].iloc[0]), "giorno": str(t_base.date()),
                "inizio": str(t_base),
                "ore": round((t["Timestamp"].iloc[-1] - t_base).total_seconds() / 3600, 1),
                "sog_mediana": round(sog_med, 1), "tipo": "veloce" if sog_med >= 6 else "lenta",
                "scenari": {}}
        tipi = cv.TEST if det in con_test else ["nessuna"]
        i0 = len(t) // 2
        for tipo in tipi:
            if tipo == "nessuna":
                d, a0 = t.copy(), None
            else:
                d, a0 = cv.inserisci(t.iloc[:i0 + cv.DOPO_ANOMALIA].reset_index(drop=True), tipo, i0), i0
            sc, v = scenario(cv, d, tipo, a0, t_base)
            sc["traccia"] = k
            scenari.append(sc)
            voce["scenari"][tipo] = v
        voci.append(voce)

    nome, pesi = (a.modello.split(":") + ["best"])[:2]
    cartella = cv.cartella_modello(nome)
    model, conf, stats = cv.inf.carica_modello(str(cartella), pesi)
    soglie = cv.inf.soglie_del_modello(model, conf, stats, str(cartella), pesi)
    so = soglie.get("orizzonte")
    cv.til.tf.random.set_seed(a.seme)
    print(f"modello {nome}:{pesi} caricato, {len(scenari)} scenari da far girare ({time.time() - t0:.0f} s)", flush=True)
    ris = cv.gira_modello(cv.inf, cv.til, model, conf, stats, soglie, scenari, a.campioni, a.lotto)
    for sc, r in zip(scenari, ris):
        voci[sc["traccia"]]["scenari"][sc["tipo"]]["modelli"][nome] = r

    dati = {"modelli": [nome], "pesi": {nome: pesi},
            "test": cv.TEST, "scala": cv.SCALA, "orizzonti_s": cv.ORIZZONTI_S, "n_futuro": cv.N_FUTURO,
            "n_ventaglio": cv.N_VENTAGLIO,
            "orizzonte": {nome: None if so is None else {"soglia": round(so["soglia"], 1), "minuti": so["minuti"],
                                                        "sog_cancello": so["sog_cancello"]}},
            "buco_s": cv.inf.BUCO_SEGNALE_S,
            "creato": time.strftime("%Y-%m-%d %H:%M"), "tracce": voci}
    os.makedirs(os.path.dirname(os.path.abspath(a.uscita)), exist_ok=True)
    with open(a.uscita, "w", encoding="utf-8") as f:
        json.dump(dati, f, separators=(",", ":"), ensure_ascii=False)
    n_prev = sum(1 for r in ris if r["orig"])
    print(f"-> {a.uscita} ({os.path.getsize(a.uscita) / 1e6:.1f} MB): {len(voci)} tracce, "
          f"{n_prev}/{len(ris)} scenari con previsioni ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
