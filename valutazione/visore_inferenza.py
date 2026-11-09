"""MARCS — visore dell'inferenza: pagina HTML con tracce vere della Danimarca, le previsioni del
modello rispetto alla strada vera e il rilevamento anomalie, anche con anomalie inserite.

Lo script fa girare i modelli una volta e scrive tutto dentro valutazione/visore/visore_inferenza.html,
che si apre con un doppio clic (internet serve solo per la mappa: Leaflet e le tessere della mappa).
La pagina e' fatta da valutazione/visore/modello_pagina.html, con i dati al posto del segnaposto
della riga "const D = ..." (le previsioni in base64, interi a 16 bit, per tenere il file leggero).

Dati: tracce delle navi degli ultimi 2 blocchi di validazione (novembre 2024 e gennaio 2025), mai
viste in training; le soglie vengono dai primi 4 blocchi, come in test_anomalie.py, ma con il metodo
delle finestre scorrevoli (passi con almeno STORIA_MIN_SOGLIE punti di storia, come
soglie_da_validazione); per i modelli con dN/dE anche la soglia del punteggio a orizzonte
(soglia_orizzonte, dalle stesse sequenze). Una traccia = un pezzo fra due buchi di piu' di un'ora, al massimo 24 h,
una sola per nave: 3 su 5 di navi veloci (SOG mediana >= 6 nodi), 2 su 5 di navi lente (1-6 nodi:
pescherecci, manovre).

Per ogni traccia e ogni modello:
  - rilevamento come in inferenza_locale.rileva_anomalie_traccia (finestre scorrevoli, soglie per
    cella, a contrario, punto estremo, fuori rotta con il punteggio a orizzonte, buchi nel segnale,
    salti impossibili);
  - da un punto ogni PASSO_ORIGINI (con almeno 15 punti di storia): previsione delle 2 ore dopo
    (24 passi) leggendo prima la storia (31 punti, o gli ultimi 16 a inizio traccia), con la
    traiettoria centrale (previsione_centrale) e N_VENTAGLIO delle 16 traiettorie estratte;
  - errori a 30 min, 1 h e 2 h della traiettoria centrale e della regola "va dritta" (SOG e COG del
    punto di partenza), alla stessa ora della traccia vera.
Test: la stessa traccia con un'anomalia inserita a meta' (test_anomalie.inserisci): salto di 3 km a
nord, velocita' falsa (+10 nodi), giri lenti (raggio 500 m a 3 nodi), virata di 90 gradi; la
traccia continua per 3 ore dopo l'inizio dell'anomalia.

Uso:
    python valutazione/visore_inferenza.py                                  # v9c 36 e v5, 20 tracce
    python valutazione/visore_inferenza.py --modelli 300s_v5:best --tracce 10
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, haversine_m, sequenze_grezze  # noqa: E402
from test_anomalie import inserisci  # noqa: E402

QUI = REPO / "valutazione" / "visore"
COLONNE = ["Timestamp", "MMSI", "Latitude", "Longitude", "SOG", "COG"]
TEST = ["nessuna", "salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
N_FUTURO = 24            # passi previsti (2 h a 300 s)
N_VENTAGLIO = 6          # traiettorie estratte mostrate oltre a quella centrale
PASSO_ORIGINI = 2        # previsione da un punto ogni tanti
STORIA_CORTA = 16        # a inizio traccia la previsione legge gli ultimi 16 punti
MIN_PUNTI, MAX_PUNTI = 120, 288
PRIMA_ANOMALIA, DOPO_ANOMALIA = 6, 36   # previsioni da 6 punti prima; traccia tenuta 3 h dopo l'inizio
ORIZZONTI_S = [1800, 3600, 7200]
NODO_MS = 0.514444
SCALA = 1e4              # previsioni in decimillesimi di grado rispetto al punto di partenza (circa 10 m)


def scegli_tracce(til, files, n, rng):
    """Una traccia per nave (il pezzo piu' lungo fra due buchi), 3/5 veloci e 2/5 lente."""
    max_dt = til.MAX_DELTA_T_SECONDS
    migliori = {}
    for f in files:
        d = pd.read_csv(f, usecols=COLONNE, parse_dates=["Timestamp"])
        for mmsi, g in d.groupby("MMSI", sort=False):
            g = g.sort_values("Timestamp").drop_duplicates("Timestamp").reset_index(drop=True)
            dt = g["Timestamp"].diff().dt.total_seconds().fillna(0.0).to_numpy()
            tagli = [0] + np.flatnonzero(dt > max_dt).tolist() + [len(g)]
            for a, b in zip(tagli[:-1], tagli[1:]):
                if b - a < MIN_PUNTI:
                    continue
                t = g.iloc[a:min(b, a + MAX_PUNTI)].reset_index(drop=True)
                if til.maschera_punti_impossibili(t).any():
                    continue
                sog = np.median(t["SOG"].to_numpy(dtype=float))
                if sog < 1.0:
                    continue
                if mmsi not in migliori or len(t) > len(migliori[mmsi][0]):
                    migliori[mmsi] = (t, sog, Path(f).stem[6:16])
    veloci = [v for v in migliori.values() if v[1] >= 6.0]
    lente = [v for v in migliori.values() if v[1] < 6.0]
    n_l = (2 * n) // 5

    def pesca(lista, k):
        return [lista[i] for i in np.sort(rng.choice(len(lista), min(k, len(lista)), replace=False))]

    print(f"[DATI] tracce possibili: {len(veloci)} veloci, {len(lente)} lente")
    return pesca(veloci, n - n_l) + pesca(lente, n_l)


def soglie_scorrevoli(inf, til, model, conf, stats, raw8, mask, campioni):
    """Soglie per cella con il metodo di soglie_da_validazione (passi con storia >= STORIA_MIN_SOGLIE) e,
    se il modello ha le feature che servono, la soglia del punteggio a orizzonte (soglie["orizzonte"])."""
    fo8, fo = til.FEATURE_ORDER, list(conf["feature_order"])
    idx = [fo8.index(f) for f in fo]
    x = inf.normalize_sequences(raw8[..., idx], stats, fo)
    out = inf.punteggi_a_lotti(model, x, mask, campioni)
    v = mask[:, 1:] > 0
    v[:, :inf.STORIA_MIN_SOGLIE - 1] = False
    soglie = inf.calcola_soglie(out["elbo"][v], raw8[:, 1:, fo8.index("Latitude")][v],
                                raw8[:, 1:, fo8.index("Longitude")][v])
    soglie["scorrevole"] = True
    soglie["storia_min"] = int(inf.STORIA_MIN_SOGLIE)
    if inf.ORIZZONTE_MINUTI is not None and all(f in fo for f in inf.FEATURE_ORIZZONTE):
        soglie["orizzonte"] = inf.soglia_orizzonte(model, conf, stats, x, mask)
    return soglie


def stato_punti(det, n, righe):
    """Una lettera per punto: x salto impossibile, e estremo, f fuori rotta (punteggio a orizzonte),
    a anomalia (a contrario), b buco nel segnale (punto estremo dopo piu' di BUCO_SEGNALE_S secondi
    senza ping: segnalato, non e' un'anomalia), s sospetto, o normale, m finestra ormeggiata,
    - non giudicato (inizio traccia o dopo un buco). Se un punto e' piu' cose vale la prima."""
    st = np.array(["-"] * n)
    for k, r in enumerate(det.itertuples()):
        i = righe[k]
        buco = bool(getattr(r, "buco_segnale", False))
        if r.salto_impossibile:
            st[i] = "x"
        elif r.estremo and not buco:
            st[i] = "e"
        elif getattr(r, "fuori_rotta", False):
            st[i] = "f"
        elif r.anomalia:
            st[i] = "a"
        elif buco:
            st[i] = "b"
        elif r.sospetto:
            st[i] = "s"
        elif r.esito_finestra == "ormeggiata":
            st[i] = "m"
        elif np.isfinite(r.punteggio) and r.storia > 3:
            st[i] = "o"
    return "".join(st)


def errori(ts, lat, lon, gap_ok, i, plat, plon, ptempi, sog, cog):
    """Errori (m) a 30 min, 1 h, 2 h dal punto i: traiettoria centrale e regola "va dritta"."""
    out = []
    fine = i
    while fine + 1 < len(ts) and gap_ok[fine + 1]:
        fine += 1
    tm = np.concatenate([[0.0], ptempi])
    la_m = np.concatenate([[lat[i]], plat])
    lo_m = np.concatenate([[lon[i]], plon])
    em, er = [], []
    for tau in ORIZZONTI_S:
        t = ts[i] + tau
        if t > ts[fine] or tau > tm[-1]:
            em.append(None); er.append(None)
            continue
        la_v = np.interp(t, ts[i:fine + 1], lat[i:fine + 1])
        lo_v = np.interp(t, ts[i:fine + 1], lon[i:fine + 1])
        em.append(int(round(float(haversine_m(la_v, lo_v, np.interp(tau, tm, la_m), np.interp(tau, tm, lo_m))))))
        d = max(sog, 0.0) * NODO_MS * tau
        h = np.radians(cog)
        la_r = lat[i] + np.degrees(d * np.cos(h) / 6371000.0)
        lo_r = lon[i] + np.degrees(d * np.sin(h) / (6371000.0 * np.cos(np.radians(lat[i]))))
        er.append(int(round(float(haversine_m(la_v, lo_v, la_r, lo_r)))))
    return em + er


def gira_modello(inf, til, model, conf, stats, soglie, scenari, campioni, lotto):
    fo = list(conf["feature_order"])
    T = conf["seq_len"]
    idt = fo.index("delta_t")
    da_prima = [fo.index(f) for f in inf.FEATURES_FROM_PREVIOUS if f in fo]
    proietta = inf.funzioni_inferenza(model, campioni)["proietta"]
    risultati = []
    richieste = {T: [], STORIA_CORTA: []}          # n_storia -> (scenario, riga, x normalizzata, ultimo raw)
    for s, sc in enumerate(scenari):
        df = sc["df"]
        n = len(df)
        det = inf.rileva_anomalie_traccia(df, model, conf, stats, soglie, campioni=campioni)
        righe = np.searchsorted(df["Timestamp"].to_numpy(), det["Timestamp"].to_numpy())
        punt = np.full(n, np.nan)
        sogl = np.full(n, np.nan)
        orizz = np.full(n, np.nan)
        punt[righe] = det["punteggio"].to_numpy()
        sogl[righe] = det["soglia"].to_numpy()
        orizz[righe] = det["punteggio_orizzonte"].to_numpy(dtype=float)
        tondo = lambda a: [None if not np.isfinite(v) else round(float(v), 1) for v in a]   # noqa: E731
        risultati.append({"punt": tondo(punt), "soglia": tondo(sogl), "orizz": tondo(orizz),
                          "stato": stato_punti(det, n, righe), "orig": [], "pla": [], "plo": [],
                          "pt": [], "vla": [], "vlo": [], "err": []})
        fin = inf.finestre_scorrevoli(df, conf, stats)
        riga_df = np.searchsorted(df["Timestamp"].to_numpy(), fin["df"]["Timestamp"].to_numpy())
        lo_i = 0 if sc["i0"] is None else sc["i0"] - PRIMA_ANOMALIA
        for k in range(len(fin["punto"])):
            r, st = int(riga_df[fin["punto"][k]]), int(fin["storia"][k])
            if fin["esiti"][k] != "ok" or st < STORIA_CORTA - 1 or r < lo_i or r % PASSO_ORIGINI or r >= n - 1:
                continue
            ultimo = fin["raw"][k, st]
            if st == T - 1:
                richieste[T].append((s, r, fin["x"][k], ultimo))
            else:
                raw = fin["raw"][k, st - STORIA_CORTA + 1:st + 1].copy()
                raw[0, da_prima] = 0.0
                richieste[STORIA_CORTA].append((s, r, inf.normalize_sequences(raw[None], stats, fo)[0], ultimo))
    for n_storia, lista in richieste.items():
        for a in range(0, len(lista), lotto):
            parte = lista[a:a + lotto]
            x = np.stack([p[2] for p in parte]).astype(np.float32)
            ult = np.stack([p[3] for p in parte]).astype(np.float64)
            fut = inf.denormalizza(np.asarray(proietta(x, n_storia, N_FUTURO, True, True)), stats, fo)  # (K, B, n, D)
            la, lo, j = inf.previsione_centrale(ult, fut, fo)
            ventaglio = [inf.posizioni_previste(ult, fut[k], fo) for k in range(N_VENTAGLIO)]
            tempi = np.cumsum(np.maximum(np.take_along_axis(fut[..., idt], j[None], 0)[0], 1.0), 1)
            for b, (s, r, _, _) in enumerate(parte):
                sc, ris = scenari[s], risultati[s]
                lat0, lon0 = sc["lat"][r], sc["lon"][r]
                ris["orig"].append(r)
                ris["pla"].append(np.round((la[b] - lat0) * SCALA).astype(int).tolist())
                ris["plo"].append(np.round((lo[b] - lon0) * SCALA).astype(int).tolist())
                ris["pt"].append(np.round(tempi[b] / 10.0).astype(int).tolist())     # ora prevista, in decine di secondi
                ris["vla"].append([np.round((v[0][b] - lat0) * SCALA).astype(int).tolist() for v in ventaglio])
                ris["vlo"].append([np.round((v[1][b] - lon0) * SCALA).astype(int).tolist() for v in ventaglio])
                ris["err"].append(errori(sc["ts"], sc["lat"], sc["lon"], sc["gap_ok"], r, la[b], lo[b], tempi[b],
                                         sc["sog"][r], sc["cog"][r]))
    for ris in risultati:                         # origini in ordine; le previsioni in base64 (int16)
        o = np.argsort(ris["orig"], kind="stable")
        for c in ("orig", "pla", "plo", "pt", "vla", "vlo", "err"):
            ris[c] = [ris[c][i] for i in o]
        for c in ("pla", "plo", "pt", "vla", "vlo"):
            a = np.clip(np.asarray(ris[c], dtype=np.int64), -32767, 32767).astype("<i2")
            ris[c] = base64.b64encode(a.tobytes()).decode("ascii")
    return risultati


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelli", nargs="+", default=["300s_v9c_36:best", "300s_v5:best"])
    ap.add_argument("--tracce", type=int, default=20)
    ap.add_argument("--blocchi-soglie", type=int, default=4)
    ap.add_argument("--max-soglie", type=int, default=6000, help="sequenze di calibrazione per le soglie")
    ap.add_argument("--campioni", type=int, default=16)
    ap.add_argument("--lotto", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(QUI / "visore_inferenza.html"))
    args = ap.parse_args()
    t0 = time.time()
    import train_in_locale as til
    import inferenza_locale as inf
    til.tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    T, max_dt = til.cfg.seq_len, til.MAX_DELTA_T_SECONDS

    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    tracce = scegli_tracce(til, files[args.blocchi_soglie:], args.tracce, rng)
    raw8, mask, blocco = sequenze_grezze(til, files, REPO / "valutazione" / "risultati" / "300s", T, max_dt)
    mask = mask.astype(np.float32)
    cal = np.flatnonzero((blocco < args.blocchi_soglie) & ~gruppi_sequenze(til, raw8, mask)["ormeggiate"])
    cal = np.sort(rng.choice(cal, min(args.max_soglie, len(cal)), replace=False))
    print(f"[DATI] {len(tracce)} tracce, soglie da {len(cal)} sequenze; {time.time() - t0:.0f} s", flush=True)

    scenari, dati_tracce = [], []
    for it, (t, sog_med, giorno) in enumerate(tracce):
        n = len(t)
        i0 = max(40, n // 2)
        voce = {"mmsi": int(t["MMSI"].iloc[0]), "giorno": giorno, "inizio": str(t["Timestamp"].iloc[0]),
                "ore": round((t["Timestamp"].iloc[-1] - t["Timestamp"].iloc[0]).total_seconds() / 3600, 1),
                "sog_mediana": round(float(sog_med), 1), "tipo": "veloce" if sog_med >= 6 else "lenta",
                "scenari": {}}
        for tipo in TEST:
            if tipo == "nessuna":
                df, a0 = t.copy(), None
            else:
                df, a0 = inserisci(t.iloc[:i0 + DOPO_ANOMALIA].reset_index(drop=True), tipo, i0), i0
            ts = (df["Timestamp"] - t["Timestamp"].iloc[0]).dt.total_seconds().to_numpy()
            dt = np.diff(ts, prepend=ts[0])
            sc = {"df": df, "i0": a0, "ts": ts, "gap_ok": dt <= max_dt,
                  "lat": df["Latitude"].to_numpy(float), "lon": df["Longitude"].to_numpy(float),
                  "sog": df["SOG"].to_numpy(float), "cog": df["COG"].to_numpy(float), "traccia": it, "tipo": tipo}
            scenari.append(sc)
            voce["scenari"][tipo] = {"i0": a0, "t": [int(round(v)) for v in ts],
                                     "lat": np.round(sc["lat"], 5).tolist(), "lon": np.round(sc["lon"], 5).tolist(),
                                     "sog": np.round(sc["sog"], 1).tolist(), "cog": np.round(sc["cog"]).astype(int).tolist(),
                                     "modelli": {}}
        dati_tracce.append(voce)

    nomi, orizzonte = [], {}
    for spec in args.modelli:
        cartella, pesi = spec.split(":")
        tm = time.time()
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        soglie = soglie_scorrevoli(inf, til, model, conf, stats, raw8[cal], mask[cal], args.campioni)
        so = soglie.get("orizzonte")
        print(f"  {spec}: soglie in {time.time() - tm:.0f} s (globale {soglie['globale']:.1f}, "
              f"estrema {soglie['estrema']:.1f}, {len(soglie['celle'])} celle"
              + (f", orizzonte {so['soglia']:.1f} da {so['n_punti']} punti" if so else ", senza orizzonte") + ")",
              flush=True)
        ris = gira_modello(inf, til, model, conf, stats, soglie, scenari, args.campioni, args.lotto)
        for sc, r in zip(scenari, ris):
            dati_tracce[sc["traccia"]]["scenari"][sc["tipo"]]["modelli"][cartella] = r
        nomi.append(cartella)
        orizzonte[cartella] = None if so is None else {"soglia": round(so["soglia"], 1), "minuti": so["minuti"],
                                                       "sog_cancello": so["sog_cancello"]}
        print(f"  {spec}: fatto in {time.time() - tm:.0f} s", flush=True)

    dati = {"modelli": nomi, "pesi": {s.split(":")[0]: s.split(":")[1] for s in args.modelli},
            "test": TEST, "scala": SCALA, "orizzonti_s": ORIZZONTI_S, "n_futuro": N_FUTURO,
            "n_ventaglio": N_VENTAGLIO, "orizzonte": orizzonte,
            "buco_s": inf.BUCO_SEGNALE_S,
            "creato": time.strftime("%Y-%m-%d %H:%M"), "tracce": dati_tracce}
    pagina = (QUI / "modello_pagina.html").read_text(encoding="utf-8")
    testo = json.dumps(dati, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    Path(args.out).write_text(pagina.replace("const D = __DATI__;", f"const D = {testo};"), encoding="utf-8")
    print(f"fatto in {time.time() - t0:.0f} s -> {args.out} ({Path(args.out).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
