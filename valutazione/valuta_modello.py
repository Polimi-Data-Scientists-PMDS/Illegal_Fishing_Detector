"""MARCS — valutazione del modello: anomalie inserite ed errori di previsione.

    python valutazione/valuta_modello.py                       # il modello del repository (training/checkpoints/300s)
    python valutazione/valuta_modello.py --modello 300s_nuovo  # un modello allenato da te
    python valutazione/valuta_modello.py --semi 0              # prova piu' veloce (un quarto delle sequenze)

Due misure, sempre sugli stessi dati, per confrontare modelli diversi.

1. Rilevamento di anomalie inserite. Dati: i blocchi di validazione (navi mai viste in training,
   dataset_dnmk/dataset_pulito/<cadenza>s/validation). Per ogni seme (--semi, default 0 1 2 3) si estraggono,
   sempre uguali per lo stesso seme:
     - 20000 sequenze dei primi 4 blocchi per le soglie (calibrazione);
     - 1000 sequenze piene (32 punti) di navi in movimento degli altri 2 blocchi, in cui dal punto 16 si
       inserisce un'anomalia:
         salto               la traccia si sposta di colpo 3 km a nord e continua da li';
         velocita_incoerente la SOG dichiarata sale di 10 nodi, le posizioni restano vere;
         giri_lenti          invece di proseguire la nave gira in tondo (raggio 500 m, 3 nodi), con
                             posizioni, SOG e COG coerenti fra loro;
         deviazione_90       la nave vira di 90 gradi e prosegue alla sua velocita' (manovra plausibile:
                             misura quanto il rilevatore e' sensibile);
     - 2000 sequenze non ormeggiate degli altri 2 blocchi per i falsi allarmi;
     - 1000 sequenze piene in movimento dei primi 4 blocchi per scegliere epsilon dell'a contrario.
   Ogni sequenza, toccata o no, fa lo stesso percorso dei dati veri: DataFrame -> window_to_raw_sequence.
   Il rilevatore e' quello di inferenza/inferenza_locale.py (rileva_anomalie_traccia), applicato a tante
   sequenze insieme. Un punto e' anomalo se:
     a. a contrario: tanti punti sospetti vicini (sospetto = punteggio ELBO del passo sotto il 10% dei
        punteggi normali della sua cella; i punti con la nave quasi ferma non contano). epsilon e' il piu'
        sensibile della griglia con al massimo 1% di falsi allarmi sulle sequenze di calibrazione in
        movimento;
     b. punto estremo: punteggio sotto lo 0,1% di tutti i punteggi di calibrazione, e il punto non arriva
        dopo un buco nel segnale di piu' di 900 s;
     c. fuori rotta: la nave e' lontana da dove il modello la aspettava 30 minuti prima (punteggio a
        orizzonte sotto lo 0,05% dei punteggi di calibrazione), e allora andava ad almeno 2 nodi. Conta
        solo dove a. e il punto estremo (anche dopo un buco) non segnalano gia' il punto.
   Anomalia presa: sequenza con l'anomalia con almeno un punto anomalo dal punto 16 in poi. Falso allarme:
   sequenza normale con almeno un punto anomalo (divise in "in movimento" e "lente", velocita' massima sotto
   2 nodi). In piu' gli allarmi dal punto 16 sulle stesse sequenze delle anomalie senza l'anomalia: quanto
   delle anomalie "prese" si prenderebbe comunque. I risultati sommano i semi.
   Differenze dal rilevamento sulle tracce (inferenza_locale): finestre di 32 punti invece di quelle
   scorrevoli, soglie calcolate qui sulle sequenze di calibrazione, 8 campioni del latente e 8 traiettorie
   (--campioni, --traiettorie) invece di 16.

2. Errori di previsione: la stessa misura che il training stampa a ogni epoca (allenamento.errori_previsione),
   ma su tutte le sequenze di validazione. Partenza al punto 19 (storia di 20 punti), 12 passi (1 ora a
   300 s), latente medio, ore vere dei ping, solo le finestre in navigazione (SOG >= 2 nodi alla partenza e
   mediana >= 2 dopo); accanto la regola "va dritta alla stessa velocita'". Sequenze: sequences_validation.npz
   nella cartella del modello (o --sequenze).

Il seme di TensorFlow (--seme-tf, default 0) si fissa dopo aver caricato il modello, che si ricarica per ogni
seme: rifacendo lo stesso comando i numeri escono uguali, e un seme da solo da' gli stessi numeri che dentro
a una valutazione con piu' semi.

Uscita: valutazione/risultati/valutazione_<cartella>_<pesi>.json e le tabelle a schermo. Con --punteggi
CARTELLA si salvano anche i punteggi di ogni seme (.npz). Le sequenze dei blocchi si costruiscono la prima
volta (qualche minuto) e restano in cache in valutazione/risultati/cache (fuori da git). Tempo sul Mac con
CPU: qualche minuto per seme e qualche minuto per gli errori.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "inferenza"))
import inferenza_locale as inf  # noqa: E402
from allenamento import Allenatore, errori_previsione  # noqa: E402
from dati import (  # noqa: E402
    EARTH_RADIUS_M, FEATURE_ORDER, MAX_DELTA_T_SECONDS, NODO_MS, V_MAX_IMPLICITA_NODI, build_sequences_from_csvs,
    is_moored, window_to_raw_sequence,
)

tf = inf.tf

CHECKPOINT_BASE = REPO / "training" / "checkpoints"
DATASET_BASE = REPO / "dataset_dnmk" / "dataset_pulito"
CACHE = REPO / "valutazione" / "risultati" / "cache"

# === parametri del test ===
T = 32                         # punti per sequenza
INIZIO = 16                    # primo punto modificato dall'anomalia
RISCALDAMENTO = 3              # i primi passi non danno allarmi e non entrano nelle soglie (inf.PASSI_RISCALDAMENTO)
BLOCCHI_SOGLIE = 4             # i primi 4 blocchi di validazione fanno soglie e calibrazione
MAX_SOGLIE, MAX_PROVA, MAX_NORMALI = 20000, 1000, 2000
SOG_PROVA = 2.0                # nodi: le anomalie si inseriscono in sequenze che al punto INIZIO - 1 vanno almeno cosi'
SOG_LENTA = 2.0                # nodi: sequenza non ormeggiata con velocita' massima sotto questa -> "lenta"
LOTTO = 256
ANOMALIE = ["nessuna", "salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
ANOMALIE_VERE = ANOMALIE[1:]
EPSILON_GRIGLIA = [1e-1, 9.1e-3, 1e-3, 1e-4, 1e-6, 1e-9]

# === parametri del rilevatore (gli stessi di inferenza_locale) ===
QUANTILE_ESTREMO = inf.QUANTILE_ESTREMO          # 1e-3
ORIZZONTE_MINUTI = inf.ORIZZONTE_MINUTI          # 30
SOG_CANCELLO = inf.SOG_CANCELLO_ORIZZONTE        # 2 nodi
QUANTILE_ORIZZONTE = inf.QUANTILE_ORIZZONTE      # 5e-4
BUCO_S = float(inf.BUCO_SEGNALE_S)               # 900 s
SOG_FERMO = inf.SOG_FERMO_CONTRARIO              # 1 nodo

# Modelli caricati: restano vivi fino alla fine. inferenza_locale tiene le funzioni TF di ogni modello in una
# cache con chiave id(modello): se un modello venisse cancellato, uno caricato dopo potrebbe avere lo stesso id
# e ritrovarsi le funzioni (e i pesi) del modello vecchio.
_MODELLI_CARICATI = []


# ----------------------------------------------------------------------------
# Sequenze dei blocchi di validazione
# ----------------------------------------------------------------------------
def sequenze_grezze(csv_files, cache_dir):
    """Sequenze NON normalizzate (8 feature, FEATURE_ORDER) dai CSV, con le finestre ormeggiate tenute e i
    punti impossibili tolti come nel training. Si costruiscono blocco per blocco (i blocchi sono isolati
    anche nel training), con una cache per blocco. Ritorna (x, mask, blocco), blocco = indice del file."""
    xs, ms, bs = [], [], []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for b, f in enumerate(csv_files):
        firma = hashlib.sha1(json.dumps([os.path.basename(f), os.path.getsize(f), T, MAX_DELTA_T_SECONDS,
                                         FEATURE_ORDER, V_MAX_IMPLICITA_NODI]).encode()).hexdigest()[:8]
        cache = cache_dir / f"sequenze_{Path(f).stem}_{firma}.npz"
        if cache.exists():
            d = np.load(cache)
            x, m = d["x"], d["mask"]
        else:
            print(f"[DATI] sequenze di {Path(f).name} (la prima volta, poi dalla cache)...", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                os.symlink(f, os.path.join(tmp, os.path.basename(f)))
                x, m, _ = build_sequences_from_csvs(tmp, seq_len=T, feature_order=FEATURE_ORDER,
                                                    max_delta_t_seconds=MAX_DELTA_T_SECONDS, drop_moored=False,
                                                    v_max_kn=V_MAX_IMPLICITA_NODI)
            np.savez(cache, x=x, mask=m)
        xs.append(x); ms.append(m); bs.append(np.full(len(x), b, dtype=np.int16))
    return np.concatenate(xs), np.concatenate(ms), np.concatenate(bs)


def gruppi_sequenze(raw, mask):
    """ormeggiata / lenta / movimento per sequenza."""
    fo = FEATURE_ORDER
    la, lo, sog = raw[..., fo.index("Latitude")], raw[..., fo.index("Longitude")], raw[..., fo.index("SOG")]
    orm = np.array([is_moored(la[i][mask[i] > 0], lo[i][mask[i] > 0], sog[i][mask[i] > 0]) for i in range(len(raw))])
    sog_max = np.where(mask > 0, sog, 0.0).max(1)
    lenta = ~orm & (sog_max < SOG_LENTA)
    return {"ormeggiate": orm, "lente": lenta, "movimento": ~orm & ~lenta}


# ----------------------------------------------------------------------------
# Anomalie inserite
# ----------------------------------------------------------------------------
def sequenza_a_df(raw):
    """Sequenza grezza piena (T, 8) -> DataFrame con le colonne dei CSV."""
    fo = FEATURE_ORDER
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.cumsum(raw[:, fo.index("delta_t")]), unit="s")
    cog = np.degrees(np.arctan2(raw[:, fo.index("COG_sin")].astype(np.float64),
                                raw[:, fo.index("COG_cos")].astype(np.float64))) % 360
    return pd.DataFrame({"MMSI": 1, "Timestamp": ts,
                         "Latitude": raw[:, fo.index("Latitude")].astype(np.float64),
                         "Longitude": raw[:, fo.index("Longitude")].astype(np.float64),
                         "SOG": raw[:, fo.index("SOG")].astype(np.float64), "COG": cog})


def sposta(lat, lon, dn_m, de_m):
    """Punto spostato di dn_m metri a nord e de_m a est."""
    lat2 = lat + np.degrees(dn_m / EARTH_RADIUS_M)
    lon2 = lon + np.degrees(de_m / (EARTH_RADIUS_M * np.cos(np.radians(lat))))
    return lat2, lon2


def inserisci(df, tipo, i0=INIZIO):
    """La traccia df con l'anomalia `tipo` dal punto i0 in poi (vedi il docstring del modulo)."""
    df = df.copy()
    if tipo == "nessuna":
        return df
    if tipo == "salto":
        df.loc[i0:, "Latitude"] += np.degrees(3000.0 / EARTH_RADIUS_M)
        return df
    if tipo == "velocita_incoerente":
        df.loc[i0:, "SOG"] += 10.0
        return df
    p = df.iloc[i0 - 1]
    tau = (df["Timestamp"].iloc[i0:] - p["Timestamp"]).dt.total_seconds().to_numpy()
    if tipo == "giri_lenti":
        R, v = 500.0, 3.0 * NODO_MS
        h = np.radians(p["COG"])
        # centro a destra della rotta; la nave parte dal punto p e gira in senso orario
        cn, ce = R * np.cos(h + np.pi / 2), R * np.sin(h + np.pi / 2)
        a0 = np.arctan2(-ce, -cn)                     # angolo di p visto dal centro (da nord, orario)
        a = a0 + v * tau / R
        dn, de = cn + R * np.cos(a), ce + R * np.sin(a)
        lat, lon = sposta(p["Latitude"], p["Longitude"], dn, de)
        df.loc[i0:, "Latitude"], df.loc[i0:, "Longitude"] = lat, lon
        df.loc[i0:, "SOG"] = 3.0
        df.loc[i0:, "COG"] = np.degrees(a + np.pi / 2) % 360
        return df
    if tipo == "deviazione_90":
        h = np.radians(p["COG"] + 90.0)
        dt = np.diff(np.concatenate([[0.0], tau]))
        d = np.cumsum(df["SOG"].iloc[i0:].to_numpy() * NODO_MS * dt)
        lat, lon = sposta(p["Latitude"], p["Longitude"], d * np.cos(h), d * np.sin(h))
        df.loc[i0:, "Latitude"], df.loc[i0:, "Longitude"] = lat, lon
        df.loc[i0:, "COG"] = (p["COG"] + 90.0) % 360
        return df
    raise ValueError(tipo)


def sequenze_con_anomalia(raw_pieni, tipo):
    """Sequenze piene con l'anomalia inserita, passate da DataFrame -> window_to_raw_sequence."""
    out = []
    for raw in raw_pieni:
        df = inserisci(sequenza_a_df(raw), tipo)
        x, m, esito = window_to_raw_sequence(df, T, FEATURE_ORDER, MAX_DELTA_T_SECONDS, drop_moored=False)
        assert esito == "ok" and m.min() == 1
        out.append(x)
    return np.stack(out)


def prepara_sequenze(seme, cadenza):
    """Sequenze di un seme. Ritorna raw, mask, gruppi (ormeggiate / lente / movimento) di tutte le sequenze
    dei blocchi; gli indici estratti i_cal (soglie), i_prova (dove si inseriscono le anomalie), i_norm
    (normali), i_cal_mov (calibrazione in movimento, per epsilon); serie[anomalia] (anche "nessuna") e
    serie_cal, le sequenze grezze (N, T, 8)."""
    t0 = time.time()
    rng = np.random.default_rng(seme)
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / f"{cadenza}s" / "validation").glob("block_*.csv"))
    if len(files) <= BLOCCHI_SOGLIE:
        sys.exit(f"[ERRORE] servono piu' di {BLOCCHI_SOGLIE} blocchi in {DATASET_BASE / f'{cadenza}s' / 'validation'}")
    raw, mask, blocco = sequenze_grezze(files, CACHE)
    mask = mask.astype(np.float32)
    gruppi = gruppi_sequenze(raw, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < BLOCCHI_SOGLIE) & non_orm, (blocco >= BLOCCHI_SOGLIE) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, MAX_SOGLIE)                # le estrazioni vanno in quest'ordine: stesso seme,
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw[:, INIZIO - 1, FEATURE_ORDER.index("SOG")] >= SOG_PROVA)
    i_prova = campione(prova & pieni_mov, MAX_PROVA)  # stesse sequenze
    i_norm = campione(prova, MAX_NORMALI)
    i_cal_mov = campione(cal & pieni_mov, MAX_PROVA)
    serie = {an: sequenze_con_anomalia(raw[i_prova], an) for an in ANOMALIE}
    serie_cal = sequenze_con_anomalia(raw[i_cal_mov], "nessuna")
    print(f"[DATI] seme {seme}: soglie {len(i_cal)}, con anomalia {len(i_prova)}, normali {len(i_norm)}, "
          f"calibrazione in movimento {len(serie_cal)}; {time.time() - t0:.0f} s", flush=True)
    return SimpleNamespace(raw=raw, mask=mask, gruppi=gruppi, i_cal=i_cal, i_prova=i_prova, i_norm=i_norm,
                           i_cal_mov=i_cal_mov, serie=serie, serie_cal=serie_cal)


# ----------------------------------------------------------------------------
# Punteggi del rilevatore
# ----------------------------------------------------------------------------
def contrario_matrice(S, epsilon, p=None):
    """S: (N, L) 0/1 punti sospetti -> (N, L) 0/1 punti in segmenti anomali. Fa per tutte le righe insieme
    quello che inf.contrario_detection fa per una (stesso risultato)."""
    p = inf.QUANTILE_SOSPETTO if p is None else p
    S = (np.asarray(S) != 0).astype(np.int32)
    N, L = S.shape
    A = np.zeros((N, L), dtype=bool)
    cum = np.concatenate([np.zeros((N, 1), np.int32), np.cumsum(S, 1)], 1)
    for ns in range(1, min(inf.MAX_SEQUENCE_LENGTH, L) + 1):
        sig = np.array([k > 0 and inf.NFA(ns, k, p) < epsilon for k in range(ns + 1)])
        if not sig.any():
            continue
        K = cum[:, ns:] - cum[:, :-ns]                 # (N, L-ns+1) sospetti in ogni finestra
        W = sig[K]
        for o in range(ns):
            A[:, o:o + W.shape[1]] |= W
    return A.astype(np.float64)


def quasi_fermi(sog):
    """(N, T) punti con la nave quasi ferma: lei e il punto prima sotto SOG_FERMO nodi."""
    prima = np.concatenate([sog[:, :1], sog[:, :-1]], 1)
    return (sog < SOG_FERMO) & (prima < SOG_FERMO)


def sospetti(model, stats, raw, mask, soglie, campioni):
    """(S, s, C): S (N, T) i punti sospetti (punteggio sotto la soglia della cella; primi passi esclusi), s i
    punteggi ELBO (NaN dove non ci sono) e C i sospetti che contano per l'a contrario (S senza i quasi fermi)."""
    fo = FEATURE_ORDER
    out = inf.punteggi_a_lotti(model, inf.normalize_sequences(raw, stats, fo), mask, campioni, LOTTO)
    s = np.full(mask.shape, np.nan)
    s[:, 1:] = np.where(mask[:, 1:] > 0, out["elbo"], np.nan)
    sg = inf.soglia_per_punti(soglie, raw[..., fo.index("Latitude")], raw[..., fo.index("Longitude")])
    S = np.isfinite(s) & (s < sg)
    S[:, :RISCALDAMENTO + 1] = False
    return S, s, S & ~quasi_fermi(raw[..., fo.index("SOG")])


def scegli_epsilon(C_cal):
    """epsilon dell'a contrario: il piu' sensibile della griglia con al massimo 1% di falsi allarmi (dal
    punto INIZIO) sulle sequenze di calibrazione in movimento."""
    for e in sorted(EPSILON_GRIGLIA, reverse=True):
        if contrario_matrice(C_cal, e)[:, INIZIO:].any(1).mean() <= 0.01:
            return e
    return min(EPSILON_GRIGLIA)


def punteggi_orizzonte(model, conf, stats, raw, mask, traiettorie):
    """(N, T) punteggio a orizzonte (inf.punteggi_orizzonte) messo nel punto t0 + H che giudica, per le
    origini t0 da RISCALDAMENTO a T - H - 1; NaN altrove. Piu' basso = piu' strano."""
    H = inf.passi_orizzonte(conf, ORIZZONTE_MINUTI)
    origini = np.arange(RISCALDAMENTO, T - H)
    x = inf.normalize_sequences(raw, stats, FEATURE_ORDER)
    P = inf.punteggi_orizzonte(model, conf, stats, x, mask, np.broadcast_to(origini, (len(x), len(origini))),
                               traiettorie, ORIZZONTE_MINUTI, LOTTO)
    out = np.full(mask.shape, np.nan)
    out[:, origini + H] = P
    return out


def calcola_punteggi(cartella, pesi, d, campioni, traiettorie, seme_tf):
    """Punteggi del rilevatore sulle sequenze d di un seme. Ritorna un dict:
      epsilon, t_estr, H        epsilon dell'a contrario, soglia del punto estremo, passi dell'orizzonte;
      S_<n>, s_<n>              punti sospetti e punteggi ELBO (N, T);
      A_<n>                     a contrario o punto estremo (anche dopo un buco);
      P_<n>                     punteggio a orizzonte (N, T), NaN dove non c'e';
      P_cal                     punteggio a orizzonte delle sequenze delle soglie;
    con n le anomalie ("nessuna" = le stesse sequenze senza anomalia) e norm (le normali)."""
    model, conf, stats = inf.carica_modello(str(cartella), pesi)
    _MODELLI_CARICATI.append(model)
    if list(conf["feature_order"]) != list(FEATURE_ORDER):
        sys.exit(f"[ERRORE] il modello ha le feature {conf['feature_order']}, la valutazione {FEATURE_ORDER}")
    tf.random.set_seed(seme_tf)
    fo = FEATURE_ORDER
    la, lo = fo.index("Latitude"), fo.index("Longitude")
    cal = (d.raw[d.i_cal], d.mask[d.i_cal])
    pieni = np.ones((len(d.i_prova), T), np.float32)
    gruppi = {an: (d.serie[an], pieni) for an in ANOMALIE}
    gruppi["norm"] = (d.raw[d.i_norm], d.mask[d.i_norm])
    calm = (d.serie_cal, np.ones((len(d.serie_cal), T), np.float32))

    # 1. soglie per cella e soglia del punto estremo dai punteggi delle sequenze di calibrazione
    elbo = inf.punteggi_a_lotti(model, inf.normalize_sequences(cal[0], stats, fo), cal[1], campioni, LOTTO)["elbo"]
    v = cal[1][:, 1:] > 0
    v[:, :RISCALDAMENTO] = False
    soglie = inf.calcola_soglie(elbo[v], cal[0][:, 1:, la][v], cal[0][:, 1:, lo][v])
    t_estr = float(np.quantile(elbo[v], QUANTILE_ESTREMO))
    # 2. sospetti ed epsilon (i campioni casuali vanno in quest'ordine: stessi numeri a ogni lancio)
    Ss = {n: sospetti(model, stats, *g, soglie, campioni) for n, g in gruppi.items()}
    eps = scegli_epsilon(sospetti(model, stats, *calm, soglie, campioni)[2])
    # 3. punteggio a orizzonte e rilevamento senza orizzonte
    z = {"epsilon": eps, "t_estr": t_estr, "H": inf.passi_orizzonte(conf, ORIZZONTE_MINUTI)}
    z["P_cal"] = punteggi_orizzonte(model, conf, stats, *cal, traiettorie)
    for n, g in gruppi.items():
        S, s, C = Ss[n]
        z[f"P_{n}"] = punteggi_orizzonte(model, conf, stats, *g, traiettorie)
        with np.errstate(invalid="ignore"):
            z[f"A_{n}"] = (contrario_matrice(C, eps) > 0) | (S & (s < t_estr))
        z[f"S_{n}"], z[f"s_{n}"] = S, s
    return z


# ----------------------------------------------------------------------------
# Allarmi e risultati
# ----------------------------------------------------------------------------
def allarmi(z, d):
    """Punti anomali (N, T) del rilevatore per le sequenze con le anomalie (anche "nessuna") e per le
    normali ("norm"), dai punteggi z di un seme."""
    fo = FEATURE_ORDER
    i_dt, i_sog = fo.index("delta_t"), fo.index("SOG")
    raw = {an: d.serie[an] for an in ANOMALIE}
    raw["norm"] = d.raw[d.i_norm]
    raw["cal"] = d.raw[d.i_cal]
    H = int(z["H"])
    eps, t_estr = float(z["epsilon"]), float(z["t_estr"])

    def cancello(n):
        """punti che l'orizzonte puo' giudicare: all'origine (H passi prima) la nave andava almeno a SOG_CANCELLO"""
        return np.pad(raw[n][..., i_sog][:, :-H] >= SOG_CANCELLO, ((0, 0), (H, 0)))

    ok = np.isfinite(z["P_cal"]) & cancello("cal")
    soglia_orizzonte = np.quantile(z["P_cal"][ok], QUANTILE_ORIZZONTE)
    out = {}
    for n in ANOMALIE + ["norm"]:
        S, s, P = z[f"S_{n}"], z[f"s_{n}"], z[f"P_{n}"]
        with np.errstate(invalid="ignore"):
            estremo = S & (s < t_estr)
            fuori_rotta = np.isfinite(P) & (P < soglia_orizzonte) & cancello(n)
        contrario = contrario_matrice(S & ~quasi_fermi(raw[n][..., i_sog]), eps) > 0
        # A = a contrario o punto estremo (anche dopo un buco): il fuori rotta conta solo dove A non c'e'
        out[n] = contrario | (estremo & (raw[n][..., i_dt] <= BUCO_S)) | (fuori_rotta & ~z[f"A_{n}"])
    return out


def esiti_del_seme(z, d):
    """Per un seme: falso allarme di ogni sequenza normale, allarme dal punto INIZIO di ogni sequenza con
    l'anomalia (presa) e senza ("nessuna"), gruppi delle normali (mov, lente)."""
    A = allarmi(z, d)
    return {"falso": A["norm"].any(1), "presa": {an: A[an][:, INIZIO:].any(1) for an in ANOMALIE},
            "mov": d.gruppi["movimento"][d.i_norm], "lente": d.gruppi["lente"][d.i_norm]}


def riassunto(esiti):
    """Risultati sommati sui semi."""
    falso, mov, lente = (np.concatenate([e[k] for e in esiti]) for k in ("falso", "mov", "lente"))
    presa = {an: np.concatenate([e["presa"][an] for e in esiti]) for an in ANOMALIE}
    return {"normali_movimento": int(mov.sum()), "falsi_movimento": float(falso[mov].mean()),
            "falsi_movimento_n": int(falso[mov].sum()),
            "normali_lente": int(lente.sum()), "falsi_lente": float(falso[lente].mean()) if lente.any() else None,
            "falsi_lente_n": int(falso[lente].sum()),
            "con_anomalia": int(len(presa["salto"])),
            "prese": {an: float(presa[an].mean()) for an in ANOMALIE_VERE},
            "allarmi_senza_anomalia": float(presa["nessuna"].mean())}


def rilevamento(cartella, pesi, cadenza, semi, campioni, traiettorie, seme_tf, punteggi_dir):
    esiti, epsilon, secondi = [], {}, {}
    for seme in semi:
        d = prepara_sequenze(seme, cadenza)
        t0 = time.time()
        z = calcola_punteggi(cartella, pesi, d, campioni, traiettorie, seme_tf)
        secondi[str(seme)] = round(time.time() - t0, 1)
        if punteggi_dir is not None:
            punteggi_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(punteggi_dir / f"{cartella.name}_{pesi}_seme{seme}.npz", **z)
        e = esiti_del_seme(z, d)
        esiti.append(e)
        epsilon[str(seme)] = float(z["epsilon"])
        print(f"  seme {seme}: epsilon {z['epsilon']:g}; falsi in movimento {e['falso'][e['mov']].mean():.1%}; prese "
              + ", ".join(f"{an} {e['presa'][an].mean():.1%}" for an in ANOMALIE_VERE)
              + f" ({secondi[str(seme)]:.0f} s)", flush=True)
    ris = riassunto(esiti)
    return {"semi": list(semi), "epsilon": epsilon,
            "calcolo": {"campioni": campioni, "traiettorie": traiettorie, "seme_tf": seme_tf,
                        "secondi_per_seme": secondi},
            "rilevatore": {"quantile_estremo": QUANTILE_ESTREMO, "orizzonte_minuti": ORIZZONTE_MINUTI,
                           "sog_cancello": SOG_CANCELLO, "quantile_orizzonte": QUANTILE_ORIZZONTE,
                           "buco_s": BUCO_S, "sog_fermo": SOG_FERMO},
            **ris}


def errori(cartella, pesi, sequenze, t0):
    """Errori di previsione su tutte le sequenze di validazione (allenamento.errori_previsione)."""
    model, conf, _ = inf.carica_modello(str(cartella), pesi)
    _MODELLI_CARICATI.append(model)
    pp = conf["perdita_passi"]
    allenatore = Allenatore(model, tf.keras.optimizers.Adam(1e-5), lam=1.0, origini=pp["origini"], passi=pp["passi"])
    dv = np.load(sequenze)
    tf.random.set_seed(0)
    Em, Er, _ = errori_previsione(allenatore, dv["x"], dv["mask"], t0=t0)
    rel = sequenze.resolve()
    return {"sequenze": str(rel.relative_to(REPO) if rel.is_relative_to(REPO) else rel), "t0": t0,
            "passi": int(Em.shape[1]), "minuti_per_passo": conf["cadence_sec"] / 60, "n": int(len(Em)),
            "modello_6": float(np.median(Em[:, 5])), "regola_6": float(np.median(Er[:, 5])),
            "modello_12": float(np.median(Em[:, 11])), "regola_12": float(np.median(Er[:, 11])),
            "modello_p90_12": float(np.percentile(Em[:, 11], 90)), "regola_p90_12": float(np.percentile(Er[:, 11], 90)),
            "meglio_12": float(np.mean(Em[:, 11] < Er[:, 11]))}


# ----------------------------------------------------------------------------
# Stampa e main
# ----------------------------------------------------------------------------
def stampa(nome, ris):
    r = ris.get("rilevamento")
    if r:
        print(f"\n=== {nome} — rilevamento (semi {', '.join(map(str, r['semi']))}; epsilon "
              f"{', '.join(f'{e:g}' for e in r['epsilon'].values())})")
        print(f"anomalie prese su {r['con_anomalia']} sequenze in movimento:")
        for an, p in r["prese"].items():
            print(f"  {an:20s} {p:6.1%}")
        print(f"  {'(senza anomalia)':20s} {r['allarmi_senza_anomalia']:6.1%}   allarmi dal punto {INIZIO} sulle "
              "stesse sequenze senza l'anomalia")
        print("falsi allarmi sulle sequenze normali:")
        print(f"  in movimento {r['falsi_movimento']:6.1%}  ({r['falsi_movimento_n']} su {r['normali_movimento']})")
        if r["falsi_lente"] is not None:
            print(f"  lente        {r['falsi_lente']:6.1%}  ({r['falsi_lente_n']} su {r['normali_lente']})")
    e = ris.get("errori")
    if e:
        minuti = e["minuti_per_passo"]
        print(f"\n=== {nome} — errori di previsione (partenza al punto {e['t0']}, {e['n']} finestre in navigazione)")
        print(f"  {'':10s} {f'{6 * minuti:.0f} min':>8s} {f'{12 * minuti:.0f} min':>8s} {'p90 a ' + f'{12 * minuti:.0f} min':>14s}")
        print(f"  {'modello':10s} {e['modello_6']:6.0f} m {e['modello_12']:6.0f} m {e['modello_p90_12']:12.0f} m")
        print(f"  {'va dritta':10s} {e['regola_6']:6.0f} m {e['regola_12']:6.0f} m {e['regola_p90_12']:12.0f} m")
        print(f"  il modello sbaglia meno della regola nel {e['meglio_12']:.0%} delle finestre a {12 * minuti:.0f} min")
    print(flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modello", default="300s", help="cartella in training/checkpoints (o percorso); default 300s")
    ap.add_argument("--pesi", default="best", help="best o numero dell'epoca")
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2, 3], help="estrazioni delle sequenze")
    ap.add_argument("--campioni", type=int, default=8, help="campioni del latente per l'ELBO")
    ap.add_argument("--traiettorie", type=int, default=8, help="traiettorie del punteggio a orizzonte")
    ap.add_argument("--seme-tf", type=int, default=0, help="seme di TensorFlow (campioni del latente)")
    ap.add_argument("--sequenze", help="sequences_validation.npz per gli errori (default: nella cartella del modello)")
    ap.add_argument("--t0", type=int, default=19, help="punto di partenza della previsione per gli errori")
    ap.add_argument("--solo", choices=["rilevamento", "errori"], help="una sola delle due misure")
    ap.add_argument("--punteggi", help="cartella dove salvare i punteggi di ogni seme (.npz)")
    ap.add_argument("--out", default=str(REPO / "valutazione" / "risultati"), help="cartella del json dei risultati")
    a = ap.parse_args()
    tf.get_logger().setLevel("ERROR")            # niente avvisi sul retracing delle funzioni TF
    warnings.filterwarnings("ignore", category=UserWarning, module="keras")
    t_inizio = time.time()
    cartella = CHECKPOINT_BASE / a.modello
    if not (cartella / "config.json").exists():
        sys.exit(f"[ERRORE] modello non trovato: {cartella}")
    cadenza = int(json.loads((cartella / "config.json").read_text())["cadence_sec"])
    sequenze = Path(a.sequenze).expanduser() if a.sequenze else cartella / "sequences_validation.npz"
    if a.solo != "rilevamento" and not sequenze.exists():
        sys.exit(f"[ERRORE] per gli errori servono le sequenze di validazione: {sequenze} non c'e' (le costruisce "
                 "il training; oppure --sequenze, o --solo rilevamento)")

    ris = {"modello": str(cartella.relative_to(REPO)) if cartella.is_relative_to(REPO) else str(cartella),
           "pesi": a.pesi}
    if a.solo != "errori":
        ris["rilevamento"] = rilevamento(cartella, a.pesi, cadenza, a.semi, a.campioni, a.traiettorie, a.seme_tf,
                                         Path(a.punteggi).expanduser() if a.punteggi else None)
    if a.solo != "rilevamento":
        ris["errori"] = errori(cartella, a.pesi, sequenze, a.t0)
    stampa(f"{a.modello}:{a.pesi}", ris)
    out = Path(a.out).expanduser() / f"valutazione_{cartella.name}_{a.pesi}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"-> {out} ({time.time() - t_inizio:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
