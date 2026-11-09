"""MARCS — inferenza e rilevamento anomalie (versione locale della sezione
"Anomaly detection" di MARCS_colab.ipynb).

Le funzioni qui sotto sono copiate UGUALI nel notebook (un test lo controlla):
nel notebook i nomi importati da train_in_locale sono gia' definiti nelle celle sopra.

Cosa c'e':
- caricamento del modello da una cartella di checkpoint (v1 ... v10c, da config.json);
- modelli con le colonne della nave (v10): tipo e lunghezza della nave si attaccano a ogni punto
  delle finestre (attacca_nave); senza informazioni la nave e' "sconosciuta";
- dalla traccia di una nave alle finestre: una finestra scorrevole per ogni punto (il
  punto giudicato con tutta la storia che il modello conosce) o, per confronto, finestre
  consecutive con lo stesso taglio del training;
- punteggio per passo con la storia (ELBO del passo, come GeoTrackNet) e previsione
  di n passi che prima legge tutta la storia e poi genera;
- soglie per cella dai dati di validazione e rilevamento a contrario;
- le funzioni di Pietro con lo stesso nome, corrette.
"""

import json
import math
import operator as op
import os
import sys
import warnings
from functools import lru_cache, reduce

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_in_locale import (  # noqa: E402
    CATEGORIE, EARTH_RADIUS_M, FEATURE_ORDER, FEATURES_FROM_PREVIOUS, MAX_DELTA_T_SECONDS, MOORED_RADIUS_M,
    MOORED_SOG_MAX, V_MAX_IMPLICITA_NODI, build_features_for_chunk, build_model_from_config, colonne_nave,
    colonne_nave_config, con_colonne_nave, is_moored, leggi_colonne_nave, leggi_tabella_corrente,
    load_model_config, maschera_punti_impossibili, normalize_sequences, tf, tfd, window_to_raw_sequence,
)

# === [notebook: anomaly detection — parametri] ===
FINESTRE_SCORREVOLI = True   # una finestra per ogni punto, che finisce su di lui: ogni punto ha 31 punti di
                             # storia (a seq_len 32), tranne a inizio traccia e dopo un buco. False: finestre
                             # consecutive come nel training (a ogni taglio la memoria riparte da zero)
PASSI_RISCALDAMENTO = 3      # punti con al massimo tanti punti di storia: non danno allarmi (con le finestre
                             # scorrevoli solo a inizio traccia e dopo un buco; con quelle consecutive i primi
                             # di ogni finestra) e non entrano nelle soglie
STORIA_MIN_SOGLIE = 16       # con le finestre scorrevoli le soglie vengono dai punti di validazione con almeno
                             # tanti punti di storia (soglie_da_validazione)
QUANTILE_SOSPETTO = 0.1      # punto sospetto se il punteggio sta sotto il 10% dei punteggi normali della sua cella
CELLA_GRADI = 0.1            # celle della mappa delle soglie (come GeoTrackNet)
MIN_PUNTI_CELLA = 50         # celle con meno punti di validazione usano la soglia globale
CONTRARIO_EPSILON = 1e-9     # soglia NFA come GeoTrackNet. Il codice di Pietro usava 0.0091: con il modello v2
                             # dava falsi allarmi sul 7,5% delle sequenze normali, con 1e-9 sullo 0,7%
                             # (valutazione/test_anomalie.py, epsilon scelto con falsi allarmi <= 1%)
QUANTILE_ESTREMO = 1e-3      # punto anomalo anche da solo se il punteggio sta sotto lo 0,1% di tutti i punteggi
                             # normali (es. un salto di posizione: un solo punto strano, l'a contrario non lo vede).
                             # Scelto con test_anomalie.py: salti di 3 km trovati nel 74% dei casi (1e-4: 3%)
SOG_FERMO_CONTRARIO = 1.0    # nodi: un punto con la nave quasi ferma (lui e il punto prima sotto questa SOG) non
                             # conta per l'a contrario; il controllo del punto estremo resta. Una nave ferma ha
                             # posizioni che ballano di qualche decina di metri e punteggi bassi: senza questo
                             # dava allarmi sul 7% delle sequenze lente normali, con questo sul 2,7% (v5), senza
                             # perdere anomalie inserite (prova falsi_lente nel RESOCONTO). None: spento
ORIZZONTE_MINUTI = 30        # punteggio "a orizzonte": dove doveva essere la nave secondo il modello 30 minuti
                             # fa? Trova giri lenti e virate che passo per passo sembrano normali. None: spento
ORIZZONTE_TRAIETTORIE = 16   # traiettorie estratte dal modello per ogni punto di partenza. Con 8 lo stesso punto
                             # poteva dare allarme o no a seconda dell'estrazione (correlazione dei ranghi fra due
                             # ripetizioni 0,78 sui giri lenti, con 16 0,85); stesso livello, il doppio del tempo
SOG_CANCELLO_ORIZZONTE = 2.0 # nodi: il punteggio a orizzonte conta solo se 30 minuti fa la nave andava almeno a
                             # questa velocita' (quasi tutti i suoi falsi allarmi erano navi lente o ferme)
QUANTILE_ORIZZONTE = 5e-4    # punto "fuori rotta" se il punteggio a orizzonte sta sotto lo 0,05% dei punteggi
                             # normali che passano il cancello (fissato sui semi 0-1, confermato sui semi 2-3)
BUCO_SEGNALE_S = 900         # secondi: un punto estremo che arriva dopo un buco di piu' di 15 minuti diventa
                             # "buco nel segnale" e non anomalia di movimento (la nave ha fatto strada senza
                             # ping, il punteggio e' basso anche se e' tutto normale). None: contati come anomalie


# === [notebook: caricamento del modello] ===
def carica_modello(checkpoint_dir, weights="best"):
    """(model, conf, stats) da una cartella di checkpoint.
    weights: "best" (weights_best, o l'ultima epoca se non c'e'), un numero di epoca
    o il percorso di un file .weights.h5."""
    conf = load_model_config(checkpoint_dir)
    with open(os.path.join(checkpoint_dir, "normalization_stats.json")) as f:
        stats = json.load(f)
    wdir = os.path.join(checkpoint_dir, "weights")
    if isinstance(weights, str) and weights.endswith(".h5"):
        wp = weights
    elif weights == "best":
        wp = os.path.join(wdir, "weights_best.weights.h5")
        if not os.path.exists(wp):
            with open(os.path.join(checkpoint_dir, "last_epoch.json")) as f:
                last = json.load(f)["last_epoch"]
            wp = os.path.join(wdir, f"weights_epoch{last:03d}.weights.h5")
    else:
        wp = os.path.join(wdir, f"weights_epoch{int(weights):03d}.weights.h5")
    tab = None
    if conf.get("base_corrente"):                      # v9/v9c: la tabella salvata col modello
        tab = leggi_tabella_corrente(os.path.join(checkpoint_dir, conf["base_corrente"]["file"]))
    model = build_model_from_config(conf, tabella_corrente=tab)
    carica_pesi(model, wp)
    print(f"Modello {conf.get('model_tag', '?')} caricato da {wp}")
    return model, conf, stats


def carica_pesi(model, weights_path):
    """model.load_weights, anche con pesi salvati dall'altra versione di Keras.
    Lo stesso modello viene salvato da Keras 3 (script locale) sotto "cell/..." e da
    tf_keras (Colab, TF_USE_LEGACY_KERAS=1) sotto "layers/vrnn_cell/...": per il resto
    i file sono identici. Se il caricamento diretto fallisce, si rinomina il gruppo in
    una copia temporanea e si carica quella."""
    try:
        model.load_weights(weights_path)
        return
    except ValueError as errore:
        primo_errore = errore
    import shutil
    import tempfile
    import h5py
    tmp = tempfile.mkdtemp()
    try:
        copia = os.path.join(tmp, os.path.basename(weights_path))
        shutil.copyfile(weights_path, copia)
        with h5py.File(copia, "r+") as f:
            if "cell" in f and "layers" not in f:                 # Keras 3 -> tf_keras
                f.create_group("layers")
                f.move("cell", "layers/vrnn_cell")
            elif "layers/vrnn_cell" in f and "cell" not in f:     # tf_keras -> Keras 3
                f.move("layers/vrnn_cell", "cell")
                if len(f["layers"]) == 0:
                    del f["layers"]
            else:
                raise primo_errore
        model.load_weights(copia)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def config_minima(feature_order):
    """Configurazione di ripiego quando non si passa conf (funzioni di Pietro)."""
    fo = list(feature_order)
    v2 = "dN" in fo
    return {"feature_order": fo, "seq_len": 32, "max_delta_t_seconds": MAX_DELTA_T_SECONDS,
            "moored_radius_m": MOORED_RADIUS_M if v2 else None,
            "moored_sog_max": MOORED_SOG_MAX if v2 else None}


def denormalizza(x, stats, feature_order):
    """Inverso dello z-score, feature per feature (ultimo asse)."""
    out = np.empty_like(np.asarray(x), dtype=np.float64)
    for j, f in enumerate(feature_order):
        out[..., j] = np.asarray(x)[..., j] * stats[f]["std"] + stats[f]["mean"]
    return out


# === [notebook: finestre dalla traccia di una nave] ===
def attacca_nave(x, conf, nave=None):
    """Modelli con le colonne della nave (v10): attacca a ogni punto delle finestre x (N, T, D) le
    colonne della nave (colonne_nave: tipo e lunghezza, uguali lungo la traccia). nave: (C,) per tutte
    le finestre, (N, C) una per finestra, o None = nave sconosciuta (categoria "sconosciuto",
    lunghezza non nota; nel training sono le navi senza tipo nei file AIS). Esempio per un
    peschereccio di 24 m: nave = colonne_nave_da_ais("Fishing", 24.0). Per i modelli senza le
    colonne x resta com'e'."""
    if not colonne_nave_config(conf):
        return x
    if nave is None:
        nave = colonne_nave([CATEGORIE.index("sconosciuto")], [np.nan])[0]
    nave = np.asarray(nave, dtype=np.float32)
    if nave.ndim == 1:
        nave = np.broadcast_to(nave, (len(x), len(nave)))
    return con_colonne_nave(x, nave)


def finestre_da_traccia(df_nave, conf, stats, nave=None):
    """Taglia la traccia di UNA nave (colonne MMSI, Timestamp, Latitude, Longitude, SOG,
    COG) come nel training: prima si spezza dove c'e' un buco piu' lungo di
    max_delta_t_seconds, poi ogni pezzo in finestre consecutive di seq_len punti
    (l'ultima, piu' corta, viene riempita e mascherata).
    Prima di tutto escono i punti impossibili (salti AIS andata e ritorno oltre
    V_MAX_IMPLICITA_NODI, come nel training v3): il modello non li vede, tornano in "tolti".
    Ritorna un dict con x (normalizzate; con le colonne della nave per i modelli v10, vedi
    attacca_nave), mask, raw (non normalizzate), esiti ("ok" o "ormeggiata"), righe (inizio, fine)
    di ogni finestra, df (traccia ordinata, senza i punti impossibili) e tolti (i punti impossibili)."""
    fo = list(conf["feature_order"])
    T = conf["seq_len"]
    max_dt = conf.get("max_delta_t_seconds")
    df = df_nave.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    togli = maschera_punti_impossibili(df, conf.get("v_max_implicita_nodi", V_MAX_IMPLICITA_NODI))
    tolti = df[togli].reset_index(drop=True)
    df = df[~togli].reset_index(drop=True)
    dt = df["Timestamp"].diff().dt.total_seconds().fillna(0.0).to_numpy()
    tagli = [0] + [i for i in range(1, len(df)) if max_dt is not None and dt[i] > max_dt] + [len(df)]
    xs, ms, esiti, righe = [], [], [], []
    for a, b in zip(tagli[:-1], tagli[1:]):
        for i0 in range(a, b, T):
            i1 = min(i0 + T, b)
            w = df.iloc[i0:i1]
            x, m, esito = window_to_raw_sequence(w, T, fo, max_dt, drop_moored=False)
            if x is None:
                continue
            if conf.get("moored_radius_m") is not None and is_moored(
                    w["Latitude"], w["Longitude"], w["SOG"],
                    conf["moored_radius_m"], conf["moored_sog_max"]):
                esito = "ormeggiata"
            xs.append(x); ms.append(m); esiti.append(esito); righe.append((i0, i1))
    raw = np.stack(xs) if xs else np.zeros((0, T, len(fo)), dtype=np.float32)
    mask = np.stack(ms) if ms else np.zeros((0, T), dtype=np.float32)
    return {"x": attacca_nave(normalize_sequences(raw, stats, fo), conf, nave), "mask": mask, "raw": raw,
            "esiti": esiti, "righe": righe, "df": df, "tolti": tolti}


def finestre_scorrevoli(df_nave, conf, stats, nave=None):
    """Finestra scorrevole: per OGNI punto della traccia di UNA nave la finestra che finisce
    su di lui (lui e i seq_len-1 punti prima). Il punto sta nell'ultima posizione, con tutta
    la storia che il modello conosce: 31 punti a seq_len 32, come l'ultimo passo delle
    finestre del training. Solo a inizio traccia e dopo un buco piu' lungo di
    max_delta_t_seconds i punti prima non ci sono: la finestra e' piu' corta, riempita e
    mascherata come nel training (il primo punto di ogni pezzo ha una finestra di un punto
    solo: serve per l'esito, il modello non lo giudica).
    Esempio a seq_len 32: il punto 33 ha la finestra 2-33, il punto 34 la 3-34, il punto 5
    la 0-5 (5 punti di storia).
    Prima, come in finestre_da_traccia, escono i punti impossibili. Ogni finestra e' uguale
    a window_to_raw_sequence sugli stessi punti (un test lo controlla), ma le feature si
    calcolano una volta per pezzo. L'esito "ormeggiata" e' quello della finestra che finisce
    sul punto (come nel training, che scarta le finestre ormeggiate).
    Ritorna un dict con x (normalizzate; con le colonne della nave per i modelli v10, vedi
    attacca_nave), mask, raw (non normalizzate), punto (riga di df
    giudicata da ogni finestra), storia (punti prima di lui nella finestra), esiti ("ok" o
    "ormeggiata"), df (traccia ordinata, senza i punti impossibili) e tolti."""
    fo = list(conf["feature_order"])
    T = conf["seq_len"]
    max_dt = conf.get("max_delta_t_seconds")
    df = df_nave.copy()
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.dropna(subset=["Timestamp", "Latitude", "Longitude"])
    df = df.sort_values("Timestamp").reset_index(drop=True)
    togli = maschera_punti_impossibili(df, conf.get("v_max_implicita_nodi", V_MAX_IMPLICITA_NODI))
    tolti = df[togli].reset_index(drop=True)
    df = df[~togli].reset_index(drop=True)
    dt = df["Timestamp"].diff().dt.total_seconds().fillna(0.0).to_numpy()
    tagli = [0] + [i for i in range(1, len(df)) if max_dt is not None and dt[i] > max_dt] + [len(df)]
    da_prima = [fo.index(f) for f in FEATURES_FROM_PREVIOUS if f in fo]
    ormeggio = conf.get("moored_radius_m") is not None
    lat_all = df["Latitude"].to_numpy(dtype=np.float64)
    lon_all = df["Longitude"].to_numpy(dtype=np.float64)
    sog_all = pd.to_numeric(df["SOG"], errors="coerce").to_numpy(dtype=np.float64)
    xs, ms, punti, storie, esiti = [], [], [], [], []
    for a, b in zip(tagli[:-1], tagli[1:]):
        if b <= a:
            continue
        F = build_features_for_chunk(df.iloc[a:b])[fo].to_numpy(dtype=np.float32)
        for i in range(b - a):
            s = max(0, i - T + 1)
            L = i - s + 1
            x = np.repeat(F[i:i + 1], T, axis=0)            # riempimento: copia dell'ultimo punto
            x[:L] = F[s:i + 1]
            x[0, da_prima] = 0.0                            # primo punto della finestra: niente punto prima
            x[L:, da_prima] = 0.0
            m = np.zeros(T, dtype=np.float32)
            m[:L] = 1.0
            esito = "ok"
            if ormeggio and is_moored(lat_all[a + s:a + i + 1], lon_all[a + s:a + i + 1], sog_all[a + s:a + i + 1],
                                      conf["moored_radius_m"], conf["moored_sog_max"]):
                esito = "ormeggiata"
            xs.append(x); ms.append(m); punti.append(a + i); storie.append(L - 1); esiti.append(esito)
    raw = np.stack(xs) if xs else np.zeros((0, T, len(fo)), dtype=np.float32)
    mask = np.stack(ms) if ms else np.zeros((0, T), dtype=np.float32)
    return {"x": attacca_nave(normalize_sequences(raw, stats, fo), conf, nave), "mask": mask, "raw": raw,
            "punto": np.asarray(punti, dtype=int), "storia": np.asarray(storie, dtype=int),
            "esiti": esiti, "df": df, "tolti": tolti}


# === [notebook: punteggi e previsioni con la storia] ===
def crea_funzioni_inferenza(model, campioni=16):
    """Due funzioni TF sul modello, con `campioni` estrazioni del latente:
    - punteggi(x, mask): per t=1..T-1, dict con
        post  = log p(x_t | z dal posterior)  (ha gia' visto il punto)
        elbo  = post - KL                      (punteggio per passo, come GeoTrackNet)
        prior = log media_k p(x_t | z_k dal prior)  (previsione prima di vedere il punto)
        pred_prior, pred_post = media prevista di x_t
    - proietta(x, n_storia, n_futuro, con_storia, tutte): legge n_storia punti reali con la
      memoria del modello (se con_storia), poi genera n_futuro passi dal prior
      rimettendo in ingresso la propria previsione. Ritorna (B, n_futuro, D) (solo le feature, senza
      le colonne della nave), la media delle
      `campioni` traiettorie; con tutte=True le traiettorie una per una, (campioni, B, n_futuro, D),
      da cui previsione_centrale sceglie la previsione."""
    cell = model.cell
    K = int(campioni)
    D = cell.data_size                  # feature del modello; dopo vengono le colonne della nave (v10)

    @tf.function(reduce_retracing=True)
    def punteggi(x, mask):
        x = tf.convert_to_tensor(x, tf.float32)
        mask = tf.convert_to_tensor(mask, tf.float32)
        B = tf.shape(x)[0]
        T = x.shape[1]
        xr = tf.tile(x, [K, 1, 1])
        mr = tf.tile(mask, [K, 1])
        (h, c), lat_enc = cell.get_initial_state(B * K)
        post_l, elbo_l, prior_l, pred_p_l, pred_q_l = [], [], [], [], []
        for t in range(1, T):
            x_prev, x_t = xr[:, t - 1], xr[:, t]
            m = mr[:, t:t + 1]
            xpe = cell.data_feat_extractor(x_prev)
            xte = cell.data_feat_extractor(x_t)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            z_q, z_p = post.sample(), prior.sample()
            lq, lp = cell.latent_feat_extractor(z_q), cell.latent_feat_extractor(z_p)
            gen_q = cell.generativa(lq, rnn_out, x_prev, x_t)    # con la base v4/v5 se c'e'
            gen_p = cell.generativa(lp, rnn_out, x_prev, x_t)
            lpx_q = tf.reduce_sum(gen_q.log_prob(x_t[:, :D]), -1)
            lpx_p = tf.reduce_sum(gen_p.log_prob(x_t[:, :D]), -1)
            kl = tf.reduce_sum(tfd.kl_divergence(post, prior), -1)
            lat_enc = m * lq + (1.0 - m) * lp
            rs = lambda v: tf.reshape(v, [K, -1] + v.shape[1:].as_list())
            post_l.append(tf.reduce_mean(rs(lpx_q), 0))
            elbo_l.append(tf.reduce_mean(rs(lpx_q - kl), 0))
            prior_l.append(tf.reduce_logsumexp(rs(lpx_p), 0) - tf.math.log(float(K)))
            pred_p_l.append(tf.reduce_mean(rs(gen_p.mean()), 0))
            pred_q_l.append(tf.reduce_mean(rs(gen_q.mean()), 0))
        st = lambda l: tf.stack(l, 1)
        return {"post": st(post_l), "elbo": st(elbo_l), "prior": st(prior_l),
                "pred_prior": st(pred_p_l), "pred_post": st(pred_q_l)}

    @tf.function(reduce_retracing=True)
    def proietta(x, n_storia, n_futuro, con_storia=True, tutte=False):
        x = tf.convert_to_tensor(x, tf.float32)
        xr = tf.tile(x, [K, 1, 1])
        (h, c), lat_enc = cell.get_initial_state(tf.shape(xr)[0])
        if con_storia:
            for t in range(1, n_storia):
                xpe = cell.data_feat_extractor(xr[:, t - 1])
                xte = cell.data_feat_extractor(xr[:, t])
                rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
                prior = cell.prior(rnn_out)
                post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
                lat_enc = cell.latent_feat_extractor(post.sample())
        x_prev = xr[:, n_storia - 1]
        out = []
        for _ in range(n_futuro):
            xpe = cell.data_feat_extractor(x_prev)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            lp = cell.latent_feat_extractor(cell.prior(rnn_out).sample())
            g = cell.generativa(lp, rnn_out, x_prev, fiducia=cell.fiducia_previsione).mean()   # v9c: fiducia fissa
            x_prev = cell.con_nave(g, x_prev)                     # v10: la nave resta quella
            lat_enc = lp
            out.append(g)
        o = tf.stack(out, 1)
        o = tf.reshape(o, [K, -1, n_futuro, o.shape[-1]])
        return o if tutte else tf.reduce_mean(o, 0)

    return {"punteggi": punteggi, "proietta": proietta}


_FUNZIONI_INFERENZA = {}


def funzioni_inferenza(model, campioni=16):
    """crea_funzioni_inferenza una volta sola per modello e numero di campioni."""
    chiave = (id(model), int(campioni))
    if chiave not in _FUNZIONI_INFERENZA:
        _FUNZIONI_INFERENZA[chiave] = crea_funzioni_inferenza(model, campioni)
    return _FUNZIONI_INFERENZA[chiave]


def punteggi_a_lotti(model, x, mask, campioni=16, lotto=256):
    """punteggi() su tanti finestre, a lotti. Ritorna un dict di array numpy."""
    f = funzioni_inferenza(model, campioni)["punteggi"]
    parti = [f(x[s:s + lotto], mask[s:s + lotto]) for s in range(0, len(x), lotto)]
    return {k: np.concatenate([np.asarray(p[k]) for p in parti], 0) for k in parti[0]}


def posizioni_previste(ultimo_raw, futuro_raw, feature_order):
    """ultimo_raw (B, D): ultimo punto osservato; futuro_raw (B, n, D): passi previsti,
    entrambi non normalizzati. Ritorna lat, lon (B, n). Con dN/dE (v2) si sommano gli
    spostamenti previsti partendo dall'ultimo punto; senza (v1) si usano Lat/Lon previste."""
    fo = list(feature_order)
    if "dN" in fo and "dE" in fo:
        n = futuro_raw.shape[1]
        lat = np.empty(futuro_raw.shape[:2]); lon = np.empty(futuro_raw.shape[:2])
        la = np.asarray(ultimo_raw[:, fo.index("Latitude")], dtype=np.float64)
        lo = np.asarray(ultimo_raw[:, fo.index("Longitude")], dtype=np.float64)
        for k in range(n):
            la_new = la + np.degrees(futuro_raw[:, k, fo.index("dN")] / EARTH_RADIUS_M)
            lo = lo + np.degrees(futuro_raw[:, k, fo.index("dE")]
                                 / (EARTH_RADIUS_M * np.cos(np.radians(0.5 * (la + la_new)))))
            la = la_new
            lat[:, k], lon[:, k] = la, lo
        return lat, lon
    return futuro_raw[..., fo.index("Latitude")], futuro_raw[..., fo.index("Longitude")]


def previsione_centrale(ultimo_raw, futuri_raw, feature_order):
    """ultimo_raw (B, D): ultimo punto osservato; futuri_raw (K, B, n, D): passi previsti delle K
    traiettorie estratte (proietta con tutte=True), non normalizzati. A ogni passo sceglie fra le K
    posizioni quella piu' vicina alle altre (medoide). Ritorna lat, lon (B, n) e l'indice della
    traiettoria scelta a ogni passo (B, n), per prendere anche SOG, COG... di quel passo.
    Perche' non la media: le K traiettorie si aprono a ventaglio (chi gira a destra, chi a
    sinistra) e la loro media resta indietro, come se la nave rallentasse. Il medoide e' una
    delle posizioni previste davvero. Misurato (v3, 1000 tratti a 300 s): errore mediano a 1 h
    2,70 km contro 3,21 della media; dopo 4 h su una nave dritta la previsione fa l'87% della
    strada contro il 78%."""
    K = futuri_raw.shape[0]
    pos = [posizioni_previste(ultimo_raw, futuri_raw[k], feature_order) for k in range(K)]
    la = np.stack([p[0] for p in pos])                       # (K, B, n)
    lo = np.stack([p[1] for p in pos])
    coslat = np.cos(np.radians(0.5 * (la[:, None] + la[None])))
    dist = np.hypot(la[:, None] - la[None], (lo[:, None] - lo[None]) * coslat)   # (K, K, B, n), in gradi
    j = dist.sum(1).argmin(0)                                # (B, n)
    return np.take_along_axis(la, j[None], 0)[0], np.take_along_axis(lo, j[None], 0)[0], j


# === [notebook: punteggio a orizzonte] ===
FEATURE_ORIZZONTE = ("Latitude", "Longitude", "dN", "dE")   # servono al punteggio a orizzonte (la v1 non ha dN, dE)


def passi_orizzonte(conf, minuti=None):
    """Passi del modello in `minuti` (default ORIZZONTE_MINUTI): 6 a 300 s per 30 minuti."""
    minuti = ORIZZONTE_MINUTI if minuti is None else minuti
    return max(1, int(round(minuti * 60 / conf.get("cadence_sec", 300))))


def _dist_m(la1, lo1, la2, lo2):
    """Distanza in metri fra punti vicini (piano locale)."""
    k = np.cos(np.radians(0.5 * (la1 + la2)))
    return np.hypot(np.radians(la1 - la2) * EARTH_RADIUS_M, np.radians(lo1 - lo2) * EARTH_RADIUS_M * k)


def crea_rollout_orizzonte(model, traiettorie, passi):
    """Funzione TF f(x, origini): x (B, T, D) normalizzate, origini (B, O) interi -> (K, B, O, H, D)
    passi previsti (normalizzati), K = traiettorie, H = passi. Da ogni origine: legge la storia fino
    all'origine con la memoria del modello (latente dal posterior, come proietta), poi genera H passi
    dal prior rimettendo in ingresso la propria previsione. Con la base "dritta_tempo" (v5, v9c) i
    tempi dei ping intermedi sono quelli veri: quando arriva il punto da giudicare si sanno gia'.
    v9c: la fiducia nella tabella e' quella di previsione. La lettura della storia si fa una volta
    sola per tutte le origini della stessa finestra."""
    cell = model.cell
    K, H = int(traiettorie), int(passi)
    Dm = cell.data_size                 # feature previste (x puo' avere dopo le colonne della nave, v10)
    tempi_veri = getattr(cell, "tipo_base", None) == "dritta_tempo"
    fid = getattr(cell, "fiducia_previsione", None)
    m_dt = tf.one_hot(cell.base_indici["delta_t"], cell.data_size, dtype=tf.float32) if tempi_veri else None

    @tf.function(reduce_retracing=True)
    def f(x, origini):
        x = tf.convert_to_tensor(x, tf.float32)
        origini = tf.convert_to_tensor(origini, tf.int32)
        B = tf.shape(x)[0]
        T, D = x.shape[1], x.shape[2]
        O = tf.shape(origini)[1]                              # 1 sulle tracce, 23 per la soglia
        xr = tf.tile(x, [K, 1, 1])
        orr = tf.tile(origini, [K, 1])                        # (K*B, O), righe come xr
        (h, c), lat = cell.get_initial_state(B * K)
        hs, cs, ls = [h], [c], [lat]                          # indice t: memoria dopo aver letto il punto t
        for t in range(1, T):
            xpe = cell.data_feat_extractor(xr[:, t - 1])
            xte = cell.data_feat_extractor(xr[:, t])
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            lat = cell.latent_feat_extractor(post.sample())
            hs.append(h)
            cs.append(c)
            ls.append(lat)
        scegli = lambda l: tf.reshape(tf.gather(tf.stack(l, 1), orr, batch_dims=1), [-1, l[0].shape[-1]])
        h, c, lat = scegli(hs), scegli(cs), scegli(ls)        # (K*B*O, .)
        punto = lambda idx: tf.reshape(tf.gather(xr, idx, batch_dims=1), [-1, D])
        x_prev = punto(orr)
        out = []
        for s in range(H):
            x_t = punto(tf.minimum(orr + 1 + s, T - 1))[:, :Dm] if tempi_veri else None
            xpe = cell.data_feat_extractor(x_prev)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
            lp = cell.latent_feat_extractor(cell.prior(rnn_out).sample())
            g = cell.generativa(lp, rnn_out, x_prev, x_t, fiducia=fid).mean()
            if tempi_veri:
                g = g * (1.0 - m_dt) + x_t * m_dt               # il tempo del ping e' quello vero
            x_prev = cell.con_nave(g, x_prev)                   # v10: la nave resta quella
            lat = lp
            out.append(g)
        return tf.reshape(tf.stack(out, 1), [K, B, O, H, Dm])
    return f


_ROLLOUT_ORIZZONTE = {}


def punteggi_orizzonte(model, conf, stats, x, mask, origini, traiettorie=ORIZZONTE_TRAIETTORIE, minuti=None,
                       lotto=256):
    """Punteggio a orizzonte: per ogni finestra e origine t0 (origini (N, O) interi), dove doveva essere la
    nave secondo il modello H passi dopo (H = passi_orizzonte), confrontato con dove e' davvero.
    Il modello estrae K traiettorie da t0; il centro e' quella in mezzo alle altre (medoide delle K
    posizioni a t0 + H) e la larghezza del ventaglio e' la mediana delle distanze dal centro.
    Punteggio = - distanza(vera, centro) / (larghezza + 50 m): piu' basso = piu' strano. NaN se t0 + H
    non e' un punto vero della finestra. Esempio: nave a 10 nodi che a t0 comincia a girare in tondo;
    dopo 30 minuti il modello la aspetta 9,3 km avanti, con un ventaglio largo 300 m, e lei e' entro
    1 km da t0: distanza dal centro oltre 8 km, punteggio sotto -23. Passo per passo invece ogni
    punto del giro sembra normale."""
    fo = list(conf["feature_order"])
    servono = FEATURE_ORIZZONTE
    if any(k not in fo for k in servono):
        raise ValueError(f"il punteggio a orizzonte richiede le feature {servono}")
    H = passi_orizzonte(conf, minuti)
    chiave = (id(model), int(traiettorie), H)
    if chiave not in _ROLLOUT_ORIZZONTE:
        _ROLLOUT_ORIZZONTE[chiave] = crea_rollout_orizzonte(model, traiettorie, H)
    f = _ROLLOUT_ORIZZONTE[chiave]
    x = np.asarray(x, dtype=np.float32)
    mask = np.asarray(mask)
    origini = np.asarray(origini, dtype=np.int64)
    N, T = mask.shape
    iLa, iLo, iN, iE = (fo.index(k) for k in servono)
    out = np.full(origini.shape, np.nan)
    for s in range(0, N, lotto):
        o = origini[s:s + lotto]
        b = np.arange(len(o))[:, None]
        oc, ac = np.clip(o, 0, T - 1), np.clip(o + H, 0, T - 1)
        p = denormalizza(np.asarray(f(x[s:s + lotto], oc.astype(np.int32))), stats, fo)   # (K, b, O, H, D)
        r = denormalizza(x[s:s + lotto, :, :len(fo)], stats, fo)
        la0, lo0 = r[b, oc, iLa], r[b, oc, iLo]                                            # (b, O)
        la_p = la0[None] + np.degrees(p[..., iN].sum(-1) / EARTH_RADIUS_M)                 # (K, b, O)
        lo_p = lo0[None] + np.degrees(p[..., iE].sum(-1) / (EARTH_RADIUS_M * np.cos(np.radians(la0[None]))))
        j = _dist_m(la_p[:, None], lo_p[:, None], la_p[None], lo_p[None]).sum(1).argmin(0)   # medoide (b, O)
        la_c = np.take_along_axis(la_p, j[None], 0)[0]
        lo_c = np.take_along_axis(lo_p, j[None], 0)[0]
        larghezza = np.median(_dist_m(la_p, lo_p, la_c[None], lo_c[None]), 0)
        d = _dist_m(r[b, ac, iLa], r[b, ac, iLo], la_c, lo_c)
        m = mask[s:s + lotto]
        valido = (o >= 0) & (o + H < T) & (m[b, oc] > 0) & (m[b, ac] > 0)
        out[s:s + lotto] = np.where(valido, -d / (larghezza + 50.0), np.nan)
    return out


def soglia_orizzonte(model, conf, stats, x, mask, traiettorie=ORIZZONTE_TRAIETTORIE, minuti=None,
                     sog_cancello=SOG_CANCELLO_ORIZZONTE, quantile=QUANTILE_ORIZZONTE,
                     origine_min=PASSI_RISCALDAMENTO):
    """Soglia del punteggio a orizzonte da finestre NORMALI (x normalizzate, mask): tutte le origini da
    origine_min in poi, solo quelle con SOG >= sog_cancello all'origine (il cancello: le navi lente
    girano e si fermano spesso e davano quasi tutti i falsi allarmi), quantile dei punteggi. Il dict
    va in soglie["orizzonte"] (soglie_da_validazione) ed e' salvabile in JSON."""
    fo = list(conf["feature_order"])
    H = passi_orizzonte(conf, minuti)
    T = x.shape[1]
    origini = np.arange(origine_min, T - H)
    P = punteggi_orizzonte(model, conf, stats, x, mask, np.broadcast_to(origini, (len(x), len(origini))),
                           traiettorie, minuti)
    sog0 = denormalizza(x[:, :, :len(fo)], stats, fo)[:, origini, fo.index("SOG")]
    ok = np.isfinite(P) & (sog0 >= sog_cancello)
    if not ok.any():
        raise ValueError(f"nessun punto di validazione con SOG >= {sog_cancello} nodi all'origine")
    return {"minuti": ORIZZONTE_MINUTI if minuti is None else minuti, "passi": int(H),
            "traiettorie": int(traiettorie), "sog_cancello": float(sog_cancello), "quantile": float(quantile),
            "origine_min": int(origine_min), "soglia": float(np.quantile(P[ok], quantile)), "n_punti": int(ok.sum())}


# === [notebook: soglie per cella e a contrario] ===
def calcola_soglie(punteggi, lat, lon, cella_deg=CELLA_GRADI, quantile=QUANTILE_SOSPETTO,
                   min_punti=MIN_PUNTI_CELLA, quantile_estremo=QUANTILE_ESTREMO):
    """Mappa delle soglie dai punteggi di punti NORMALI (validazione): per ogni cella di
    cella_deg gradi il quantile dei punteggi; celle con meno di min_punti valori usano
    la soglia globale. In piu' la soglia "estrema" (quantile_estremo di tutti i punteggi):
    sotto di lei un punto e' anomalo anche da solo. Il dict e' salvabile in JSON."""
    p = np.asarray(punteggi, dtype=np.float64).ravel()
    la = np.asarray(lat, dtype=np.float64).ravel()
    lo = np.asarray(lon, dtype=np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(la) & np.isfinite(lo)
    p, la, lo = p[ok], la[ok], lo[ok]
    soglie = {"cella_deg": cella_deg, "quantile": quantile, "min_punti": min_punti,
              "globale": float(np.quantile(p, quantile)), "n_punti": int(len(p)),
              "quantile_estremo": quantile_estremo, "estrema": float(np.quantile(p, quantile_estremo)),
              "celle": {}}
    tab = pd.DataFrame({"i": np.floor(la / cella_deg).astype(int),
                        "j": np.floor(lo / cella_deg).astype(int), "p": p})
    for (i, j), g in tab.groupby(["i", "j"]):
        if len(g) >= min_punti:
            soglie["celle"][f"{i}_{j}"] = float(np.quantile(g["p"].to_numpy(), quantile))
    return soglie


def soglia_per_punti(soglie, lat, lon):
    """Soglia della cella di ogni punto (globale se la cella non e' nella mappa)."""
    c = soglie["cella_deg"]
    lat = np.asarray(lat, dtype=np.float64)
    ci = np.floor(lat / c).astype(int).ravel()
    cj = np.floor(np.asarray(lon, dtype=np.float64) / c).astype(int).ravel()
    celle, g = soglie["celle"], soglie["globale"]
    return np.array([celle.get(f"{i}_{j}", g) for i, j in zip(ci, cj)]).reshape(lat.shape)


def soglie_da_validazione(model, conf, stats, npz_path, max_seq=None, campioni=16, seed=0,
                          scorrevole=FINESTRE_SCORREVOLI, orizzonte=None, nave=None):
    """Soglie per cella dai punteggi delle sequenze di validazione salvate dal training
    (sequences_validation.npz: navi mai viste in training, normalizzate, senza le
    finestre ormeggiate). max_seq: al massimo tante sequenze, a caso (None: tutte).
    scorrevole (finestre scorrevoli in inferenza): i passi validi con almeno
    STORIA_MIN_SOGLIE punti di storia, che hanno una storia simile a quella dei punti
    giudicati dalla finestra scorrevole (31 punti). Prima si usava solo l'ultimo punto delle
    finestre piene: un punto per finestra, troppo pochi per le celle (sui giri in tondo di
    valutazione/confronto_finestre.py il 75% dei punti finiva sulla soglia globale e se ne
    trovava un terzo invece di due terzi).
    Altrimenti (finestre consecutive) tutti i passi validi dopo il riscaldamento.
    orizzonte (default: si' se ORIZZONTE_MINUTI non e' None, con la finestra scorrevole, l'unico modo
    in cui rileva_anomalie_traccia lo usa, e se il modello ha le FEATURE_ORIZZONTE, che la v1 non ha):
    anche la soglia del punteggio a orizzonte (soglia_orizzonte, sulle stesse sequenze), in
    soglie["orizzonte"].
    nave (modelli v10): colonne della nave di ogni sequenza del file (N, C). None: quelle di
    leggi_colonne_nave("validation") se sono tante quante le sequenze (sono quelle delle sequenze di
    validazione della v3, usate da v4 a v10c), altrimenti nave sconosciuta per tutte (con un avviso)."""
    d = np.load(npz_path)
    x, m = d["x"], d["mask"].astype(np.float32)
    if colonne_nave_config(conf) and nave is None:
        try:
            nave = leggi_colonne_nave("validation", conf.get("cadence_sec", 300))
        except FileNotFoundError:
            nave = None
        if nave is None or len(nave) != len(x):
            warnings.warn("colonne della nave delle sequenze di validazione non trovate: nave sconosciuta "
                          "per tutte", stacklevel=2)
            nave = None
    x = attacca_nave(x, conf, nave)
    if max_seq and len(x) > max_seq:
        idx = np.sort(np.random.default_rng(seed).choice(len(x), max_seq, replace=False))
        x, m = x[idx], m[idx]
    fo = list(conf["feature_order"])
    out = punteggi_a_lotti(model, x, m, campioni)
    raw = denormalizza(x[:, :, :len(fo)], stats, fo)
    storia_min = STORIA_MIN_SOGLIE if scorrevole else PASSI_RISCALDAMENTO + 1
    v = m[:, 1:] > 0                     # colonna i = punto i+1 della finestra, che ha i+1 punti di storia
    v[:, :storia_min - 1] = False
    soglie = calcola_soglie(out["elbo"][v], raw[:, 1:, fo.index("Latitude")][v],
                          raw[:, 1:, fo.index("Longitude")][v])
    soglie["scorrevole"] = bool(scorrevole)     # metodo con cui sono fatte: deve essere quello dell'inferenza
    soglie["storia_min"] = int(storia_min)      # punti di storia minimi dei punti usati
    if orizzonte is None:
        orizzonte = ORIZZONTE_MINUTI is not None and bool(scorrevole) and all(k in fo for k in FEATURE_ORIZZONTE)
    if orizzonte:
        soglie["orizzonte"] = soglia_orizzonte(model, conf, stats, x, m)
    return soglie


# Lunghezza massima delle finestre dell'a contrario (24 passi = 2 h a 300 s)
MAX_SEQUENCE_LENGTH = 4 * 6


def calculate_n_event(max_len):
    """Calcola il numero totale di segmenti possibili nella sequenza."""
    n_event = 0
    for ns in range(1, max_len + 1):
        n_ci = max_len - ns + 1
        n_event += n_ci
    return n_event


N_EVENT = calculate_n_event(MAX_SEQUENCE_LENGTH)


def nCr(n, r):
    """Calcola le combinazioni (n su r)."""
    if r < 0 or r > n:
        return 0
    r = min(r, n - r)
    if r == 0:
        return 1
    numer = reduce(op.mul, range(n, n - r, -1), 1)
    denom = reduce(op.mul, range(1, r + 1), 1)
    return numer // denom


def nonzero_segments(x_):
    """Ritorna una lista di indici dei segmenti consecutivi non nulli."""
    result = []
    run = []
    for i, val in enumerate(x_):
        if val != 0:
            run.append(i)
        elif run:
            result.append(run)
            run = []
    if run:
        result.append(run)
    return result


@lru_cache(maxsize=None)
def NFA(ns, k, p=0.1, n_tests=300):
    """
    Number of False Alarms (NFA).
    ns: lunghezza del segmento
    k: numero di punti anomali trovati nel segmento
    p: probabilita' che un punto sia anomalo sotto l'ipotesi nulla (H0)
    (con cache: gli stessi (ns, k) si ripetono moltissime volte)
    """
    b_value = 0
    for t in range(k, ns + 1):
        # Distribuzione Binomiale: probabilita' di avere almeno k successi in ns prove
        b_value += nCr(ns, t) * (p ** t) * ((1 - p) ** (ns - t))
    # L'NFA moltiplica la probabilita' per il numero di test totali effettuati
    return n_tests * b_value


def contrario_detection(v_A_, epsilon=CONTRARIO_EPSILON, p=QUANTILE_SOSPETTO):
    """
    Algoritmo di rilevamento 'A Contrario'.
    INPUT:
        v_A_: vettore binario (1 se il punto e' sospetto, 0 altrimenti)
        epsilon: soglia critica (NFA < epsilon significa anomalia significativa)
        p: probabilita' di un punto sospetto per caso (= quantile delle soglie)
    OUTPUT:
        v_anomalies: vettore che indica i segmenti identificati come anomalie
    """
    v_A_ = np.array(v_A_)
    v_anomalies = np.zeros(len(v_A_))
    max_seq_len = min(MAX_SEQUENCE_LENGTH, len(v_A_))
    if not v_A_.any():
        return v_anomalies
    cum = np.concatenate([[0], np.cumsum(v_A_ != 0)])

    # Analizza tutte le possibili finestre temporali partendo dalla piu' lunga
    for d_ns in range(max_seq_len, 0, -1):
        for d_ci in range(len(v_A_) - d_ns + 1):
            d_k_xi = int(cum[d_ci + d_ns] - cum[d_ci])
            if d_k_xi == 0:
                continue
            # Se la probabilita' casuale di vedere d_k_xi punti e' molto bassa (sotto epsilon)
            # allora il segmento e' un'anomalia reale
            if NFA(d_ns, d_k_xi, p) < epsilon:
                v_anomalies[d_ci: d_ci + d_ns] = 1

    return v_anomalies


# === [notebook: rilevamento sulla traccia di una nave] ===
def rileva_anomalie_traccia(df_nave, model, conf, stats, soglie, epsilon=CONTRARIO_EPSILON,
                            campioni=16, passi_riscaldamento=PASSI_RISCALDAMENTO,
                            scorrevole=FINESTRE_SCORREVOLI, nave=None):
    """Traccia di UNA nave -> DataFrame punto per punto con:
    esito_finestra ("ok", "ormeggiata"), storia (punti prima di lui nella sua finestra),
    punteggio (ELBO del passo), soglia della cella, sospetto (punteggio < soglia), estremo
    (punteggio < soglia estrema: anomalo anche da solo), fermo (lui e il punto prima sotto
    SOG_FERMO_CONTRARIO nodi: un suo sospetto non conta per l'a contrario), punteggio_orizzonte e
    fuori_rotta (solo con soglie["orizzonte"] e finestre scorrevoli: il punto e' lontano da dove il
    modello aspettava la nave ORIZZONTE_MINUTI prima, che allora andava ad almeno
    SOG_CANCELLO_ORIZZONTE nodi; punteggi_orizzonte), buco_segnale (punto estremo dopo un buco di piu'
    di BUCO_SEGNALE_S secondi: segnalato a parte, non e' un'anomalia di movimento), salto_impossibile e
    anomalia (segmento significativo a contrario, punto estremo che non e' un buco nel segnale, punto
    fuori rotta o salto impossibile).
    scorrevole (default): ogni punto e' giudicato dalla finestra che finisce su di lui
    (finestre_scorrevoli), quindi con 31 punti di storia tranne a inizio traccia e dopo un
    buco. Le soglie vanno calcolate allo stesso modo (soglie_da_validazione con scorrevole).
    Altrimenti finestre consecutive (finestre_da_traccia): a ogni taglio la memoria riparte
    da zero. I punti con al massimo passi_riscaldamento punti di storia non danno allarmi;
    le finestre ormeggiate non vengono valutate. L'a contrario gira sui sospetti di tutta
    la traccia.
    Se soglie["scorrevole"] non e' il modo scelto qui (soglie senza il campo: consecutive)
    esce un avviso (warnings): le soglie vanno ricalcolate nello stesso modo.
    I punti impossibili (la nave salta lontano oltre V_MAX_IMPLICITA_NODI e torna: errore
    AIS o posizione falsificata) il modello non li vede: tornano nel risultato al loro
    posto, senza punteggio, con esito_finestra "salto" e anomalia per regola.
    nave (modelli v10): colonne della nave, per esempio colonne_nave_da_ais("Fishing", 24.0); None =
    nave sconosciuta (attacca_nave)."""
    fin = (finestre_scorrevoli(df_nave, conf, stats, nave) if scorrevole
           else finestre_da_traccia(df_nave, conf, stats, nave))
    df = fin["df"]
    n = len(df)
    esito = np.array([""] * n, dtype=object)
    storia = np.full(n, -1, dtype=int)
    punteggio = np.full(n, np.nan)
    punteggio_orizz = np.full(n, np.nan)
    anomalia = np.zeros(n, dtype=bool)
    so = soglie.get("orizzonte")                         # soglie senza orizzonte: niente punteggio a orizzonte
    if so is not None and not scorrevole:
        warnings.warn("punteggio a orizzonte solo con le finestre scorrevoli: qui non si calcola", stacklevel=2)
    soglia_estrema = soglie.get("estrema", -np.inf)     # soglie vecchie senza "estrema": solo a contrario
    modo_soglie = bool(soglie.get("scorrevole", False))   # soglie senza il campo: fatte prima, consecutive
    if modo_soglie != bool(scorrevole):
        nome = {True: "scorrevoli", False: "consecutive"}
        warnings.warn(f"soglie calcolate con finestre {nome[modo_soglie]}, rilevamento con finestre "
                      f"{nome[bool(scorrevole)]}: per giudicare i punti nello stesso modo delle soglie "
                      f"ricalcolale con soglie_da_validazione(..., scorrevole={bool(scorrevole)})", stacklevel=2)
    if scorrevole:
        punto, st = fin["punto"], fin["storia"]
        esito[punto] = fin["esiti"]
        storia[punto] = st
        da_valutare = np.array([k for k, e in enumerate(fin["esiti"]) if e == "ok" and st[k] >= 1], dtype=int)
        if len(da_valutare):
            out = punteggi_a_lotti(model, fin["x"][da_valutare], fin["mask"][da_valutare], campioni)
            # il punto giudicato e' l'ultimo della finestra: passo st - 1 dei punteggi (t = 1..T-1)
            punteggio[punto[da_valutare]] = out["elbo"][np.arange(len(da_valutare)), st[da_valutare] - 1]
        if so is not None and len(da_valutare):
            # origine H passi prima del punto, nella stessa finestra (stesso pezzo di traccia); conta solo se
            # la nave allora andava ad almeno sog_cancello nodi
            H = so["passi"]
            cand = da_valutare[st[da_valutare] - H >= so.get("origine_min", PASSI_RISCALDAMENTO)]
            orig = st[cand] - H
            sog0 = fin["raw"][cand, orig, list(conf["feature_order"]).index("SOG")]
            cand, orig = cand[sog0 >= so["sog_cancello"]], orig[sog0 >= so["sog_cancello"]]
            if len(cand):
                punteggio_orizz[punto[cand]] = punteggi_orizzonte(
                    model, conf, stats, fin["x"][cand], fin["mask"][cand], orig[:, None], so["traiettorie"],
                    so["minuti"])[:, 0]
    else:
        da_valutare = [k for k, e in enumerate(fin["esiti"]) if e == "ok"]
        for k, (i0, i1) in enumerate(fin["righe"]):
            esito[i0:i1] = fin["esiti"][k]
            storia[i0:i1] = np.arange(i1 - i0)
        if da_valutare:
            out = punteggi_a_lotti(model, fin["x"][da_valutare], fin["mask"][da_valutare], campioni)
            for r, k in enumerate(da_valutare):
                i0, i1 = fin["righe"][k]
                punteggio[i0 + 1:i1] = out["elbo"][r, :i1 - i0 - 1]
    valutato = esito == "ok"
    soglia = np.where(valutato, soglia_per_punti(soglie, df["Latitude"].to_numpy(), df["Longitude"].to_numpy()),
                      np.nan)
    with np.errstate(invalid="ignore"):
        sospetto = valutato & np.isfinite(punteggio) & (punteggio < soglia) & (storia > passi_riscaldamento)
        estremo = sospetto & (punteggio < soglia_estrema)
        fuori_rotta = valutato & (punteggio_orizz < so["soglia"]) if so is not None else np.zeros(n, dtype=bool)
    # Nave quasi ferma (lei e il punto prima sotto SOG_FERMO_CONTRARIO): le posizioni ballano e i punteggi
    # sono bassi anche se va tutto bene, quindi i suoi sospetti non contano per l'a contrario. Esempio:
    # peschereccio fermo a 0,3 nodi per un'ora, 12 punti sospetti di fila -> nessun allarme; se pero' un
    # punto e' estremo (es. un salto di 3 km) l'allarme resta.
    fermo = np.zeros(n, dtype=bool)
    if SOG_FERMO_CONTRARIO is not None:
        sog = pd.to_numeric(df["SOG"], errors="coerce").to_numpy(dtype=np.float64)
        sog_prima = np.concatenate([sog[:1], sog[:-1]])
        with np.errstate(invalid="ignore"):
            fermo = (sog < SOG_FERMO_CONTRARIO) & (sog_prima < SOG_FERMO_CONTRARIO)
    conta = sospetto & ~fermo
    # A contrario sulla traccia intera, pezzo per pezzo fra due buchi di tempo, e non finestra per
    # finestra: un tratto anomalo a cavallo di due finestre resta un tratto solo (come GeoTrackNet,
    # che lo applica a tutta la traccia). Con epsilon 1e-9 servono circa 12 sospetti vicini: una
    # finestra da sola, tagliata in due, spesso non li avrebbe.
    max_dt = conf.get("max_delta_t_seconds")
    buchi = df["Timestamp"].diff().dt.total_seconds().to_numpy()
    tagli = [0] + (np.flatnonzero(buchi > max_dt).tolist() if max_dt is not None else []) + [n]
    for a, b in zip(tagli[:-1], tagli[1:]):
        if conta[a:b].any():
            anomalia[a:b] = contrario_detection(conta[a:b].astype(int), epsilon) > 0
    # Punto estremo subito dopo un buco nel segnale: senza ping la nave ha girato o cambiato velocita' e il
    # punto nuovo e' lontano da dove il modello lo aspettava, quindi il punteggio e' basso anche se va tutto
    # bene. Esempio: ping dopo 40 minuti, la nave nel frattempo ha girato: il punto e' a chilometri dalla
    # previsione. Va segnalato a parte (un AIS spento e' un segnale anche lui), non come movimento strano.
    # Sulle tracce normali in movimento era la meta' dei falsi allarmi del punto estremo.
    buco_segnale = np.zeros(n, dtype=bool)
    if BUCO_SEGNALE_S is not None:
        with np.errstate(invalid="ignore"):
            buco_segnale = estremo & (buchi > BUCO_SEGNALE_S)
    anomalia |= estremo & ~buco_segnale
    anomalia |= fuori_rotta
    df = df.copy()
    df["esito_finestra"] = esito
    df["storia"] = storia
    df["punteggio"] = punteggio
    df["soglia"] = soglia
    df["sospetto"] = sospetto
    df["estremo"] = estremo
    df["fermo"] = fermo
    df["punteggio_orizzonte"] = punteggio_orizz
    df["fuori_rotta"] = fuori_rotta
    df["buco_segnale"] = buco_segnale
    df["anomalia"] = anomalia
    df["salto_impossibile"] = False
    if len(fin["tolti"]):
        t = fin["tolti"].copy()
        t["esito_finestra"] = "salto"
        t["storia"] = -1
        t["punteggio"] = np.nan
        t["soglia"] = np.nan
        t["sospetto"] = False
        t["estremo"] = False
        t["fermo"] = False
        t["punteggio_orizzonte"] = np.nan
        t["fuori_rotta"] = False
        t["buco_segnale"] = False
        t["anomalia"] = True
        t["salto_impossibile"] = True
        df = pd.concat([df, t], ignore_index=True).sort_values("Timestamp", kind="stable")
        df = df.reset_index(drop=True)
    return df


# === [notebook: funzioni di Pietro, corrette] ===
def predict_nth_future_point(
    ais_context_df,
    model,
    normalization_stats,
    feature_order,
    nth_point_index,
    conf=None,
    campioni=16,
    centrale=True,
    nave=None,
):
    """
    Predice l'n-esimo punto futuro di una traccia AIS, dato un contesto storico.

    Correzioni v2:
    - il modello legge TUTTA la storia (ultimi seq_len punti) con la sua memoria e poi
      genera i passi futuri (prima partiva dal solo ultimo punto, a memoria vuota);
    - si prende davvero il passo n-esimo (prima l'indice usciva dall'array);
    - con dN/dE, Latitude e Longitude del vettore ritornato sono la posizione ottenuta
      sommando gli spostamenti previsti all'ultimo punto osservato.
    v5: con centrale=True (default) la previsione e' il medoide delle `campioni` traiettorie
    (previsione_centrale), con centrale=False la loro media (come prima, resta indietro).
    v10: nave = colonne della nave (attacca_nave; None = sconosciuta), serve conf del modello.

    Returns:
        np.ndarray: l'n-esimo punto futuro predetto (feature normalizzate), o None.
    """
    if ais_context_df.empty:
        print("Il DataFrame di contesto e' vuoto.")
        return None
    if nth_point_index < 1:
        print("nth_point_index deve essere almeno 1.")
        return None
    fo = list(feature_order)
    conf = conf or config_minima(fo)
    T = conf["seq_len"]
    ctx = ais_context_df.copy()
    ctx["Timestamp"] = pd.to_datetime(ctx["Timestamp"])
    ctx = ctx.sort_values("Timestamp").iloc[-T:]
    x_raw, m, esito = window_to_raw_sequence(ctx, T, fo, conf.get("max_delta_t_seconds"), drop_moored=False)
    if esito != "ok":
        print(f"Contesto non utilizzabile: {esito}")
        return None
    n_storia = int(m.sum())
    x = attacca_nave(normalize_sequences(x_raw[None, :n_storia], normalization_stats, fo), conf, nave)
    proietta = funzioni_inferenza(model, campioni)["proietta"]
    if centrale:
        futuri = np.asarray(proietta(x, n_storia, int(nth_point_index), True, True))    # (K, 1, n, D)
        lat, lon, j = previsione_centrale(x_raw[None, n_storia - 1],
                                          denormalizza(futuri, normalization_stats, fo), fo)
        out = futuri[j[0, -1], 0, nth_point_index - 1].astype(np.float64)
    else:
        futuro = np.asarray(proietta(x, n_storia, int(nth_point_index), True))      # (1, n, D)
        futuro_raw = denormalizza(futuro, normalization_stats, fo)
        lat, lon = posizioni_previste(x_raw[None, n_storia - 1], futuro_raw, fo)
        out = futuro[0, nth_point_index - 1].astype(np.float64)
    for f, v in (("Latitude", lat[0, -1]), ("Longitude", lon[0, -1])):
        out[fo.index(f)] = (v - normalization_stats[f]["mean"]) / normalization_stats[f]["std"]
    return out


def detect_anomaly_future_prediction(
    ais_context_df,
    true_future_df,
    model,
    normalization_stats,
    feature_order,
    seq_len=32,
    anomaly_threshold_factor=None,
    max_delta_t_seconds=3600,
    prediction_steps=1,
    conf=None,
    soglie=None,
    campioni=16,
    nave=None,
):
    """
    Dice se il punto futuro vero (true_future_df, una riga) e' anomalo, dato il contesto.

    v2: si calcola il punteggio del punto (ELBO del passo, con la storia letta dal
    modello) e lo si confronta con le soglie (soglie = calcola_soglie(...) sui dati di
    validazione). Un punto da solo e' anomalo se sta sotto la soglia estrema (lo 0,1%
    piu' basso dei punteggi normali): sotto la soglia della cella (10%) e' solo sospetto,
    perche' ci finisce un punto normale su 10. Con soglie vecchie senza "estrema" si usa
    la soglia della cella. Prima si confrontava una previsione fatta dal solo ultimo
    punto con una soglia di 3 deviazioni standard, che non scattava mai per la posizione.
    anomaly_threshold_factor resta solo per compatibilita'.
    v10: nave = colonne della nave (attacca_nave; None = sconosciuta), serve conf del modello.
    """
    if prediction_steps != 1:
        raise ValueError("Il punteggio e' definito per il punto successivo: prediction_steps=1.")
    if true_future_df.empty or len(true_future_df) != 1:
        print("True future DataFrame must contain exactly one row for comparison.")
        return True
    if soglie is None:
        raise ValueError("Servono le soglie: soglie = calcola_soglie(...) sui dati di validazione.")
    fo = list(feature_order)
    conf = conf or config_minima(fo)
    T = conf.get("seq_len", seq_len)
    combined = pd.concat([ais_context_df, true_future_df], ignore_index=True)
    combined["Timestamp"] = pd.to_datetime(combined["Timestamp"])
    combined = combined.sort_values("Timestamp").iloc[-T:]
    x_raw, m, esito = window_to_raw_sequence(combined, T, fo, max_delta_t_seconds, drop_moored=False)
    if esito != "ok" or m.sum() < 2:
        print(f"Sequenza (contesto + punto futuro) non utilizzabile: {esito}")
        return False
    n = int(m.sum())
    x = attacca_nave(normalize_sequences(x_raw[None], normalization_stats, fo), conf, nave)
    out = funzioni_inferenza(model, campioni)["punteggi"](x, m[None])
    punteggio = float(np.asarray(out["elbo"])[0, n - 2])
    ultimo = combined.iloc[-1]
    soglia = float(soglia_per_punti(soglie, [ultimo["Latitude"]], [ultimo["Longitude"]])[0])
    if "estrema" not in soglie:
        print(f"Punteggio del punto futuro: {punteggio:.2f} | soglia della sua cella: {soglia:.2f}")
        return punteggio < soglia
    print(f"Punteggio del punto futuro: {punteggio:.2f} | soglia della sua cella (sospetto): {soglia:.2f} "
          f"| soglia estrema (anomalo): {soglie['estrema']:.2f}")
    return punteggio < min(soglia, soglie["estrema"])


def evaluate_prediction_accuracy(
    df_full_data,
    model,
    normalization_stats,
    feature_order,
    cadence_sec,
    prediction_lookahead_hours=1,
    context_seq_len=20,
    conf=None,
    max_finestre=300,
    campioni=16,
    plot=True,
    centrale=True,
    navi=None,
):
    """
    Errore della previsione a prediction_lookahead_hours ore su dati veri.

    Per ogni nave (senza i punti impossibili, come nel training) prende finestre di
    context_seq_len punti di storia seguite dai punti futuri, senza buchi, salta quelle
    ormeggiate, fa prevedere il punto finale e lo confronta col vero e con la regola
    "va dritta alla stessa velocita'". centrale: come in predict_nth_future_point.
    Ritorna un dict di liste: errori di latitudine e longitudine (gradi e km),
    distanza (km), SOG (nodi), COG (gradi), e gli stessi per la regola.
    v10: navi = {MMSI: colonne della nave} (attacca_nave); le navi che mancano sono sconosciute.
    """
    fo = list(feature_order)
    conf = conf or config_minima(fo)
    steps = max(1, int(round(prediction_lookahead_hours * 3600 / cadence_sec)))
    max_dt = conf.get("max_delta_t_seconds") or MAX_DELTA_T_SECONDS
    chiavi = ["Latitude_diff_deg", "Longitude_diff_deg", "lat_km", "lon_km", "distanza_km",
              "SOG_diff", "COG_diff_deg", "regola_dritta_distanza_km"]
    ris = {k: [] for k in chiavi}
    km_per_deg = math.pi / 180.0 * EARTH_RADIUS_M / 1000.0
    n_fin = 0
    for mmsi, g in df_full_data.groupby("MMSI", sort=False):
        g = g.copy()
        g["Timestamp"] = pd.to_datetime(g["Timestamp"])
        g = g.sort_values("Timestamp").reset_index(drop=True)
        g = g[~maschera_punti_impossibili(g, conf.get("v_max_implicita_nodi", V_MAX_IMPLICITA_NODI))]
        g = g.reset_index(drop=True)
        L = context_seq_len + steps
        for i in range(0, len(g) - L + 1, L):
            w = g.iloc[i:i + L]
            if (w["Timestamp"].diff().dt.total_seconds().iloc[1:] > max_dt).any():
                continue
            ctx, vero = w.iloc[:context_seq_len], w.iloc[-1]
            if conf.get("moored_radius_m") is not None and is_moored(
                    ctx["Latitude"], ctx["Longitude"], ctx["SOG"],
                    conf["moored_radius_m"], conf["moored_sog_max"]):
                continue
            pred = predict_nth_future_point(ctx, model, normalization_stats, fo, steps, conf, campioni, centrale,
                                            (navi or {}).get(mmsi))
            if pred is None:
                continue
            p = denormalizza(pred[None], normalization_stats, fo)[0]
            lat_p, lon_p = p[fo.index("Latitude")], p[fo.index("Longitude")]
            cog_p = math.degrees(math.atan2(p[fo.index("COG_sin")], p[fo.index("COG_cos")])) % 360
            dlat, dlon = abs(lat_p - vero["Latitude"]), abs(lon_p - vero["Longitude"])
            coslat = math.cos(math.radians(vero["Latitude"]))
            ris["Latitude_diff_deg"].append(dlat)
            ris["Longitude_diff_deg"].append(dlon)
            ris["lat_km"].append(dlat * km_per_deg)
            ris["lon_km"].append(dlon * km_per_deg * coslat)
            ris["distanza_km"].append(math.hypot(dlat * km_per_deg, dlon * km_per_deg * coslat))
            ris["SOG_diff"].append(abs(p[fo.index("SOG")] - vero["SOG"]))
            d = abs(cog_p - vero["COG"] % 360)
            ris["COG_diff_deg"].append(min(d, 360 - d))
            # regola "va dritta": ultima velocita' e rotta per il tempo reale trascorso
            u = ctx.iloc[-1]
            t_s = (vero["Timestamp"] - u["Timestamp"]).total_seconds()
            dist_m = max(u["SOG"], 0) * 0.514444 * t_s
            la_d = u["Latitude"] + math.degrees(dist_m * math.cos(math.radians(u["COG"])) / EARTH_RADIUS_M)
            lo_d = u["Longitude"] + math.degrees(dist_m * math.sin(math.radians(u["COG"]))
                                                 / (EARTH_RADIUS_M * math.cos(math.radians(u["Latitude"]))))
            ris["regola_dritta_distanza_km"].append(
                math.hypot((la_d - vero["Latitude"]) * km_per_deg,
                           (lo_d - vero["Longitude"]) * km_per_deg * coslat))
            n_fin += 1
            if n_fin >= max_finestre:
                break
        if n_fin >= max_finestre:
            break
    print(f"Valutate {n_fin} finestre ({steps} passi = {prediction_lookahead_hours} h nel futuro)")
    for k in ("distanza_km", "regola_dritta_distanza_km", "SOG_diff", "COG_diff_deg"):
        if ris[k]:
            print(f"  {k}: mediana {np.median(ris[k]):.3f}, media {np.mean(ris[k]):.3f}")
    if plot and n_fin:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(f"Accuratezza di predizione a {prediction_lookahead_hours} h ({n_fin} finestre)")
        axes[0].boxplot([ris["distanza_km"], ris["regola_dritta_distanza_km"]])
        axes[0].set_xticks([1, 2], ["modello", "va dritta"]); axes[0].set_title("Distanza (km)")
        for ax, k, t in zip(axes[1:], ("lat_km", "SOG_diff", "COG_diff_deg"),
                            ("Errore latitudine (km)", "Errore SOG (nodi)", "Errore COG (gradi)")):
            ax.boxplot([ris[k]]); ax.set_title(t)
        plt.tight_layout()
        plt.show()
    return ris
