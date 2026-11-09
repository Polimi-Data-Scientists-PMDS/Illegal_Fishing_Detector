"""v9 "base corrente": la v5 con la regola "segui la corrente" (regola_corrente.py) come base
del generativo al posto di "va dritta".

Base della v5: il punto nuovo e' il punto prima spostato di SOG x tempo lungo la COG.
Base della v9 (9 novembre, versione con due tabelle): dalle navi passate nella stessa casella
con la stessa direzione (tabelle dai dati di training: 32 settori da 11,25 gradi, caselle di
0,02 / 0,05 / 0,1 gradi, la piu' fine con almeno 5 punti, attenuazione n / (n + 10)):
  - lo spostamento va lungo COG + giro medio dello spostamento (direzione t -> t+1 meno COG_t);
  - la COG del punto nuovo e' COG + giro medio della COG (COG_t+1 meno COG_t).
I due giri sono diversi: su una nave dritta con corrente laterale la COG resta uguale ma lo
spostamento e' sempre un po' di lato. I giri valgono solo per le navi in movimento (le tabelle
vengono da navi sopra 1 nodo): peso 0 sotto SOG_GIRO[0] nodi, 1 sopra SOG_GIRO[1], in mezzo
lineare. Sotto 0,5 nodi la COG AIS e' spesso il valore vecchio ripetuto (43% dei punti): la
prima versione la girava anche li' e l'ELBO esplodeva (diagnosi_v9_lente.py).
La rete aggiunge la correzione, come nella v5. In previsione, passo dopo passo, la nave segue
cosi' la corrente delle rotte.
Esempio: nave a 10 nodi diretta a 40 gradi in una casella dove le navi dirette fra 33,75 e 45
gradi girano in media di -8 gradi per passo: la base mette il punto nuovo 1543 m lungo 32 gradi.

La tabella resta fissa (non si allena); va salvata col modello (tabella_corrente.npz).
Con la tabella vuota la v9 e' identica alla v5 (controllo in --fumo).

  python esperimento_v9.py --tabella                  # costruisce v9_dati/tabella_corrente.npz e la controlla
  python esperimento_v9.py --fumo                     # controlli con TensorFlow
  python esperimento_v9.py --prova 4000 --lambda 1    # come la prova v7 "nessuna", con la base corrente
  python esperimento_v9.py --completo --lambda 1 --cartella 300s_v9
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import regola_corrente as rc  # noqa: E402

DATI9 = QUI / "v9_dati"
PARAMETRI = {"settori": 32, "griglie": [0.02, 0.05, 0.1], "k_attenua": 10.0, "n_min": 5,
             "sog_min": 1.0, "spostamento_min_m": 30.0, "sog_giro": [1.0, 2.0]}


# ----------------------------------------------------------------------------- tabella (numpy)
def costruisci_tabella(par=PARAMETRI):
    """Per livello: (passo, chiavi, giro dello spostamento, giro della COG), gia' attenuati."""
    conf = json.loads((rc.V3 / "config.json").read_text())
    stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos")
    raw, m = rc.carica_raw(rc.V3 / "sequences.npz", fo, stats, campi)
    ok = m[:, :-1] & m[:, 1:]
    g = lambda f, a, b: raw[f][:, a:b][ok]
    lat, lon, sog = g("Latitude", 0, -1), g("Longitude", 0, -1), g("SOG", 0, -1)
    cog = np.arctan2(g("COG_sin", 0, -1), g("COG_cos", 0, -1))
    cog1 = np.arctan2(g("COG_sin", 1, None), g("COG_cos", 1, None))
    dn, de = g("dN", 1, None), g("dE", 1, None)
    del raw, m, ok
    t = (sog >= par["sog_min"]) & (np.hypot(dn, de) >= par["spostamento_min_m"])
    lat, lon, cog, cog1 = (a[t].astype(np.float64) for a in (lat, lon, cog, cog1))
    disp = np.arctan2(de[t], dn[t]).astype(np.float64)
    print(f"  punti usati {len(lat):,}", flush=True)
    S = par["settori"]
    sett = rc.settore(cog, S)
    livelli = []
    for p in par["griglie"]:
        k = rc.chiavi(lat, lon, p, sett, S)
        u, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        giro = {}
        for nome, ang in (("sp", disp - cog), ("cog", cog1 - cog)):
            giro[nome] = np.arctan2(np.bincount(inv, np.sin(ang)), np.bincount(inv, np.cos(ang)))
        ok = n >= par["n_min"]
        a = n[ok] / (n[ok] + par["k_attenua"])
        livelli.append((p, u[ok], (giro["sp"][ok] * a).astype(np.float32), (giro["cog"][ok] * a).astype(np.float32)))
        print(f"  livello {p}: {ok.sum():,} caselle-settore con almeno {par['n_min']} punti", flush=True)
    return {"S": S, "livelli": livelli, "parametri": par}


def salva_tabella(tab, percorso):
    arr = {"S": np.array(tab["S"]), "passi": np.array([lv[0] for lv in tab["livelli"]]),
           "parametri": np.array(json.dumps(tab["parametri"]))}
    for i, (_, k, d, dc) in enumerate(tab["livelli"]):
        arr[f"chiavi_{i}"], arr[f"delta_{i}"], arr[f"delta_cog_{i}"] = k, d, dc
    np.savez(percorso, **arr)


def leggi_tabella(percorso=None):
    z = np.load(percorso or DATI9 / "tabella_corrente.npz")
    passi = z["passi"].tolist()
    return {"S": int(z["S"]), "parametri": json.loads(str(z["parametri"])),
            "livelli": [(float(p), z[f"chiavi_{i}"], z[f"delta_{i}"], z[f"delta_cog_{i}"]) for i, p in enumerate(passi)]}


def peso_giro(sog, par=PARAMETRI):
    a, b = par["sog_giro"]
    return np.clip((sog - a) / (b - a), 0.0, 1.0)


def delta_np(tab, lat, lon, cog):
    """(giro dello spostamento, giro della COG), radianti, gia' attenuati, della casella piu'
    fine trovata; 0 se nessuna."""
    S = tab["S"]
    sett = rc.settore(cog, S)
    d, dc = np.zeros(len(lat)), np.zeros(len(lat))
    fatto = np.zeros(len(lat), dtype=bool)
    for p, k_tab, d_tab, dc_tab in tab["livelli"]:
        if len(k_tab) == 0:
            continue
        k = rc.chiavi(lat, lon, p, sett, S)
        j = np.clip(np.searchsorted(k_tab, k), 0, len(k_tab) - 1)
        trov = (k_tab[j] == k) & ~fatto
        d[trov] = d_tab[j[trov]]
        dc[trov] = dc_tab[j[trov]]
        fatto |= trov
    return d, dc


def prova_tabella():
    """La tabella salvata deve dare gli stessi errori della regola (regola_corrente.py)."""
    DATI9.mkdir(exist_ok=True)
    tab = costruisci_tabella()
    salva_tabella(tab, DATI9 / "tabella_corrente.npz")
    tab = leggi_tabella()
    conf = json.loads((rc.V3 / "config.json").read_text())
    stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
    raw, m = rc.carica_raw(QUI / "v6_dati" / "sequences_validation_12000.npz", fo, stats, campi)
    t0, H = 19, 12
    sog = raw["SOG"]
    ok = m[:, t0:t0 + H + 1].min(1) & (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    r = {f: a[ok] for f, a in raw.items()}
    lat, lon = r["Latitude"][:, t0].astype(np.float64), r["Longitude"][:, t0].astype(np.float64)
    cog = np.arctan2(r["COG_sin"][:, t0], r["COG_cos"][:, t0]).astype(np.float64)
    v = np.maximum(r["SOG"][:, t0], 0) * rc.NODO
    pn = pe = 0.0
    E = []
    w = peso_giro(r["SOG"][:, t0].astype(np.float64))
    for s in range(H):
        d_sp, d_cog = delta_np(tab, lat, lon, cog)
        rotta = cog + w * d_sp
        cog = cog + w * d_cog
        passo = v * r["delta_t"][:, t0 + 1 + s]
        dn, de = passo * np.cos(rotta), passo * np.sin(rotta)
        pn, pe = pn + dn, pe + de
        lat = lat + np.degrees(dn / rc.R)
        lon = lon + np.degrees(de / (rc.R * np.cos(np.radians(lat))))
        vn = np.cumsum(r["dN"][:, t0 + 1:t0 + 2 + s], 1)[:, -1]
        ve = np.cumsum(r["dE"][:, t0 + 1:t0 + 2 + s], 1)[:, -1]
        E.append(np.hypot(pn - vn, pe - ve))
    E = np.stack(E, 1)
    print(f"tabella salvata, regola su {ok.sum()} finestre: errore mediano 6 passi {np.median(E[:, 5]):.0f} m, "
          f"12 passi {np.median(E[:, 11]):.0f} m (diagnosi_v9.py, due tabelle: 509 e 1469)",
          flush=True)


# ----------------------------------------------------------------------------- modello (TensorFlow)
def _tf():
    import esperimento_v6 as e6
    import esperimento_v7 as e7
    return e6, e7, e6.til, e6.tf


e6, e7, til, tf = _tf()


class _Tabella:
    """Contenitore semplice (Keras non lo traccia): costanti della tabella."""

    def __init__(self, tab):
        self.S = int(tab["S"])
        self.livelli = [(float(p), tf.constant(k, tf.int64), tf.constant(d, tf.float32), tf.constant(dc, tf.float32))
                        for p, k, d, dc in tab["livelli"]]
        self.sog_giro = tuple(float(v) for v in tab["parametri"].get("sog_giro", (1.0, 2.0)))


class VRNNCellCorrente(til.VRNNCell):
    def imposta_corrente(self, tab):
        object.__setattr__(self, "_tab_corrente", _Tabella(tab))

    def gira(self, lat, lon, cog):
        t = self._tab_corrente
        S = t.S
        due_pi = 2.0 * math.pi
        sett = tf.math.floormod(tf.cast(tf.floor(tf.math.floormod(cog, due_pi) / (due_pi / S)), tf.int64), S)
        d = tf.zeros_like(lat)
        dc = tf.zeros_like(lat)
        fatto = tf.zeros_like(lat, dtype=tf.bool)
        for passo, chiavi, delta, delta_cog in t.livelli:
            if chiavi.shape[0] == 0:
                continue
            iy = tf.cast(tf.floor(lat / passo), tf.int64) + 100000
            ix = tf.cast(tf.floor(lon / passo), tf.int64) + 100000
            k = (iy * 1000000 + ix) * S + sett
            j = tf.minimum(tf.searchsorted(chiavi, k, out_type=tf.int64), chiavi.shape[0] - 1)
            trov = tf.logical_and(tf.equal(tf.gather(chiavi, j), k), tf.logical_not(fatto))
            d = tf.where(trov, tf.gather(delta, j), d)
            dc = tf.where(trov, tf.gather(delta_cog, j), dc)
            fatto = tf.logical_or(fatto, trov)
        return d, dc

    def media_base(self, x_prev, dt=None):
        if self.tipo_base is None:
            return None
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * til.NODO_MS * tf.maximum(tempo, 0.0)
        s, c = raw[:, i["COG_sin"]], raw[:, i["COG_cos"]]
        lat, lon = raw[:, i["Latitude"]], raw[:, i["Longitude"]]
        cog = tf.atan2(s, c)
        d_sp, d_cog = self.gira(lat, lon, cog)
        a, b = self._tab_corrente.sog_giro
        w = tf.clip_by_value((raw[:, i["SOG"]] - a) / (b - a), 0.0, 1.0)     # solo navi in movimento
        rotta = cog + w * d_sp
        cog_nuova = cog + w * d_cog
        # come la v5 (dn = d * COG_cos): la lunghezza del vettore COG resta, quindi in previsione
        # una COG incerta (vettore corto) accorcia il passo; con delta 0 e' esattamente la base v5
        modulo = tf.sqrt(s * s + c * c)
        dn, de = d * modulo * tf.cos(rotta), d * modulo * tf.sin(rotta)
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        colonne[i["COG_sin"]], colonne[i["COG_cos"]] = modulo * tf.sin(cog_nuova), modulo * tf.cos(cog_nuova)
        m_grado = math.pi / 180.0 * til.EARTH_RADIUS_M
        colonne[i["Latitude"]] = lat + dn / m_grado
        colonne[i["Longitude"]] = lon + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std


def modello_v9(conf, pesi, tab):
    c = e7.cella_da_config(conf, classe=VRNNCellCorrente)
    c.imposta_corrente(tab)
    m = til.VRNN(c)
    m(np.zeros((1, conf["seq_len"], conf["data_dim"]), np.float32), training=False)
    if pesi:
        m.load_weights(pesi)
    return m


class VRNNCellFiducia(VRNNCellCorrente):
    """v9c: la rete decide punto per punto quanto fidarsi della tabella.
    base = base v5 + a * (base corrente - base v5), con a = 1 + Dense(latente, uscita LSTM): due
    numeri, uno per posizione e spostamento (Lat, Lon, dN, dE) e uno per la COG.
    Perche': nella v9b la rete aggiunge la sua correzione ma non vede di quanto la tabella ha girato
    la nave, quindi dove la tabella sbaglia (una nave che va dritta in una casella dove in media si
    gira) non puo' rimediare; con a puo' tornare verso "va dritta" (a = 0) o girare di piu' (a > 1).
    Con il Dense a zero a = 1 e la v9c e' identica alla v9b."""

    def imposta_fiducia(self):
        i = self.base_indici
        M = np.zeros((2, self.data_size), np.float32)
        for f in ("Latitude", "Longitude", "dN", "dE"):
            M[0, i[f]] = 1.0
        for f in ("COG_sin", "COG_cos"):
            M[1, i[f]] = 1.0
        object.__setattr__(self, "_fid_M", tf.constant(M))
        object.__setattr__(self, "_fid_resto", tf.constant((1.0 - M.sum(0))[None, :]))

    def base_mista(self, a, x_prev, dt=None):
        b0 = til.VRNNCell.media_base(self, x_prev, dt)
        b1 = VRNNCellCorrente.media_base(self, x_prev, dt)
        return b0 + (tf.matmul(a, self._fid_M) + self._fid_resto) * (b1 - b0)

    def generativa(self, latent_encoded, rnn_out, x_prev, x_t=None):
        forza = getattr(self, "_fid_forza", None)      # solo per le prove: fiducia fissa (es. 1 = v9b)
        if forza is None:
            a = 1.0 + self.fiducia(tf.concat([latent_encoded, rnn_out], axis=-1))
        else:
            a = tf.zeros_like(rnn_out[:, :2]) + float(forza)
        j = self.base_indici["delta_t"]
        if x_t is None:          # come la v5: prima il delta_t previsto, poi la base con quel tempo
            prima = self.generative(latent_encoded, rnn_out, base=self.base_mista(a, x_prev))
            norm = prima.mean()[:, j]
        else:
            norm = x_t[:, j]
        dt = norm * self.base_std[j] + self.base_media[j]
        return self.generative(latent_encoded, rnn_out, base=self.base_mista(a, x_prev, dt))

    def fiducia_valori(self, latent_encoded, rnn_out):
        return 1.0 + self.fiducia(tf.concat([latent_encoded, rnn_out], axis=-1))


class TrainerRolloutPieno(e6.TrainerPassi):
    """v9c: nella perdita a piu' passi (e negli errori di previsione) la previsione segue la tabella
    per intero (fiducia 1), come si fara' in inferenza; l'ELBO usa la fiducia appresa. Il cambio si
    fa quando tf.function traccia il grafo, quindi resta dentro il grafo giusto."""

    def rollout(self, *a, **k):
        cell = self.model.cell
        object.__setattr__(cell, "_fid_forza", getattr(cell, "_fid_previsione", None) or 1.0)
        try:
            return super().rollout(*a, **k)
        finally:
            object.__setattr__(cell, "_fid_forza", None)


STRATI_V5 = ("data_feat_extractor", "latent_feat_extractor", "prior", "approx_posterior", "generative", "rnn_cell")


def modello_v9c(conf, pesi, tab, da_v5=True):
    """da_v5=True: pesi di una v5 (copiati strato per strato, fiducia a zero, quindi = v9b);
    False: pesi di una v9c salvata."""
    c = e7.cella_da_config(conf, classe=VRNNCellFiducia)
    c.fiducia = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros",
                                      name="fiducia_corrente")
    c.imposta_corrente(tab)
    c.imposta_fiducia()
    m = til.VRNN(c)
    m(np.zeros((1, conf["seq_len"], conf["data_dim"]), np.float32), training=False)
    ids = [id(v) for v in m.trainable_variables]
    if len(ids) != len(set(ids)) or not any("fiducia" in v.path for v in m.trainable_variables):
        raise RuntimeError("variabili della v9c non tracciate bene")
    if pesi and da_v5:
        v = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
        for nome in STRATI_V5:
            getattr(c, nome).set_weights(getattr(v.cell, nome).get_weights())
    elif pesi:
        m.load_weights(pesi)
    return m


def fumo_c():
    """Controlli della v9c: = v9b all'inizio, gradiente fino alla fiducia, training senza errori."""
    tab = leggi_tabella()
    xt, mt, xv, mv = e6.carica_piccoli()
    conf = e6.leggi(e6.V5)
    pesi = str(e6.V5 / "weights" / "weights_epoch028.weights.h5")
    m5 = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
    mb = modello_v9(conf, pesi, tab)
    mc = modello_v9c(conf, pesi, tab)
    diff = max(float(np.max(np.abs(a - b))) for n in STRATI_V5
               for a, b in zip(getattr(m5.cell, n).get_weights(), getattr(mc.cell, n).get_weights()))
    print(f"pesi copiati: differenza massima con la v5 {diff:.1e} (deve essere 0)", flush=True)
    tf.random.set_seed(1)
    b = e6.TrainerPassi(mb, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(xv[:2000], mv[:2000])
    tf.random.set_seed(1)
    c = e6.TrainerPassi(mc, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(xv[:2000], mv[:2000])
    print(f"fiducia a zero: v9b ELBO {b['elbo']:.4f} passi {b['passi']:.4f} | v9c ELBO {c['elbo']:.4f} "
          f"passi {c['passi']:.4f} (devono coincidere a meno del rumore)", flush=True)
    tr = e6.TrainerPassi(mc, tf.keras.optimizers.Adam(5e-5), lam=1.0)
    k0 = mc.cell.fiducia.kernel.numpy().copy()
    for s in range(20):
        tr.train_step(xt[s * 32:(s + 1) * 32], mt[s * 32:(s + 1) * 32])
    k1 = mc.cell.fiducia.kernel.numpy()
    print(f"20 passi di training senza errori; la fiducia si e' mossa di {np.abs(k1 - k0).max():.2e} "
          f"(deve essere > 0)", flush=True)
    import tempfile, os
    f = os.path.join(tempfile.mkdtemp(dir=str(QUI)), "v9c.weights.h5")
    mc.save_weights(f)
    m2 = modello_v9c(conf, f, tab, da_v5=False)
    d2 = max(float(np.max(np.abs(a - b))) for a, b in zip(mc.get_weights(), m2.get_weights()))
    print(f"salva e rileggi: differenza {d2:.1e} (deve essere 0)", flush=True)


def forza_fiducia(lam, valori=(None, 0.0, 0.5, 1.0)):
    """Previsione dei pesi della prova v9c con la fiducia fissata a mano (None = quella appresa)."""
    tab = leggi_tabella()
    _, _, xv, mv = e6.carica_piccoli()
    conf = e6.leggi(e6.V5)
    pesi = str(DATI9 / f"prova_fiducia_l{lam}.weights.h5")
    for f in valori:
        m = modello_v9c(conf, pesi, tab, da_v5=False)
        object.__setattr__(m.cell, "_fid_forza", f)
        tr = e6.TrainerPassi(m, tf.keras.optimizers.Adam(1e-5), lam=1.0)
        nome = "appresa" if f is None else f"fissa {f}"
        e6.stampa_errori(e6.riassunto_errori(*e6.errori_orizzonte(tr, xv, mv)), f"v9c prova lambda {lam}, fiducia {nome}: ")


def tabella_vuota(tab):
    return {"S": tab["S"], "parametri": tab["parametri"],
            "livelli": [(p, np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros(0, np.float32))
                        for p, _, _, _ in tab["livelli"]]}


def fumo():
    tab = leggi_tabella()
    xt, mt, xv, mv = e6.carica_piccoli()
    conf = e6.leggi(e6.V5)
    pesi = str(e6.V5 / "weights" / "weights_best.weights.h5")
    m5 = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
    m0 = modello_v9(conf, pesi, tabella_vuota(tab))
    diff = max(float(np.max(np.abs(a - b))) for a, b in zip(m5.get_weights(), m0.get_weights()))
    print(f"pesi caricati: differenza massima con la v5 {diff:.1e} (deve essere 0)", flush=True)
    tf.random.set_seed(1)
    a = e6.TrainerPassi(m5, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(xv[:2000], mv[:2000])
    tf.random.set_seed(1)
    b = e6.TrainerPassi(m0, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(xv[:2000], mv[:2000])
    print(f"tabella vuota: v5 ELBO {a['elbo']:.4f} passi {a['passi']:.4f} | v9 ELBO {b['elbo']:.4f} passi "
          f"{b['passi']:.4f} (devono coincidere a meno del rumore)", flush=True)
    # TensorFlow contro numpy: stesso delta sugli stessi punti
    cell = modello_v9(conf, pesi, tab).cell
    fo = list(conf["feature_order"])
    st = conf["base_stats"]
    raw = {f: xv[..., fo.index(f)] * st[f]["std"] + st[f]["mean"] for f in ("Latitude", "Longitude", "COG_sin", "COG_cos")}
    ok = mv > 0
    lat, lon = raw["Latitude"][ok][:50000], raw["Longitude"][ok][:50000]
    cog = np.arctan2(raw["COG_sin"][ok][:50000], raw["COG_cos"][ok][:50000])
    d_tf, dc_tf = (v.numpy() for v in cell.gira(tf.constant(lat, tf.float32), tf.constant(lon, tf.float32),
                                                tf.constant(cog, tf.float32)))
    d_np, dc_np = delta_np(tab, lat.astype(np.float64), lon.astype(np.float64), cog.astype(np.float64))
    print(f"giri TF contro numpy su {len(lat)} punti: spostamento uguale nel {np.mean(np.abs(d_tf - d_np) < 1e-5):.2%}, "
          f"COG nel {np.mean(np.abs(dc_tf - dc_np) < 1e-5):.2%}; |giro| medio spostamento "
          f"{np.degrees(np.abs(d_np)).mean():.2f}, COG {np.degrees(np.abs(dc_np)).mean():.2f} gradi", flush=True)
    m9 = modello_v9(conf, pesi, tab)
    tf.random.set_seed(1)
    c9 = e6.TrainerPassi(m9, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(xv[:2000], mv[:2000])
    print(f"con la tabella, senza training: v9 ELBO {c9['elbo']:.4f} passi {c9['passi']:.4f} (v5 {a['elbo']:.4f} "
          f"{a['passi']:.4f})", flush=True)
    for nome, mod in (("v5", m5), ("v9 senza training (pesi v5)", m9)):
        tr = e6.TrainerPassi(mod, tf.keras.optimizers.Adam(1e-5), lam=1.0)
        e6.stampa_errori(e6.riassunto_errori(*e6.errori_orizzonte(tr, xv, mv)), f"{nome}: ")
    tr = e6.TrainerPassi(m9, tf.keras.optimizers.Adam(5e-5), lam=1.0)
    for s in range(20):
        tr.train_step(xt[s * 32:(s + 1) * 32], mt[s * 32:(s + 1) * 32])
    print("20 passi di training senza errori", flush=True)


def prova(n_passi, lam, lr=5e-5, vuota=False, fiducia=False, rollout_pieno=False):
    """Come esperimento_v7.prova "nessuna" (stesso seme, stessi lotti), con la base corrente.
    Parte dalla v5 all'epoca 28 (come la v6 e la v9 complete; weights_best intanto cambia).
    vuota=True: controllo con la tabella vuota (= base v5, cioe' la v6 in piccolo)."""
    tab = leggi_tabella()
    if vuota:
        tab = tabella_vuota(tab)
    xt, mt, xv, mv = e6.carica_piccoli()
    conf = e6.leggi(e6.V5)
    pesi = str(e6.V5 / "weights" / "weights_epoch028.weights.h5")
    tf.random.set_seed(42)
    model = modello_v9c(conf, pesi, tab) if fiducia else modello_v9(conf, pesi, tab)
    Tr = TrainerRolloutPieno if rollout_pieno else e6.TrainerPassi
    tr = Tr(model, tf.keras.optimizers.Adam(lr), lam=lam)
    rng = np.random.default_rng(42)
    t0 = time.time()
    for s in range(1, n_passi + 1):
        i = rng.choice(len(xt), 32, replace=False)
        tr.train_step(xt[i], mt[i])
        if s % 500 == 0:
            print(f"  corrente passo {s}: elbo {float(tr.trackers['elbo'].result()):.4f} "
                  f"passi {float(tr.trackers['passi'].result()):.4f}", flush=True)
            for k in tr.trackers.values():
                k.reset_state()
    v = tr.valuta(xv, mv)
    e = e6.riassunto_errori(*e6.errori_orizzonte(tr, xv, mv))
    nome = "controllo tabella vuota" if vuota else ("base corrente con fiducia (v9c)" if fiducia else "base corrente")
    if rollout_pieno:
        nome += ", previsione a fiducia piena"
    print(f"{nome} (da 300s_v5 epoca 28, lambda {lam}): {n_passi} passi in {time.time() - t0:.0f} s, "
          f"ELBO {v['elbo']:.4f} passi {v['passi']:.4f}", flush=True)
    e6.stampa_errori(e, "  ")
    suff = ("_vuota" if vuota else "") + ("_fiducia" if fiducia else "") + ("_pieno" if rollout_pieno else "")
    model.save_weights(str(DATI9 / f"prova{suff}_l{lam}.weights.h5"))
    if fiducia:
        a = []
        cell = model.cell
        for k in range(0, 2000, 500):
            xb = tf.constant(xv[k:k + 500], tf.float32)
            st = cell.get_initial_state(batch_size=xb.shape[0])
            for t in range(1, xb.shape[1]):
                out = cell(inputs=(xb[:, t - 1], xb[:, t], tf.ones([xb.shape[0]])), state=st, training=False)
                rnn_in = tf.concat([cell.data_feat_extractor(xb[:, t - 1]), st[1]], -1)
                ro, _ = cell.rnn_cell(rnn_in, states=st[0], training=False)
                a.append(cell.fiducia_valori(cell.latent_feat_extractor(cell.prior(ro).loc), ro).numpy())
                st = out["state"]
        a = np.concatenate(a)
        print(f"  fiducia (latente a priori) posizione: mediana {np.median(a[:, 0]):.2f} (10-90% "
              f"{np.percentile(a[:, 0], 10):.2f}-{np.percentile(a[:, 0], 90):.2f}); COG: mediana "
              f"{np.median(a[:, 1]):.2f} ({np.percentile(a[:, 1], 10):.2f}-{np.percentile(a[:, 1], 90):.2f})", flush=True)
    (QUI / f"v9_prova_l{lam}{suff}.json").write_text(json.dumps({"valutazione": v, "errori": e}, indent=1))


def completo(cartella, lam, lr=5e-5, epoche=12, pazienza=3, lr_pazienza=2, fiducia=False, rollout_pieno=False):
    """Fine-tuning completo con la base corrente: stesso ciclo di esperimento_v7.completo."""
    import datetime
    import shutil
    tab = leggi_tabella()
    out = e6.CK / cartella
    wdir = out / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    conf = e6.leggi(e6.V5)
    # stessi pesi di partenza della v6 completa: la v5 all'epoca 28, che era la migliore quando la v6 e'
    # partita (01:04 del 9 novembre); intanto la v5 continua e weights_best cambia
    pesi0 = str(e6.V5 / "weights" / "weights_epoch028.weights.h5")
    conf_out = dict(conf)
    conf_out["model_tag"] = "v9c" if fiducia else "v9"
    conf_out["perdita_passi"] = {"lambda": lam, "origini": [11, 19], "passi": 12, "scala_m": 1000.0,
                                 "latente": "media", "tempo_vero": True, "fine_tuning_da": pesi0,
                                 "learning_rate_fine_tuning": lr}
    conf_out["base_corrente"] = {"file": "tabella_corrente.npz", **tab["parametri"],
                                 "fonte": str(rc.V3 / "sequences.npz"), "fiducia": bool(fiducia),
                                 "fiducia_previsione": 1.0 if rollout_pieno else None}
    (out / "config.json").write_text(json.dumps(conf_out, indent=2))
    salva_tabella(tab, out / "tabella_corrente.npz")
    shutil.copy2(e6.V5 / "normalization_stats.json", out / "normalization_stats.json")
    (out / "dati_usati.json").write_text(json.dumps({
        "nota": "stesse sequenze della v3 (non copiate per non occupare disco)",
        "training": str(e6.V3 / "sequences.npz"), "validazione": str(e6.V3 / "sequences_validation.npz")}, indent=2))
    stato = {"best": None, "best_epoch": None, "senza": 0}
    start = 1
    model = modello_v9c(conf, pesi0, tab) if fiducia else modello_v9(conf, pesi0, tab)
    if (out / "last_epoch.json").exists():
        inf_ = json.loads((out / "last_epoch.json").read_text())
        stato.update({k: inf_[k] for k in stato})
        start = inf_["last_epoch"] + 1
        lr = inf_["learning_rate"]
        model.load_weights(str(wdir / f"weights_epoch{start - 1:03d}.weights.h5"))
        print(f"[RESUME] riprendo dall'epoca {start}", flush=True)
    print(f"partenza: {pesi0} + base corrente", flush=True)
    Tr = TrainerRolloutPieno if rollout_pieno else e6.TrainerPassi
    tr = Tr(model, tf.keras.optimizers.Adam(lr), lam=lam)
    d = np.load(e6.V3 / "sequences.npz")
    x, m = d["x"], d["mask"]
    dv = np.load(e6.V3 / "sequences_validation.npz")
    xv, mv = dv["x"], dv["mask"]
    iv = np.sort(np.random.default_rng(0).choice(len(xv), 12000, replace=False))
    log = out / "training_log.csv"
    if start == 1:
        v = tr.valuta(xv, mv)
        e = e6.riassunto_errori(*e6.errori_orizzonte(tr, xv[iv], mv[iv]))
        print(f"v9 di partenza (pesi v5): validazione ELBO {v['elbo']:.4f} passi {v['passi']:.4f} "
              f"totale {v['totale']:.4f}", flush=True)
        e6.stampa_errori(e, "  ")
        (out / "partenza.json").write_text(json.dumps({"valutazione": v, "errori": e}, indent=1))
    for ep in range(start, epoche + 1):
        t0 = time.time()
        for k in tr.trackers.values():
            k.reset_state()
        idx = np.random.default_rng(1000 + ep).permutation(len(x))
        for s_ in range(len(x) // 32):
            i = np.sort(idx[s_ * 32:(s_ + 1) * 32])
            tr.train_step(x[i], m[i])
            if (s_ + 1) % 1000 == 0:
                print(f"[Epoca {ep:03d} | passo {s_ + 1:05d}] " + "  ".join(
                    f"{k} {float(v.result()):.4f}" for k, v in tr.trackers.items())
                    + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        tm = {k: float(v.result()) for k, v in tr.trackers.items()}
        v = tr.valuta(xv, mv)
        e = e6.riassunto_errori(*e6.errori_orizzonte(tr, xv[iv], mv[iv]))
        lr_ora = float(tr.optimizer.learning_rate.numpy())
        meglio = stato["best"] is None or v["totale"] < stato["best"]
        if meglio:
            stato.update(best=v["totale"], best_epoch=ep, senza=0)
        else:
            stato["senza"] += 1
        print(f"\nEpoca {ep:03d}: training loss {tm['loss']:.4f} (elbo {tm['elbo']:.4f}, passi {tm['passi']:.4f}) | "
              f"validazione elbo {v['elbo']:.4f} passi {v['passi']:.4f} totale {v['totale']:.4f}"
              + ("  <- nuovo migliore" if meglio else f"  ({stato['senza']} senza miglioramento)")
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        e6.stampa_errori(e, "  ")
        nuovo = not log.exists()
        with open(log, "a") as f:
            if nuovo:
                f.write("epoch,loss,elbo,passi,val_elbo,val_passi,val_totale,err6_modello,err6_regola,"
                        "err12_modello,err12_regola,learning_rate,epoch_time_min,timestamp\n")
            f.write(f"{ep},{tm['loss']:.6f},{tm['elbo']:.6f},{tm['passi']:.6f},{v['elbo']:.6f},{v['passi']:.6f},"
                    f"{v['totale']:.6f},{e['modello_6']:.1f},{e['regola_6']:.1f},{e['modello_12']:.1f},"
                    f"{e['regola_12']:.1f},{lr_ora:.3e},{(time.time() - t0) / 60:.2f},"
                    f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        if stato["senza"] > 0 and stato["senza"] % lr_pazienza == 0 and lr_ora > til.cfg.lr_min:
            tr.optimizer.learning_rate.assign(max(lr_ora / 2, til.cfg.lr_min))
            print(f"[LR] {lr_ora:.2e} -> {max(lr_ora / 2, til.cfg.lr_min):.2e}", flush=True)
        model.save_weights(str(wdir / f"weights_epoch{ep:03d}.weights.h5"))
        if meglio:
            model.save_weights(str(wdir / "weights_best.weights.h5"))
        (out / "last_epoch.json").write_text(json.dumps({
            "last_epoch": ep, "learning_rate": float(tr.optimizer.learning_rate.numpy()), **stato}))
        print(flush=True)
        if stato["senza"] >= pazienza:
            print(f"[STOP] {pazienza} epoche senza miglioramento; migliore {stato['best_epoch']}", flush=True)
            break
    print(f"fine: migliore epoca {stato['best_epoch']} (totale {stato['best']:.4f})", flush=True)


def carica_v9(cartella, pesi="best"):
    cart = e6.CK / cartella
    conf = e6.leggi(cart)
    tab = leggi_tabella(cart / "tabella_corrente.npz")
    base_conf = {k: v for k, v in conf.items() if k not in ("base_corrente",)}
    nome = "weights_best.weights.h5" if pesi == "best" else f"weights_epoch{int(pesi):03d}.weights.h5"
    if conf["base_corrente"].get("fiducia"):
        m = modello_v9c(base_conf, str(cart / "weights" / nome), tab, da_v5=False)
        # fiducia da usare in previsione (None = quella appresa): chi prevede la imposta in
        # _fid_forza mentre fa la previsione (TrainerRolloutPieno, punteggio_orizzonte)
        object.__setattr__(m.cell, "_fid_previsione", conf["base_corrente"].get("fiducia_previsione"))
        return m, conf
    return modello_v9(base_conf, str(cart / "weights" / nome), tab), conf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tabella", action="store_true")
    ap.add_argument("--fumo", action="store_true")
    ap.add_argument("--prova", type=int, default=0)
    ap.add_argument("--vuota", action="store_true", help="con --prova: controllo a tabella vuota")
    ap.add_argument("--fiducia", action="store_true", help="v9c: la rete decide quanto fidarsi della tabella")
    ap.add_argument("--fumo-c", dest="fumo_c", action="store_true")
    ap.add_argument("--forza", action="store_true", help="previsione della prova v9c con fiducia fissa")
    ap.add_argument("--rollout-pieno", dest="rollout_pieno", action="store_true",
                    help="v9c: perdita a piu' passi con fiducia 1 nella previsione")
    ap.add_argument("--completo", action="store_true")
    ap.add_argument("--cartella", default="300s_v9")
    ap.add_argument("--epoche", type=int, default=12, help="con --completo: ultima epoca (si riprende da last_epoch.json)")
    ap.add_argument("--lambda", dest="lam", type=float, default=1.0)
    a = ap.parse_args()
    if a.tabella:
        prova_tabella()
    if a.fumo:
        fumo()
    if a.fumo_c:
        fumo_c()
    if a.forza:
        forza_fiducia(a.lam)
    if a.prova:
        prova(a.prova, a.lam, vuota=a.vuota, fiducia=a.fiducia, rollout_pieno=a.rollout_pieno)
    if a.completo:
        completo(a.cartella, a.lam, fiducia=a.fiducia, rollout_pieno=a.rollout_pieno, epoche=a.epoche)
