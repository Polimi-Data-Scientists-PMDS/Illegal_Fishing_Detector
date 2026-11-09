"""v10: la v9c 36 piu' il tipo di nave (9 novembre, fase 2 del piano dopo le misure 1–3).

Due cose in piu' rispetto alla v9c:
1. Tabella corrente per gruppo di navi (pesca / merci e cisterne / passeggeri / altre): nella casella
   si usa prima il giro medio delle navi dello stesso gruppo; se la casella del gruppo non ha almeno
   5 punti, si passa al livello piu' grosso del gruppo e poi alla tabella di tutte le navi
   (tabella_per_tipo.py, "4 gruppi, poi unica": -3% a 1 ora sulla regola senza rete; merci -5%,
   passeggeri -13%, pescherecci +3%).
2. Tipo e lunghezza della nave in ingresso, come la v8 ma solo con campi che non cambiano lungo la
   traccia: categoria (8 numeri, uno solo a 1) e log(1+L)/log(401) con "presente". Entrano
   nell'estrattore delle feature con un MLP piccolo il cui ultimo strato parte da zero. Con il tipo
   la rete puo' anche imparare a fidarsi meno della tabella dove non serve (pescherecci).
Niente ROT, prua, stato di navigazione: nei bivi non aiutano (bivi_campi.py), e nel test delle
anomalie resterebbero quelli della traccia vera anche dove l'anomalia inserita cambia il moto.

Ingresso per punto: [8 feature | gruppo | 8 categorie | lunghezza, lunghezza_ok] = 19 colonne; le
11 colonne in piu' sono uguali in tutti i punti della sequenza. Il generativo e la perdita restano
sulle 8 feature, quindi ELBO ed errori sono confrontabili con la v9c.

Partenza: pesi della v9c 36 (con lo strato nuovo a zero la rete e' la v9c; cambia solo la tabella).

  python esperimenti/esperimento_v10.py --fumo
  python esperimenti/esperimento_v10.py --completo --cartella 300s_v10 --epoche 12
"""

import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).resolve().parent
REPO = QUI.parent
sys.path.insert(0, str(QUI / "storico_8_9_novembre"))
sys.path.insert(0, str(QUI))
import esperimento_v9 as e9  # noqa: E402
import tabella_per_tipo as tp  # noqa: E402
from sequenze_extra import CATEGORIE  # noqa: E402

e6, e7, til, tf = e9.e6, e9.e7, e9.til, e9.tf
EXTRA = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"
V9C = e6.CK / "300s_v9c_36"
GRUPPI = tp.GRUPPI["4 gruppi"]
GRUPPO_DI = np.array([GRUPPI["di"][i] for i in range(len(CATEGORIE))], np.int64)
N_CAT = len(CATEGORIE)
NOMI_EXTRA = ["gruppo"] + [f"categoria_{c}" for c in CATEGORIE] + ["lunghezza", "lunghezza_ok"]
N_EXTRA = len(NOMI_EXTRA)


# ----------------------------------------------------------------------------- colonne in piu'
def colonne_extra(categoria, lunghezza):
    """(N,) categoria (indice in CATEGORIE) e lunghezza (m, NaN se non nota) -> (N, N_EXTRA)."""
    categoria = np.asarray(categoria, np.int64)
    N = len(categoria)
    out = np.zeros((N, N_EXTRA), np.float32)
    out[:, 0] = GRUPPO_DI[categoria]
    out[np.arange(N), 1 + categoria] = 1.0
    L = np.asarray(lunghezza, np.float64)
    ok = np.isfinite(L) & (L > 0)
    out[:, 1 + N_CAT] = np.where(ok, np.log1p(np.clip(np.nan_to_num(L), 0, 400)) / np.log(401.0), 0.0)
    out[:, 2 + N_CAT] = ok
    return out


def extra_split(split):
    z = np.load(EXTRA / f"sequenze_extra_{split}.npz")
    return colonne_extra(z["categoria"], z["lunghezza"])


def con_extra(x, extra):
    """x (N, T, 8) normalizzata, extra (N, C) -> (N, T, 8 + C) float32."""
    x = np.asarray(x, np.float32)
    return np.concatenate([x, np.broadcast_to(extra[:, None, :], x.shape[:2] + (extra.shape[1],))], -1)


# ----------------------------------------------------------------------------- tabella
def costruisci_tabella(escluse=None, verso_unica=None):
    """escluse: gruppi (indici in GRUPPI["nomi"]) senza tabella propria, che usano quella unica (v10b).
    verso_unica: K; le caselle del gruppo con pochi punti vanno verso la tabella unica (v10c,
    tabella_per_tipo.verso_unica) invece che verso "va dritta"."""
    raw, m = tp.dati_training()
    cat = np.load(EXTRA / "sequenze_extra_training.npz")["categoria"].astype(np.int64)
    gruppi = tp.costruisci(raw, m, GRUPPO_DI[cat])
    if escluse:
        gruppi = tp.togli_gruppi(gruppi, list(escluse))
    unica = tp.costruisci(raw, m, None)
    if verso_unica:
        gruppi = tp.verso_unica(gruppi, unica, verso_unica)
    return {"S": tp.PAR["settori"], "parametri": dict(tp.PAR), "nomi_gruppi": GRUPPI["nomi"],
            "gruppi": gruppi, "unica": unica}


def salva_tabella(tab, percorso):
    arr = {"S": np.array(tab["S"]), "parametri": np.array(json.dumps(tab["parametri"])),
           "nomi_gruppi": np.array(json.dumps(tab["nomi_gruppi"])), "categoria_gruppo": GRUPPO_DI}
    for nome in ("gruppi", "unica"):
        arr[f"passi_{nome}"] = np.array([lv["passo"] for lv in tab[nome]["livelli"]])
        for i, lv in enumerate(tab[nome]["livelli"]):
            arr[f"chiavi_{nome}_{i}"] = lv["chiavi"]
            arr[f"delta_{nome}_{i}"] = np.asarray(lv["d"], np.float32)
            arr[f"delta_cog_{nome}_{i}"] = np.asarray(lv["dc"], np.float32)
    np.savez(percorso, **arr)


def leggi_tabella(percorso):
    z = np.load(percorso)
    tab = {"S": int(z["S"]), "parametri": json.loads(str(z["parametri"])),
           "nomi_gruppi": json.loads(str(z["nomi_gruppi"]))}
    for nome in ("gruppi", "unica"):
        tab[nome] = {"S": tab["S"], "livelli": [
            {"passo": float(p), "chiavi": z[f"chiavi_{nome}_{i}"], "d": z[f"delta_{nome}_{i}"],
             "dc": z[f"delta_cog_{nome}_{i}"]} for i, p in enumerate(z[f"passi_{nome}"])]}
    return tab


def senza_gruppi(tab):
    """Stessa tabella con la parte per gruppo vuota: resta quella di tutte le navi (= v9c)."""
    t = dict(tab)
    t["gruppi"] = {"S": tab["S"], "livelli": [{"passo": lv["passo"], "chiavi": np.zeros(0, np.int64),
                                                "d": np.zeros(0, np.float32), "dc": np.zeros(0, np.float32)}
                                               for lv in tab["gruppi"]["livelli"]]}
    return t


def ordine_np(tab):
    """Ordine di ricerca per tabella_per_tipo.cerca: gruppo (fine -> grosso), poi tutte le navi."""
    n = len(tab["gruppi"]["livelli"])
    return [(tab["gruppi"], i, False) for i in range(n)] + [(tab["unica"], i, True) for i in range(n)]


# ----------------------------------------------------------------------------- modello
class _TabellaV10:
    def __init__(self, tab):
        self.S = int(tab["S"])
        self.ordine = []
        for nome, per_gruppo in (("gruppi", True), ("unica", False)):
            for lv in tab[nome]["livelli"]:
                self.ordine.append((float(lv["passo"]), tf.constant(lv["chiavi"], tf.int64),
                                    tf.constant(np.asarray(lv["d"], np.float32)),
                                    tf.constant(np.asarray(lv["dc"], np.float32)), per_gruppo))
        self.sog_giro = tuple(float(v) for v in tab["parametri"].get("sog_giro", (1.0, 2.0)))


class EstrattoreV10(tf.keras.layers.Layer):
    """Estrattore della v9c sulle 8 feature + MLP piccolo su categoria e lunghezza (ultimo strato a
    zero). La colonna del gruppo (la prima dopo le 8) serve solo alla tabella."""

    def __init__(self, base, D, out_size, nascosti=32, **kw):
        super().__init__(**kw)
        self.base, self.D = base, D
        self.cov_nascosto = tf.keras.layers.Dense(nascosti, activation="relu", name="cov_nascosto")
        self.cov_uscita = tf.keras.layers.Dense(out_size, kernel_initializer="zeros", name="cov_uscita")

    def call(self, x):
        return self.base(x[:, :self.D]) + self.cov_uscita(self.cov_nascosto(x[:, self.D + 1:]))


class VRNNCellV10(e9.VRNNCellFiducia):
    """v9c con x di 8 + N_EXTRA colonne: l'estrattore le legge tutte, la tabella usa il gruppo,
    generativo e perdita solo le prime 8."""

    def imposta_corrente(self, tab):
        object.__setattr__(self, "_tab_corrente", _TabellaV10(tab))

    def gira_gruppo(self, lat, lon, cog, g):
        t = self._tab_corrente
        S = t.S
        due_pi = 2.0 * math.pi
        sett = tf.math.floormod(tf.cast(tf.floor(tf.math.floormod(cog, due_pi) / (due_pi / S)), tf.int64), S)
        d, dc = tf.zeros_like(lat), tf.zeros_like(lat)
        fatto = tf.zeros_like(lat, dtype=tf.bool)
        for passo, chiavi, delta, delta_cog, per_gruppo in t.ordine:
            if chiavi.shape[0] == 0:
                continue
            iy = tf.cast(tf.floor(lat / passo), tf.int64) + 100000
            ix = tf.cast(tf.floor(lon / passo), tf.int64) + 100000
            k = ((iy * 1000000 + ix) * S + sett) * 16 + (g if per_gruppo else 0)
            j = tf.minimum(tf.searchsorted(chiavi, k, out_type=tf.int64), chiavi.shape[0] - 1)
            trov = tf.logical_and(tf.equal(tf.gather(chiavi, j), k), tf.logical_not(fatto))
            d = tf.where(trov, tf.gather(delta, j), d)
            dc = tf.where(trov, tf.gather(delta_cog, j), dc)
            fatto = tf.logical_or(fatto, trov)
        return d, dc

    def media_base_gruppo(self, x_prev_tutto, dt=None):
        """Come esperimento_v9.VRNNCellCorrente.media_base, con la tabella del gruppo della nave."""
        D = self.data_size
        g = tf.cast(tf.round(x_prev_tutto[:, D]), tf.int64)
        x_prev = x_prev_tutto[:, :D]
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * til.NODO_MS * tf.maximum(tempo, 0.0)
        s, c = raw[:, i["COG_sin"]], raw[:, i["COG_cos"]]
        lat, lon = raw[:, i["Latitude"]], raw[:, i["Longitude"]]
        cog = tf.atan2(s, c)
        d_sp, d_cog = self.gira_gruppo(lat, lon, cog, g)
        a, b = self._tab_corrente.sog_giro
        w = tf.clip_by_value((raw[:, i["SOG"]] - a) / (b - a), 0.0, 1.0)
        rotta = cog + w * d_sp
        cog_nuova = cog + w * d_cog
        modulo = tf.sqrt(s * s + c * c)
        dn, de = d * modulo * tf.cos(rotta), d * modulo * tf.sin(rotta)
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        colonne[i["COG_sin"]], colonne[i["COG_cos"]] = modulo * tf.sin(cog_nuova), modulo * tf.cos(cog_nuova)
        m_grado = math.pi / 180.0 * til.EARTH_RADIUS_M
        colonne[i["Latitude"]] = lat + dn / m_grado
        colonne[i["Longitude"]] = lon + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std

    def base_mista(self, a, x_prev_tutto, dt=None):
        b0 = til.VRNNCell.media_base(self, x_prev_tutto[:, :self.data_size], dt)
        b1 = self.media_base_gruppo(x_prev_tutto, dt)
        return b0 + (tf.matmul(a, self._fid_M) + self._fid_resto) * (b1 - b0)

    def call(self, inputs, state, training=False, return_value=None):
        D = self.data_size
        x_prev_t, x_target_t, mask = inputs
        x_target = x_target_t[:, :D]
        (h, c), prev_latent_encoded = state
        if len(mask.shape) == 1:
            mask = tf.expand_dims(mask, axis=-1)
        x_prev_encoded = self.data_feat_extractor(x_prev_t)
        x_target_encoded = self.data_feat_extractor(x_target_t)
        rnn_out, [new_h, new_c] = self.rnn_cell(tf.concat([x_prev_encoded, prev_latent_encoded], -1),
                                                states=[h, c], training=training)
        prior = self.prior(rnn_out)
        q = self.approx_posterior(rnn_out, x_target_encoded, prior_mu=prior.loc)
        z = q.sample(seed=self.random_seed)
        lat = self.latent_feat_extractor(z)
        lat_prior = self.latent_feat_extractor(prior.sample(seed=self.random_seed))
        kl = tf.reduce_sum(til.tfd.kl_divergence(q, prior), axis=-1)
        gen = self.generativa(lat, rnn_out, x_prev_t, x_target_t)
        out = {"log_q_z": tf.reduce_sum(q.log_prob(z), -1), "log_p_z": tf.reduce_sum(prior.log_prob(z), -1),
               "log_p_x_given_z": tf.reduce_sum(gen.log_prob(x_target), -1), "kl": kl, "rnn_out": rnn_out,
               "state": ([new_h, new_c], mask * lat + (1.0 - mask) * lat_prior)}
        if return_value is not None:
            gp = self.generativa(lat_prior, rnn_out, x_prev_t, x_target_t)
            out["return_value"] = mask * gen.mean() + (1.0 - mask) * gp.mean()
        return out


class TrainerV10(e6.TrainerPassi):
    """Perdita a piu' passi come la v9c (previsione a fiducia piena), con le colonne in piu' del punto
    di partenza riattaccate a ogni passo previsto."""

    def rollout(self, x, stato, t0, training, media=True):
        cell = self.model.cell
        object.__setattr__(cell, "_fid_forza", getattr(cell, "_fid_previsione", None) or 1.0)
        try:
            D = cell.data_size
            cov = x[:, t0, D:]
            (h, c), lat = stato
            xp = x[:, t0]
            cn_p = ce_p = cn_t = ce_t = 0.0
            errori = []
            for s in range(1, self.passi + 1):
                xt = x[:, t0 + s, :D]
                xpe = cell.data_feat_extractor(xp)
                rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c], training=training)
                prior = cell.prior(rnn_out)
                lp = cell.latent_feat_extractor(prior.loc if media else prior.sample())
                g = cell.generativa(lp, rnn_out, xp, xt if self.tempo_vero else None).mean()
                if self.tempo_vero:
                    g = g * (1.0 - self.m_dt) + xt * self.m_dt
                cn_p += self._raw(g[:, self.iN], self.iN)
                ce_p += self._raw(g[:, self.iE], self.iE)
                cn_t += self._raw(xt[:, self.iN], self.iN)
                ce_t += self._raw(xt[:, self.iE], self.iE)
                errori.append(tf.sqrt(tf.square(cn_p - cn_t) + tf.square(ce_p - ce_t) + 1.0))
                xp, lat = tf.concat([g, cov], -1), lp
            return tf.stack(errori, 1)
        finally:
            object.__setattr__(cell, "_fid_forza", None)


def errori_v10(trainer, x8, extra, m, t0=19, lotto=512):
    """esperimento_v6.errori_orizzonte con le colonne in piu'. Ritorna anche le finestre usate."""
    cell = trainer.model.cell
    H = trainer.passi
    ok = m[:, t0:t0 + H + 1].min(1) > 0
    std, mu = cell.base_std.numpy(), cell.base_media.numpy()
    i = cell.base_indici
    sog = x8[:, :, i["SOG"]] * std[i["SOG"]] + mu[i["SOG"]]
    ok &= (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    xs, raws = con_extra(x8[ok], extra[ok]), x8[ok] * std + mu

    @tf.function(reduce_retracing=True)
    def un_lotto(xb):
        B = tf.shape(xb)[0]
        stato = cell.get_initial_state(B)
        mk = tf.ones([B], tf.float32)
        for t in range(1, t0 + 1):
            stato = cell(inputs=(xb[:, t - 1], xb[:, t], mk), state=stato, training=False)["state"]
        return trainer.rollout(xb, stato, t0, False, media=True)

    Em = np.concatenate([un_lotto(tf.constant(xs[a:a + lotto])).numpy() for a in range(0, len(xs), lotto)], 0)
    dt = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["delta_t"]], 1)
    d = np.maximum(raws[:, t0, i["SOG"]], 0)[:, None] * e6.NODO * dt
    rn, re = d * raws[:, t0, i["COG_cos"]][:, None], d * raws[:, t0, i["COG_sin"]][:, None]
    vn = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["dN"]], 1)
    ve = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["dE"]], 1)
    return Em, np.hypot(rn - vn, re - ve), ok


def conf_base(cartella=V9C):
    conf = e6.leggi(cartella)
    return {k: v for k, v in conf.items() if k not in ("base_corrente", "colonne_extra", "perdita_passi")}


def modello_v10(conf, tab, v9c=None, pesi=None, nascosti=32):
    """v9c: modello v9c gia' caricato da cui copiare i pesi (strato nuovo a zero); pesi: file della v10."""
    c = e7.cella_da_config(conf, classe=VRNNCellV10)
    c.fiducia = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros",
                                      name="fiducia_corrente")
    c.imposta_corrente(tab)
    c.imposta_fiducia()
    base = c.data_feat_extractor
    try:
        del c.data_feat_extractor
    except Exception:
        pass
    c.data_feat_extractor = EstrattoreV10(base, conf["data_dim"], c.encoded_data_size, nascosti, name="estrattore_cov")
    m = til.VRNN(c)
    m(np.zeros((1, conf["seq_len"], conf["data_dim"] + N_EXTRA), np.float32), training=False)
    ids = [id(v) for v in m.trainable_variables]
    if (len(ids) != len(set(ids)) or not any("fiducia" in v.path for v in m.trainable_variables)
            or not any("cov_" in v.path for v in m.trainable_variables)):
        raise RuntimeError("variabili della v10 non tracciate bene")
    if v9c is not None:
        for nome in e9.STRATI_V5:
            if nome != "data_feat_extractor":
                getattr(c, nome).set_weights(getattr(v9c.cell, nome).get_weights())
        c.data_feat_extractor.base.set_weights(v9c.cell.data_feat_extractor.get_weights())
        c.fiducia.set_weights(v9c.cell.fiducia.get_weights())
    elif pesi:
        m.load_weights(pesi)
    object.__setattr__(c, "_fid_previsione", 1.0)
    return m


def carica_v10(cartella, pesi="best"):
    cart = e6.CK / cartella
    tab = leggi_tabella(cart / "tabella_corrente.npz")
    nome = "weights_best.weights.h5" if pesi == "best" else f"weights_epoch{int(pesi):03d}.weights.h5"
    return modello_v10(conf_base(cart), tab, pesi=str(cart / "weights" / nome)), e6.leggi(cart)


# ----------------------------------------------------------------------------- controlli
def fumo():
    t_inizio = time.time()
    tab = costruisci_tabella()
    for nome in ("gruppi", "unica"):
        print(f"tabella {nome}: " + ", ".join(f"{lv['passo']}: {len(lv['chiavi']):,}" for lv in tab[nome]["livelli"]),
              flush=True)
    conf = conf_base()
    dv = np.load(e6.V3 / "sequences_validation.npz")
    iv = np.sort(np.random.default_rng(0).choice(len(dv["x"]), 3000, replace=False))
    xv, mv = dv["x"][iv], dv["mask"][iv]
    exv = extra_split("validation")[iv]
    m9, _ = e9.carica_v9("300s_v9c_36")
    # 1) parte per gruppo vuota e strato nuovo a zero: deve essere la v9c 36
    m0 = modello_v10(conf, senza_gruppi(tab), v9c=m9)
    tf.random.set_seed(1)
    a = e9.TrainerRolloutPieno(m9, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(xv, mv)
    tf.random.set_seed(1)
    b = TrainerV10(m0, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(con_extra(xv, exv), mv)
    print(f"1) senza tabella per gruppo: v9c 36 ELBO {a['elbo']:.4f} passi {a['passi']:.4f} | v10 ELBO {b['elbo']:.4f} "
          f"passi {b['passi']:.4f} (devono coincidere a meno del rumore)", flush=True)
    Em9, _ = e6.errori_orizzonte(e9.TrainerRolloutPieno(m9, tf.keras.optimizers.Adam(1e-5), lam=1.0), xv, mv)
    Em0, Er0, _ = errori_v10(TrainerV10(m0, tf.keras.optimizers.Adam(1e-5), lam=1.0), xv, exv, mv)
    print(f"   errori a 1 h su {len(Em9)} finestre: v9c {np.median(Em9[:, 11]):.1f} m, v10 {np.median(Em0[:, 11]):.1f} m; "
          f"differenza massima {np.abs(Em9 - Em0).max():.2e} m (deve essere ~0)", flush=True)
    # 2) giri della tabella per gruppo: TensorFlow contro numpy (tabella_per_tipo.cerca)
    m10 = modello_v10(conf, tab, v9c=m9)
    st = conf["base_stats"]
    fo = list(conf["feature_order"])
    ok = mv > 0
    raw = {f: (xv[..., fo.index(f)] * st[f]["std"] + st[f]["mean"])[ok][:50000] for f in
           ("Latitude", "Longitude", "COG_sin", "COG_cos")}
    g = np.broadcast_to(exv[:, None, 0], mv.shape)[ok][:50000].astype(np.int64)
    cog = np.arctan2(raw["COG_sin"], raw["COG_cos"])
    d_tf, dc_tf = (v.numpy() for v in m10.cell.gira_gruppo(tf.constant(raw["Latitude"], tf.float32),
                                                           tf.constant(raw["Longitude"], tf.float32),
                                                           tf.constant(cog, tf.float32), tf.constant(g)))
    d_np, dc_np = tp.cerca(ordine_np(tab), raw["Latitude"].astype(np.float64), raw["Longitude"].astype(np.float64),
                           cog.astype(np.float64), g)
    print(f"2) giri TF contro numpy su {len(g)} punti: spostamento uguale nel {np.mean(np.abs(d_tf - d_np) < 1e-5):.2%}, "
          f"COG nel {np.mean(np.abs(dc_tf - dc_np) < 1e-5):.2%}", flush=True)
    # 3) con la tabella per gruppo, prima del training
    tf.random.set_seed(1)
    c_ = TrainerV10(m10, tf.keras.optimizers.Adam(1e-5), lam=1.0).valuta(con_extra(xv, exv), mv)
    Em1, _, _ = errori_v10(TrainerV10(m10, tf.keras.optimizers.Adam(1e-5), lam=1.0), xv, exv, mv)
    print(f"3) con la tabella per gruppo, senza training: ELBO {c_['elbo']:.4f} passi {c_['passi']:.4f}; errore a 30 min "
          f"{np.median(Em1[:, 5]):.0f} m (v9c {np.median(Em9[:, 5]):.0f}), a 1 h {np.median(Em1[:, 11]):.0f} m "
          f"(v9c {np.median(Em9[:, 11]):.0f})", flush=True)
    # 4) training: gradienti fino allo strato nuovo, salva e rileggi
    dt_ = np.load(e6.V3 / "sequences.npz")
    it = np.sort(np.random.default_rng(1).choice(len(dt_["x"]), 640, replace=False))
    xt, mt = con_extra(dt_["x"][it], extra_split("training")[it]), dt_["mask"][it]
    tr = TrainerV10(m10, tf.keras.optimizers.Adam(5e-5), lam=1.0)
    k0 = m10.cell.data_feat_extractor.cov_uscita.kernel.numpy().copy()
    for s in range(20):
        tr.train_step(xt[s * 32:(s + 1) * 32], mt[s * 32:(s + 1) * 32])
    k1 = m10.cell.data_feat_extractor.cov_uscita.kernel.numpy()
    print(f"4) 20 passi di training senza errori; lo strato nuovo si e' mosso di {np.abs(k1 - k0).max():.2e} (deve "
          f"essere > 0)", flush=True)
    import os
    import tempfile
    f = os.path.join(tempfile.mkdtemp(), "v10.weights.h5")
    m10.save_weights(f)
    m2 = modello_v10(conf, tab, pesi=f)
    d2 = max(float(np.max(np.abs(p - q))) for p, q in zip(m10.get_weights(), m2.get_weights()))
    print(f"   salva e rileggi: differenza {d2:.1e} (deve essere 0); {time.time() - t_inizio:.0f} s", flush=True)


# ----------------------------------------------------------------------------- training
def completo(cartella, lr=5e-5, epoche=12, pazienza=3, lr_pazienza=2, escluse=None, verso_unica=None):
    """Fine-tuning dalla v9c 36, stesso ciclo di esperimento_v9.completo. escluse: vedi costruisci_tabella."""
    out = e6.CK / cartella
    wdir = out / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    pesi0 = V9C / "weights" / "weights_best.weights.h5"
    if not (out / "tabella_corrente.npz").exists():
        salva_tabella(costruisci_tabella(escluse, verso_unica), out / "tabella_corrente.npz")
    tab = leggi_tabella(out / "tabella_corrente.npz")
    conf = conf_base()
    conf_out = e6.leggi(V9C)
    conf_out["model_tag"] = "v10"
    conf_out["perdita_passi"] = dict(conf_out["perdita_passi"], fine_tuning_da=str(pesi0), learning_rate_fine_tuning=lr)
    conf_out["base_corrente"] = {"file": "tabella_corrente.npz", **tab["parametri"], "fonte": str(e6.V3 / "sequences.npz"),
                                 "fiducia": True, "fiducia_previsione": 1.0, "gruppi": tab["nomi_gruppi"],
                                 "categoria_gruppo": dict(zip(CATEGORIE, GRUPPO_DI.tolist())),
                                 "gruppi_senza_tabella": [GRUPPI["nomi"][g] for g in (escluse or [])],
                                 "verso_unica_K": verso_unica,
                                 "ordine": "casella del gruppo (0,02 -> 0,1), poi casella di tutte le navi"}
    conf_out["colonne_extra"] = {"nomi": NOMI_EXTRA, "categorie": CATEGORIE, "nascosti": 32,
                                 "lunghezza": "log(1+L)/log(401), L tagliata a 400 m",
                                 "fonte": "esperimenti/sequenze_extra.py (sequenze_extra_*.npz)"}
    (out / "config.json").write_text(json.dumps(conf_out, indent=2))
    (out / "normalization_stats.json").write_text((V9C / "normalization_stats.json").read_text())
    (out / "dati_usati.json").write_text(json.dumps({
        "nota": "stesse sequenze della v3 (non copiate), colonne in piu' da sequenze_extra.py",
        "training": str(e6.V3 / "sequences.npz"), "validazione": str(e6.V3 / "sequences_validation.npz"),
        "extra": str(EXTRA)}, indent=2))
    stato = {"best": None, "best_epoch": None, "senza": 0}
    start = 1
    if (out / "last_epoch.json").exists():
        inf_ = json.loads((out / "last_epoch.json").read_text())
        stato.update({k: inf_[k] for k in stato})
        start = inf_["last_epoch"] + 1
        lr = inf_["learning_rate"]
        model = modello_v10(conf, tab, pesi=str(wdir / f"weights_epoch{start - 1:03d}.weights.h5"))
        print(f"[RESUME] riprendo dall'epoca {start}", flush=True)
    else:
        m9, _ = e9.carica_v9("300s_v9c_36")
        model = modello_v10(conf, tab, v9c=m9)
        del m9
    print(f"partenza: {pesi0} + tabella per gruppo + tipo e lunghezza", flush=True)
    tr = TrainerV10(model, tf.keras.optimizers.Adam(lr), lam=1.0)
    d = np.load(e6.V3 / "sequences.npz")
    x, m = d["x"], d["mask"]
    ex = extra_split("training")
    dv = np.load(e6.V3 / "sequences_validation.npz")
    xv8, mv = dv["x"], dv["mask"]
    exv = extra_split("validation")
    xv = con_extra(xv8, exv)
    iv = np.sort(np.random.default_rng(0).choice(len(xv8), 12000, replace=False))

    def errori():
        Em, Er, _ = errori_v10(tr, xv8[iv], exv[iv], mv[iv])
        return e6.riassunto_errori(Em, Er)

    log = out / "training_log.csv"
    if start == 1:
        v = tr.valuta(xv, mv)
        e = errori()
        print(f"v10 di partenza (pesi v9c 36): validazione ELBO {v['elbo']:.4f} passi {v['passi']:.4f} "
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
            tr.train_step(con_extra(x[i], ex[i]), m[i])
            if (s_ + 1) % 1000 == 0:
                print(f"[Epoca {ep:03d} | passo {s_ + 1:05d}] " + "  ".join(
                    f"{k} {float(v.result()):.4f}" for k, v in tr.trackers.items())
                    + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        tm = {k: float(v.result()) for k, v in tr.trackers.items()}
        v = tr.valuta(xv, mv)
        e = errori()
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fumo", action="store_true")
    ap.add_argument("--completo", action="store_true")
    ap.add_argument("--cartella", default="300s_v10")
    ap.add_argument("--epoche", type=int, default=12)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--escludi", type=int, nargs="*", default=[],
                    help="gruppi senza tabella propria (v10b: 0 1 = altre e pesca usano la tabella unica)")
    ap.add_argument("--verso-unica", dest="verso_unica", type=float, default=None,
                    help="K: caselle del gruppo tirate verso la tabella unica con peso n/(n+K) (v10c: 10)")
    a = ap.parse_args()
    if a.fumo:
        fumo()
    if a.completo:
        completo(a.cartella, lr=a.lr, epoche=a.epoche, escluse=a.escludi, verso_unica=a.verso_unica)
