"""v8 "colonne AIS in piu'": stato di navigazione, ROT, prua, tipo e lunghezza della nave come
informazioni in ingresso (covariate). La rete le legge ma non le deve prevedere: la perdita
(ELBO) resta sulle 8 feature di sempre, quindi resta confrontabile con v5/v6.

Ingresso per punto: [8 feature | C covariate]. Le covariate entrano nell'estrattore delle
feature del punto con un MLP piccolo il cui ultimo strato parte da zero: all'inizio il
modello e' identico a quello di partenza (v5 o v6) e impara da li'. In previsione le
covariate del punto di partenza restano quelle (stato, ROT, prua sono le ultime note; tipo e
lunghezza non cambiano).

Covariate (codifica_covariate, 18 numeri), dalle colonne di colonne_extra.py:
  stato di navigazione, una fra: motore, pesca, ancora/ormeggio, vela, altro/sconosciuto (5)
  ROT: valore / 10 tagliato a +-2 (cioe' +-20 gradi al minuto) e "presente" (2)
  prua: seno e coseno di (prua - COG) e "presente" (3); 511 = non disponibile
  tipo di nave, uno fra: pesca, cargo/cisterna, passeggeri/veloci, diporto/vela,
  servizio (rimorchio, pilota, soccorso, dragaggio, autorita', militare), altro (6)
  lunghezza: log(1+L)/log(401) e "presente" (2)
Esempio: peschereccio di 24 m, "Engaged in fishing", ROT 6 gradi/min, prua 20 gradi a destra
della COG -> pesca=1, ROT 0,6, prua (0,34, 0,94), tipo pesca=1, lunghezza 0,54.

  python esperimento_v8.py --fumo        # controlli con covariate finte (tutte zero)
"""

import argparse
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import esperimento_v6 as e6  # noqa: E402
import esperimento_v7 as e7  # noqa: E402

til, tf = e6.til, e6.tf
N_COV = 18
NOMI_COV = (["nav_motore", "nav_pesca", "nav_ferma", "nav_vela", "nav_altro", "rot", "rot_ok",
             "prua_sin", "prua_cos", "prua_ok", "tipo_pesca", "tipo_cargo", "tipo_passeggeri",
             "tipo_diporto", "tipo_servizio", "tipo_altro", "lunghezza", "lunghezza_ok"])


def codifica_covariate(df):
    """df con le colonne di colonne_extra.py (Navigational status, ROT, Heading, Ship type,
    Length) e COG -> array (righe, 18) float32."""
    n = len(df)
    out = np.zeros((n, N_COV), np.float32)
    nav = df["Navigational status"].fillna("").str.lower()
    out[:, 0] = nav.str.contains("engine")
    out[:, 1] = nav.str.contains("fishing")
    out[:, 2] = nav.str.contains("anchor") | nav.str.contains("moored")
    out[:, 3] = nav.str.contains("sailing")
    out[:, 4] = out[:, :4].sum(1) == 0
    rot = np.asarray(df["ROT"], dtype=float)
    ok = np.isfinite(rot)
    out[:, 5] = np.where(ok, np.clip(rot / 10.0, -2, 2), 0)
    out[:, 6] = ok
    hd = np.asarray(df["Heading"], dtype=float)
    ok = np.isfinite(hd) & (hd >= 0) & (hd < 360)
    d = np.radians(np.where(ok, hd, 0) - np.asarray(df["COG"], dtype=float))
    out[:, 7], out[:, 8], out[:, 9] = np.where(ok, np.sin(d), 0), np.where(ok, np.cos(d), 0), ok
    t = df["Ship type"].fillna("").str.lower()
    out[:, 10] = t.str.contains("fishing")
    out[:, 11] = t.str.contains("cargo") | t.str.contains("tanker")
    out[:, 12] = t.str.contains("passenger") | t.str.contains("hsc")
    out[:, 13] = t.str.contains("pleasure") | t.str.contains("sailing")
    out[:, 14] = t.str.contains("tug|pilot|sar|dredg|law|military|towing|port tender|anti-pollution|medical")
    out[:, 15] = out[:, 10:15].sum(1) == 0
    L = np.asarray(df["Length"], dtype=float)
    ok = np.isfinite(L) & (L > 0)
    out[:, 16], out[:, 17] = np.where(ok, np.log1p(np.clip(L, 0, 400)) / np.log(401.0), 0), ok
    return out


class EstrattoreCov(tf.keras.layers.Layer):
    """MLP di prima sulle 8 feature + MLP piccolo sulle covariate (ultimo strato a zero)."""

    def __init__(self, base, D, out_size, nascosti=32, **kw):
        super().__init__(**kw)
        self.base, self.D = base, D
        self.cov_nascosto = tf.keras.layers.Dense(nascosti, activation="relu", name="cov_nascosto")
        self.cov_uscita = tf.keras.layers.Dense(out_size, kernel_initializer="zeros", name="cov_uscita")

    def call(self, x):
        return self.base(x[:, :self.D]) + self.cov_uscita(self.cov_nascosto(x[:, self.D:]))


class VRNNCellCov(til.VRNNCell):
    """Come VRNNCell, ma x ha D + C colonne: l'estrattore le legge tutte, il generativo e la
    perdita solo le prime D."""

    def call(self, inputs, state, training=False, return_value=None):
        D = self.data_size
        x_prev_t, x_target_t, mask = inputs
        x_prev, x_target = x_prev_t[:, :D], x_target_t[:, :D]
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
        gen = self.generativa(lat, rnn_out, x_prev, x_target)
        out = {"log_q_z": tf.reduce_sum(q.log_prob(z), -1), "log_p_z": tf.reduce_sum(prior.log_prob(z), -1),
               "log_p_x_given_z": tf.reduce_sum(gen.log_prob(x_target), -1), "kl": kl, "rnn_out": rnn_out,
               "state": ([new_h, new_c], mask * lat + (1.0 - mask) * lat_prior)}
        if return_value is not None:
            gp = self.generativa(lat_prior, rnn_out, x_prev, x_target)
            out["return_value"] = mask * gen.mean() + (1.0 - mask) * gp.mean()
        return out


class TrainerCov(e6.TrainerPassi):
    """Rollout con le covariate del punto di partenza tenute ferme."""

    def rollout(self, x, stato, t0, training, media=True):
        cell = self.model.cell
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
            g = cell.generativa(lp, rnn_out, xp[:, :D], xt if self.tempo_vero else None).mean()
            if self.tempo_vero:
                g = g * (1.0 - self.m_dt) + xt * self.m_dt
            cn_p += self._raw(g[:, self.iN], self.iN)
            ce_p += self._raw(g[:, self.iE], self.iE)
            cn_t += self._raw(xt[:, self.iN], self.iN)
            ce_t += self._raw(xt[:, self.iE], self.iE)
            errori.append(tf.sqrt(tf.square(cn_p - cn_t) + tf.square(ce_p - ce_t) + 1.0))
            xp, lat = tf.concat([g, cov], -1), lp
        return tf.stack(errori, 1)


def modello_cov(conf, pesi, n_cov=N_COV, nascosti=32):
    """Modello v5/v6 (conf, pesi) con le covariate: identico a quello di partenza all'inizio."""
    vecchio = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
    c = e7.cella_da_config(conf, classe=VRNNCellCov)
    base = c.data_feat_extractor
    try:
        del c.data_feat_extractor
    except Exception:
        pass
    c.data_feat_extractor = EstrattoreCov(base, conf["data_dim"], c.encoded_data_size, nascosti, name="estrattore_cov")
    m = til.VRNN(c)
    m(np.zeros((1, conf["seq_len"], conf["data_dim"] + n_cov), np.float32), training=False)
    vc = vecchio.cell
    for nome in ("latent_feat_extractor", "prior", "approx_posterior", "generative", "rnn_cell"):
        getattr(c, nome).set_weights(getattr(vc, nome).get_weights())
    c.data_feat_extractor.base.set_weights(vc.data_feat_extractor.get_weights())
    return m, vecchio


def fumo():
    """Covariate finte (zero e poi casuali): all'inizio la v8 deve dare la stessa ELBO della v5."""
    xt, mt, xv, mv = e6.carica_piccoli()
    conf = e6.leggi(e6.V5)
    pesi = str(e6.V5 / "weights" / "weights_best.weights.h5")
    m8, m5 = modello_cov(conf, pesi)
    rng = np.random.default_rng(0)
    cv = rng.normal(size=xv.shape[:2] + (N_COV,)).astype(np.float32)
    xv8 = np.concatenate([xv, cv], -1)
    tf.random.set_seed(1)
    a = e6.TrainerPassi(m5, tf.keras.optimizers.Adam(1e-5), lam=0.25).valuta(xv[:2000], mv[:2000])
    tf.random.set_seed(1)
    b = TrainerCov(m8, tf.keras.optimizers.Adam(1e-5), lam=0.25).valuta(xv8[:2000], mv[:2000])
    print(f"v5 ELBO {a['elbo']:.4f} passi {a['passi']:.4f} | v8 (covariate casuali, pesi nuovi a zero) "
          f"ELBO {b['elbo']:.4f} passi {b['passi']:.4f}  (devono coincidere a meno del rumore)", flush=True)
    tr = TrainerCov(m8, tf.keras.optimizers.Adam(5e-5), lam=0.25)
    ct = rng.normal(size=xt.shape[:2] + (N_COV,)).astype(np.float32)
    xt8 = np.concatenate([xt, ct], -1)
    with tf.GradientTape() as tape:
        rs, ks, n, ps, pn = tr.perdite(xt8[:32], mt[:32], True)
        loss = (-rs + ks) / n + 0.25 * ps / pn
    g = tape.gradient(loss, m8.trainable_variables)
    print("gradienti dei pesi nuovi:", [(v.path, round(float(tf.norm(x)), 4)) for v, x in zip(m8.trainable_variables, g)
                                        if "cov_" in v.path], flush=True)
    for s in range(30):
        tr.train_step(xt8[s * 32:(s + 1) * 32], mt[s * 32:(s + 1) * 32])
    print("30 passi di training senza errori; ELBO dopo:", round(tr.valuta(xv8[:2000], mv[:2000])["elbo"], 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fumo", action="store_true")
    a = ap.parse_args()
    if a.fumo:
        fumo()
