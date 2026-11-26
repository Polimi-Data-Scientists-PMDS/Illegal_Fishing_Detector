"""MARCS — il modello: VRNN (GeoTrackNet) con la base "va dritta" e la tabella corrente.

La rete e' quella di GeoTrackNet: a ogni punto una LSTM (64) legge il punto prima e la variabile
latente (32); prior, posterior e generativo sono MLP (64, 64). Il generativo da' la distribuzione
(normale, una per feature) del punto nuovo. Intorno alla rete:

- pavimento della sigma del generativo in unita' fisiche (SIGMA_FLOOR_PHYS): la rete non puo' dirsi
  sicura oltre il rumore vero del dato (500 m sulla posizione assoluta, 10 m sullo spostamento);
- base "va dritta" con l'ora vera: la media del punto nuovo parte dalla regola "stessa SOG e COG,
  spostamento = SOG x tempo", con il tempo vero del ping nuovo (quando il ping arriva e' noto), e la
  rete aggiunge solo la correzione. Esempio: 10 nodi verso est, ping dopo 300 s -> base 1543 m piu' a
  est; la rete dice solo di quanto la nave si discosta;
- base "corrente": la base segue la tabella corrente (tabella_corrente.py), cioe' la nave gira come le
  navi passate nella stessa casella con la stessa direzione;
- fiducia: la rete decide punto per punto quanto fidarsi della tabella:
  base = va dritta + a * (tabella - va dritta), a = 1 + Dense(...) (Dense a zero all'inizio: si parte
  fidandosi del tutto). In previsione a = fiducia_previsione = 1.

Ingresso del modello: x (B, T, D), le D = 8 feature normalizzate (dati.FEATURE_ORDER).
I nomi degli attributi e degli strati (data_feat_extractor, prior, generative, fiducia, ...) sono quelli
dei file dei pesi: non vanno cambiati.
"""

import json
import math
import os

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from dati import EARTH_RADIUS_M, NODO_MS
from tabella_corrente import TabellaTF, leggi_tabella_corrente, salva_tabella_corrente  # noqa: F401

tfd = tfp.distributions


# === [notebook: pavimento della sigma] ===
# Pavimento della deviazione standard del generativo, in unita' fisiche
# (metri per Lat/Lon/dN/dE, nodi per SOG, secondi per delta_t). Si converte in
# unita' normalizzate con le statistiche (sigma_floor_normalized).
SIGMA_FLOOR_PHYS = {
    "Latitude": 500.0, "Longitude": 500.0,   # "in che zona": scala ~1 km
    "dN": 10.0, "dE": 10.0,                  # movimento fine: rumore GPS
    "SOG": 0.1,                              # risoluzione del dato (1 decimale)
    "COG_sin": 0.01, "COG_cos": 0.01,
    "delta_t": 5.0,
}


def sigma_floor_normalized(stats, feature_order, floors_phys=None):
    """Converte SIGMA_FLOOR_PHYS (metri, nodi, secondi) in unita' normalizzate.
    Lat/Lon: le std sono in gradi, quindi metri -> gradi prima di dividere."""
    floors_phys = floors_phys or SIGMA_FLOOR_PHYS
    m_per_deg_lat = math.pi / 180.0 * EARTH_RADIUS_M
    out = []
    for f in feature_order:
        floor = float(floors_phys[f])
        if f == "Latitude":
            floor = floor / m_per_deg_lat
        elif f == "Longitude":
            lat0 = stats["Latitude"]["mean"]
            floor = floor / (m_per_deg_lat * math.cos(math.radians(lat0)))
        out.append(floor / max(stats[f]["std"], 1e-8))
    return out


# === [notebook: MLP e distribuzioni] ===
def build_mlp(hidden_sizes, output_size, activation="relu", name=None):
    layers = []
    for h in hidden_sizes:
        layers.append(tf.keras.layers.Dense(h, activation=activation))
    layers.append(tf.keras.layers.Dense(output_size, activation=None))
    return tf.keras.Sequential(layers, name=name)


class ConditionalNormalDistribution(tf.keras.layers.Layer):
    def __init__(self, size, hidden_layer_sizes, sigma_min=1e-4,
                 raw_sigma_bias=0.25, activation="relu",
                 name="conditional_normal_distribution", **kwargs):
        super().__init__(name=name, **kwargs)
        self.size = size
        # sigma_min: un numero o una lista (un pavimento per feature)
        self.sigma_min = tf.constant(sigma_min, dtype=tf.float32)
        self.raw_sigma_bias = raw_sigma_bias
        self.fcnet = build_mlp(hidden_layer_sizes, 2 * size, activation, f"{name}_fcnet")

    def condition(self, *tensor_list, base=None, **unused_kwargs):
        x = tf.concat(tensor_list, axis=-1)
        outs = self.fcnet(x)
        mu, raw_sigma = tf.split(outs, num_or_size_splits=2, axis=-1)
        if base is not None:          # la rete da' la correzione rispetto alla media di base
            mu = mu + base
        sigma = tf.nn.softplus(raw_sigma + self.raw_sigma_bias)
        sigma = tf.maximum(sigma, self.sigma_min)
        return mu, sigma

    def call(self, *inputs, **kwargs):
        mu, sigma = self.condition(*inputs, **kwargs)
        return tfd.Normal(loc=mu, scale=sigma)


class NormalApproximatePosterior(ConditionalNormalDistribution):
    def condition(self, *tensor_list, prior_mu, **kwargs):
        mu, sigma = super().condition(*tensor_list, **kwargs)
        return mu + prior_mu, sigma


# === [notebook: VRNNCell] ===
class VRNNCell(tf.keras.layers.Layer):
    """Un passo della VRNN. inputs = (x_prev, x_target, mask): punto prima e punto nuovo, (B, D).
    base_stats: statistiche di normalizzazione (per passare da unita' normalizzate a metri e nodi);
    tabella_corrente: la tabella (dict di tabella_corrente.py o TabellaTF)."""

    def __init__(self, data_size, latent_size, base_stats, feature_order, tabella_corrente,
                 rnn_hidden_size=None, fcnet_hidden_sizes=None, encoded_data_size=None,
                 encoded_latent_size=None, sigma_min=1e-4, raw_sigma_bias=0.25,
                 random_seed=None, generative_sigma_min=None, fiducia_previsione=1.0,
                 name="vrnn_cell", **kwargs):
        super().__init__(name=name, **kwargs)
        self.data_size = data_size               # D: feature del punto
        fo = list(feature_order)
        servono = ["Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t"]
        if any(f not in fo for f in servono):
            raise ValueError(f"il modello serve le feature {servono}")
        self.base_indici = {f: fo.index(f) for f in fo}
        self.base_media = tf.constant([base_stats[f]["mean"] for f in fo], tf.float32)
        self.base_std = tf.constant([max(base_stats[f]["std"], 1e-8) for f in fo], tf.float32)
        # La base gira come le navi passate nella stessa casella con la stessa direzione (tabella
        # corrente); la rete decide punto per punto quanto fidarsi della tabella (self.fiducia); in
        # previsione la fiducia e' fissa (fiducia_previsione, 1 = segue la tabella per intero).
        # Vedi media_base_corrente e generativa.
        self.fiducia_previsione = float(fiducia_previsione)
        tab = tabella_corrente if isinstance(tabella_corrente, TabellaTF) else TabellaTF(tabella_corrente)
        object.__setattr__(self, "_corrente", tab)      # costanti: Keras non le deve tracciare
        M = np.zeros((2, self.data_size), np.float32)
        for f in ("Latitude", "Longitude", "dN", "dE"):     # primo numero: posizione e spostamento
            M[0, self.base_indici[f]] = 1.0
        for f in ("COG_sin", "COG_cos"):                      # secondo: la COG
            M[1, self.base_indici[f]] = 1.0
        object.__setattr__(self, "_fid_M", tf.constant(M))
        object.__setattr__(self, "_fid_resto", tf.constant((1.0 - M.sum(0))[None, :]))
        self.latent_size = latent_size
        self.rnn_hidden_size = rnn_hidden_size or latent_size
        self.fcnet_hidden_sizes = fcnet_hidden_sizes or [latent_size]
        self.encoded_data_size = encoded_data_size or latent_size
        self.encoded_latent_size = encoded_latent_size or latent_size
        self.random_seed = random_seed

        self.data_feat_extractor = build_mlp(self.fcnet_hidden_sizes, self.encoded_data_size, name="data_feat_extractor")
        self.latent_feat_extractor = build_mlp(self.fcnet_hidden_sizes, self.encoded_latent_size, name="latent_feat_extractor")
        self.prior = ConditionalNormalDistribution(self.latent_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="prior")
        self.approx_posterior = NormalApproximatePosterior(self.latent_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="approximate_posterior")
        # pavimento per feature (generative_sigma_min, da SIGMA_FLOOR_PHYS)
        gen_sigma_min = sigma_min if generative_sigma_min is None else generative_sigma_min
        self.generative = ConditionalNormalDistribution(self.data_size, self.fcnet_hidden_sizes, gen_sigma_min, raw_sigma_bias, name="generative")
        self.rnn_cell = tf.keras.layers.LSTMCell(self.rnn_hidden_size)
        # a zero: fiducia 1 dappertutto, cioe' la tabella seguita per intero
        self.fiducia = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros",
                                             name="fiducia_corrente")

    def get_initial_state(self, batch_size, dtype=tf.float32):
        h0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        c0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        z0 = tf.zeros([batch_size, self.encoded_latent_size], dtype=dtype)
        return [h0, c0], z0

    def media_base(self, x_prev, dt=None):
        """Media di partenza del generativo dal punto prima, in unita' normalizzate (la regola
        "va dritta"): SOG, COG e delta_t uguali; dN e dE = SOG x tempo lungo la COG; Lat e Lon
        spostate di dN e dE. dt: tempo in secondi (uno per riga), quello vero del punto nuovo, o
        None per il delta_t del punto prima (la colonna delta_t della base resta quella del punto
        prima). Esempio: 10 nodi verso est, 300 s -> dN 0, dE 1543 m."""
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * NODO_MS * tf.maximum(tempo, 0.0)
        dn, de = d * raw[:, i["COG_cos"]], d * raw[:, i["COG_sin"]]
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        m_grado = math.pi / 180.0 * EARTH_RADIUS_M
        lat = raw[:, i["Latitude"]]
        colonne[i["Latitude"]] = lat + dn / m_grado
        colonne[i["Longitude"]] = raw[:, i["Longitude"]] + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std

    def media_base_corrente(self, x_prev, dt=None):
        """Come media_base, ma la nave segue la "corrente" delle rotte: lo spostamento va lungo
        COG + giro medio dello spostamento della tabella e la COG nuova e' COG + giro medio della
        COG. I giri valgono solo per le navi in movimento: peso 0 sotto sog_giro[0] nodi, 1 sopra
        sog_giro[1], in mezzo lineare (sotto 0,5 nodi la COG AIS e' spesso il valore vecchio
        ripetuto). Con giri zero e' esattamente media_base. Esempio: nave a 10 nodi diretta a 40
        gradi, giro medio della casella -8 gradi: il punto nuovo va 1543 m lungo 32 gradi."""
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * NODO_MS * tf.maximum(tempo, 0.0)
        s, c = raw[:, i["COG_sin"]], raw[:, i["COG_cos"]]
        lat, lon = raw[:, i["Latitude"]], raw[:, i["Longitude"]]
        cog = tf.atan2(s, c)
        d_sp, d_cog = self._corrente.giri(lat, lon, cog)
        a, b = self._corrente.sog_giro
        w = tf.clip_by_value((raw[:, i["SOG"]] - a) / (b - a), 0.0, 1.0)
        rotta = cog + w * d_sp
        cog_nuova = cog + w * d_cog
        # come media_base (dn = d * COG_cos): la lunghezza del vettore COG resta, quindi in
        # previsione una COG incerta (vettore corto) accorcia il passo
        modulo = tf.sqrt(s * s + c * c)
        dn, de = d * modulo * tf.cos(rotta), d * modulo * tf.sin(rotta)
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        colonne[i["COG_sin"]], colonne[i["COG_cos"]] = modulo * tf.sin(cog_nuova), modulo * tf.cos(cog_nuova)
        m_grado = math.pi / 180.0 * EARTH_RADIUS_M
        colonne[i["Latitude"]] = lat + dn / m_grado
        colonne[i["Longitude"]] = lon + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std

    def _base(self, x_prev, dt, a):
        """Base del generativo: va dritta + a * (tabella - va dritta), con a (B, 2): un numero per
        posizione e spostamento, uno per la COG (0 = va dritta, 1 = segue la tabella)."""
        b1 = self.media_base_corrente(x_prev, dt)
        b0 = self.media_base(x_prev, dt)
        return b0 + (tf.matmul(a, self._fid_M) + self._fid_resto) * (b1 - b0)

    def generativa(self, latent_encoded, rnn_out, x_prev, x_t=None, fiducia=None):
        """Distribuzione del punto nuovo. La base usa il tempo vero del punto nuovo, che e' noto
        quando il punto arriva (colonna delta_t di x_t; delle altre colonne di x_t non si usa niente).
        Il delta_t stesso resta previsto senza saperlo. In previsione (x_t None) si usa il delta_t
        previsto dal modello. Esempio: punto prima a 10 nodi verso est, ping nuovo dopo 360 s
        invece di 300: la base mette il punto 1852 m piu' a est invece di 1543.
        fiducia None = quella appresa dalla rete (punteggi, training); un numero = fissa, per le
        previsioni (chi prevede passa self.fiducia_previsione)."""
        if fiducia is None:
            a = 1.0 + self.fiducia(tf.concat([latent_encoded, rnn_out], axis=-1))
        else:
            a = tf.zeros_like(rnn_out[:, :2]) + float(fiducia)
        j = self.base_indici["delta_t"]
        if x_t is None:
            prima = self.generative(latent_encoded, rnn_out, base=self._base(x_prev, None, a))
            norm = prima.mean()[:, j]
        else:
            norm = x_t[:, j]
        dt = norm * self.base_std[j] + self.base_media[j]
        return self.generative(latent_encoded, rnn_out, base=self._base(x_prev, dt, a))

    def call(self, inputs, state, training=False, return_value=None):
        x_prev, x_target, mask = inputs
        (h, c), prev_latent_encoded = state

        if len(mask.shape) == 1:
            mask = tf.expand_dims(mask, axis=-1)

        x_prev_encoded   = self.data_feat_extractor(x_prev)
        x_target_encoded = self.data_feat_extractor(x_target)

        rnn_inputs = tf.concat([x_prev_encoded, prev_latent_encoded], axis=-1)
        rnn_out, [new_h, new_c] = self.rnn_cell(rnn_inputs, states=[h, c], training=training)

        latent_dist_prior = self.prior(rnn_out)
        latent_dist_q = self.approx_posterior(rnn_out, x_target_encoded, prior_mu=latent_dist_prior.loc)

        latent_state       = latent_dist_q.sample(seed=self.random_seed)
        latent_encoded     = self.latent_feat_extractor(latent_state)
        latent_state_prior = latent_dist_prior.sample(seed=self.random_seed)
        latent_prior_encoded = self.latent_feat_extractor(latent_state_prior)

        log_q_z      = tf.reduce_sum(latent_dist_q.log_prob(latent_state), axis=-1)
        log_p_z      = tf.reduce_sum(latent_dist_prior.log_prob(latent_state), axis=-1)
        analytic_kl  = tf.reduce_sum(tfd.kl_divergence(latent_dist_q, latent_dist_prior), axis=-1)

        generative_dist = self.generativa(latent_encoded, rnn_out, x_prev, x_target)
        log_p_x_given_z = tf.reduce_sum(generative_dist.log_prob(x_target), axis=-1)

        latent_encoded_return = mask * latent_encoded + (1.0 - mask) * latent_prior_encoded
        new_state = ([new_h, new_c], latent_encoded_return)

        outputs = {
            "log_q_z": log_q_z, "log_p_z": log_p_z,
            "log_p_x_given_z": log_p_x_given_z, "kl": analytic_kl,
            "rnn_out": rnn_out, "state": new_state,
        }

        if return_value is not None:
            generative_dist_prior = self.generativa(latent_prior_encoded, rnn_out, x_prev, x_target)
            pred_post  = generative_dist.mean()
            pred_prior = generative_dist_prior.mean()
            outputs["return_value"] = mask * pred_post + (1.0 - mask) * pred_prior

        return outputs

    def sample_step(self, x_prev, state, training=False):
        (h, c), prev_latent_encoded = state
        x_prev_encoded = self.data_feat_extractor(x_prev)
        rnn_inputs = tf.concat([x_prev_encoded, prev_latent_encoded], axis=-1)
        rnn_out, [new_h, new_c] = self.rnn_cell(rnn_inputs, states=[h, c], training=training)
        latent_dist_prior    = self.prior(rnn_out)
        latent_state_prior   = latent_dist_prior.sample(seed=self.random_seed)
        latent_prior_encoded = self.latent_feat_extractor(latent_state_prior)
        generative_dist = self.generativa(latent_prior_encoded, rnn_out, x_prev, fiducia=self.fiducia_previsione)
        sample = generative_dist.sample(seed=self.random_seed)
        aux    = generative_dist.mean()
        return sample, aux, ([new_h, new_c], latent_prior_encoded)


# === [notebook: VRNN] ===
class VRNN(tf.keras.Model):
    def __init__(self, vrnn_cell, name="vrnn_model", **kwargs):
        super().__init__(name=name, **kwargs)
        self.cell = vrnn_cell

    def call(self, x, seq_mask=None, training=False, return_value=None):
        x = tf.convert_to_tensor(x, dtype=tf.float32)
        batch_size = tf.shape(x)[0]
        seq_len    = tf.shape(x)[1]

        mask = tf.ones([batch_size, seq_len], dtype=tf.float32) if seq_mask is None else tf.cast(seq_mask, tf.float32)
        initial_state = self.cell.get_initial_state(batch_size=batch_size, dtype=x.dtype)

        ta_log_q_z    = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_log_p_z    = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_log_p_x_gz = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_kl         = tf.TensorArray(tf.float32, size=seq_len - 1, dynamic_size=False)
        ta_preds      = tf.TensorArray(tf.float32, size=0, dynamic_size=True, clear_after_read=False)

        if return_value is not None:
            ta_preds = tf.TensorArray(x.dtype, size=seq_len - 1, dynamic_size=False, clear_after_read=False)

        def condition(t, *args):
            return t < seq_len

        def body(t, state, ta_lqz, ta_lpz, ta_lpxgz, ta_k, ta_p):
            out = self.cell(
                inputs=(x[:, t - 1, :], x[:, t, :], mask[:, t]),
                state=state, training=training, return_value=return_value,
            )
            ta_lqz   = ta_lqz.write(t - 1,   out["log_q_z"])
            ta_lpz   = ta_lpz.write(t - 1,   out["log_p_z"])
            ta_lpxgz = ta_lpxgz.write(t - 1, out["log_p_x_given_z"])
            ta_k     = ta_k.write(t - 1,     out["kl"])
            if return_value is not None:
                ta_p = ta_p.write(t - 1, out["return_value"])
            return t + 1, out["state"], ta_lqz, ta_lpz, ta_lpxgz, ta_k, ta_p

        _, _, ta_log_q_z, ta_log_p_z, ta_log_p_x_gz, ta_kl, ta_preds = tf.while_loop(
            condition, body,
            loop_vars=(tf.constant(1, tf.int32), initial_state,
                       ta_log_q_z, ta_log_p_z, ta_log_p_x_gz, ta_kl, ta_preds),
        )

        outputs = {
            "log_q_z":         tf.transpose(ta_log_q_z.stack()),
            "log_p_z":         tf.transpose(ta_log_p_z.stack()),
            "log_p_x_given_z": tf.transpose(ta_log_p_x_gz.stack()),
            "kl":              tf.transpose(ta_kl.stack()),
        }
        if return_value is not None:
            outputs["return_value"] = tf.transpose(ta_preds.stack())
        return outputs

    def sample_sequence(self, x0, seq_len):
        x_prev     = tf.convert_to_tensor(x0, dtype=tf.float32)
        batch_size = tf.shape(x_prev)[0]
        state      = self.cell.get_initial_state(batch_size=batch_size, dtype=x_prev.dtype)

        ta_samples = tf.TensorArray(x_prev.dtype, size=seq_len,     dynamic_size=False)
        ta_aux     = tf.TensorArray(x_prev.dtype, size=seq_len - 1, dynamic_size=False)
        ta_samples = ta_samples.write(0, x_prev)

        def cond(t, *_): return t < seq_len

        def body(t, xp, st, ta_s, ta_a):
            x_new, aux, new_st = self.cell.sample_step(xp, st, training=False)
            ta_s = ta_s.write(t,     x_new)
            ta_a = ta_a.write(t - 1, aux)
            return t + 1, x_new, new_st, ta_s, ta_a

        _, _, _, ta_samples, ta_aux = tf.while_loop(
            cond, body,
            loop_vars=(tf.constant(1, tf.int32), x_prev, state, ta_samples, ta_aux),
        )
        return tf.transpose(ta_samples.stack(), [1, 0, 2]), tf.transpose(ta_aux.stack(), [1, 0, 2])


# === [notebook: costruzione e caricamento del modello] ===
def load_model_config(checkpoint_dir):
    """config.json del checkpoint."""
    with open(os.path.join(checkpoint_dir, "config.json")) as f:
        return json.load(f)


def build_model_from_config(conf, weights_path=None, random_seed=None, tabella_corrente=None):
    """Costruisce il VRNN dalla configurazione (config.json) e dalla tabella corrente salvata col
    modello (leggi_tabella_corrente(cartella / conf["base_corrente"]["file"]); modello_da_cartella lo
    fa da sola), crea le variabili con un forward pass finto (model.build non basta con il
    tf.while_loop) e carica i pesi se dati.
    random_seed: None per il training (con un seme fisso i campioni del latente sarebbero uguali a
    ogni passo del ciclo srotolato di allenamento.py)."""
    corrente = conf.get("base_corrente") or {}
    if conf.get("base_generativa") != "dritta_tempo" or not corrente.get("fiducia"):
        raise ValueError("config.json non e' di questo modello (servono la base 'dritta_tempo', la tabella "
                         "corrente e la fiducia)")
    if tabella_corrente is None:
        raise ValueError(f"passa tabella_corrente (file {corrente.get('file')} nella cartella del checkpoint)")
    cell = VRNNCell(
        data_size=conf["data_dim"], latent_size=conf["latent_size"],
        base_stats=conf["base_stats"], feature_order=conf["feature_order"],
        tabella_corrente=tabella_corrente,
        rnn_hidden_size=conf["rnn_hidden_size"],
        fcnet_hidden_sizes=list(conf["fcnet_hidden_sizes"]),
        encoded_data_size=conf["encoded_data_size"],
        encoded_latent_size=conf["encoded_latent_size"],
        sigma_min=conf["latent_sigma_min"],
        generative_sigma_min=conf["generative_sigma_min"],
        random_seed=random_seed,
        fiducia_previsione=corrente.get("fiducia_previsione", 1.0),
    )
    model = VRNN(cell)
    model(np.zeros((1, conf["seq_len"], conf["data_dim"]), dtype=np.float32), training=False)
    if weights_path:
        model.load_weights(weights_path)
    return model


def file_pesi(cartella, pesi="best"):
    """Percorso dei pesi in una cartella di checkpoint: "best" o il numero dell'epoca."""
    nome = "weights_best.weights.h5" if str(pesi) == "best" else f"weights_epoch{int(pesi):03d}.weights.h5"
    return os.path.join(cartella, "weights", nome)


def modello_da_cartella(cartella, pesi="best", random_seed=None):
    """Modello di una cartella di checkpoint (config, tabella e pesi). Ritorna (modello, config).
    Per l'inferenza c'e' inferenza_locale.carica_modello, che legge anche i pesi salvati da Colab."""
    conf = load_model_config(cartella)
    tab = leggi_tabella_corrente(os.path.join(cartella, conf["base_corrente"]["file"]))
    return build_model_from_config(conf, file_pesi(cartella, pesi), random_seed, tab), conf


STRATI = ("data_feat_extractor", "latent_feat_extractor", "prior", "approx_posterior", "generative",
          "rnn_cell", "fiducia")


def conta_parametri(model):
    """Numero di pesi per strato della cella e in tutto."""
    out = {nome: int(sum(np.prod(v.shape) for v in getattr(model.cell, nome).weights)) for nome in STRATI}
    out["totale"] = int(sum(np.prod(v.shape) for v in model.weights))
    return out
