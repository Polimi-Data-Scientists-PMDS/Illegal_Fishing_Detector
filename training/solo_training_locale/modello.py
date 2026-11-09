"""MARCS — il modello: VRNN (GeoTrackNet) con la base "va dritta", la tabella corrente e la nave.

La rete e' quella del codice iniziale (GeoTrackNet): a ogni punto una LSTM (64) legge il punto prima e
la variabile latente (32); prior, posterior e generativo sono MLP (64, 64). Il generativo da' la
distribuzione (normale, una per feature) del punto nuovo. Quello che e' cambiato e' intorno alla rete,
e ogni pezzo si accende con un campo della config (config.json salvata col modello):

- pavimento della sigma del generativo in unita' fisiche (v2, SIGMA_FLOOR_PHYS): la rete non puo'
  dirsi sicura oltre il rumore vero del dato (500 m sulla posizione assoluta, 10 m sullo spostamento);
- base_generativa (v4, v5): la media del punto nuovo parte dalla regola "va dritta" (stessa SOG e COG,
  spostamento = SOG x tempo) e la rete aggiunge solo la correzione. "dritta_tempo" (v5) usa l'ora vera
  del ping nuovo, che quando il ping arriva e' nota. Esempio: 10 nodi verso est, ping dopo 300 s ->
  base 1543 m piu' a est; la rete dice solo di quanto la nave si discosta;
- base_corrente (v9): la base segue la tabella corrente (tabella_corrente.py): la nave gira come le navi
  passate nella stessa casella con la stessa direzione. Con "fiducia" (v9c) la rete decide punto per
  punto quanto fidarsi della tabella: base = va dritta + a * (tabella - va dritta), a = 1 + Dense(...)
  (Dense a zero all'inizio: si parte fidandosi del tutto). In previsione a = fiducia_previsione = 1;
- tabella per gruppo di navi (v10): stessa base, con la tabella del gruppo della nave dove c'e';
- colonne_nave (v10): tipo e lunghezza della nave (dati.py) entrano nell'estrattore delle feature con
  un MLP piccolo (32) il cui ultimo strato parte da zero: all'inizio la rete e' quella senza nave.

Ingresso del modello: x (B, T, D + C), le D feature normalizzate (FEATURE_ORDER) e le C colonne della
nave (0 senza). Generativo, ELBO e previsioni sono solo sulle D feature.
I nomi degli strati (data_feat_extractor, prior, generative, ...) sono quelli del codice iniziale: i file
dei pesi li usano, quindi non vanno cambiati.
"""

import json
import math
import os

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp

from dati import EARTH_RADIUS_M, FEATURE_ORDER_V1, NODO_MS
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
        # v2: sigma_min puo' essere un numero o una lista (un pavimento per feature)
        self.sigma_min = tf.constant(sigma_min, dtype=tf.float32)
        self.raw_sigma_bias = raw_sigma_bias
        self.fcnet = build_mlp(hidden_layer_sizes, 2 * size, activation, f"{name}_fcnet")

    def condition(self, *tensor_list, base=None, **unused_kwargs):
        x = tf.concat(tensor_list, axis=-1)
        outs = self.fcnet(x)
        mu, raw_sigma = tf.split(outs, num_or_size_splits=2, axis=-1)
        if base is not None:          # v4: la rete da' la correzione rispetto alla media di base
            mu = mu + base
        sigma = tf.nn.softplus(raw_sigma + self.raw_sigma_bias)
        sigma = tf.maximum(sigma, self.sigma_min)
        return mu, sigma

    def call(self, *inputs, **kwargs):
        mu, sigma = self.condition(*inputs, **kwargs)
        return tfd.Normal(loc=mu, scale=sigma)


class ConditionalBernoulliDistribution(tf.keras.layers.Layer):
    def __init__(self, size, hidden_layer_sizes, activation="relu",
                 bias_init=0.0, name="conditional_bernoulli_distribution", **kwargs):
        super().__init__(name=name, **kwargs)
        self.size = size
        self.bias_init = bias_init
        self.fcnet = build_mlp(hidden_layer_sizes, size, activation, f"{name}_fcnet")

    def condition(self, *tensor_list):
        x = tf.concat(tensor_list, axis=-1)
        return self.fcnet(x) + self.bias_init

    def call(self, *inputs):
        return tfd.Bernoulli(logits=self.condition(*inputs), dtype=tf.float32)


class NormalApproximatePosterior(ConditionalNormalDistribution):
    def condition(self, *tensor_list, prior_mu, **kwargs):
        mu, sigma = super().condition(*tensor_list, **kwargs)
        return mu + prior_mu, sigma


# === [notebook: estrattore con la nave (v10)] ===
class EstrattoreConNave(tf.keras.layers.Layer):
    """Estrattore delle feature con le colonne della nave: base(feature) + MLP(nave), con l'ultimo
    strato dell'MLP a zero (all'inizio = estrattore senza nave). La prima colonna della nave (il gruppo)
    serve solo alla tabella e qui non entra. I nomi base / cov_nascosto / cov_uscita sono nei file dei pesi."""

    def __init__(self, base, D, out_size, nascosti=32, **kw):
        super().__init__(**kw)
        self.base, self.D = base, D
        self.cov_nascosto = tf.keras.layers.Dense(nascosti, activation="relu", name="cov_nascosto")
        self.cov_uscita = tf.keras.layers.Dense(out_size, kernel_initializer="zeros", name="cov_uscita")

    def call(self, x):
        return self.base(x[:, :self.D]) + self.cov_uscita(self.cov_nascosto(x[:, self.D + 1:]))


# === [notebook: VRNNCell] ===
class VRNNCell(tf.keras.layers.Layer):
    """Un passo della VRNN. inputs = (x_prev, x_target, mask): punto prima e punto nuovo, (B, D + C)."""

    def __init__(self, data_size, latent_size, rnn_hidden_size=None,
                 fcnet_hidden_sizes=None, encoded_data_size=None,
                 encoded_latent_size=None, sigma_min=1e-4, raw_sigma_bias=0.25,
                 generative_distribution="normal", generative_bias_init=0.0,
                 random_seed=None, generative_sigma_min=None, base_generativa=None,
                 base_stats=None, feature_order=None, tabella_corrente=None, fiducia_corrente=False,
                 fiducia_previsione=None, colonne_nave=0, nascosti_nave=32, name="vrnn_cell", **kwargs):
        super().__init__(name=name, **kwargs)
        self.data_size = data_size               # D: feature del punto (il generativo e' su queste)
        self.colonne_nave = int(colonne_nave)    # C: colonne della nave in coda (0 = senza)
        # v4/v5: media di base del generativo (media_base, generativa). None: come v1-v3
        self.tipo_base = base_generativa
        if base_generativa is not None:
            if base_generativa not in ("dritta", "dritta_tempo"):
                raise ValueError(f"base_generativa sconosciuta: {base_generativa}")
            fo = list(feature_order)
            servono = ["SOG", "COG_sin", "COG_cos", "delta_t", "dN", "dE"]
            if any(f not in fo for f in servono) or base_stats is None:
                raise ValueError(f"base '{base_generativa}': servono le feature {servono} e le loro statistiche")
            self.base_indici = {f: fo.index(f) for f in fo}
            self.base_media = tf.constant([base_stats[f]["mean"] for f in fo], tf.float32)
            self.base_std = tf.constant([max(base_stats[f]["std"], 1e-8) for f in fo], tf.float32)
        # v9: la base gira come le navi passate nella stessa casella con la stessa direzione (tabella
        # corrente, v10 anche per gruppo di navi). v9c: la rete decide punto per punto quanto fidarsi della
        # tabella (fiducia_corrente); in previsione la fiducia e' fissa (fiducia_previsione, 1 = segue la
        # tabella per intero). Vedi media_base_corrente e generativa.
        self.fiducia_previsione = None if fiducia_previsione is None else float(fiducia_previsione)
        object.__setattr__(self, "_corrente", None)      # costanti: Keras non le deve tracciare
        if tabella_corrente is not None:
            if base_generativa is None or not {"Latitude", "Longitude"} <= set(self.base_indici):
                raise ValueError("la base corrente serve con base_generativa e con Latitude e Longitude")
            tab = tabella_corrente if isinstance(tabella_corrente, TabellaTF) else TabellaTF(tabella_corrente)
            if tab.ha_gruppi and not self.colonne_nave:
                raise ValueError("tabella per gruppo di navi senza le colonne della nave (il gruppo e' la prima)")
            object.__setattr__(self, "_corrente", tab)
        self.usa_fiducia = bool(fiducia_corrente)
        if self.usa_fiducia:
            if tabella_corrente is None:
                raise ValueError("fiducia_corrente senza tabella_corrente")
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
        self.generative_distribution = generative_distribution
        self.random_seed = random_seed

        estrattore = build_mlp(self.fcnet_hidden_sizes, self.encoded_data_size, name="data_feat_extractor")
        if self.colonne_nave:
            estrattore = EstrattoreConNave(estrattore, self.data_size, self.encoded_data_size, nascosti_nave,
                                           name="estrattore_con_nave")
        self.data_feat_extractor = estrattore
        self.latent_feat_extractor = build_mlp(self.fcnet_hidden_sizes, self.encoded_latent_size, name="latent_feat_extractor")
        self.prior = ConditionalNormalDistribution(self.latent_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="prior")
        self.approx_posterior = NormalApproximatePosterior(self.latent_size, self.fcnet_hidden_sizes, sigma_min, raw_sigma_bias, name="approximate_posterior")

        if generative_distribution == "bernoulli":
            self.generative = ConditionalBernoulliDistribution(self.data_size, self.fcnet_hidden_sizes, bias_init=generative_bias_init, name="generative")
        else:
            # v2: pavimento per feature (generative_sigma_min); v1: lo stesso sigma_min dei latenti
            gen_sigma_min = sigma_min if generative_sigma_min is None else generative_sigma_min
            self.generative = ConditionalNormalDistribution(self.data_size, self.fcnet_hidden_sizes, gen_sigma_min, raw_sigma_bias, name="generative")

        self.rnn_cell = tf.keras.layers.LSTMCell(self.rnn_hidden_size)
        if self.usa_fiducia:
            # a zero: fiducia 1 dappertutto, cioe' la v9 senza fiducia
            self.fiducia = tf.keras.layers.Dense(2, kernel_initializer="zeros", bias_initializer="zeros",
                                                 name="fiducia_corrente")

    def get_initial_state(self, batch_size, dtype=tf.float32):
        h0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        c0 = tf.zeros([batch_size, self.rnn_hidden_size], dtype=dtype)
        z0 = tf.zeros([batch_size, self.encoded_latent_size], dtype=dtype)
        return [h0, c0], z0

    def media_base(self, x_prev, dt=None):
        """v4: media di partenza del generativo dal punto prima, in unita' normalizzate (la
        regola "va dritta"): SOG, COG e delta_t uguali; dN e dE = SOG x tempo lungo la COG;
        Lat e Lon spostate di dN e dE. La rete aggiunge la correzione. None per i modelli
        senza base (v1-v3). Il tempo e' il delta_t del punto prima, oppure dt (secondi, uno per
        riga) se dato: v5, il tempo vero del punto nuovo (la colonna delta_t della base resta
        quella del punto prima). Esempio: 10 nodi verso est, 300 s -> dN 0, dE 1543 m.
        x_prev puo' avere in coda le colonne della nave: qui non servono."""
        if self.tipo_base is None:
            return None
        x_prev = x_prev[:, :self.data_size]
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * NODO_MS * tf.maximum(tempo, 0.0)
        dn, de = d * raw[:, i["COG_cos"]], d * raw[:, i["COG_sin"]]
        colonne = tf.unstack(raw, num=self.data_size, axis=-1)
        colonne[i["dN"]], colonne[i["dE"]] = dn, de
        if "Latitude" in i and "Longitude" in i:
            m_grado = math.pi / 180.0 * EARTH_RADIUS_M
            lat = raw[:, i["Latitude"]]
            colonne[i["Latitude"]] = lat + dn / m_grado
            colonne[i["Longitude"]] = raw[:, i["Longitude"]] + de / (m_grado * tf.cos(lat * (math.pi / 180.0)))
        return (tf.stack(colonne, axis=-1) - self.base_media) / self.base_std

    def gruppo_nave(self, x_prev):
        """Gruppo della nave (prima colonna della nave) per la tabella per gruppo; None se non serve."""
        if self._corrente is None or not self._corrente.ha_gruppi or x_prev.shape[-1] <= self.data_size:
            return None
        return tf.cast(tf.round(x_prev[:, self.data_size]), tf.int64)

    def media_base_corrente(self, x_prev, dt=None):
        """v9: come media_base, ma la nave segue la "corrente" delle rotte: lo spostamento va lungo
        COG + giro medio dello spostamento della tabella e la COG nuova e' COG + giro medio della
        COG. I giri valgono solo per le navi in movimento: peso 0 sotto sog_giro[0] nodi, 1 sopra
        sog_giro[1], in mezzo lineare (sotto 0,5 nodi la COG AIS e' spesso il valore vecchio
        ripetuto). Con giri zero e' esattamente media_base. Esempio: nave a 10 nodi diretta a 40
        gradi, giro medio della casella -8 gradi: il punto nuovo va 1543 m lungo 32 gradi.
        v10: con la tabella per gruppo, il gruppo e' la prima colonna della nave in x_prev."""
        gruppo = self.gruppo_nave(x_prev)
        x_prev = x_prev[:, :self.data_size]
        i = self.base_indici
        raw = x_prev * self.base_std + self.base_media
        tempo = raw[:, i["delta_t"]] if dt is None else dt
        d = tf.maximum(raw[:, i["SOG"]], 0.0) * NODO_MS * tf.maximum(tempo, 0.0)
        s, c = raw[:, i["COG_sin"]], raw[:, i["COG_cos"]]
        lat, lon = raw[:, i["Latitude"]], raw[:, i["Longitude"]]
        cog = tf.atan2(s, c)
        d_sp, d_cog = self._corrente.giri(lat, lon, cog, gruppo)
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
        """Base del generativo: media_base (v4/v5), media_base_corrente (v9) o, nella v9c,
        base v5 + a * (base corrente - base v5) con a (B, 2): un numero per posizione e
        spostamento, uno per la COG (0 = va dritta, 1 = segue la tabella)."""
        if self._corrente is None:
            return self.media_base(x_prev, dt)
        b1 = self.media_base_corrente(x_prev, dt)
        if a is None:
            return b1
        b0 = self.media_base(x_prev, dt)
        return b0 + (tf.matmul(a, self._fid_M) + self._fid_resto) * (b1 - b0)

    def generativa(self, latent_encoded, rnn_out, x_prev, x_t=None, fiducia=None):
        """Distribuzione del punto nuovo (D feature) con la base del modello (nessuna per v1-v3).
        v5 ("dritta_tempo"): la base usa il tempo vero del punto nuovo, che e' noto quando il
        punto arriva (colonna delta_t di x_t; delle altre colonne di x_t non si usa niente). Il
        delta_t stesso resta previsto senza saperlo. In previsione (x_t None) si usa il delta_t
        previsto dal modello. Esempio: punto prima a 10 nodi verso est, ping nuovo dopo 360 s
        invece di 300: la base mette il punto 1852 m piu' a est invece di 1543.
        v9c: fiducia None = quella appresa dalla rete (punteggi, training); un numero = fissa,
        per le previsioni (chi prevede passa self.fiducia_previsione)."""
        a = None
        if self.usa_fiducia:
            if fiducia is None:
                a = 1.0 + self.fiducia(tf.concat([latent_encoded, rnn_out], axis=-1))
            else:
                a = tf.zeros_like(rnn_out[:, :2]) + float(fiducia)
        if self.tipo_base != "dritta_tempo":
            return self.generative(latent_encoded, rnn_out, base=self._base(x_prev, None, a))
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
        x_target_feat = x_target[:, :self.data_size]          # senza le colonne della nave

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
        log_p_x_given_z = tf.reduce_sum(generative_dist.log_prob(x_target_feat), axis=-1)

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

    def con_nave(self, x_nuovo, x_prev):
        """Riattacca al punto previsto (D feature) le colonne della nave del punto prima."""
        if not self.colonne_nave:
            return x_nuovo
        return tf.concat([x_nuovo, x_prev[:, self.data_size:]], axis=-1)

    def sample_step(self, x_prev, state, training=False):
        (h, c), prev_latent_encoded = state
        x_prev_encoded = self.data_feat_extractor(x_prev)
        rnn_inputs = tf.concat([x_prev_encoded, prev_latent_encoded], axis=-1)
        rnn_out, [new_h, new_c] = self.rnn_cell(rnn_inputs, states=[h, c], training=training)
        latent_dist_prior    = self.prior(rnn_out)
        latent_state_prior   = latent_dist_prior.sample(seed=self.random_seed)
        latent_prior_encoded = self.latent_feat_extractor(latent_state_prior)
        generative_dist = self.generativa(latent_prior_encoded, rnn_out, x_prev, fiducia=self.fiducia_previsione)
        sample = self.con_nave(generative_dist.sample(seed=self.random_seed), x_prev)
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
# Il modello v1 non ha config.json: questi sono i suoi valori (6 feature, sigma_min
# 1e-4 ovunque, nessun filtro ormeggio, clipping tensore per tensore).
CONFIG_V1 = {
    "model_tag": "v1", "feature_order": FEATURE_ORDER_V1, "data_dim": 6, "seq_len": 32,
    "latent_size": 32, "rnn_hidden_size": 64, "fcnet_hidden_sizes": [64, 64],
    "encoded_data_size": 32, "encoded_latent_size": 32, "generative_class": "normal",
    "latent_sigma_min": 1e-4, "generative_sigma_min": 1e-4,
    "moored_radius_m": None, "moored_sog_max": None, "max_delta_t_seconds": 3600,
}


def load_model_config(checkpoint_dir):
    """config.json del checkpoint; se manca e' il modello v1."""
    path = os.path.join(checkpoint_dir, "config.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return dict(CONFIG_V1)


def colonne_nave_config(conf):
    """Campo delle colonne della nave nella config (None senza). I modelli v10/v10b/v10c degli
    esperimenti lo chiamano "colonne_extra"."""
    return conf.get("colonne_nave") or conf.get("colonne_extra")


def larghezza_ingresso(conf):
    """Colonne di x: le D feature piu' le colonne della nave."""
    cn = colonne_nave_config(conf)
    return conf["data_dim"] + (len(cn["nomi"]) if cn else 0)


def build_model_from_config(conf, weights_path=None, random_seed=None, tabella_corrente=None):
    """Costruisce il VRNN dalla configurazione, crea le variabili con un forward pass
    finto (model.build non basta con il tf.while_loop) e carica i pesi se dati.
    v9/v9c/v10 (conf["base_corrente"]): serve la tabella salvata col modello
    (leggi_tabella_corrente(cartella / conf["base_corrente"]["file"]); modello_da_cartella lo fa da sola).
    random_seed: None per il training (con un seme fisso i campioni del latente sarebbero uguali a
    ogni passo del ciclo srotolato di allenamento.py)."""
    corrente = conf.get("base_corrente")
    if corrente and tabella_corrente is None:
        raise ValueError(f"modello con base corrente: passa tabella_corrente (file {corrente['file']} "
                         "nella cartella del checkpoint)")
    cn = colonne_nave_config(conf)
    cell = VRNNCell(
        data_size=conf["data_dim"], latent_size=conf["latent_size"],
        generative_distribution=conf["generative_class"],
        rnn_hidden_size=conf["rnn_hidden_size"],
        fcnet_hidden_sizes=list(conf["fcnet_hidden_sizes"]),
        encoded_data_size=conf["encoded_data_size"],
        encoded_latent_size=conf["encoded_latent_size"],
        sigma_min=conf["latent_sigma_min"],
        generative_sigma_min=conf["generative_sigma_min"],
        random_seed=random_seed,
        base_generativa=conf.get("base_generativa"),      # v1-v3: assente -> None
        base_stats=conf.get("base_stats"),
        feature_order=conf.get("feature_order"),
        tabella_corrente=tabella_corrente if corrente else None,
        fiducia_corrente=bool(corrente and corrente.get("fiducia")),
        fiducia_previsione=corrente.get("fiducia_previsione") if corrente else None,
        colonne_nave=len(cn["nomi"]) if cn else 0,
        nascosti_nave=cn.get("nascosti", 32) if cn else 32,
    )
    model = VRNN(cell)
    model(np.zeros((1, conf["seq_len"], larghezza_ingresso(conf)), dtype=np.float32), training=False)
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
    tab = None
    if conf.get("base_corrente"):
        tab = leggi_tabella_corrente(os.path.join(cartella, conf["base_corrente"]["file"]))
    return build_model_from_config(conf, file_pesi(cartella, pesi), random_seed, tab), conf


STRATI_RETE = ("latent_feat_extractor", "prior", "approx_posterior", "generative", "rnn_cell", "fiducia")


def copia_pesi(da, a):
    """Fine-tuning: copia nel modello `a` i pesi del modello `da`, strato per strato. I pezzi che `da`
    non ha (la fiducia della v9c, l'MLP della nave della v10) restano come sono, a zero: il modello
    nuovo all'inizio fa esattamente quello che faceva `da`, e il training parte da li'."""
    ca, cd = a.cell, da.cell
    for nome in STRATI_RETE:
        if hasattr(ca, nome) and hasattr(cd, nome):
            getattr(ca, nome).set_weights(getattr(cd, nome).get_weights())
    est_a, est_d = ca.data_feat_extractor, cd.data_feat_extractor
    if isinstance(est_a, EstrattoreConNave) and not isinstance(est_d, EstrattoreConNave):
        est_a.base.set_weights(est_d.get_weights())
    elif isinstance(est_d, EstrattoreConNave) and not isinstance(est_a, EstrattoreConNave):
        est_a.set_weights(est_d.base.get_weights())
    else:
        est_a.set_weights(est_d.get_weights())


def conta_parametri(model):
    """Numero di pesi per strato della cella e in tutto."""
    out = {}
    for nome in ("data_feat_extractor",) + STRATI_RETE:
        if hasattr(model.cell, nome):
            out[nome] = int(sum(np.prod(v.shape) for v in getattr(model.cell, nome).weights))
    out["totale"] = int(sum(np.prod(v.shape) for v in model.weights))
    return out
