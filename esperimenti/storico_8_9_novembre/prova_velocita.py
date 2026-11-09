"""Prova di velocita' del training MARCS (non tocca train_in_locale.py: lo importa soltanto).

Per ogni configurazione: modello nuovo (stessa inizializzazione del training, seme 42), Adam,
stesso passo di training di VRNNTrainer; si scartano i primi passi (costruzione del grafo e, con
XLA, compilazione) e si cronometra lo stesso numero di sequenze per tutti.
Configurazioni: lotti 32 / 128 / 256, con e senza XLA (jit_compile), e la cella "snella" che non
calcola log_q_z, log_p_z e il generativo dal prior quando non servono alla loss.

Uso: python prova_velocita.py [--sequenze 12800] [--checkpoint 300s_v3]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
import train_in_locale as til  # noqa: E402

tf, tfd = til.tf, til.tfd


class TrainerXLA(til.VRNNTrainer):
    """Stesso passo di VRNNTrainer.train_step, compilato con XLA."""

    @tf.function(jit_compile=True)
    def train_step(self, x, mask=None):
        with tf.GradientTape() as tape:
            total_loss, metrics = self.loss_module(self.model, x, mask=mask, training=True)
        grads = tape.gradient(total_loss, self.model.trainable_variables)
        if self.grad_clip_norm is not None:
            grads, _ = tf.clip_by_global_norm(grads, self.grad_clip_norm)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        self.train_loss_tracker.update_state(metrics["loss"])
        self.train_recon_tracker.update_state(metrics["recon_loss"])
        self.train_kl_tracker.update_state(metrics["kl_loss"])
        return metrics


class CellaSnella(til.VRNNCell):
    """VRNNCell.call senza i conti che la loss non usa (log_q_z, log_p_z, generativo dal prior
    quando return_value e' None). Stessi pesi, stessa loss."""

    def call(self, inputs, state, training=False, return_value=None):
        x_prev, x_target, mask = inputs
        (h, c), prev_latent_encoded = state
        if len(mask.shape) == 1:
            mask = tf.expand_dims(mask, axis=-1)
        x_prev_encoded = self.data_feat_extractor(x_prev)
        x_target_encoded = self.data_feat_extractor(x_target)
        rnn_inputs = tf.concat([x_prev_encoded, prev_latent_encoded], axis=-1)
        rnn_out, [new_h, new_c] = self.rnn_cell(rnn_inputs, states=[h, c], training=training)
        latent_dist_prior = self.prior(rnn_out)
        latent_dist_q = self.approx_posterior(rnn_out, x_target_encoded, prior_mu=latent_dist_prior.loc)
        latent_state = latent_dist_q.sample(seed=self.random_seed)
        latent_encoded = self.latent_feat_extractor(latent_state)
        latent_state_prior = latent_dist_prior.sample(seed=self.random_seed)
        latent_prior_encoded = self.latent_feat_extractor(latent_state_prior)
        analytic_kl = tf.reduce_sum(tfd.kl_divergence(latent_dist_q, latent_dist_prior), axis=-1)
        generative_dist = self.generative(latent_encoded, rnn_out)
        log_p_x_given_z = tf.reduce_sum(generative_dist.log_prob(x_target), axis=-1)
        latent_encoded_return = mask * latent_encoded + (1.0 - mask) * latent_prior_encoded
        zeri = tf.zeros_like(log_p_x_given_z)
        outputs = {"log_q_z": zeri, "log_p_z": zeri, "log_p_x_given_z": log_p_x_given_z, "kl": analytic_kl,
                   "rnn_out": rnn_out, "state": ([new_h, new_c], latent_encoded_return)}
        if return_value is not None:
            generative_dist_prior = self.generative(latent_prior_encoded, rnn_out)
            outputs["return_value"] = mask * generative_dist.mean() + (1.0 - mask) * generative_dist_prior.mean()
        return outputs


def costruisci(conf, snella):
    if not snella:
        return til.build_model_from_config(conf, random_seed=til.cfg.seed)
    cell = CellaSnella(
        data_size=conf["data_dim"], latent_size=conf["latent_size"],
        generative_distribution=conf["generative_class"], rnn_hidden_size=conf["rnn_hidden_size"],
        fcnet_hidden_sizes=list(conf["fcnet_hidden_sizes"]), encoded_data_size=conf["encoded_data_size"],
        encoded_latent_size=conf["encoded_latent_size"], sigma_min=conf["latent_sigma_min"],
        generative_sigma_min=conf["generative_sigma_min"], random_seed=til.cfg.seed)
    model = til.VRNN(cell)
    model(np.zeros((1, conf["seq_len"], conf["data_dim"]), dtype=np.float32), training=False)
    return model


def prova(conf, x, m, batch, xla, snella, n_sequenze, riscaldamento=3):
    tf.keras.utils.set_random_seed(til.cfg.seed)
    model = costruisci(conf, snella)
    classe = TrainerXLA if xla else til.VRNNTrainer
    trainer = classe(model=model, optimizer=tf.keras.optimizers.Adam(learning_rate=til.cfg.learning_rate),
                     loss_module=til.VRNNLossModule(beta=til.cfg.beta, normalize_by_valid_steps=True),
                     grad_clip_norm=til.cfg.grad_clip_norm)
    t0 = time.time()
    for k in range(riscaldamento):
        out = trainer.train_step(x[k * batch:(k + 1) * batch], m[k * batch:(k + 1) * batch])
    float(out["loss"])
    t_avvio = time.time() - t0
    passi = n_sequenze // batch
    inizio = riscaldamento * batch
    t0 = time.time()
    for k in range(passi):
        s = inizio + k * batch
        out = trainer.train_step(x[s:s + batch], m[s:s + batch])
    loss = float(out["loss"])
    dt = time.time() - t0
    return {"lotto": batch, "xla": xla, "snella": snella, "passi": passi, "secondi": round(dt, 2),
            "passi_al_secondo": round(passi / dt, 1), "sequenze_al_secondo": round(passi * batch / dt),
            "avvio_s": round(t_avvio, 1), "loss_ultimo_passo": round(loss, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequenze", type=int, default=12800, help="sequenze cronometrate per configurazione")
    ap.add_argument("--checkpoint", default="300s_v3")
    ap.add_argument("--solo", default=None, help="es. 32,no,no per una configurazione sola (lotto,xla,snella)")
    args = ap.parse_args()
    ck = REPO / "training" / "checkpoints" / args.checkpoint
    conf = til.load_model_config(str(ck))
    d = np.load(ck / "sequences.npz")
    n_tot = len(d["mask"])
    serve = args.sequenze + 3 * 256
    idx = np.sort(np.random.default_rng(0).choice(n_tot, serve, replace=False))
    x, m = d["x"][idx], d["mask"][idx]
    print(f"{n_tot} sequenze di training in {ck.name}; ne uso {serve} (le stesse per tutte le prove)")

    if args.solo:
        b, xl, sn = args.solo.split(",")
        configurazioni = [(int(b), xl == "si", sn == "si")]
    else:
        configurazioni = [(b, xl, False) for b in (32, 128, 256) for xl in (False, True)]
        configurazioni += [(32, False, True), (256, False, True), (256, True, True)]
    risultati = []
    for b, xl, sn in configurazioni:
        try:
            r = prova(conf, x, m, b, xl, sn, args.sequenze)
        except Exception as e:  # XLA potrebbe non reggere qualche operazione di TFP
            r = {"lotto": b, "xla": xl, "snella": sn, "errore": f"{type(e).__name__}: {str(e)[:300]}"}
        r["minuti_per_epoca"] = round(n_tot / r["sequenze_al_secondo"] / 60, 2) if "sequenze_al_secondo" in r else None
        risultati.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)

    print(f"\n{'lotto':>5} {'XLA':>4} {'snella':>6} {'passi/s':>8} {'seq/s':>7} {'min/epoca':>9} {'avvio s':>7} {'loss':>8}")
    for r in risultati:
        if "errore" in r:
            print(f"{r['lotto']:>5} {'si' if r['xla'] else 'no':>4} {'si' if r['snella'] else 'no':>6}  ERRORE {r['errore'][:80]}")
            continue
        print(f"{r['lotto']:>5} {'si' if r['xla'] else 'no':>4} {'si' if r['snella'] else 'no':>6} "
              f"{r['passi_al_secondo']:>8} {r['sequenze_al_secondo']:>7} {r['minuti_per_epoca']:>9} "
              f"{r['avvio_s']:>7} {r['loss_ultimo_passo']:>8}")
    out = Path(__file__).with_name("prova_velocita.json")
    out.write_text(json.dumps(risultati, indent=2, ensure_ascii=False))
    print(f"\nrisultati in {out}")


if __name__ == "__main__":
    main()
