"""v6 "perdita su piu' passi": la v5 imparata anche a prevedere da sola per un'ora.

Il training di oggi (v1-v5) corregge il modello solo sul passo dopo, con la storia vera
(teacher forcing). In previsione invece il modello cammina sulle sue previsioni e gli
errori si sommano. Qui alla perdita di sempre (ELBO) si aggiunge un pezzo:

  perdita = ELBO + lambda * media_passi( log(1 + errore_m / scala_m) )

dove, da alcuni punti di partenza della finestra (origini, es. 11 e 19), dopo aver letto
la storia vera il modello prevede H passi (es. 12 = un'ora) da solo: latente = media del
prior, punto dopo = media del generativo, tempo vero del ping (come la regola "va dritta"
e la valutazione con tempi veri). errore_m = distanza fra lo spostamento previsto
sommato (dN, dE) e quello vero. Il logaritmo pesa meno gli errori enormi (salti AIS).

Esempio: alla partenza la nave va a 10 nodi verso est; dopo 6 passi il modello la mette
900 m dalla posizione vera -> log(1 + 900/1000) = 0,64.

Si parte dai pesi della v5 (fine-tuning), stesse sequenze .npz della v3. Non tocca
train_in_locale.py (lo usano i training in corso): la cella e' la stessa, cambia solo
la perdita.

  python esperimento_v6.py --estrai                  # sottoinsiemi piccoli per le prove (scratchpad)
  python esperimento_v6.py --fumo                    # controllo veloce: perdita, gradienti, coerenza
  python esperimento_v6.py --prova 2000 --lambda 0 0.5 2 8   # A/B veloce del peso
  python esperimento_v6.py --completo --lambda 2     # fine-tuning in training/checkpoints/300s_v6
"""

import argparse
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
import train_in_locale as til  # noqa: E402

tf = til.tf
CK = REPO / "training" / "checkpoints"
V3 = CK / "300s_v3"
V5 = CK / "300s_v5"
PICCOLI = QUI / "v6_dati"
NODO = 1852.0 / 3600.0


def leggi(conf_dir):
    return json.loads((conf_dir / "config.json").read_text())


class TrainerPassi:
    """Come til.VRNNTrainer, con la perdita su piu' passi. Il ciclo sul tempo e' srotolato
    in Python (31 passi), per tenere gli stati alle origini; per questo il modello va costruito
    con random_seed=None (con un seme fisso le 31 estrazioni sarebbero uguali fra loro)."""

    def __init__(self, model, optimizer, beta=1.0, lam=1.0, origini=(11, 19), passi=12,
                 scala_m=1000.0, latente="media", grad_clip_norm=5.0):
        self.model, self.optimizer = model, optimizer
        self.beta, self.lam = float(beta), float(lam)
        self.origini, self.passi = tuple(int(o) for o in origini), int(passi)
        self.scala_m, self.latente = float(scala_m), latente
        self.grad_clip_norm = grad_clip_norm
        cell = model.cell
        if cell.tipo_base is None:
            raise ValueError("serve un modello con base (v4/v5): le statistiche delle feature sono nella cella")
        self.tempo_vero = cell.tipo_base == "dritta_tempo"
        i = cell.base_indici
        self.iN, self.iE, self.iDT = i["dN"], i["dE"], i["delta_t"]
        D = cell.data_size
        self.m_dt = tf.one_hot(self.iDT, D)              # colonna delta_t: si rimette quella vera
        self.trackers = {k: tf.keras.metrics.Mean(name=k) for k in ("loss", "elbo", "recon", "kl", "passi")}

    def _raw(self, v, j):
        cell = self.model.cell
        return v * cell.base_std[j] + cell.base_media[j]

    def rollout(self, x, stato, t0, training, media=True):
        """Dal punto t0 (storia vera letta fino a t0) prevede i passi t0+1..t0+H da solo.
        Ritorna gli errori in metri (B, H) dello spostamento sommato rispetto al vero."""
        cell = self.model.cell
        (h, c), lat = stato
        xp = x[:, t0]
        cn_p = ce_p = cn_t = ce_t = 0.0
        errori = []
        for s in range(1, self.passi + 1):
            xt = x[:, t0 + s]
            xpe = cell.data_feat_extractor(xp)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c], training=training)
            prior = cell.prior(rnn_out)
            z = prior.loc if media else prior.sample()
            lp = cell.latent_feat_extractor(z)
            g = cell.generativa(lp, rnn_out, xp, xt if self.tempo_vero else None).mean()
            if self.tempo_vero:
                g = g * (1.0 - self.m_dt) + xt * self.m_dt
            cn_p += self._raw(g[:, self.iN], self.iN)
            ce_p += self._raw(g[:, self.iE], self.iE)
            cn_t += self._raw(xt[:, self.iN], self.iN)
            ce_t += self._raw(xt[:, self.iE], self.iE)
            errori.append(tf.sqrt(tf.square(cn_p - cn_t) + tf.square(ce_p - ce_t) + 1.0))
            xp, lat = g, lp
        return tf.stack(errori, 1)

    def perdite(self, x, mask, training):
        cell = self.model.cell
        x = tf.convert_to_tensor(x, tf.float32)
        mask = tf.cast(mask, tf.float32)
        T = x.shape[1]
        B = tf.shape(x)[0]
        stato = cell.get_initial_state(B)
        rec, kl, stati = [], [], {}
        for t in range(1, T):
            out = cell(inputs=(x[:, t - 1], x[:, t], mask[:, t]), state=stato, training=training)
            rec.append(out["log_p_x_given_z"])
            kl.append(out["kl"])
            stato = out["state"]
            if t in self.origini:
                stati[t] = stato
        vm = mask[:, 1:]
        rec_sum = tf.reduce_sum(tf.stack(rec, 1) * vm)
        kl_sum = tf.reduce_sum(tf.stack(kl, 1) * vm)
        n_val = tf.reduce_sum(vm)
        p_sum, p_n = 0.0, 0.0
        for t0 in self.origini:
            E = self.rollout(x, stati[t0], t0, training, media=self.latente == "media")
            ok = tf.reduce_prod(mask[:, t0:t0 + self.passi + 1], axis=1)
            p_sum += tf.reduce_sum(tf.math.log1p(E / self.scala_m) * ok[:, None])
            p_n += tf.reduce_sum(ok) * self.passi
        return rec_sum, kl_sum, n_val, p_sum, p_n

    @tf.function
    def train_step(self, x, mask):
        with tf.GradientTape() as tape:
            rec_sum, kl_sum, n_val, p_sum, p_n = self.perdite(x, mask, True)
            n_val = n_val + 1e-8
            elbo = (-rec_sum + self.beta * kl_sum) / n_val
            passi = p_sum / (p_n + 1e-8)
            loss = elbo + self.lam * passi
        grads = tape.gradient(loss, self.model.trainable_variables)
        if self.grad_clip_norm is not None:
            grads, _ = tf.clip_by_global_norm(grads, self.grad_clip_norm)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
        m = {"loss": loss, "elbo": elbo, "recon": -rec_sum / n_val, "kl": kl_sum / n_val, "passi": passi}
        for k, v in m.items():
            self.trackers[k].update_state(v)
        return m

    @tf.function(reduce_retracing=True)
    def eval_step(self, x, mask):
        return self.perdite(x, mask, False)

    def valuta(self, x, m, lotto=512):
        s = np.zeros(5)
        for a in range(0, len(x), lotto):
            s += np.array([float(v) for v in self.eval_step(x[a:a + lotto], m[a:a + lotto])])
        rec, kl, n, ps, pn = s
        elbo = (-rec + self.beta * kl) / max(n, 1e-8)
        passi = ps / max(pn, 1e-8)
        return {"elbo": elbo, "passi": passi, "totale": elbo + self.lam * passi}


def errori_orizzonte(trainer, x, m, t0=19, lotto=512):
    """Errori in metri a ogni passo da t0 (storia di t0+1 punti), modello (latente medio, tempi
    veri) e regola "va dritta" (SOG e COG del punto t0, tempo vero), sulle finestre in
    navigazione (SOG >= 2 nodi al punto t0 e mediana >= 2 da t0 in poi)."""
    cell = trainer.model.cell
    H = trainer.passi
    ok = m[:, t0:t0 + H + 1].min(1) > 0
    std, mu = cell.base_std.numpy(), cell.base_media.numpy()
    raw = x * std + mu
    i = cell.base_indici
    sog = raw[:, :, i["SOG"]]
    ok &= (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    xs, raws = x[ok], raw[ok]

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
    d = np.maximum(raws[:, t0, i["SOG"]], 0)[:, None] * NODO * dt
    rn, re = d * raws[:, t0, i["COG_cos"]][:, None], d * raws[:, t0, i["COG_sin"]][:, None]
    vn = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["dN"]], 1)
    ve = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["dE"]], 1)
    Er = np.hypot(rn - vn, re - ve)
    return Em, Er


def riassunto_errori(Em, Er, passi=(6, 12)):
    out = {"n": int(len(Em))}
    for p in passi:
        out[f"modello_{p}"] = float(np.median(Em[:, p - 1]))
        out[f"regola_{p}"] = float(np.median(Er[:, p - 1]))
        out[f"modello_p90_{p}"] = float(np.percentile(Em[:, p - 1], 90))
        out[f"regola_p90_{p}"] = float(np.percentile(Er[:, p - 1], 90))
        out[f"meglio_{p}"] = float(np.mean(Em[:, p - 1] < Er[:, p - 1]))
    return out


def stampa_errori(r, testa=""):
    print(f"{testa}errore mediano (p90) su {r['n']} finestre in navigazione: "
          f"6 passi modello {r['modello_6']:.0f} m ({r['modello_p90_6']:.0f}) regola {r['regola_6']:.0f} m "
          f"({r['regola_p90_6']:.0f}), meglio nel {100 * r['meglio_6']:.0f}%; "
          f"12 passi modello {r['modello_12']:.0f} m ({r['modello_p90_12']:.0f}) regola {r['regola_12']:.0f} m "
          f"({r['regola_p90_12']:.0f}), meglio nel {100 * r['meglio_12']:.0f}%", flush=True)


def modello_v5(pesi=None):
    conf = leggi(V5)
    pesi = pesi or str(V5 / "weights" / "weights_best.weights.h5")
    return conf, til.build_model_from_config(conf, weights_path=pesi, random_seed=None), pesi


def estrai(n_train=60000, n_val=12000):
    """Sottoinsiemi fissi (seme 0) per le prove: si carica il .npz grande una volta sola."""
    PICCOLI.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for nome, n in (("sequences", n_train), ("sequences_validation", n_val)):
        d = np.load(V3 / f"{nome}.npz")
        x, m = d["x"], d["mask"]
        i = np.sort(rng.choice(len(x), n, replace=False))
        np.savez(PICCOLI / f"{nome}_{n}.npz", x=x[i], mask=m[i], indici=i)
        print(f"{nome}: {n} di {len(x)} -> {PICCOLI / f'{nome}_{n}.npz'}", flush=True)
        del d, x, m


def carica_piccoli():
    t = np.load(PICCOLI / "sequences_60000.npz")
    v = np.load(PICCOLI / "sequences_validation_12000.npz")
    return t["x"], t["mask"], v["x"], v["mask"]


def fumo():
    """Controlli prima di spendere tempo: con lambda 0 la perdita srotolata deve dare la stessa
    ELBO di til.evaluate_npy (a meno del rumore delle estrazioni); il pezzo nuovo deve dare
    gradienti finiti; gli errori del rollout devono stare vicini a quelli misurati prima
    (v5: circa 0,7 km a 30 min e 2,4 km a 1 h, la regola un po' meno)."""
    xt, mt, xv, mv = carica_piccoli()
    conf, model, _ = modello_v5()
    tr = TrainerPassi(model, tf.keras.optimizers.Adam(1e-5), lam=1.0)
    t0 = time.time()
    a = til.evaluate_npy(til.VRNNTrainer(model, tf.keras.optimizers.Adam(1e-5), til.VRNNLossModule()), xv[:3000], mv[:3000])
    b = tr.valuta(xv[:3000], mv[:3000])
    print(f"ELBO validazione su 3000: til {a['loss']:.4f}  srotolata {b['elbo']:.4f}  | passi {b['passi']:.4f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    with tf.GradientTape() as tape:
        rs, ks, n, ps, pn = tr.perdite(xt[:32], mt[:32], True)
        passi = ps / pn
    g = tape.gradient(passi, model.trainable_variables)
    nn = [v.name for v, gg in zip(model.trainable_variables, g) if gg is None]
    norma = tf.linalg.global_norm([gg for gg in g if gg is not None])
    print(f"gradiente del pezzo nuovo: norma {float(norma):.3f}, variabili senza gradiente {nn}", flush=True)
    Em, Er = errori_orizzonte(tr, xv, mv)
    stampa_errori(riassunto_errori(Em, Er), "v5 ")
    t0 = time.time()
    for s in range(20):
        tr.train_step(xt[s * 32:(s + 1) * 32], mt[s * 32:(s + 1) * 32])
    t1 = time.time()
    for s in range(20, 70):
        tr.train_step(xt[s * 32:(s + 1) * 32], mt[s * 32:(s + 1) * 32])
    print(f"train_step: primi 20 (con la compilazione) {t1 - t0:.0f} s, poi {50 / (time.time() - t1):.1f} passi/s", flush=True)


def prova(n_passi, lambdas, latente="media", lr=5e-5):
    xt, mt, xv, mv = carica_piccoli()
    ris = {}
    for lam in lambdas:
        tf.random.set_seed(42)
        conf, model, pesi = modello_v5()
        tr = TrainerPassi(model, tf.keras.optimizers.Adam(lr), lam=lam, latente=latente)
        if not ris:
            v0 = tr.valuta(xv, mv)
            e0 = riassunto_errori(*errori_orizzonte(tr, xv, mv))
            print(f"v5 di partenza ({pesi}): ELBO {v0['elbo']:.4f} passi {v0['passi']:.4f}", flush=True)
            stampa_errori(e0, "  ")
            ris["v5"] = {"valutazione": v0, "errori": e0}
        rng = np.random.default_rng(42)
        t0 = time.time()
        for s in range(1, n_passi + 1):
            i = rng.choice(len(xt), 32, replace=False)
            met = tr.train_step(xt[i], mt[i])
            if s % 500 == 0:
                print(f"  lambda {lam} passo {s}: elbo {float(tr.trackers['elbo'].result()):.4f} "
                      f"passi {float(tr.trackers['passi'].result()):.4f}", flush=True)
                for k in tr.trackers.values():
                    k.reset_state()
        v = tr.valuta(xv, mv)
        e = riassunto_errori(*errori_orizzonte(tr, xv, mv))
        print(f"lambda {lam} ({latente}, lr {lr}): {n_passi} passi in {time.time() - t0:.0f} s, "
              f"ELBO {v['elbo']:.4f} passi {v['passi']:.4f}", flush=True)
        stampa_errori(e, "  ")
        ris[f"lambda_{lam}"] = {"valutazione": v, "errori": e}
        (QUI / f"v6_prova_{latente}.json").write_text(json.dumps(ris, indent=1))
        del tr, model
        tf.keras.backend.clear_session()


def completo(cartella, lam, latente="media", lr=5e-5, epoche=12, pazienza=3, lr_pazienza=2,
             origini=(11, 19), passi=12, scala_m=1000.0):
    out = CK / cartella
    wdir = out / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    conf = leggi(V5)
    info5 = json.loads((V5 / "last_epoch.json").read_text())
    conf["model_tag"] = "v6"
    conf["perdita_passi"] = {
        "lambda": lam, "origini": list(origini), "passi": passi, "scala_m": scala_m, "latente": latente,
        "tempo_vero": True, "fine_tuning_da": str(V5 / "weights" / "weights_best.weights.h5"),
        "epoca_v5": info5.get("best_epoch"), "learning_rate_fine_tuning": lr,
        "nota": "perdita = ELBO + lambda * media log(1 + errore_m / scala_m) sui passi previsti da soli"}
    (out / "config.json").write_text(json.dumps(conf, indent=2))
    shutil.copy2(V5 / "normalization_stats.json", out / "normalization_stats.json")
    (out / "dati_usati.json").write_text(json.dumps({
        "nota": "stesse sequenze della v3 (non copiate per non occupare disco)",
        "training": str(V3 / "sequences.npz"), "validazione": str(V3 / "sequences_validation.npz")}, indent=2))

    stato = {"best": None, "best_epoch": None, "senza": 0}
    start, pesi = 1, None
    if (out / "last_epoch.json").exists():
        info = json.loads((out / "last_epoch.json").read_text())
        stato.update({k: info[k] for k in stato})
        start = info["last_epoch"] + 1
        lr = info["learning_rate"]
        pesi = str(wdir / f"weights_epoch{start - 1:03d}.weights.h5")
        print(f"[RESUME] riprendo dall'epoca {start}", flush=True)
    _, model, pesi_usati = modello_v5(pesi)
    print(f"pesi di partenza: {pesi_usati}", flush=True)
    tr = TrainerPassi(model, tf.keras.optimizers.Adam(lr), lam=lam, latente=latente, origini=origini,
                      passi=passi, scala_m=scala_m)

    d = np.load(V3 / "sequences.npz")
    x, m = d["x"], d["mask"]
    dv = np.load(V3 / "sequences_validation.npz")
    xv, mv = dv["x"], dv["mask"]
    iv = np.sort(np.random.default_rng(0).choice(len(xv), 12000, replace=False))
    log = out / "training_log.csv"
    if start == 1:
        v = tr.valuta(xv, mv)
        e = riassunto_errori(*errori_orizzonte(tr, xv[iv], mv[iv]))
        print(f"v5 di partenza: validazione ELBO {v['elbo']:.4f} passi {v['passi']:.4f} totale {v['totale']:.4f}", flush=True)
        stampa_errori(e, "  ")
        (out / "partenza_v5.json").write_text(json.dumps({"valutazione": v, "errori": e}, indent=1))
    for ep in range(start, epoche + 1):
        t0 = time.time()
        for k in tr.trackers.values():
            k.reset_state()
        idx = np.random.default_rng(1000 + ep).permutation(len(x))
        n_passi = len(x) // 32
        for s in range(n_passi):
            i = np.sort(idx[s * 32:(s + 1) * 32])
            tr.train_step(x[i], m[i])
            if (s + 1) % 1000 == 0:
                print(f"[Epoca {ep:03d} | passo {s + 1:05d}] " + "  ".join(
                    f"{k} {float(v.result()):.4f}" for k, v in tr.trackers.items())
                    + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        tm = {k: float(v.result()) for k, v in tr.trackers.items()}
        v = tr.valuta(xv, mv)
        e = riassunto_errori(*errori_orizzonte(tr, xv[iv], mv[iv]))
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
        stampa_errori(e, "  ")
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
    ap.add_argument("--estrai", action="store_true")
    ap.add_argument("--fumo", action="store_true")
    ap.add_argument("--prova", type=int, default=0)
    ap.add_argument("--completo", action="store_true")
    ap.add_argument("--lambda", dest="lambdas", type=float, nargs="+", default=[2.0])
    ap.add_argument("--latente", choices=["media", "campione"], default="media")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--cartella", default="300s_v6")
    a = ap.parse_args()
    if a.estrai:
        estrai()
    elif a.fumo:
        fumo()
    elif a.prova:
        prova(a.prova, a.lambdas, a.latente, a.lr)
    elif a.completo:
        completo(a.cartella, a.lambdas[0], a.latente, a.lr)
