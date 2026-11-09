"""MARCS — come si allena il modello: perdita, passo di training, validazione e ciclo delle epoche.

Perdita = ELBO + lambda * perdita a piu' passi.
- ELBO (come nel codice iniziale): quanto il modello si aspettava ogni punto vero sapendo i punti prima
  (ricostruzione) piu' la KL fra posterior e prior del latente. Insegna il punto dopo.
- Perdita a piu' passi (v6, dalla v9c sempre accesa, lambda = 1): dai punti 11 e 19 di ogni sequenza il
  modello prevede da solo i 12 passi dopo (1 ora a 300 s), con il latente medio, la fiducia della
  tabella fissa a 1 e le ore vere dei ping. Si paga log(1 + errore / 1 km) sulla posizione a ogni passo.
  Perche': con il solo ELBO il modello impara bene il punto dopo ma, lasciato andare da solo, la
  previsione deriva (sulle navi dritte rallentava: dopo 4 ore aveva fatto il 77% della strada vera).
  Il logaritmo fa pesare un errore da 100 m a 200 m quanto uno da 5 a 10 km: contano tutte le navi, non
  solo quelle che sbagliano di piu'.
  Esempio: errore a 1 ora di 1 km -> log(2) = 0,69; di 3 km -> log(4) = 1,39.

Rispetto al codice iniziale (VRNNTrainer con il solo ELBO, 40 epoche fisse, nessuna validazione):
- clipping del gradiente sulla norma globale (v2; prima tensore per tensore);
- a ogni epoca: ELBO e perdita a piu' passi su tutta la validazione, ed errori di previsione a 30 minuti
  e a 1 ora contro la regola "va dritta" su 12.000 sequenze di validazione;
- si tiene la migliore epoca per ELBO + lambda * passi in validazione (weights_best), si dimezza il
  learning rate dopo lr_pazienza epoche senza miglioramento e ci si ferma dopo pazienza epoche;
- il ciclo sul tempo e' srotolato in Python (31 passi) per tenere lo stato del modello alle origini
  delle previsioni: per questo il modello si costruisce con random_seed=None (con un seme fisso i 31
  campioni del latente sarebbero uguali fra loro).
"""

import datetime
import json
import os
import time

import numpy as np
import tensorflow as tf

from dati import NODO_MS, con_colonne_nave


# === [notebook: perdita e passo di training] ===
class Allenatore:
    """ELBO + lambda * perdita a piu' passi, con lo stesso modello per il training e la validazione."""

    def __init__(self, model, optimizer, beta=1.0, lam=1.0, origini=(11, 19), passi=12,
                 scala_m=1000.0, grad_clip_norm=5.0):
        self.model, self.optimizer = model, optimizer
        self.beta, self.lam = float(beta), float(lam)
        self.origini, self.passi = tuple(int(o) for o in origini), int(passi)
        self.scala_m = float(scala_m)
        self.grad_clip_norm = grad_clip_norm
        cell = model.cell
        if self.lam > 0 and cell.tipo_base is None:
            raise ValueError("la perdita a piu' passi serve un modello con base (v4 in poi): le statistiche "
                             "delle feature per i metri sono nella cella")
        self.tempo_vero = cell.tipo_base == "dritta_tempo"
        if cell.tipo_base is not None:
            i = cell.base_indici
            self.iN, self.iE, self.iDT = i["dN"], i["dE"], i["delta_t"]
            self.m_dt = tf.one_hot(self.iDT, cell.data_size)   # colonna delta_t: si rimette quella vera
        # in previsione la tabella si segue per intero (fiducia fissa), come in inferenza
        self.fiducia_previsione = ((1.0 if cell.fiducia_previsione is None else cell.fiducia_previsione)
                                   if cell.usa_fiducia else None)
        self.trackers = {k: tf.keras.metrics.Mean(name=k) for k in ("loss", "elbo", "recon", "kl", "passi")}
        self._previsioni = {}

    def _metri(self, v, j):
        cell = self.model.cell
        return v * cell.base_std[j] + cell.base_media[j]

    def rollout(self, x, stato, t0, training, media=True):
        """Dal punto t0 (storia vera letta fino a t0) prevede da solo i passi t0+1..t0+H.
        Ritorna gli errori in metri (B, H) della posizione (spostamenti sommati) rispetto al vero."""
        cell = self.model.cell
        D = cell.data_size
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
            g = cell.generativa(lp, rnn_out, xp, xt if self.tempo_vero else None,
                                fiducia=self.fiducia_previsione).mean()
            if self.tempo_vero:
                g = g * (1.0 - self.m_dt) + xt * self.m_dt
            cn_p += self._metri(g[:, self.iN], self.iN)
            ce_p += self._metri(g[:, self.iE], self.iE)
            cn_t += self._metri(xt[:, self.iN], self.iN)
            ce_t += self._metri(xt[:, self.iE], self.iE)
            errori.append(tf.sqrt(tf.square(cn_p - cn_t) + tf.square(ce_p - ce_t) + 1.0))
            xp, lat = cell.con_nave(g, xp), lp
        return tf.stack(errori, 1)

    def perdite(self, x, mask, training):
        """Somme: (log p(x|z), KL, passi validi, perdita a piu' passi, previsioni valide)."""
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
        if self.lam > 0:
            for t0 in self.origini:
                E = self.rollout(x, stati[t0], t0, training, media=True)
                ok = tf.reduce_prod(mask[:, t0:t0 + self.passi + 1], axis=1)    # solo previsioni senza buchi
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
        """ELBO, perdita a piu' passi e totale medi su un insieme (validazione)."""
        s = np.zeros(5)
        for a in range(0, len(x), lotto):
            s += np.array([float(v) for v in self.eval_step(x[a:a + lotto], m[a:a + lotto])])
        rec, kl, n, ps, pn = s
        elbo = (-rec + self.beta * kl) / max(n, 1e-8)
        passi = ps / max(pn, 1e-8)
        return {"elbo": elbo, "passi": passi, "totale": elbo + self.lam * passi}

    def previsione(self, t0):
        """tf.function che legge la storia vera fino a t0 e prevede i passi dopo (fatta una volta sola)."""
        if t0 not in self._previsioni:
            cell = self.model.cell

            @tf.function(reduce_retracing=True)
            def f(xb):
                B = tf.shape(xb)[0]
                stato = cell.get_initial_state(B)
                mk = tf.ones([B], tf.float32)
                for t in range(1, t0 + 1):
                    stato = cell(inputs=(xb[:, t - 1], xb[:, t], mk), state=stato, training=False)["state"]
                return self.rollout(xb, stato, t0, False, media=True)
            self._previsioni[t0] = f
        return self._previsioni[t0]


# === [notebook: errori di previsione] ===
def errori_previsione(allenatore, x, m, colonne=None, t0=19, lotto=512):
    """Errori in metri a ogni passo da t0 (storia di t0+1 punti), del modello (latente medio, ore vere
    dei ping) e della regola "va dritta" (SOG e COG del punto t0, ore vere), sulle finestre in
    navigazione: SOG >= 2 nodi al punto t0 e mediana >= 2 da t0 in poi. x: (N, T, D) normalizzata,
    colonne: colonne della nave (N, C) o None. Ritorna (errori modello, errori regola, finestre usate)."""
    cell = allenatore.model.cell
    H = allenatore.passi
    ok = m[:, t0:t0 + H + 1].min(1) > 0
    std, mu = cell.base_std.numpy(), cell.base_media.numpy()
    i = cell.base_indici
    sog = x[:, :, i["SOG"]] * std[i["SOG"]] + mu[i["SOG"]]
    ok &= (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    xs = x[ok] if colonne is None else con_colonne_nave(x[ok], colonne[ok])
    raws = x[ok] * std + mu
    f = allenatore.previsione(t0)
    Em = np.concatenate([f(tf.constant(xs[a:a + lotto])).numpy() for a in range(0, len(xs), lotto)], 0)
    dt = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["delta_t"]], 1)
    d = np.maximum(raws[:, t0, i["SOG"]], 0)[:, None] * NODO_MS * dt
    rn, re = d * raws[:, t0, i["COG_cos"]][:, None], d * raws[:, t0, i["COG_sin"]][:, None]
    vn = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["dN"]], 1)
    ve = np.cumsum(raws[:, t0 + 1:t0 + H + 1, i["dE"]], 1)
    return Em, np.hypot(rn - vn, re - ve), ok


def riassunto_errori(Em, Er, passi=(6, 12)):
    """Mediane e 90-esimi percentili a 6 e 12 passi (30 minuti e 1 ora), modello e regola."""
    out = {"n": int(len(Em))}
    for p in passi:
        out[f"modello_{p}"] = float(np.median(Em[:, p - 1]))
        out[f"regola_{p}"] = float(np.median(Er[:, p - 1]))
        out[f"modello_p90_{p}"] = float(np.percentile(Em[:, p - 1], 90))
        out[f"regola_p90_{p}"] = float(np.percentile(Er[:, p - 1], 90))
        out[f"meglio_{p}"] = float(np.mean(Em[:, p - 1] < Er[:, p - 1]))
    return out


def stampa_errori(r, testa=""):
    if r is None:
        return
    print(f"{testa}errore mediano (p90) su {r['n']} finestre in navigazione: "
          f"6 passi modello {r['modello_6']:.0f} m ({r['modello_p90_6']:.0f}) regola {r['regola_6']:.0f} m "
          f"({r['regola_p90_6']:.0f}), meglio nel {100 * r['meglio_6']:.0f}%; "
          f"12 passi modello {r['modello_12']:.0f} m ({r['modello_p90_12']:.0f}) regola {r['regola_12']:.0f} m "
          f"({r['regola_p90_12']:.0f}), meglio nel {100 * r['meglio_12']:.0f}%", flush=True)


# === [notebook: ciclo delle epoche] ===
def allena(allenatore, cartella, training, validazione, epoche, pazienza, lr_pazienza, lr_min,
           batch_size=32, n_errori=12000, seme_lotti=1000, stampa_ogni=1000):
    """Ciclo delle epoche con validazione, learning rate, stop anticipato e checkpoint.

    training / validazione: (x (N, T, D) normalizzata, mask (N, T), colonne della nave (N, C) o None).
    cartella: checkpoint del modello; se c'e' last_epoch.json si riprende da li' (stessi pesi, learning
    rate e stato dello stop anticipato). Ordine dei lotti: permutazione con seme seme_lotti + epoca
    (diversa a ogni epoca, uguale se si rilancia). Ritorna lo stato finale (migliore epoca e totale)."""
    model = allenatore.model
    wdir = os.path.join(cartella, "weights")
    os.makedirs(wdir, exist_ok=True)
    x, m, col = training
    xv8, mv, colv = validazione
    xv = xv8 if colv is None else con_colonne_nave(xv8, colv)
    iv = np.sort(np.random.default_rng(0).choice(len(xv8), min(n_errori, len(xv8)), replace=False))

    def errori():
        # v1-v3 (senza base) non hanno le statistiche per i metri nella cella: niente errori in metri
        if model.cell.tipo_base is None:
            return None
        Em, Er, _ = errori_previsione(allenatore, xv8[iv], mv[iv], None if colv is None else colv[iv])
        return riassunto_errori(Em, Er)

    stato = {"best": None, "best_epoch": None, "senza": 0}
    start = 1
    f_last = os.path.join(cartella, "last_epoch.json")
    if os.path.exists(f_last):
        with open(f_last) as f:
            inf = json.load(f)
        stato.update({k: inf[k] for k in stato})
        start = inf["last_epoch"] + 1
        allenatore.optimizer.learning_rate.assign(inf["learning_rate"])
        print(f"[RESUME] riprendo dall'epoca {start}, learning rate {inf['learning_rate']:.2e}", flush=True)
    else:
        v, e = allenatore.valuta(xv, mv), errori()
        print(f"[PARTENZA] validazione ELBO {v['elbo']:.4f} passi {v['passi']:.4f} totale {v['totale']:.4f}",
              flush=True)
        stampa_errori(e, "  ")
        with open(os.path.join(cartella, "partenza.json"), "w") as f:
            json.dump({"valutazione": v, "errori": e}, f, indent=1)

    log = os.path.join(cartella, "training_log.csv")
    for ep in range(start, epoche + 1):
        t0 = time.time()
        for k in allenatore.trackers.values():
            k.reset_state()
        idx = np.random.default_rng(seme_lotti + ep).permutation(len(x))
        for s in range(len(x) // batch_size):
            i = np.sort(idx[s * batch_size:(s + 1) * batch_size])
            allenatore.train_step(x[i] if col is None else con_colonne_nave(x[i], col[i]), m[i])
            if (s + 1) % stampa_ogni == 0:
                print(f"[Epoca {ep:03d} | passo {s + 1:05d}] " + "  ".join(
                    f"{k} {float(v.result()):.4f}" for k, v in allenatore.trackers.items())
                    + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        tm = {k: float(v.result()) for k, v in allenatore.trackers.items()}
        v, e = allenatore.valuta(xv, mv), errori()
        lr_ora = float(allenatore.optimizer.learning_rate.numpy())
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
        e = e or {k: float("nan") for k in ("modello_6", "regola_6", "modello_12", "regola_12")}
        nuovo = not os.path.exists(log)
        with open(log, "a") as f:
            if nuovo:
                f.write("epoch,loss,elbo,passi,val_elbo,val_passi,val_totale,err6_modello,err6_regola,"
                        "err12_modello,err12_regola,learning_rate,epoch_time_min,timestamp\n")
            f.write(f"{ep},{tm['loss']:.6f},{tm['elbo']:.6f},{tm['passi']:.6f},{v['elbo']:.6f},{v['passi']:.6f},"
                    f"{v['totale']:.6f},{e['modello_6']:.1f},{e['regola_6']:.1f},{e['modello_12']:.1f},"
                    f"{e['regola_12']:.1f},{lr_ora:.3e},{(time.time() - t0) / 60:.2f},"
                    f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        if stato["senza"] > 0 and stato["senza"] % lr_pazienza == 0 and lr_ora > lr_min:
            allenatore.optimizer.learning_rate.assign(max(lr_ora / 2, lr_min))
            print(f"[LR] {lr_ora:.2e} -> {max(lr_ora / 2, lr_min):.2e}", flush=True)
        model.save_weights(os.path.join(wdir, f"weights_epoch{ep:03d}.weights.h5"))
        if meglio:
            model.save_weights(os.path.join(wdir, "weights_best.weights.h5"))
        with open(f_last, "w") as f:
            json.dump({"last_epoch": ep, "learning_rate": float(allenatore.optimizer.learning_rate.numpy()),
                       **stato}, f)
        print(flush=True)
        if stato["senza"] >= pazienza:
            print(f"[STOP] {pazienza} epoche senza miglioramento; migliore {stato['best_epoch']}", flush=True)
            break
    print(f"fine: migliore epoca {stato['best_epoch']} (totale {stato['best']:.4f})", flush=True)
    return stato
