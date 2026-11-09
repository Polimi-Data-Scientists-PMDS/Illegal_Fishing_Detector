"""Salti di posizione: quale punteggio del modello li vede meglio come "punto estremo"?

Stesse sequenze di valutazione/test_anomalie.py (seme 0, soglie dai primi 4 blocchi, 3000
sequenze piene in movimento dagli altri 2 con le anomalie dal punto 16, 5000 normali qualsiasi
per i falsi allarmi, 3000 piene in movimento dei primi 4 blocchi per la calibrazione).
Punteggi per passo (piu' alto = piu' normale):
  elbo        post - KL (quello di oggi)
  post        log p(x | z dal posterior)
  -kl         quanto il posterior si e' dovuto spostare dal prior per spiegare il punto
  prior       log media_k p(x | z_k dal prior) (previsione prima di vedere il punto)
  pos_post    log p di dN e dE soltanto (posterior)
  pos_prior   log media_k p di dN e dE soltanto (prior)
  post-2kl, post-4kl
Per ognuno: soglia estrema = quantile q dei punteggi normali di calibrazione; sequenza trovata
se dal punto 16 un punto sta sotto. Poi il rilevamento di oggi (a contrario su elbo, epsilon
1e-9, + punto estremo elbo 1e-3) con in piu' il punto estremo del punteggio nuovo.
Non scrive niente nel repository.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, sequenze_grezze  # noqa: E402
import test_anomalie as ta  # noqa: E402

tf, tfd = til.tf, til.tfd
K, LOTTO, INIZIO, EPS = 16, 256, ta.INIZIO, 1e-9
QUANTILI = [1e-3, 3e-4, 1e-4]
QUI = Path(__file__).parent


def crea_punteggi(model, fo):
    cell = model.cell
    jn, je = fo.index("dN"), fo.index("dE")

    @tf.function(reduce_retracing=True)
    def f(x, mask):
        B = tf.shape(x)[0]
        T = x.shape[1]
        xr = tf.tile(x, [K, 1, 1])
        mr = tf.tile(mask, [K, 1])
        (h, c), lat_enc = cell.get_initial_state(B * K)
        rs = lambda v: tf.reshape(v, [K, -1] + v.shape[1:].as_list())
        lmk = lambda v: tf.reduce_logsumexp(rs(v), 0) - tf.math.log(float(K))
        uscite = {k: [] for k in ("post", "kl", "prior", "pos_post", "pos_prior")}
        for t in range(1, T):
            xpe = cell.data_feat_extractor(xr[:, t - 1])
            xte = cell.data_feat_extractor(xr[:, t])
            m = mr[:, t:t + 1]
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            lq = cell.latent_feat_extractor(post.sample())
            lp = cell.latent_feat_extractor(prior.sample())
            gq = cell.generativa(lq, rnn_out, xr[:, t - 1], xr[:, t])   # base v4/v5 se c'e'
            gp = cell.generativa(lp, rnn_out, xr[:, t - 1], xr[:, t])
            lpq, lpp = gq.log_prob(xr[:, t]), gp.log_prob(xr[:, t])
            kl = tf.reduce_sum(tfd.kl_divergence(post, prior), -1)
            uscite["post"].append(tf.reduce_mean(rs(tf.reduce_sum(lpq, -1)), 0))
            uscite["kl"].append(tf.reduce_mean(rs(kl), 0))
            uscite["prior"].append(lmk(tf.reduce_sum(lpp, -1)))
            uscite["pos_post"].append(tf.reduce_mean(rs(lpq[:, jn] + lpq[:, je]), 0))
            uscite["pos_prior"].append(lmk(lpp[:, jn] + lpp[:, je]))
            lat_enc = m * lq + (1.0 - m) * lp
        return {k: tf.stack(v, 1) for k, v in uscite.items()}
    return f


def punteggi(f, x, mask):
    parti = [f(tf.constant(x[s:s + LOTTO]), tf.constant(mask[s:s + LOTTO])) for s in range(0, len(x), LOTTO)]
    o = {k: np.concatenate([np.asarray(p[k]) for p in parti], 0) for k in parti[0]}
    d = {"elbo": o["post"] - o["kl"], "post": o["post"], "-kl": -o["kl"], "prior": o["prior"],
         "pos_post": o["pos_post"], "pos_prior": o["pos_prior"],
         "post-2kl": o["post"] - 2 * o["kl"], "post-4kl": o["post"] - 4 * o["kl"]}
    m = mask[:, 1:] > 0
    m[:, :inf.PASSI_RISCALDAMENTO] = False                 # come test_anomalie: niente allarmi nel riscaldamento
    return {k: np.where(m, v, np.nan) for k, v in d.items()}


def main():
    t0 = time.time()
    modelli = sys.argv[1:] or ["300s_v3:best", "300s_v2:best"]
    tf.random.set_seed(0)
    rng = np.random.default_rng(0)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, REPO / "valutazione" / "risultati" / "300s", T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < 4) & non_orm, (blocco >= 4) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, 20000)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, 3000)
    i_norm = campione(prova, 5000)
    i_cal_mov = campione(cal & pieni_mov, 3000)
    serie = {a: ta.sequenze_con_anomalia(til, raw8[i_prova], a, T, max_dt) for a in ta.ANOMALIE}
    serie_cal = ta.sequenze_con_anomalia(til, raw8[i_cal_mov], "nessuna", T, max_dt)
    uno = lambda n: np.ones((n, T), np.float32)
    ris = {}
    for spec in modelli:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(f) for f in fo]
        nz = lambda r: inf.normalize_sequences(r[..., idx], stats, fo)
        f = crea_punteggi(model, fo)
        ts = time.time()
        P_cal = punteggi(f, nz(raw8[i_cal]), mask[i_cal])
        P = {a: punteggi(f, nz(serie[a]), uno(len(i_prova))) for a in ta.ANOMALIE}
        P_norm = punteggi(f, nz(raw8[i_norm]), mask[i_norm])
        P_cm = punteggi(f, nz(serie_cal), uno(len(i_cal_mov)))
        print(f"\n=== {spec}: punteggi in {time.time() - ts:.0f} s", flush=True)

        # rilevamento di oggi: soglie per cella su elbo, a contrario + punto estremo elbo 1e-3
        lat_c, lon_c = raw8[i_cal][:, 1:, fo8.index("Latitude")], raw8[i_cal][:, 1:, fo8.index("Longitude")]
        v = np.isfinite(P_cal["elbo"])
        soglie = inf.calcola_soglie(P_cal["elbo"][v], lat_c[v], lon_c[v])

        def oggi(Pd, raw):
            sg = inf.soglia_per_punti(soglie, raw[:, 1:, fo8.index("Latitude")], raw[:, 1:, fo8.index("Longitude")])
            with np.errstate(invalid="ignore"):
                S = np.isfinite(Pd["elbo"]) & (Pd["elbo"] < sg)
                E = S & (Pd["elbo"] < soglie["estrema"])
            A = ta.contrario_matrice(inf, S, EPS) > 0
            return A | E                                     # (N, T-1): punto t = indice + 1

        base = {a: oggi(P[a], serie[a]) for a in ta.ANOMALIE}
        base_norm = oggi(P_norm, raw8[i_norm])
        base_cm = oggi(P_cm, serie_cal)
        da = INIZIO - 1
        r = {"oggi": {a: float(base[a][:, da:].any(1).mean()) for a in ta.ANOMALIE}}
        r["oggi"]["falsi_normali"] = float(base_norm.any(1).mean())
        r["oggi"]["falsi_calibrazione"] = float(base_cm[:, da:].any(1).mean())
        print(f"  oggi (a contrario + estremo elbo): " + ", ".join(f"{k} {v:.1%}" for k, v in r["oggi"].items()))
        print(f"  {'punteggio':10s} {'q':>6s} | estremo da solo: " + " ".join(f"{a[:8]:>8s}" for a in ta.ANOMALIE)
              + f" {'f.norm':>7s} | oggi + estremo nuovo: " + " ".join(f"{a[:8]:>8s}" for a in ta.ANOMALIE)
              + f" {'f.norm':>7s} {'f.cal':>6s}")
        r["punteggi"] = {}
        for nome in P_cal:
            pc = P_cal[nome][np.isfinite(P_cal[nome])]
            for q in QUANTILI:
                t = float(np.quantile(pc, q))
                with np.errstate(invalid="ignore"):
                    E = {a: P[a][nome] < t for a in ta.ANOMALIE}
                    E_norm, E_cm = P_norm[nome] < t, P_cm[nome] < t
                solo = {a: float(E[a][:, da:].any(1).mean()) for a in ta.ANOMALIE}
                solo["falsi_normali"] = float(E_norm.any(1).mean())
                ins = {a: float((base[a] | E[a])[:, da:].any(1).mean()) for a in ta.ANOMALIE}
                ins["falsi_normali"] = float((base_norm | E_norm).any(1).mean())
                ins["falsi_calibrazione"] = float((base_cm | E_cm)[:, da:].any(1).mean())
                r["punteggi"].setdefault(nome, {})[f"{q:g}"] = {"soglia": t, "da_solo": solo, "insieme": ins}
                print(f"  {nome:10s} {q:6g} | {'':16s} " + " ".join(f"{solo[a]:8.1%}" for a in ta.ANOMALIE)
                      + f" {solo['falsi_normali']:7.1%} | {'':20s} " + " ".join(f"{ins[a]:8.1%}" for a in ta.ANOMALIE)
                      + f" {ins['falsi_normali']:7.1%} {ins['falsi_calibrazione']:6.1%}", flush=True)
        ris[spec] = r
    ris["secondi"] = round(time.time() - t0, 1)
    (QUI / "indaga_punteggi.json").write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"\nfatto in {ris['secondi']} s; risultati in {QUI / 'indaga_punteggi.json'}")


if __name__ == "__main__":
    main()
