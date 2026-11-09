"""Perche' il v3 vede meno il salto di 3 km di test_anomalie.py?

Stesse sequenze e stesse soglie di test_anomalie.py (seme 0, soglie dai primi 4 blocchi,
3000 sequenze piene in movimento dagli altri 2). Per ogni modello, nel punto del salto
(t = 16) delle sequenze col salto e delle stesse senza salto:
  - punteggio elbo = post (quanto il modello "spiega" il punto dopo averlo visto) - KL;
  - punteggio prior (previsione prima di vedere il punto);
  - per ogni feature, log p dal posterior;
  - spostamento a nord dN previsto (media e incertezza, in metri) dal posterior e dal prior.
Non scrive niente nel repository.

Uso: python indaga_salti.py 300s_v2:best 300s_v3:8 300s_v3:13 ...
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, sequenze_grezze  # noqa: E402
import test_anomalie as ta  # noqa: E402

tf, tfd = til.tf, til.tfd
K, LOTTO, T_SALTO, Q = 16, 256, ta.INIZIO, 1e-3


def analisi_passo(model, x, t_obj):
    """Nel passo t_obj: log p per feature (posterior e prior), KL, media e sigma del generativo."""
    cell = model.cell

    @tf.function
    def f(xb):
        B = tf.shape(xb)[0]
        xr = tf.tile(xb, [K, 1, 1])
        (h, c), lat_enc = cell.get_initial_state(B * K)
        for t in range(1, t_obj + 1):
            xpe = cell.data_feat_extractor(xr[:, t - 1])
            xte = cell.data_feat_extractor(xr[:, t])
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            lq = cell.latent_feat_extractor(post.sample())
            if t == t_obj:
                lp = cell.latent_feat_extractor(prior.sample())
                gq = cell.generativa(lq, rnn_out, xr[:, t - 1], xr[:, t])   # base v4/v5 se c'e'
                gp = cell.generativa(lp, rnn_out, xr[:, t - 1], xr[:, t])
                kl = tf.reduce_sum(tfd.kl_divergence(post, prior), -1)
                rs = lambda v: tf.reduce_mean(tf.reshape(v, [K, -1] + v.shape[1:].as_list()), 0)
                return {"lp_post": rs(gq.log_prob(xr[:, t])), "lp_prior": rs(gp.log_prob(xr[:, t])),
                        "kl": rs(kl), "mu_post": rs(gq.mean()), "mu_prior": rs(gp.mean()),
                        "sd_post": rs(gq.stddev()), "sd_prior": rs(gp.stddev())}
            lat_enc = lq                              # sequenze piene: maschera tutta a 1

    parti = [f(tf.constant(x[s:s + LOTTO])) for s in range(0, len(x), LOTTO)]
    return {k: np.concatenate([np.asarray(p[k]) for p in parti], 0) for k in parti[0]}


def main():
    modelli = sys.argv[1:] or ["300s_v2:best", "300s_v3:13"]
    til.tf.random.set_seed(0)
    rng = np.random.default_rng(0)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, REPO / "valutazione" / "risultati" / "300s", T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < 4) & non_orm, (blocco >= 4) & non_orm

    def campione(sel, n):                              # come test_anomalie.py, stesso ordine di estrazione
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, 20000)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, T_SALTO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, 3000)
    serie = {a: ta.sequenze_con_anomalia(til, raw8[i_prova], a, T, max_dt) for a in ("nessuna", "salto")}
    uni = np.ones((len(i_prova), T), np.float32)
    jdn = fo8.index("dN")
    dn_oss = {a: serie[a][:, T_SALTO, jdn] for a in serie}
    print(f"{len(i_cal)} sequenze per le soglie, {len(i_prova)} di prova; dN osservato nel punto {T_SALTO}, "
          f"mediana: senza salto {np.median(dn_oss['nessuna']):.0f} m, col salto {np.median(dn_oss['salto']):.0f} m")
    args = SimpleNamespace(campioni=K, batch=LOTTO)
    ris = {}
    for spec in modelli:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(f) for f in fo]
        out = inf.punteggi_a_lotti(model, inf.normalize_sequences(raw8[i_cal][..., idx], stats, fo),
                                   mask[i_cal], K, LOTTO)
        v = mask[i_cal][:, 1:] > 0
        v[:, :inf.PASSI_RISCALDAMENTO] = False
        soglie = inf.calcola_soglie(out["elbo"][v], raw8[i_cal][:, 1:, fo8.index("Latitude")][v],
                                    raw8[i_cal][:, 1:, fo8.index("Longitude")][v])
        t_elbo, med_elbo = float(np.quantile(out["elbo"][v], Q)), float(np.median(out["elbo"][v]))
        t_prior, med_prior = float(np.quantile(out["prior"][v], Q)), float(np.median(out["prior"][v]))
        r = {"soglia_estrema_elbo": t_elbo, "mediana_elbo_normale": med_elbo,
             "soglia_estrema_prior": t_prior, "mediana_prior_normale": med_prior}
        sd_dn, mu_dn = stats["dN"]["std"], stats["dN"]["mean"]
        for a in serie:
            x = inf.normalize_sequences(serie[a][..., idx], stats, fo)
            S, s, _ = ta.sospetti(inf, model, conf, stats, serie[a], uni, soglie, fo8, args)
            o = inf.punteggi_a_lotti(model, x, uni, K, LOTTO)
            p = analisi_passo(model, x, T_SALTO)
            j = fo.index("dN")
            r[a] = {
                "trovati_punto_estremo": float((S & (s < t_elbo))[:, T_SALTO:].any(1).mean()),
                "prior_sotto_soglia_estrema_da_16": float((o["prior"][:, T_SALTO - 1:] < t_prior).any(1).mean()),
                "elbo_t16": float(np.median(o["elbo"][:, T_SALTO - 1])),
                "post_t16": float(np.median(o["post"][:, T_SALTO - 1])),
                "kl_t16": float(np.median(p["kl"])),
                "prior_t16": float(np.median(o["prior"][:, T_SALTO - 1])),
                "lp_post_per_feature": {f: float(np.median(p["lp_post"][:, i])) for i, f in enumerate(fo)},
                "lp_prior_per_feature": {f: float(np.median(p["lp_prior"][:, i])) for i, f in enumerate(fo)},
                "dN_previsto_post_m": float(np.median(p["mu_post"][:, j] * sd_dn + mu_dn)),
                "dN_previsto_prior_m": float(np.median(p["mu_prior"][:, j] * sd_dn + mu_dn)),
                "sigma_dN_post_m": float(np.median(p["sd_post"][:, j] * sd_dn)),
                "sigma_dN_prior_m": float(np.median(p["sd_prior"][:, j] * sd_dn)),
                "quota_post_vicino_al_salto": float(np.mean(np.abs(p["mu_post"][:, j] * sd_dn + mu_dn - dn_oss[a])
                                                            < 500.0)),
            }
        ris[spec] = r
        n, sa = r["nessuna"], r["salto"]
        print(f"\n=== {spec}: soglia estrema elbo {t_elbo:.1f} (mediana normale {med_elbo:.1f}, "
              f"distanza {med_elbo - t_elbo:.1f}); prior {t_prior:.1f} (mediana {med_prior:.1f})")
        print(f"  salti trovati dal punto estremo: {sa['trovati_punto_estremo']:.1%} "
              f"(senza salto: {n['trovati_punto_estremo']:.1%})")
        print(f"  punto {T_SALTO}, mediane     senza salto   col salto   calo")
        for k in ("elbo_t16", "post_t16", "prior_t16"):
            print(f"    {k:18s} {n[k]:12.2f} {sa[k]:11.2f} {n[k] - sa[k]:7.2f}")
        print(f"    {'kl_t16':18s} {n['kl_t16']:12.2f} {sa['kl_t16']:11.2f} {n['kl_t16'] - sa['kl_t16']:7.2f}")
        print("  calo di log p (posterior) per feature: " + ", ".join(
            f"{f} {n['lp_post_per_feature'][f] - sa['lp_post_per_feature'][f]:.1f}" for f in fo))
        print("  calo di log p (prior) per feature:     " + ", ".join(
            f"{f} {n['lp_prior_per_feature'][f] - sa['lp_prior_per_feature'][f]:.1f}" for f in fo))
        print(f"  dN col salto: osservato {np.median(dn_oss['salto']):.0f} m | previsto dal posterior "
              f"{sa['dN_previsto_post_m']:.0f} m (sigma {sa['sigma_dN_post_m']:.0f}) | dal prior "
              f"{sa['dN_previsto_prior_m']:.0f} m (sigma {sa['sigma_dN_prior_m']:.0f}) | posterior entro 500 m "
              f"dal salto nel {sa['quota_post_vicino_al_salto']:.0%} dei casi")
        print(f"  dN senza salto: previsto dal posterior {n['dN_previsto_post_m']:.0f} m (sigma "
              f"{n['sigma_dN_post_m']:.0f}), dal prior {n['dN_previsto_prior_m']:.0f} m (sigma {n['sigma_dN_prior_m']:.0f})")
        print(f"  col punteggio prior e la sua soglia estrema: salti {sa['prior_sotto_soglia_estrema_da_16']:.1%}, "
              f"senza salto {n['prior_sotto_soglia_estrema_da_16']:.1%}")
    out = Path(__file__).with_name("indaga_salti.json")
    out.write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"\nrisultati in {out}")


if __name__ == "__main__":
    main()
