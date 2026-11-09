"""Rilevamento della v10 fatto come quello della v9c 36 (storico_8_9_novembre/rilevatore_fuso.py
--calcola), con le colonne del tipo di nave attaccate a ogni sequenza del test.

Stesse sequenze (rilevatore_fuso.prepara, semi 0-3), stesse anomalie inserite, stessi K = 8 campioni
e 8 traiettorie, stesse soglie calcolate da capo per ogni modello. Le colonne in piu' di una
sequenza con anomalia sono quelle della nave da cui viene (tipo e lunghezza non cambiano).

Con --v9c 300s_v9c_48 ... calcola sulle stesse sequenze anche quei modelli v9c con
rilevatore_fuso.calcola (lo stesso codice usato per la v9c 36); --senza-v10 salta la v10.

  python esperimenti/rilevatore_v10.py --cartella 300s_v10 [--pesi best] [--semi 0 1 2 3] [--v9c NOME ...] [--senza-v10]
Uscita: <dati>/<cartella>_<pesi>[_semeN].npz, poi: python esperimenti/falsi_per_tipo.py --dati <dati> --modello ...
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import falsi_per_tipo as ft  # noqa: E402
import esperimento_v10 as e10  # noqa: E402

rf = ft.rf
po, til, inf, ta, tf = rf.po, rf.til, rf.inf, rf.ta, rf.tf
T, INIZIO, H_MIN = rf.T, rf.INIZIO, rf.H_MIN


def prepara(seed=0, max_soglie=20000, max_prova=1000, max_normali=2000):
    """rilevatore_fuso.prepara, che in piu' restituisce i_cal_mov (le sequenze di calibrazione in cui
    si inserisce 'nessuna'), per sapere di che nave sono."""
    til.cfg.seq_len = T
    ta.INIZIO = INIZIO
    ta.inserisci.__defaults__ = (INIZIO,)
    inf.PASSI_RISCALDAMENTO = 3
    cache = po.REPO / "valutazione" / "risultati" / "300s"
    rng = np.random.default_rng(seed)
    fo8, max_dt = til.FEATURE_ORDER, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (ta.DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = ta.sequenze_grezze(til, files, cache, T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = ta.gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < 4) & non_orm, (blocco >= 4) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, max_soglie)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, max_prova)
    i_norm = campione(prova, max_normali)
    i_cal_mov = campione(cal & pieni_mov, max_prova)
    serie = {an: ta.sequenze_con_anomalia(til, raw8[i_prova], an, T, max_dt) for an in ta.ANOMALIE}
    serie_cal = ta.sequenze_con_anomalia(til, raw8[i_cal_mov], "nessuna", T, max_dt)
    return SimpleNamespace(raw8=raw8, mask=mask, gruppi=gruppi, i_cal=i_cal, i_prova=i_prova, i_norm=i_norm,
                           i_cal_mov=i_cal_mov, serie=serie, serie_cal=serie_cal, max_dt=max_dt)


def extra_test():
    """Colonne in piu' (esperimento_v10.colonne_extra) per tutte le sequenze del test."""
    zt = np.load(e10.EXTRA / "sequenze_mmsi_test.npz")
    navi = pd.read_csv(e10.EXTRA / "navi.csv").set_index("MMSI")
    tipo = navi["tipo"].reindex(zt["mmsi"])
    cat = np.array([ft.CATEGORIE.index(ft.CATEGORIA_DI.get(t, "altro")) if isinstance(t, str) else 0 for t in tipo])
    return e10.colonne_extra(cat, navi["lunghezza"].reindex(zt["mmsi"]).to_numpy(np.float64))


def crea_punteggi(model, K):
    """inferenza_locale.crea_funzioni_inferenza()['punteggi'] (solo elbo), con le colonne in piu'."""
    cell = model.cell
    D = cell.data_size

    @tf.function(reduce_retracing=True)
    def punteggi(x, mask):
        x = tf.convert_to_tensor(x, tf.float32)
        mask = tf.convert_to_tensor(mask, tf.float32)
        xr = tf.tile(x, [K, 1, 1])
        mr = tf.tile(mask, [K, 1])
        (h, c), lat_enc = cell.get_initial_state(tf.shape(xr)[0])
        elbo_l = []
        for t in range(1, x.shape[1]):
            x_prev, x_t = xr[:, t - 1], xr[:, t]
            m = mr[:, t:t + 1]
            xpe = cell.data_feat_extractor(x_prev)
            xte = cell.data_feat_extractor(x_t)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            z_q, z_p = post.sample(), prior.sample()
            lq, lp = cell.latent_feat_extractor(z_q), cell.latent_feat_extractor(z_p)
            gen_q = cell.generativa(lq, rnn_out, x_prev, x_t)
            lpx_q = tf.reduce_sum(gen_q.log_prob(x_t[:, :D]), -1)
            kl = tf.reduce_sum(til.tfd.kl_divergence(post, prior), -1)
            lat_enc = m * lq + (1.0 - m) * lp
            elbo_l.append(tf.reduce_mean(tf.reshape(lpx_q - kl, [K, -1]), 0))
        return {"elbo": tf.stack(elbo_l, 1)}
    return punteggi


def punteggi_a_lotti(f, x, mask, lotto):
    parti = [f(x[s:s + lotto], mask[s:s + lotto]) for s in range(0, len(x), lotto)]
    return {k: np.concatenate([np.asarray(p[k]) for p in parti], 0) for k in parti[0]}


def sospetti(f, conf, stats, raw8, cov, mask, soglie, lotto):
    """test_anomalie.sospetti con le colonne in piu'."""
    fo8 = til.FEATURE_ORDER
    fo = list(conf["feature_order"])
    x = e10.con_extra(inf.normalize_sequences(raw8[..., [fo8.index(c) for c in fo]], stats, fo), cov)
    out = punteggi_a_lotti(f, x, mask, lotto)
    s = np.full(mask.shape, np.nan)
    s[:, 1:] = np.where(mask[:, 1:] > 0, out["elbo"], np.nan)
    sg = inf.soglia_per_punti(soglie, raw8[..., fo8.index("Latitude")], raw8[..., fo8.index("Longitude")])
    S = np.isfinite(s) & (s < sg)
    S[:, :inf.PASSI_RISCALDAMENTO + 1] = False
    return S, s, S & ~ta.fermi(inf, raw8, fo8)


def crea_rollout(model, K, H, origini):
    """punteggio_orizzonte.crea_rollout (tempi veri, latente) con le colonne in piu' riattaccate."""
    cell = model.cell
    D = cell.data_size
    m_dt = tf.one_hot(cell.base_indici["delta_t"], D, dtype=tf.float32)
    origini = list(origini)
    ultima = max(origini)

    @tf.function(reduce_retracing=True)
    def f(x):
        xr = tf.tile(x, [K, 1, 1])
        (h, c), lat = cell.get_initial_state(tf.shape(xr)[0])
        stati = {}
        for t in range(1, ultima + 1):
            xpe = cell.data_feat_extractor(xr[:, t - 1])
            xte = cell.data_feat_extractor(xr[:, t])
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            lat = cell.latent_feat_extractor(post.sample())
            if t in origini:
                stati[t] = (h, c, lat)
        h = tf.concat([stati[t][0] for t in origini], 0)
        c = tf.concat([stati[t][1] for t in origini], 0)
        lat = tf.concat([stati[t][2] for t in origini], 0)
        x_prev = tf.concat([xr[:, t] for t in origini], 0)
        cov = x_prev[:, D:]
        out = []
        object.__setattr__(cell, "_fid_forza", getattr(cell, "_fid_previsione", None) or 1.0)
        for s in range(H):
            x_t = tf.concat([xr[:, t + 1 + s, :D] for t in origini], 0)
            xpe = cell.data_feat_extractor(x_prev)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
            lp = cell.latent_feat_extractor(cell.prior(rnn_out).sample())
            g = cell.generativa(lp, rnn_out, x_prev, x_t).mean()
            g = g * (1.0 - m_dt) + x_t * m_dt
            lat = lp
            out.append(g)
            x_prev = tf.concat([g, cov], -1)
        object.__setattr__(cell, "_fid_forza", None)
        o = tf.stack(out, 1)
        return tf.reshape(o, [len(origini), K, -1, H, D])
    return f


def punteggi_orizzonte(model, conf, stats, raw8, cov, mask, H, origini, K, lotto):
    """punteggio_orizzonte.punteggi_orizzonte (medoide, ventaglio latente) con le colonne in piu'."""
    fo8 = til.FEATURE_ORDER
    fo = list(conf["feature_order"])
    x = e10.con_extra(inf.normalize_sequences(raw8[..., [fo8.index(c) for c in fo]], stats, fo), cov)
    f = crea_rollout(model, K, H, origini)
    iN, iE = fo.index("dN"), fo.index("dE")
    sN, mN = stats["dN"]["std"], stats["dN"]["mean"]
    sE, mE = stats["dE"]["std"], stats["dE"]["mean"]
    la8, lo8 = fo8.index("Latitude"), fo8.index("Longitude")
    N, T_ = mask.shape
    out = np.full((N, T_), np.nan)
    o = np.array(origini)
    for s in range(0, N, lotto):
        r = raw8[s:s + lotto]
        lat0, lon0 = r[:, o, la8].T, r[:, o, lo8].T
        p = np.asarray(f(tf.constant(x[s:s + lotto])))
        dn = (p[..., iN] * sN + mN).sum(-1)
        de = (p[..., iE] * sE + mE).sum(-1)
        la_p = lat0[:, None] + np.degrees(dn / po.R)
        lo_p = lon0[:, None] + np.degrees(de / (po.R * np.cos(np.radians(lat0[:, None]))))
        la_v, lo_v = r[:, o + H, la8].T, r[:, o + H, lo8].T
        Dm = po.dist(la_p[:, :, None], lo_p[:, :, None], la_p[:, None], lo_p[:, None])
        j = Dm.sum(2).argmin(1)
        la_c = np.take_along_axis(la_p, j[:, None], 1)[:, 0]
        lo_c = np.take_along_axis(lo_p, j[:, None], 1)[:, 0]
        sparsi = np.median(po.dist(la_p, lo_p, la_c[:, None], lo_c[:, None]), 1)
        d = po.dist(la_v, lo_v, la_c, lo_c)
        valido = (mask[s:s + lotto][:, o + H] > 0).T
        out[s:s + lotto][:, o + H] = np.where(valido, -d / (sparsi + 50.0), np.nan).T
    return out


def calcola(cartella, pesi, d, cov_test, dati, suff, K=8, lotto=256, minuti=H_MIN):
    """rilevatore_fuso.calcola per la v10."""
    ts = time.time()
    fo8 = til.FEATURE_ORDER
    la8, lo8, so8 = fo8.index("Latitude"), fo8.index("Longitude"), fo8.index("SOG")
    model, conf = e10.carica_v10(cartella, pesi)
    stats = json.loads((e10.e6.CK / cartella / "normalization_stats.json").read_text())
    f = crea_punteggi(model, K)
    raw8, mask, i_cal, i_norm = d.raw8, d.mask, d.i_cal, d.i_norm
    cov_cal, cov_norm = cov_test[i_cal], cov_test[i_norm]
    cov_prova, cov_cal_mov = cov_test[d.i_prova], cov_test[d.i_cal_mov]
    pieni = np.ones((len(d.i_prova), T), np.float32)
    pieni_cal = np.ones((len(d.serie_cal), T), np.float32)
    fo = list(conf["feature_order"])
    x = e10.con_extra(inf.normalize_sequences(raw8[i_cal][..., [fo8.index(c) for c in fo]], stats, fo), cov_cal)
    out = punteggi_a_lotti(f, x, mask[i_cal], lotto)
    v = mask[i_cal][:, 1:] > 0
    v[:, :inf.PASSI_RISCALDAMENTO] = False
    soglie = inf.calcola_soglie(out["elbo"][v], raw8[i_cal][:, 1:, la8][v], raw8[i_cal][:, 1:, lo8][v])
    t_estr = float(np.quantile(out["elbo"][v], 1e-3))
    S = {an: sospetti(f, conf, stats, d.serie[an], cov_prova, pieni, soglie, lotto) for an in ta.ANOMALIE}
    S_norm = sospetti(f, conf, stats, raw8[i_norm], cov_norm, mask[i_norm], soglie, lotto)
    S_cal = sospetti(f, conf, stats, d.serie_cal, cov_cal_mov, pieni_cal, soglie, lotto)
    eps = min(ta.EPSILON_GRIGLIA)
    for e in sorted(ta.EPSILON_GRIGLIA, reverse=True):
        if ta.contrario_matrice(inf, S_cal[2], e)[:, INIZIO:].any(1).mean() <= 0.01:
            eps = e
            break

    def oggi(Ss):
        S_, s_, C_ = Ss
        with np.errstate(invalid="ignore"):
            return (ta.contrario_matrice(inf, C_, eps) > 0) | (S_ & (s_ < t_estr))
    print(f"  {cartella}: oggi pronto (epsilon {eps:g}) in {time.time() - ts:.0f} s", flush=True)
    H = minuti * 60 // 300
    origini = list(range(inf.PASSI_RISCALDAMENTO, T - H))
    pof = lambda r, c, m: punteggi_orizzonte(model, conf, stats, r, c, m, H, origini, K, lotto)
    tf.random.set_seed(0)
    salva = {"epsilon": eps, "t_estr": t_estr, "H": H}
    salva["P_cal"] = pof(raw8[i_cal], cov_cal, mask[i_cal])
    for an in ta.ANOMALIE:
        salva[f"P_{an}"] = pof(d.serie[an], cov_prova, pieni)
        salva[f"A_{an}"] = oggi(S[an])
        salva[f"S_{an}"], salva[f"s_{an}"] = S[an][0], S[an][1]
        salva[f"lat_{an}"], salva[f"lon_{an}"] = d.serie[an][..., la8], d.serie[an][..., lo8]
        salva[f"sog_{an}"] = d.serie[an][..., so8]
    salva["P_norm"], salva["A_norm"] = pof(raw8[i_norm], cov_norm, mask[i_norm]), oggi(S_norm)
    salva["P_calm"], salva["A_calm"] = pof(d.serie_cal, cov_cal_mov, pieni_cal), oggi(S_cal)
    salva["S_norm"], salva["s_norm"] = S_norm[0], S_norm[1]
    salva["S_calm"], salva["s_calm"] = S_cal[0], S_cal[1]
    for nome, r in (("cal", raw8[i_cal]), ("norm", raw8[i_norm]), ("calm", d.serie_cal)):
        salva[f"lat_{nome}"], salva[f"lon_{nome}"], salva[f"sog_{nome}"] = r[..., la8], r[..., lo8], r[..., so8]
    salva["sog_prova"] = d.serie["nessuna"][..., so8]
    salva["mov"], salva["lente"] = d.gruppi["movimento"][i_norm], d.gruppi["lente"][i_norm]
    dati.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dati / f"{cartella}_{pesi}{suff}.npz", **salva)
    print(f"  {cartella}: salvato in {time.time() - ts:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cartella", default="300s_v10")
    ap.add_argument("--pesi", default="best")
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--dati", default=str(ft.DATI.parent / "rilevatore_dati_v10"))
    ap.add_argument("--v9c", nargs="*", default=[])
    ap.add_argument("--senza-v10", dest="senza_v10", action="store_true")
    a = ap.parse_args()
    dati = Path(a.dati)
    cov_test = extra_test()
    for seme in a.semi:
        d = prepara(seed=seme)
        assert len(d.raw8) == len(cov_test)
        suff = "" if seme == 0 else f"_seme{seme}"
        if not a.senza_v10:
            calcola(a.cartella, a.pesi, d, cov_test, dati, suff)
        for nome in a.v9c:
            rf.DATI = dati
            rf.calcola(f"{nome}:best", d, suff=suff)
        print(f"seme {seme} fatto", flush=True)


if __name__ == "__main__":
    main()
