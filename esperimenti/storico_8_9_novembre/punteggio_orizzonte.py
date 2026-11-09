"""Proposta B (9 novembre: rilevamento di oggi con i punti fermi fuori dall'a contrario, come
inferenza_locale; carica anche la v9): punteggio "dove doveva essere H minuti fa", con lo stesso modello.

Per ogni punto t0 (dopo il riscaldamento) il modello, con la memoria di tutta la storia fino a t0,
prevede K traiettorie per H minuti (per la v5 con le ore vere dei ping: quando arriva il punto
da giudicare le ore dei ping intermedi si sanno gia'; per gli altri modelli passo per passo).
Al punto t = t0 + H: distanza fra posizione vera e centro delle K posizioni previste, divisa per
quanto sono sparse (mediana delle distanze dal centro + 50 m). Una nave che gira in tondo
o devia piano e' a ogni passo plausibile, ma dopo H minuti e' lontana da dove doveva essere.

Stesse sequenze e anomalie di valutazione/test_anomalie.py (stesse estrazioni con lo stesso seme),
sul campione di navi (dati_campione) a 30 o 300 s, oppure (--tutti) su tutti i dati a 300 s.
A 30 s le partenze sono una ogni 10 punti (circa una ogni 5 minuti, come a 300 s) e l'a contrario
del rilevamento di oggi lavora su un punto ogni 10 (vedi anomalie_campione.py --contrario-decimato).

Rilevamenti confrontati (anomalia contata dal suo primo punto; falsi allarmi su sequenze normali):
  oggi            a contrario sull'ELBO (epsilon scelto con <= 1% di falsi allarmi in calibrazione)
                  oppure punto estremo (quantile 1e-3 a 300 s, 1e-4 a 30 s)
  orizzonte       punto con punteggio a orizzonte sotto il quantile q (q dalla griglia) dei punti di calibrazione
  oggi+orizzonte  l'uno o l'altro

  python punteggio_orizzonte.py --cadenza 300 --minuti 30 --modelli 300s_v5:best 300s_v3:best
  python punteggio_orizzonte.py --cadenza 30 --minuti 30 --modelli 30s_campione6_v5:best
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

QUI = Path(__file__).parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402
import test_anomalie as ta  # noqa: E402

tf = til.tf
R = 6371000.0
Q_ORIZZ = [1e-2, 3e-3, 1e-3, 3e-4]


def dist(la1, lo1, la2, lo2):
    k = np.cos(np.radians(0.5 * (la1 + la2)))
    return np.hypot(np.radians(la1 - la2) * R, np.radians(lo1 - lo2) * R * k)


def crea_rollout(model, K, H, origini, tempi_veri, rumore=False):
    """x (B, T, D) normalizzata -> (n_origini, K, B, H, D) passi previsti (normalizzati)."""
    cell = model.cell
    if tempi_veri:
        m_dt = tf.one_hot(cell.base_indici["delta_t"], len(cell.base_indici), dtype=tf.float32)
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
        out = []
        # v9c: in previsione la fiducia nella tabella e' quella della config (1 = segue la tabella);
        # si fissa mentre tf.function traccia, solo per i passi previsti
        forza = getattr(cell, "_fid_previsione", None)
        if forza is not None:
            object.__setattr__(cell, "_fid_forza", forza)
        for s in range(H):
            x_t = tf.concat([xr[:, t + 1 + s] for t in origini], 0) if tempi_veri else None
            xpe = cell.data_feat_extractor(x_prev)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
            lp = cell.latent_feat_extractor(cell.prior(rnn_out).sample())
            gd = cell.generativa(lp, rnn_out, x_prev, x_t)
            x_prev = gd.sample() if rumore else gd.mean()     # rumore: anche il rumore del generativo
            if tempi_veri:
                x_prev = x_prev * (1.0 - m_dt) + x_t * m_dt
            lat = lp
            out.append(x_prev)
        if forza is not None:
            object.__setattr__(cell, "_fid_forza", None)
        o = tf.stack(out, 1)
        return tf.reshape(o, [len(origini), K, -1, H, o.shape[-1]])
    return f


def punteggi_orizzonte(model, conf, stats, raw8, mask, H, origini, K, lotto, centro, ventaglio="latente"):
    """-> (N, T) punteggio a orizzonte nei punti t0 + H (piu' basso = piu' strano), NaN altrove.
    ventaglio: "latente" (K traiettorie col latente estratto e la media del generativo, come prima),
    "rumore" (anche il rumore del generativo: ventaglio quasi calibrato, vedi ventaglio.py --rumore),
    "misto" (centro dalle traiettorie senza rumore, larghezza da quelle con il rumore),
    "distanza" (solo la distanza dal centro, divisore fisso 50 m), "relativa" (distanza divisa per il
    10% della strada che la nave fa in H minuti alla SOG di partenza, + 50 m)."""
    fo8 = til.FEATURE_ORDER
    fo = list(conf["feature_order"])
    idx = [fo8.index(f) for f in fo]
    x = inf.normalize_sequences(raw8[..., idx], stats, fo)
    tv = conf.get("base_generativa") == "dritta_tempo"
    f = crea_rollout(model, K, H, origini, tv, rumore=(ventaglio == "rumore"))
    f_largo = crea_rollout(model, K, H, origini, tv, rumore=True) if ventaglio == "misto" else None
    iN, iE = fo.index("dN"), fo.index("dE")
    sN, mN = stats["dN"]["std"], stats["dN"]["mean"]
    sE, mE = stats["dE"]["std"], stats["dE"]["mean"]
    la8, lo8 = fo8.index("Latitude"), fo8.index("Longitude")
    N, T = mask.shape
    out = np.full((N, T), np.nan)
    o = np.array(origini)
    for s in range(0, N, lotto):
        r = raw8[s:s + lotto]
        lat0, lon0 = r[:, o, la8].T, r[:, o, lo8].T                # (O, b)

        def punti(fun):
            p = np.asarray(fun(tf.constant(x[s:s + lotto])))       # (O, K, b, H, D)
            dn = (p[..., iN] * sN + mN).sum(-1)                    # (O, K, b) spostamento a H passi
            de = (p[..., iE] * sE + mE).sum(-1)
            return (lat0[:, None] + np.degrees(dn / R),
                    lon0[:, None] + np.degrees(de / (R * np.cos(np.radians(lat0[:, None])))))
        la_p, lo_p = punti(f)
        la_v, lo_v = r[:, o + H, la8].T, r[:, o + H, lo8].T
        if centro == "media":
            la_c, lo_c = la_p.mean(1), lo_p.mean(1)
        else:                                                      # medoide dei K punti
            D = dist(la_p[:, :, None], lo_p[:, :, None], la_p[:, None], lo_p[:, None])   # (O, K, K, b)
            j = D.sum(2).argmin(1)                                 # (O, b)
            la_c = np.take_along_axis(la_p, j[:, None], 1)[:, 0]
            lo_c = np.take_along_axis(lo_p, j[:, None], 1)[:, 0]
        if f_largo is not None:
            la_p, lo_p = punti(f_largo)
        sparsi = np.median(dist(la_p, lo_p, la_c[:, None], lo_c[:, None]), 1)
        d = dist(la_v, lo_v, la_c, lo_c)
        valido = (mask[s:s + lotto][:, o + H] > 0).T
        if ventaglio == "distanza":
            div = 50.0
        elif ventaglio == "relativa":
            sog0 = np.maximum(r[:, o, fo8.index("SOG")].T, 0.0)            # (O, b) nodi
            dt_h = r[:, o[:, None] + 1 + np.arange(H)[None], fo8.index("delta_t")].sum(-1).T   # (O, b) s
            div = 0.1 * sog0 * 1852.0 / 3600.0 * dt_h + 50.0
        else:
            div = sparsi + 50.0
        sc = np.where(valido, -d / div, np.nan)
        out[s:s + lotto][:, o + H] = sc.T
    return out


def carica(cartella, pesi):
    """Come inf.carica_modello; la v9 (base corrente) ha bisogno della sua cella."""
    cart = ta.CHECKPOINT_BASE / cartella
    conf = json.loads((cart / "config.json").read_text())
    if "base_corrente" in conf:
        import esperimento_v9 as e9
        model, conf = e9.carica_v9(cartella, pesi)
        stats = json.loads((cart / "normalization_stats.json").read_text())
        return model, conf, stats
    return inf.carica_modello(str(cart), pesi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadenza", type=int, choices=[30, 300], default=300)
    ap.add_argument("--tutti", action="store_true", help="a 300 s tutti i dati invece del campione di navi")
    ap.add_argument("--minuti", type=int, default=30)
    ap.add_argument("--modelli", nargs="+", required=True)
    ap.add_argument("--centro", choices=["medoide", "media"], default="medoide")
    ap.add_argument("--max-soglie", type=int, default=None)
    ap.add_argument("--max-prova", type=int, default=None)
    ap.add_argument("--max-normali", type=int, default=None)
    ap.add_argument("--campioni", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ventaglio", choices=["latente", "rumore", "misto", "distanza", "relativa"], default="latente")
    a = ap.parse_args()
    f = 10 if a.cadenza == 30 else 1
    a.max_soglie = a.max_soglie or 20000 // f
    a.max_prova = a.max_prova or 1000
    a.max_normali = a.max_normali or 2000
    lotto = 256 // f
    T = 32 * f
    til.cfg.seq_len = T
    ta.INIZIO = 16 * f
    ta.inserisci.__defaults__ = (16 * f,)
    inf.PASSI_RISCALDAMENTO = 3 * f
    INIZIO = ta.INIZIO
    if a.cadenza == 30 or not a.tutti:
        ta.DATASET_BASE = QUI / "dati_campione"
        cache = QUI / "anomalie_campione" / f"{a.cadenza}s"
    else:
        cache = REPO / "valutazione" / "risultati" / "300s"
    contrario = ta.contrario_matrice
    if f > 1:                                 # a contrario su un punto ogni 10 (anomalie_campione.py)
        inf.MAX_SEQUENCE_LENGTH = 24

        def contrario(inf_, S, epsilon, p=None):
            S = np.asarray(S)
            A = np.zeros(S.shape, dtype=np.float64)
            A[:, ::f] = ta.contrario_matrice(inf_, S[:, ::f], epsilon, p)
            return A
    q_estremo = 1e-3 / f
    H = a.minuti * 60 // a.cadenza
    origini = list(range(inf.PASSI_RISCALDAMENTO, T - H, f))
    print(f"[CADENZA {a.cadenza} s] finestre {T}, anomalia dal punto {INIZIO}, orizzonte {a.minuti} min = {H} passi, "
          f"{len(origini)} partenze, centro {a.centro}, K {a.campioni}, ventaglio {a.ventaglio}", flush=True)

    t0 = time.time()
    tf.random.set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    fo8, max_dt = til.FEATURE_ORDER, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (ta.DATASET_BASE / f"{a.cadenza}s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = ta.sequenze_grezze(til, files, cache, T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = ta.gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < 4) & non_orm, (blocco >= 4) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, a.max_soglie)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, a.max_prova)
    i_norm = campione(prova, a.max_normali)
    i_cal_mov = campione(cal & pieni_mov, a.max_prova)
    serie = {an: ta.sequenze_con_anomalia(til, raw8[i_prova], an, T, max_dt) for an in ta.ANOMALIE}
    serie_cal = ta.sequenze_con_anomalia(til, raw8[i_cal_mov], "nessuna", T, max_dt)
    pieni = np.ones((len(i_prova), T), np.float32)
    pieni_cal = np.ones((len(serie_cal), T), np.float32)
    print(f"[DATI] soglie {len(i_cal)}, prova {len(i_prova)}, normali {len(i_norm)}, calibrazione {len(serie_cal)}; "
          f"{time.time() - t0:.0f} s", flush=True)
    la8, lo8 = fo8.index("Latitude"), fo8.index("Longitude")
    ris = {"cadenza": a.cadenza, "minuti": a.minuti, "passi": H, "centro": a.centro, "K": a.campioni,
           "q_estremo": q_estremo, "tutti": a.tutti, "modelli": {}}

    for spec in a.modelli:
        ts = time.time()
        cartella, pesi = spec.split(":")
        model, conf, stats = carica(cartella, pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(x) for x in fo]
        args = SimpleNamespace(campioni=a.campioni, batch=lotto)
        # --- rilevamento di oggi (come test_anomalie) ---
        x = inf.normalize_sequences(raw8[i_cal][..., idx], stats, fo)
        out = inf.punteggi_a_lotti(model, x, mask[i_cal], a.campioni, lotto)
        v = mask[i_cal][:, 1:] > 0
        v[:, :inf.PASSI_RISCALDAMENTO] = False
        soglie = inf.calcola_soglie(out["elbo"][v], raw8[i_cal][:, 1:, la8][v], raw8[i_cal][:, 1:, lo8][v])
        t_estr = float(np.quantile(out["elbo"][v], q_estremo))
        S = {an: ta.sospetti(inf, model, conf, stats, serie[an], pieni, soglie, fo8, args) for an in ta.ANOMALIE}
        S_norm = ta.sospetti(inf, model, conf, stats, raw8[i_norm], mask[i_norm], soglie, fo8, args)
        S_cal = ta.sospetti(inf, model, conf, stats, serie_cal, pieni_cal, soglie, fo8, args)
        eps = min(ta.EPSILON_GRIGLIA)
        for e in sorted(ta.EPSILON_GRIGLIA, reverse=True):
            if contrario(inf, S_cal[2], e)[:, INIZIO:].any(1).mean() <= 0.01:
                eps = e
                break

        def oggi(Ss):
            # a contrario sui sospetti senza i punti fermi (SOG_FERMO_CONTRARIO), punto estremo su tutti
            S_, s_, C_ = Ss
            with np.errstate(invalid="ignore"):
                return (contrario(inf, C_, eps) > 0) | (S_ & (s_ < t_estr))
        A_oggi = {an: oggi(S[an]) for an in ta.ANOMALIE}
        A_oggi_norm, A_oggi_cal = oggi(S_norm), oggi(S_cal)
        print(f"  {spec}: rilevamento di oggi pronto (epsilon {eps:g}) in {time.time() - ts:.0f} s", flush=True)
        # --- punteggio a orizzonte ---
        po = lambda r, m: punteggi_orizzonte(model, conf, stats, r, m, H, origini, a.campioni, lotto, a.centro,
                                             a.ventaglio)
        P_cal = po(raw8[i_cal], mask[i_cal])
        P = {an: po(serie[an], pieni) for an in ta.ANOMALIE}
        P_norm, P_calm = po(raw8[i_norm], mask[i_norm]), po(serie_cal, pieni_cal)
        ok = np.isfinite(P_cal)
        q_soglie = {f"{q:g}": float(np.quantile(P_cal[ok], q)) for q in Q_ORIZZ}
        print(f"  {spec}: punteggi a orizzonte in {time.time() - ts:.0f} s; soglie {q_soglie}", flush=True)

        def orizz(Pm, t):
            with np.errstate(invalid="ignore"):
                return np.isfinite(Pm) & (Pm < t)
        quota = lambda A: float(A[:, INIZIO:].any(1).mean())
        quota_tutta = lambda A: float(A.any(1).mean())
        mov, lente = gruppi["movimento"][i_norm], gruppi["lente"][i_norm]
        r = {"epsilon": eps, "soglia_estrema": t_estr, "soglie_orizzonte": q_soglie,
             "oggi": {"rilevate": {an: quota(A_oggi[an]) for an in ta.ANOMALIE},
                      "falsi_calibrazione": quota(A_oggi_cal),
                      "falsi_normali_movimento": quota_tutta(A_oggi_norm[mov]),
                      "falsi_normali_lente": quota_tutta(A_oggi_norm[lente])},
             "orizzonte": {}, "oggi_piu_orizzonte": {}}
        for q, t in q_soglie.items():
            Ao = {an: orizz(P[an], t) for an in ta.ANOMALIE}
            Ao_n, Ao_c = orizz(P_norm, t), orizz(P_calm, t)
            r["orizzonte"][q] = {"rilevate": {an: quota(Ao[an]) for an in ta.ANOMALIE},
                                 "falsi_calibrazione": quota(Ao_c),
                                 "falsi_normali_movimento": quota_tutta(Ao_n[mov]),
                                 "falsi_normali_lente": quota_tutta(Ao_n[lente])}
            r["oggi_piu_orizzonte"][q] = {"rilevate": {an: quota(Ao[an] | A_oggi[an]) for an in ta.ANOMALIE},
                                          "falsi_calibrazione": quota(Ao_c | A_oggi_cal),
                                          "falsi_normali_movimento": quota_tutta((Ao_n | A_oggi_norm)[mov]),
                                          "falsi_normali_lente": quota_tutta((Ao_n | A_oggi_norm)[lente])}
        ris["modelli"][spec] = r
        an_ = [x for x in ta.ANOMALIE if x != "nessuna"]
        print(f"\n==== {spec} ({a.cadenza} s, orizzonte {a.minuti} min): sequenze trovate dal punto {INIZIO}")
        print(f"  {'':24s} " + " ".join(f"{x[:10]:>10s}" for x in an_) + "   falsi: nessuna  calibr.  movimento  lente")

        def riga(nome, d):
            print(f"  {nome:24s} " + " ".join(f"{d['rilevate'][x]:10.1%}" for x in an_)
                  + f"   {d['rilevate']['nessuna']:13.1%} {d['falsi_calibrazione']:8.1%} "
                    f"{d['falsi_normali_movimento']:10.1%} {d['falsi_normali_lente']:6.1%}")
        riga("oggi", r["oggi"])
        for q in q_soglie:
            riga(f"orizzonte q={q}", r["orizzonte"][q])
        for q in q_soglie:
            riga(f"oggi + orizz. q={q}", r["oggi_piu_orizzonte"][q])
        print(f"  ({time.time() - ts:.0f} s)", flush=True)
    ris["secondi"] = round(time.time() - t0, 1)
    nome = f"punteggio_orizzonte_{a.cadenza}s_{a.minuti}min{'_tutti' if a.tutti else ''}{a.tag}.json"
    (QUI / nome).write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"fatto in {ris['secondi']} s -> {nome}")


if __name__ == "__main__":
    main()
