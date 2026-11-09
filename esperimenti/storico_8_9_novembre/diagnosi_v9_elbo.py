"""Da dove viene il divario di ELBO della v9b senza training (-15.14 contro -17.98 della v5)?

Rifa' a mano il passo della cella (come VRNNCell.call) e tiene il log p(x|z) per feature invece
della somma; poi lo divide per gruppi di punti: per fascia di SOG del punto prima e per giro
(|giro COG| piccolo o grande). Stessi pesi v5 per tutti e due i modelli: cambia solo la base.
Uscita: tabella per feature (v5, v9b, differenza) e per gruppo.
"""

import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import esperimento_v9 as e9  # noqa: E402

e6, til, tf = e9.e6, e9.til, e9.tf


def per_feature(model, x, m, lotto=500, seme=1):
    """log p(x_t | z_t) per feature (punti validi), kl per punto, e x_prev grezzo per i gruppi."""
    cell = model.cell
    lp_tutti, kl_tutti = [], []
    tf.random.set_seed(seme)
    for a in range(0, len(x), lotto):
        xb = tf.constant(x[a:a + lotto], tf.float32)
        mb = tf.constant(m[a:a + lotto], tf.float32)
        st = cell.get_initial_state(batch_size=xb.shape[0], dtype=tf.float32)
        (h, c), prev_lat = st
        lp_b, kl_b = [], []
        for t in range(1, xb.shape[1]):
            x_prev, x_t, mk = xb[:, t - 1], xb[:, t], mb[:, t][:, None]
            rnn_in = tf.concat([cell.data_feat_extractor(x_prev), prev_lat], -1)
            rnn_out, [h, c] = cell.rnn_cell(rnn_in, states=[h, c], training=False)
            prior = cell.prior(rnn_out)
            q = cell.approx_posterior(rnn_out, cell.data_feat_extractor(x_t), prior_mu=prior.loc)
            z = q.sample()
            ze = cell.latent_feat_extractor(z)
            zp = cell.latent_feat_extractor(prior.sample())
            g = cell.generativa(ze, rnn_out, x_prev, x_t)
            lp_b.append(g.log_prob(x_t).numpy())
            kl_b.append(tf.reduce_sum(til.tfd.kl_divergence(q, prior), -1).numpy())
            prev_lat = mk * ze + (1.0 - mk) * zp
        lp_tutti.append(np.stack(lp_b, 1))
        kl_tutti.append(np.stack(kl_b, 1))
    return np.concatenate(lp_tutti), np.concatenate(kl_tutti)


def main():
    tab = e9.leggi_tabella()
    _, _, xv, mv = e6.carica_piccoli()
    xv, mv = xv[:2000], mv[:2000]
    conf = e6.leggi(e6.V5)
    pesi = str(e6.V5 / "weights" / "weights_best.weights.h5")
    fo = list(conf["feature_order"])
    st = conf["base_stats"]
    m5 = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
    m9 = e9.modello_v9(conf, pesi, tab)
    lp5, kl5 = per_feature(m5, xv, mv)
    lp9, kl9 = per_feature(m9, xv, mv)
    ok = mv[:, 1:] > 0
    print(f"punti validi {ok.sum():,}")
    print(f"ELBO (meno, per punto) v5 {-(lp5.sum(-1) - kl5)[ok].mean():.4f}  v9b {-(lp9.sum(-1) - kl9)[ok].mean():.4f}")
    print(f"KL medio v5 {kl5[ok].mean():.4f}  v9b {kl9[ok].mean():.4f}")
    print("log p per feature (media sui punti validi; piu' alto = meglio):")
    for j, f in enumerate(fo):
        a, b = lp5[..., j][ok].mean(), lp9[..., j][ok].mean()
        print(f"  {f:10s} v5 {a:8.4f}  v9b {b:8.4f}  differenza {b - a:+8.4f}")

    # gruppi: SOG del punto prima e giro COG della tabella
    raw = {f: xv[:, :-1, fo.index(f)] * st[f]["std"] + st[f]["mean"] for f in ("Latitude", "Longitude", "SOG", "COG_sin", "COG_cos")}
    raw1 = {f: xv[:, 1:, fo.index(f)] * st[f]["std"] + st[f]["mean"] for f in ("COG_sin", "COG_cos")}
    cog = np.arctan2(raw["COG_sin"], raw["COG_cos"])
    cog1 = np.arctan2(raw1["COG_sin"], raw1["COG_cos"])
    d_sp, d_cog = e9.delta_np(tab, raw["Latitude"][ok].astype(np.float64), raw["Longitude"][ok].astype(np.float64),
                              cog[ok].astype(np.float64))
    w = e9.peso_giro(raw["SOG"][ok])
    giro_cog = np.degrees(np.abs(w * d_cog))
    vero_cog = np.degrees(np.abs(np.angle(np.exp(1j * (cog1[ok] - cog[ok])))))
    sog = raw["SOG"][ok]
    d_tot = (lp9.sum(-1) - kl9)[ok] - (lp5.sum(-1) - kl5)[ok]          # >0: v9b meglio
    d_feat = {f: lp9[..., j][ok] - lp5[..., j][ok] for j, f in enumerate(fo)}
    print("\ndifferenza v9b - v5 del log p (per punto; negativo = v9b peggio), per gruppo:")
    intest = "  gruppo                         quota   totale " + " ".join(f"{f[:7]:>8s}" for f in fo)
    print(intest)
    gruppi = [("SOG < 1", sog < 1), ("SOG 1-2", (sog >= 1) & (sog < 2)), ("SOG 2-5", (sog >= 2) & (sog < 5)),
              ("SOG >= 5", sog >= 5),
              ("giro COG < 1 grado", giro_cog < 1), ("giro COG 1-10", (giro_cog >= 1) & (giro_cog < 10)),
              ("giro COG >= 10", giro_cog >= 10),
              ("COG vera ferma (=0)", vero_cog < 1e-3), ("COG vera ferma, giro >= 5", (vero_cog < 1e-3) & (giro_cog >= 5)),
              ("COG vera cambia, giro >= 5", (vero_cog >= 1e-3) & (giro_cog >= 5))]
    for nome, g in gruppi:
        if g.sum() == 0:
            continue
        r = " ".join(f"{d_feat[f][g].mean():+8.3f}" for f in fo)
        print(f"  {nome:30s} {g.mean():6.1%} {d_tot[g].mean():+8.3f} {r}")
    # contributo al divario totale (media pesata)
    print("\ncontributo al divario medio totale (somma = differenza dei log p medi):")
    for nome, g in gruppi[:4]:
        print(f"  {nome:12s} {(d_tot * g).sum() / len(d_tot):+.4f}")
    np.savez_compressed(QUI / "v9_dati" / "diagnosi_elbo.npz", lp5=lp5, lp9=lp9, kl5=kl5, kl9=kl9, ok=ok)


if __name__ == "__main__":
    main()
