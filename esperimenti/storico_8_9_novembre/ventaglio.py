"""Il ventaglio delle traiettorie e' giusto? (taratura)

Per ogni finestra di validazione in navigazione (12.000 della prova v6, partenza al punto 19,
tempi veri) il modello estrae K traiettorie (latente estratto dal prior). A ogni passo:
centro = medoide delle K posizioni; d_k = distanza di ciascuna dal centro; d_vera = distanza
della posizione vera dal centro. Se il ventaglio e' tarato, la posizione vera e' "una delle
K": cade dentro il raggio che contiene meta' delle traiettorie circa il 50% delle volte e
dentro quello del 90% circa il 90% delle volte. Molto meno = ventaglio troppo stretto
(il modello e' troppo sicuro); molto di piu' = troppo largo.

Esempio: 16 traiettorie a 1 ora, meta' entro 800 m dal centro e il 90% entro 2,5 km. Se la
nave vera e' a 3 km, e' fuori anche dal raggio del 90%.

Con --rumore a ogni passo si estrae anche il punto dalla distribuzione del modello (non solo il
latente): le traiettorie si aprono anche per il rumore di ogni passo, che si somma lungo l'orizzonte.

  python ventaglio.py --modelli 300s_v5 300s_v3
  python ventaglio.py --modelli 300s_v5 --rumore
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import esperimento_v6 as e6  # noqa: E402

til, tf = e6.til, e6.tf


def main(modelli, K=16, t0=19, H=12, n_max=3000, rumore=False, tag=""):
    _, _, xv, mv = e6.carica_piccoli()
    out = {}
    for nome in modelli:
        cart = e6.CK / nome
        conf = e6.leggi(cart)
        if "base_corrente" in conf:               # v9/v9c: cella con la tabella (e la fiducia)
            import esperimento_v9 as e9
            model, _ = e9.carica_v9(nome, "best")
        else:
            model = til.build_model_from_config(conf, str(cart / "weights" / "weights_best.weights.h5"), random_seed=None)
        if model.cell.tipo_base is None:
            print(f"{nome}: senza base, il rollout di questa prova usa la base (salto)")
            continue
        tr = e6.TrainerPassi(model, tf.keras.optimizers.Adam(1e-5), passi=H)
        cell = model.cell
        i = cell.base_indici
        std, mu = cell.base_std.numpy(), cell.base_media.numpy()
        raw = xv * std + mu
        ok = mv[:, t0:t0 + H + 1].min(1) > 0
        sog = raw[:, :, i["SOG"]]
        ok &= (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
        xs = xv[ok][:n_max]
        rs = raw[ok][:n_max]

        @tf.function(reduce_retracing=True)
        def traiettorie(xb):
            xr = tf.tile(xb, [K, 1, 1])
            B = tf.shape(xr)[0]
            stato = cell.get_initial_state(B)
            mk = tf.ones([B], tf.float32)
            for t in range(1, t0 + 1):
                stato = cell(inputs=(xr[:, t - 1], xr[:, t], mk), state=stato, training=False)["state"]
            # posizioni previste (non errori): rollout con il latente estratto
            (h, c), lat = stato
            xp = xr[:, t0]
            cn = ce = 0.0
            pos = []
            forza = getattr(cell, "_fid_previsione", None)     # v9c: fiducia fissa in previsione
            if forza is not None:
                object.__setattr__(cell, "_fid_forza", forza)
            for s in range(1, H + 1):
                xt = xr[:, t0 + s]
                xpe = cell.data_feat_extractor(xp)
                rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
                lp = cell.latent_feat_extractor(cell.prior(rnn_out).sample())
                gd = cell.generativa(lp, rnn_out, xp, xt if tr.tempo_vero else None)
                g = gd.sample() if rumore else gd.mean()
                if tr.tempo_vero:
                    g = g * (1.0 - tr.m_dt) + xt * tr.m_dt
                cn += tr._raw(g[:, tr.iN], tr.iN)
                ce += tr._raw(g[:, tr.iE], tr.iE)
                pos.append(tf.stack([cn, ce], -1))
                xp, lat = g, lp
            if forza is not None:
                object.__setattr__(cell, "_fid_forza", None)
            P = tf.stack(pos, 1)                                  # (K*B, H, 2)
            return tf.reshape(P, [K, -1, H, 2])

        P = np.concatenate([traiettorie(tf.constant(xs[a:a + 256])).numpy() for a in range(0, len(xs), 256)], 1)
        vera = np.stack([np.cumsum(rs[:, t0 + 1:t0 + H + 1, i["dN"]], 1),
                         np.cumsum(rs[:, t0 + 1:t0 + H + 1, i["dE"]], 1)], -1)   # (B, H, 2)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1).sum(1)                 # (K, B, H) somma distanze
        med = np.take_along_axis(P, D.argmin(0)[None, ..., None].repeat(2, -1), 0)[0]   # (B, H, 2)
        dk = np.linalg.norm(P - med[None], axis=-1)                              # (K, B, H)
        dv = np.linalg.norm(vera - med, axis=-1)                                 # (B, H)
        r50 = np.quantile(dk, 0.5, axis=0)
        r90 = np.quantile(dk, 0.9, axis=0)
        ris = {}
        for s in (3, 6, 12):
            k = s - 1
            ris[f"passi_{s}"] = {
                "dentro_50": float(np.mean(dv[:, k] <= r50[:, k])), "dentro_90": float(np.mean(dv[:, k] <= r90[:, k])),
                "raggio50_mediano_m": float(np.median(r50[:, k])), "raggio90_mediano_m": float(np.median(r90[:, k])),
                "errore_centro_mediano_m": float(np.median(dv[:, k]))}
            q = ris[f"passi_{s}"]
            print(f"{nome}{' +rumore' if rumore else ''} {s:2d} passi: vera dentro il raggio del 50% nel {100 * q['dentro_50']:.0f}% dei casi, "
                  f"del 90% nel {100 * q['dentro_90']:.0f}% | raggi mediani {q['raggio50_mediano_m']:.0f} / "
                  f"{q['raggio90_mediano_m']:.0f} m, errore del centro {q['errore_centro_mediano_m']:.0f} m", flush=True)
        out[nome] = {"n": int(len(xs)), **ris}
        tf.keras.backend.clear_session()
    (QUI / f"ventaglio{'_rumore' if rumore else ''}{tag}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelli", nargs="+", default=["300s_v5"])
    ap.add_argument("--rumore", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(a.modelli, rumore=a.rumore, tag=a.tag)
