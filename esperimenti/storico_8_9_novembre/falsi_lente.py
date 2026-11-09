"""Perche' il rilevamento di oggi da' il 7% di falsi allarmi sulle navi lente, e si puo'
correggere senza perdere anomalie?

Stessa prova in grande di punteggio_orizzonte.py --tutti (300 s, seme 0, soglie da 6.000
sequenze dei primi 4 blocchi, anomalie su 1.000 sequenze per tipo, falsi allarmi su 1.000
di calibrazione e 2.000 normali degli ultimi 2 blocchi), solo rilevamento di oggi.
Nave "lenta" = non ormeggiata e SOG massima nella finestra < 2 nodi.

Varianti:
  attuale       soglie per cella (10% dei punteggi della cella), a contrario + punto estremo
  fasce         soglie per cella separate per i punti sotto e sopra 2 nodi (SOG del punto):
                un punto lento si confronta con i punti lenti della stessa cella
  fermi_fuori   come attuale, ma i punti sotto 1 nodo (loro e il punto prima) non contano
                per l'a contrario; il controllo del punto estremo resta
Per ogni variante epsilon si sceglie come sempre (<= 1% di falsi allarmi in calibrazione).
Diagnosi: quanti allarmi sulle lente vengono dall'a contrario e quanti dal punto estremo, e
a che velocita' sono i punti sospetti.

  python falsi_lente.py --modelli 300s_v5:best
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import punteggio_orizzonte as po  # noqa: E402  (percorsi, til, inf, ta)

til, inf, ta = po.til, po.inf, po.ta
tf = til.tf


def main(modelli, seed=0, max_soglie=6000, max_prova=1000, max_normali=2000, campioni=8):
    T, INIZIO = 32, ta.INIZIO
    rng = np.random.default_rng(seed)
    tf.random.set_seed(seed)
    fo8, max_dt = til.FEATURE_ORDER, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (ta.DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    cache = po.REPO / "valutazione" / "risultati" / "300s"
    raw8, mask, blocco = ta.sequenze_grezze(til, files, cache, T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = ta.gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < 4) & non_orm, (blocco >= 4) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    # stesso ordine di estrazioni di punteggio_orizzonte.py: stessi campioni
    i_cal = campione(cal, max_soglie)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, max_prova)
    i_norm = campione(prova, max_normali)
    i_cal_mov = campione(cal & pieni_mov, max_prova)
    serie = {an: ta.sequenze_con_anomalia(til, raw8[i_prova], an, T, max_dt) for an in ta.ANOMALIE}
    serie_cal = ta.sequenze_con_anomalia(til, raw8[i_cal_mov], "nessuna", T, max_dt)
    pieni = np.ones((len(i_prova), T), np.float32)
    pieni_cal = np.ones((len(serie_cal), T), np.float32)
    la8, lo8, so8 = fo8.index("Latitude"), fo8.index("Longitude"), fo8.index("SOG")
    mov, lente = gruppi["movimento"][i_norm], gruppi["lente"][i_norm]
    print(f"[DATI] normali {len(i_norm)}: {mov.sum()} in movimento, {lente.sum()} lente", flush=True)
    ris = {}
    for spec in modelli:
        cartella, pesi = spec.split(":")
        model, conf, stats = inf.carica_modello(str(ta.CHECKPOINT_BASE / cartella), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(x) for x in fo]
        args = SimpleNamespace(campioni=campioni, batch=256)

        def punteggi(r, m):
            x = inf.normalize_sequences(r[..., idx], stats, fo)
            out = inf.punteggi_a_lotti(model, x, m, campioni, 256)
            s = np.full(m.shape, np.nan)
            s[:, 1:] = np.where(m[:, 1:] > 0, out["elbo"], np.nan)
            return s

        s_cal = punteggi(raw8[i_cal], mask[i_cal])
        insiemi = {an: (serie[an], pieni) for an in ta.ANOMALIE}
        insiemi["_norm"] = (raw8[i_norm], mask[i_norm])
        insiemi["_cal"] = (serie_cal, pieni_cal)
        S_ = {k: punteggi(r, m) for k, (r, m) in insiemi.items()}
        v = mask[i_cal] > 0
        v[:, :inf.PASSI_RISCALDAMENTO + 1] = False
        v[:, 0] = False
        t_estr = float(np.nanquantile(s_cal[v], 1e-3))
        lat_c, lon_c, sog_c = raw8[i_cal][..., la8], raw8[i_cal][..., lo8], raw8[i_cal][..., so8]
        soglie_tutte = inf.calcola_soglie(s_cal[v], lat_c[v], lon_c[v])
        lento_c = sog_c < 2.0
        soglie_lente = inf.calcola_soglie(s_cal[v & lento_c], lat_c[v & lento_c], lon_c[v & lento_c])
        soglie_veloci = inf.calcola_soglie(s_cal[v & ~lento_c], lat_c[v & ~lento_c], lon_c[v & ~lento_c])
        print(f"{spec}: punti di calibrazione {v.sum()}, sotto 2 nodi {(v & lento_c).sum()}; celle con soglia: "
              f"tutte {len(soglie_tutte['celle'])}, lente {len(soglie_lente['celle'])}, veloci {len(soglie_veloci['celle'])}; "
              f"soglia globale tutte {soglie_tutte['globale']:.2f} lente {soglie_lente['globale']:.2f} "
              f"veloci {soglie_veloci['globale']:.2f}", flush=True)

        def sospetti(k, variante):
            r, m = insiemi[k]
            s = S_[k]
            la, lo, so = r[..., la8], r[..., lo8], r[..., so8]
            if variante == "fasce":
                sg = np.where(so < 2.0, inf.soglia_per_punti(soglie_lente, la, lo),
                              inf.soglia_per_punti(soglie_veloci, la, lo))
            else:
                sg = inf.soglia_per_punti(soglie_tutte, la, lo)
            S = np.isfinite(s) & (s < sg)
            S[:, :inf.PASSI_RISCALDAMENTO + 1] = False
            Sc = S.copy()
            if variante == "fermi_fuori":
                fermo = (so < 1.0) & (np.roll(so, 1, axis=1) < 1.0)
                Sc &= ~fermo
            return S, Sc, s

        out = {}
        for variante in ("attuale", "fasce", "fermi_fuori"):
            SS = {k: sospetti(k, variante) for k in insiemi}
            eps = min(ta.EPSILON_GRIGLIA)
            for e in sorted(ta.EPSILON_GRIGLIA, reverse=True):
                if ta.contrario_matrice(inf, SS["_cal"][1], e)[:, INIZIO:].any(1).mean() <= 0.01:
                    eps = e
                    break

            def allarmi(k):
                S, Sc, s = SS[k]
                C = ta.contrario_matrice(inf, Sc, eps) > 0
                with np.errstate(invalid="ignore"):
                    E = S & (s < t_estr)
                return C, E

            q = lambda A: float(A[:, INIZIO:].any(1).mean())
            qt = lambda A: float(A.any(1).mean())
            r = {"epsilon": eps, "rilevate": {}}
            for an in ta.ANOMALIE:
                C, E = allarmi(an)
                r["rilevate"][an] = q(C | E)
            C, E = allarmi("_cal")
            r["falsi_calibrazione"] = q(C | E)
            C, E = allarmi("_norm")
            r["falsi_movimento"] = qt((C | E)[mov])
            r["falsi_lente"] = qt((C | E)[lente])
            r["lente_da_contrario"] = qt(C[lente])
            r["lente_da_estremo"] = qt(E[lente])
            S, _, _ = SS["_norm"]
            so_n = raw8[i_norm][..., so8]
            sl = S[lente]
            r["sospetti_lente_quota_punti"] = float(sl.mean())
            r["sospetti_movimento_quota_punti"] = float(S[mov].mean())
            r["sog_sospetti_lente_mediana"] = float(np.median(so_n[lente][sl])) if sl.any() else None
            out[variante] = r
            an_ = [x for x in ta.ANOMALIE if x != "nessuna"]
            print(f"  {variante:12s} eps {eps:g}: " + " ".join(f"{x[:8]} {r['rilevate'][x]:.1%}" for x in an_)
                  + f" | falsi: calibr {r['falsi_calibrazione']:.1%} movimento {r['falsi_movimento']:.1%} "
                    f"lente {r['falsi_lente']:.1%} (a contrario {r['lente_da_contrario']:.1%}, estremo "
                    f"{r['lente_da_estremo']:.1%}) | punti sospetti: lente {r['sospetti_lente_quota_punti']:.1%}, "
                    f"movimento {r['sospetti_movimento_quota_punti']:.1%}", flush=True)
        ris[spec] = out
        tf.keras.backend.clear_session()
    (QUI / "falsi_lente.json").write_text(json.dumps(ris, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelli", nargs="+", default=["300s_v5:best"])
    a = ap.parse_args()
    main(a.modelli)
