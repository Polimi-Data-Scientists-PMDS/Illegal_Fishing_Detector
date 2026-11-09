"""MARCS — prova funzionale del rilevamento anomalie con anomalie inserite.

Schema (come in inferenza_locale.rileva_anomalie_traccia, cioe' GeoTrackNet):
  punteggio per passo (ELBO) -> punto sospetto se sotto la soglia della sua cella
  (10° percentile dei punteggi normali) -> segmento anomalo se l'a contrario dice che
  tanti sospetti vicini non sono un caso (NFA < epsilon).
In piu' (F7b) un punto e' anomalo anche da solo se il suo punteggio sta sotto la soglia
"estrema" (quantile molto basso di tutti i punteggi normali): serve per le anomalie di un
punto solo, come un salto di posizione, che l'a contrario per costruzione non vede.
Con il punteggio a orizzonte (inferenza_locale.ORIZZONTE_MINUTI, modelli con Lat/Lon/dN/dE) si
prova anche il rilevamento completo di oggi: a contrario, oppure punto estremo che non arriva
dopo un buco nel segnale (delta_t > BUCO_SEGNALE_S), oppure punto "fuori rotta" (punteggio a
orizzonte sotto la sua soglia, solo se all'origine la nave andava almeno a SOG_CANCELLO_ORIZZONTE
nodi). Esempio: una nave a 10 nodi che comincia a girare in tondo; passo per passo ogni punto del
giro sembra normale, ma 30 minuti dopo e' a chilometri da dove il modello la aspettava.

Dati: blocchi di validazione (navi mai viste in training).
  - soglie calcolate sui primi 4 blocchi (marzo, maggio, luglio, settembre);
  - prova sugli altri 2 (novembre, gennaio), che le soglie non hanno visto.

Sulle sequenze di prova piene (32 punti) di navi in movimento, dal punto 16 in poi
(80 minuti a 300 s) si inserisce un'anomalia:
  - salto              : la traccia si sposta di colpo 3 km a nord e continua da li';
  - velocita_incoerente: la SOG dichiarata sale di 10 nodi, le posizioni restano vere;
  - giri_lenti         : invece di proseguire la nave gira in tondo (raggio 500 m, 3 nodi),
                         con posizioni, SOG e COG coerenti fra loro;
  - deviazione_90      : la nave vira di 90 gradi e prosegue alla sua velocita'
                         (manovra plausibile: serve per vedere quanto e' sensibile).
Le stesse sequenze non toccate ("nessuna") danno i falsi allarmi. Tutte le sequenze,
toccate e non, passano dallo stesso percorso: DataFrame -> window_to_raw_sequence.

Uso:
    python valutazione/test_anomalie.py                         # v1 epoca 40, v2 e v3 migliori
    python valutazione/test_anomalie.py --modelli 300s_v2:best --max-prova 500
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, descr, gruppi_sequenze, sequenze_grezze  # noqa: E402

R_TERRA_M = 6_371_000.0
NODO_MS = 0.514444
INIZIO = 16                     # primo punto modificato
EPSILON_GRIGLIA = [1e-1, 9.1e-3, 1e-3, 1e-4, 1e-6, 1e-9]
QUANTILI_ESTREMI = [1e-3, 3e-4, 1e-4, 1e-5]
ANOMALIE = ["nessuna", "salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]


# ----------------------------------------------------------------------------
# Anomalie inserite
# ----------------------------------------------------------------------------
def sequenza_a_df(raw, fo):
    """Sequenza grezza piena (T, 8) -> DataFrame con le colonne dei CSV."""
    ts = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.cumsum(raw[:, fo.index("delta_t")]), unit="s")
    cog = np.degrees(np.arctan2(raw[:, fo.index("COG_sin")].astype(np.float64),
                                raw[:, fo.index("COG_cos")].astype(np.float64))) % 360
    return pd.DataFrame({"MMSI": 1, "Timestamp": ts,
                         "Latitude": raw[:, fo.index("Latitude")].astype(np.float64),
                         "Longitude": raw[:, fo.index("Longitude")].astype(np.float64),
                         "SOG": raw[:, fo.index("SOG")].astype(np.float64), "COG": cog})


def sposta(lat, lon, dn_m, de_m):
    lat2 = lat + np.degrees(dn_m / R_TERRA_M)
    lon2 = lon + np.degrees(de_m / (R_TERRA_M * np.cos(np.radians(lat))))
    return lat2, lon2


def inserisci(df, tipo, i0=INIZIO):
    df = df.copy()
    if tipo == "nessuna":
        return df
    if tipo == "salto":
        df.loc[i0:, "Latitude"] += np.degrees(3000.0 / R_TERRA_M)
        return df
    if tipo == "velocita_incoerente":
        df.loc[i0:, "SOG"] += 10.0
        return df
    p = df.iloc[i0 - 1]
    tau = (df["Timestamp"].iloc[i0:] - p["Timestamp"]).dt.total_seconds().to_numpy()
    if tipo == "giri_lenti":
        R, v = 500.0, 3.0 * NODO_MS
        h = np.radians(p["COG"])
        # centro a destra della rotta; la nave parte dal punto p e gira in senso orario
        cn, ce = R * np.cos(h + np.pi / 2), R * np.sin(h + np.pi / 2)
        a0 = np.arctan2(-ce, -cn)                     # angolo di p visto dal centro (da nord, orario)
        a = a0 + v * tau / R
        dn, de = cn + R * np.cos(a), ce + R * np.sin(a)
        lat, lon = sposta(p["Latitude"], p["Longitude"], dn, de)
        df.loc[i0:, "Latitude"], df.loc[i0:, "Longitude"] = lat, lon
        df.loc[i0:, "SOG"] = 3.0
        df.loc[i0:, "COG"] = np.degrees(a + np.pi / 2) % 360
        return df
    if tipo == "deviazione_90":
        h = np.radians(p["COG"] + 90.0)
        dt = np.diff(np.concatenate([[0.0], tau]))
        d = np.cumsum(df["SOG"].iloc[i0:].to_numpy() * NODO_MS * dt)
        lat, lon = sposta(p["Latitude"], p["Longitude"], d * np.cos(h), d * np.sin(h))
        df.loc[i0:, "Latitude"], df.loc[i0:, "Longitude"] = lat, lon
        df.loc[i0:, "COG"] = (p["COG"] + 90.0) % 360
        return df
    raise ValueError(tipo)


def sequenze_con_anomalia(til, raw_pieni, tipo, T, max_dt):
    out = []
    for raw in raw_pieni:
        df = inserisci(sequenza_a_df(raw, til.FEATURE_ORDER), tipo)
        x, m, esito = til.window_to_raw_sequence(df, T, til.FEATURE_ORDER, max_dt, drop_moored=False)
        assert esito == "ok" and m.min() == 1
        out.append(x)
    return np.stack(out)


# ----------------------------------------------------------------------------
# A contrario su tante sequenze insieme (stesso risultato di contrario_detection)
# ----------------------------------------------------------------------------
def contrario_matrice(inf, S, epsilon, p=None):
    """S: (N, L) 0/1 punti sospetti -> (N, L) 0/1 punti in segmenti anomali.
    Fa per tutte le righe insieme quello che contrario_detection fa per una."""
    p = inf.QUANTILE_SOSPETTO if p is None else p
    S = (np.asarray(S) != 0).astype(np.int32)
    N, L = S.shape
    A = np.zeros((N, L), dtype=bool)
    cum = np.concatenate([np.zeros((N, 1), np.int32), np.cumsum(S, 1)], 1)
    for ns in range(1, min(inf.MAX_SEQUENCE_LENGTH, L) + 1):
        sig = np.array([k > 0 and inf.NFA(ns, k, p) < epsilon for k in range(ns + 1)])
        if not sig.any():
            continue
        K = cum[:, ns:] - cum[:, :-ns]                 # (N, L-ns+1) sospetti in ogni finestra
        W = sig[K]
        for o in range(ns):
            A[:, o:o + W.shape[1]] |= W
    return A.astype(np.float64)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def fermi(inf, raw8, fo8):
    """(N, T) punti con la nave quasi ferma (lui e il punto prima sotto inf.SOG_FERMO_CONTRARIO
    nodi): i loro sospetti non contano per l'a contrario, come in rileva_anomalie_traccia."""
    soglia = getattr(inf, "SOG_FERMO_CONTRARIO", None)
    if soglia is None:
        return np.zeros(raw8.shape[:2], dtype=bool)
    so = raw8[..., fo8.index("SOG")]
    prima = np.concatenate([so[:, :1], so[:, :-1]], 1)
    return (so < soglia) & (prima < soglia)


def sospetti(inf, model, conf, stats, raw8, mask, soglie, fo8, args):
    """(S, s, C): S (N, T) punti sospetti (punteggio sotto la soglia della cella; primi passi
    esclusi), s i punteggi, C i sospetti che contano per l'a contrario (S senza i punti fermi)."""
    fo = list(conf["feature_order"])
    idx = [fo8.index(f) for f in fo]
    x = inf.normalize_sequences(raw8[..., idx], stats, fo)
    out = inf.punteggi_a_lotti(model, x, mask, args.campioni, args.batch)
    s = np.full(mask.shape, np.nan)
    s[:, 1:] = np.where(mask[:, 1:] > 0, out["elbo"], np.nan)
    sg = inf.soglia_per_punti(soglie, raw8[..., fo8.index("Latitude")], raw8[..., fo8.index("Longitude")])
    S = np.isfinite(s) & (s < sg)
    S[:, :inf.PASSI_RISCALDAMENTO + 1] = False
    return S, s, S & ~fermi(inf, raw8, fo8)


def fuori_rotta(inf, model, conf, stats, raw8, mask, so, fo8):
    """(F, V): F (N, T) punti fuori rotta, V (N, T) punti valutati, come in rileva_anomalie_traccia:
    il punto t ha il punteggio a orizzonte dell'origine t - H, se l'origine non e' fra i primi passi
    (so["origine_min"]) e se li' la SOG dichiarata e' almeno so["sog_cancello"] nodi."""
    fo = list(conf["feature_order"])
    x = inf.normalize_sequences(raw8[..., [fo8.index(f) for f in fo]], stats, fo)
    H, T = so["passi"], raw8.shape[1]
    orig = np.arange(so["origine_min"], T - H)
    P = inf.punteggi_orizzonte(model, conf, stats, x, mask, np.broadcast_to(orig, (len(x), len(orig))),
                               so["traiettorie"], so["minuti"])
    V = np.zeros(mask.shape, dtype=bool)
    F = np.zeros(mask.shape, dtype=bool)
    V[:, orig + H] = np.isfinite(P) & (raw8[:, orig, fo8.index("SOG")] >= so["sog_cancello"])
    with np.errstate(invalid="ignore"):
        F[:, orig + H] = V[:, orig + H] & (P < so["soglia"])
    return F, V


def buchi(inf, raw8, fo8):
    """(N, T) punti che arrivano dopo un buco nel segnale (delta_t > inf.BUCO_SEGNALE_S secondi): un loro
    punteggio estremo non e' un'anomalia (buco_segnale in rileva_anomalie_traccia)."""
    soglia = getattr(inf, "BUCO_SEGNALE_S", None)
    if soglia is None:
        return np.zeros(raw8.shape[:2], dtype=bool)
    return raw8[..., fo8.index("delta_t")] > soglia


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadenza", type=int, default=300)
    ap.add_argument("--modelli", nargs="+", default=None,
                    help="cartella:pesi (default: <cadenza>s:40 <cadenza>s_v2:best <cadenza>s_v3:best)")
    ap.add_argument("--blocchi-soglie", type=int, default=4, help="i primi N blocchi di validazione fanno le soglie")
    ap.add_argument("--max-soglie", type=int, default=20000, help="sequenze usate per le soglie")
    ap.add_argument("--max-prova", type=int, default=3000, help="sequenze piene in movimento per le anomalie")
    ap.add_argument("--max-normali", type=int, default=5000, help="sequenze non ormeggiate qualsiasi per i falsi allarmi")
    ap.add_argument("--campioni", type=int, default=16)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--orizzonte-traiettorie", type=int, default=None,
                    help="traiettorie del punteggio a orizzonte (default inferenza_locale.ORIZZONTE_TRAIETTORIE)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "valutazione" / "risultati"))
    args = ap.parse_args()
    if args.modelli is None:
        args.modelli = [f"{args.cadenza}s:40", f"{args.cadenza}s_v2:best", f"{args.cadenza}s_v3:best"]

    t0 = time.time()
    out_dir = Path(args.out) / f"{args.cadenza}s"
    out_dir.mkdir(parents=True, exist_ok=True)
    import train_in_locale as til
    import inferenza_locale as inf
    til.tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS

    files = sorted(str(p.resolve()) for p in (DATASET_BASE / f"{args.cadenza}s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, out_dir, T, max_dt)
    mask = mask.astype(np.float32)
    gruppi = gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal = (blocco < args.blocchi_soglie) & non_orm
    prova = (blocco >= args.blocchi_soglie) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    i_cal = campione(cal, args.max_soglie)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= 2.0)
    i_prova = campione(prova & pieni_mov, args.max_prova)
    i_norm = campione(prova, args.max_normali)
    i_cal_mov = campione(cal & pieni_mov, args.max_prova)
    print(f"[DATI] soglie da {len(i_cal)} sequenze ({[Path(f).stem[6:16] for f in files[:args.blocchi_soglie]]}); "
          f"prova su {len(i_prova)} sequenze piene in movimento e {len(i_norm)} non ormeggiate "
          f"({[Path(f).stem[6:16] for f in files[args.blocchi_soglie:]]})")

    tp = time.time()
    serie = {a: sequenze_con_anomalia(til, raw8[i_prova], a, T, max_dt) for a in ANOMALIE}
    serie_cal = sequenze_con_anomalia(til, raw8[i_cal_mov], "nessuna", T, max_dt)
    m_pieni = np.ones((len(i_prova), T), np.float32)
    print(f"[DATI] anomalie inserite in {time.time() - tp:.0f} s")
    ris = {"file_soglie": files[:args.blocchi_soglie], "file_prova": files[args.blocchi_soglie:],
           "n_soglie": int(len(i_cal)), "n_prova": int(len(i_prova)), "n_normali": int(len(i_norm)),
           "inizio_anomalia": INIZIO, "campioni_K": args.campioni, "modelli": {}}

    for spec in args.modelli:
        cartella, pesi = spec.split(":")
        ck = CHECKPOINT_BASE / cartella
        if not (ck / "normalization_stats.json").exists():
            print(f"[SALTO] {spec}: checkpoint non trovato in {ck}")
            continue
        model, conf, stats = inf.carica_modello(str(ck), pesi)
        fo = list(conf["feature_order"])
        idx = [fo8.index(f) for f in fo]
        # soglie per cella dai blocchi di calibrazione
        x = inf.normalize_sequences(raw8[i_cal][..., idx], stats, fo)
        out = inf.punteggi_a_lotti(model, x, mask[i_cal], args.campioni, args.batch)
        v = mask[i_cal][:, 1:] > 0
        v[:, :inf.PASSI_RISCALDAMENTO] = False
        soglie = inf.calcola_soglie(out["elbo"][v], raw8[i_cal][:, 1:, fo8.index("Latitude")][v],
                                    raw8[i_cal][:, 1:, fo8.index("Longitude")][v])
        with open(out_dir / f"soglie_{cartella}_{pesi}.json", "w") as f:
            json.dump(soglie, f, indent=1)
        print(f"\n==================== {spec}: soglia globale {soglie['globale']:.2f}, "
              f"{len(soglie['celle'])} celle con soglia propria")

        S = {a: sospetti(inf, model, conf, stats, serie[a], m_pieni, soglie, fo8, args) for a in ANOMALIE}
        S_norm, s_norm, C_norm = sospetti(inf, model, conf, stats, raw8[i_norm], mask[i_norm], soglie, fo8, args)
        S_cal, s_cal, C_cal = sospetti(inf, model, conf, stats, serie_cal, np.ones((len(serie_cal), T), np.float32),
                            soglie, fo8, args)
        g_norm = {g: gruppi[g][i_norm] for g in ("lente", "movimento")}

        # epsilon: il piu' sensibile della griglia con al massimo 1% di falsi allarmi sulla calibrazione
        eps_scelto = min(EPSILON_GRIGLIA)
        for eps in sorted(EPSILON_GRIGLIA, reverse=True):
            if contrario_matrice(inf, C_cal, eps)[:, INIZIO:].any(1).mean() <= 0.01:
                eps_scelto = eps
                break

        r = {"soglia_globale": soglie["globale"], "celle": len(soglie["celle"]), "epsilon_scelto": eps_scelto,
             "quota_punti_sospetti": {}, "rilevate": {}, "falsi_allarmi_normali": {}}

        # punto estremo (F7b): soglia globale molto bassa dai punteggi di calibrazione
        p_cal = out["elbo"][v]
        t_estr = {f"{q:g}": float(np.quantile(p_cal, q)) for q in QUANTILI_ESTREMI}

        def estremi(Ss, t):
            """punti sospetti con punteggio sotto la soglia estrema t (warm-up gia' escluso in S)"""
            S_, s_ = Ss[:2]
            with np.errstate(invalid="ignore"):
                return S_ & (s_ < t)

        r["punto_estremo"] = {
            "soglie": t_estr,
            "rilevate": {a: {q: float(estremi(S[a], t)[:, INIZIO:].any(1).mean()) for q, t in t_estr.items()}
                         for a in ANOMALIE},
            "falsi_allarmi_calibrazione": {q: float(estremi((S_cal, s_cal), t).any(1).mean())
                                           for q, t in t_estr.items()},
            "falsi_allarmi_normali": {g: {q: float(estremi((S_norm[sel], s_norm[sel]), t).any(1).mean())
                                          for q, t in t_estr.items()} for g, sel in g_norm.items()}}
        # rilevamento completo come in rileva_anomalie_traccia: a contrario (epsilon scelto) oppure punto
        # estremo, per ogni quantile della griglia
        A = {a: contrario_matrice(inf, S[a][2], eps_scelto) > 0 for a in ANOMALIE}
        A_norm = contrario_matrice(inf, C_norm, eps_scelto) > 0
        A_cal = contrario_matrice(inf, C_cal, eps_scelto) > 0
        r["combinato"] = {"epsilon": eps_scelto, "per_quantile_estremo": {
            q: {"soglia_estrema": t,
                "rilevate": {a: float((A[a] | estremi(S[a], t))[:, INIZIO:].any(1).mean()) for a in ANOMALIE},
                "falsi_allarmi_calibrazione": float((A_cal | estremi((S_cal, s_cal), t)).any(1).mean()),
                "falsi_allarmi_normali": {g: float((A_norm[sel] | estremi((S_norm[sel], s_norm[sel]), t)).any(1).mean())
                                          for g, sel in g_norm.items()}}
            for q, t in t_estr.items()}}
        # rilevamento completo di oggi (rileva_anomalie_traccia): a contrario, oppure punto estremo che non arriva
        # dopo un buco nel segnale, oppure punto fuori rotta (punteggio a orizzonte, con il cancello sulla SOG)
        if getattr(inf, "ORIZZONTE_MINUTI", None) and all(k in fo for k in inf.FEATURE_ORIZZONTE):
            so = inf.soglia_orizzonte(model, conf, stats, x, mask[i_cal],
                                      traiettorie=args.orizzonte_traiettorie or inf.ORIZZONTE_TRAIETTORIE)
            F = {a: fuori_rotta(inf, model, conf, stats, serie[a], m_pieni, so, fo8) for a in ANOMALIE}
            F_norm = fuori_rotta(inf, model, conf, stats, raw8[i_norm], mask[i_norm], so, fo8)
            F_cal = fuori_rotta(inf, model, conf, stats, serie_cal, np.ones((len(serie_cal), T), np.float32), so, fo8)
            B = {a: buchi(inf, serie[a], fo8) for a in ANOMALIE}
            B_norm, B_cal = buchi(inf, raw8[i_norm], fo8), buchi(inf, serie_cal, fo8)

            def completo(A_, Ss, F_, B_, t):
                return A_ | (estremi(Ss, t) & ~B_) | F_

            r["orizzonte"] = dict(so, **{
                "punti_valutati": {a: float(F[a][1][:, INIZIO:].mean()) for a in ANOMALIE},
                "solo_fuori_rotta": {
                    "rilevate": {a: float(F[a][0][:, INIZIO:].any(1).mean()) for a in ANOMALIE},
                    "falsi_allarmi_calibrazione": float(F_cal[0].any(1).mean()),
                    "falsi_allarmi_normali": {g: float(F_norm[0][sel].any(1).mean()) for g, sel in g_norm.items()}},
                "per_quantile_estremo": {
                    q: {"rilevate": {a: float(completo(A[a], S[a], F[a][0], B[a], t)[:, INIZIO:].any(1).mean())
                                     for a in ANOMALIE},
                        "falsi_allarmi_calibrazione": float(completo(A_cal, (S_cal, s_cal), F_cal[0], B_cal, t)
                                                            .any(1).mean()),
                        "falsi_allarmi_normali": {
                            g: float(completo(A_norm[sel], (S_norm[sel], s_norm[sel]), F_norm[0][sel], B_norm[sel], t)
                                     .any(1).mean()) for g, sel in g_norm.items()},
                        "normali_con_estremi_dopo_un_buco": float((estremi((S_norm, s_norm), t) & B_norm)
                                                                  .any(1).mean())}
                    for q, t in t_estr.items()}})
        for a in ANOMALIE:
            r["quota_punti_sospetti"][a] = float(S[a][0][:, INIZIO:].mean())
            r["rilevate"][a] = {f"{eps:g}": float(contrario_matrice(inf, S[a][2], eps)[:, INIZIO:].any(1).mean())
                                for eps in EPSILON_GRIGLIA}
        for g, sel in g_norm.items():
            r["falsi_allarmi_normali"][g] = {
                "n": int(sel.sum()),
                "quota_punti_sospetti": float(S_norm[sel][:, inf.PASSI_RISCALDAMENTO + 1:].sum()
                                              / max(mask[i_norm][sel][:, inf.PASSI_RISCALDAMENTO + 1:].sum(), 1)),
                "sequenze_con_allarme": {f"{eps:g}": float(contrario_matrice(inf, C_norm[sel], eps).any(1).mean())
                                         for eps in EPSILON_GRIGLIA}}
        ris["modelli"][spec] = r

        print(f"quota di punti sospetti dal punto {INIZIO} (normale atteso circa 10%):")
        print("  " + "  ".join(f"{a} {r['quota_punti_sospetti'][a]:.1%}" for a in ANOMALIE))
        print(f"sequenze con un segmento anomalo dal punto {INIZIO} (per epsilon; 'nessuna' = falsi allarmi):")
        print(f"  {'anomalia':20s} " + " ".join(f"{eps:>8g}" for eps in EPSILON_GRIGLIA))
        for a in ANOMALIE:
            print(f"  {a:20s} " + " ".join(f"{r['rilevate'][a][f'{eps:g}']:8.1%}" for eps in EPSILON_GRIGLIA))
        for g, d in r["falsi_allarmi_normali"].items():
            print(f"  normali {g:12s} " + " ".join(f"{d['sequenze_con_allarme'][f'{eps:g}']:8.1%}"
                                                   for eps in EPSILON_GRIGLIA)
                  + f"   (n {d['n']}, intera sequenza, punti sospetti {d['quota_punti_sospetti']:.1%})")
        print(f"epsilon scelto sulla calibrazione (falsi allarmi <= 1%): {eps_scelto:g}")
        pe = r["punto_estremo"]
        print(f"punto estremo da solo (F7b): sequenze con almeno un punto sotto la soglia estrema, per quantile")
        print(f"  {'anomalia':20s} " + " ".join(f"{q:>8s}" for q in pe["soglie"])
              + "   soglie " + " ".join(f"{t:.1f}" for t in pe["soglie"].values()))
        for a in ANOMALIE:
            print(f"  {a:20s} " + " ".join(f"{pe['rilevate'][a][q]:8.1%}" for q in pe["soglie"]))
        for g, d in pe["falsi_allarmi_normali"].items():
            print(f"  normali {g:12s} " + " ".join(f"{d[q]:8.1%}" for q in pe["soglie"]))
        print(f"  calibrazione         " + " ".join(f"{pe['falsi_allarmi_calibrazione'][q]:8.1%}" for q in pe["soglie"]))
        c = r["combinato"]
        print(f"rilevamento completo: a contrario con epsilon {c['epsilon']:g} oppure punto estremo, per quantile")
        print(f"  {'anomalia':20s} " + " ".join(f"{q:>8s}" for q in c["per_quantile_estremo"]))
        for a in ANOMALIE:
            print(f"  {a:20s} " + " ".join(f"{d['rilevate'][a]:8.1%}" for d in c["per_quantile_estremo"].values()))
        for g in g_norm:
            print(f"  normali {g:12s} " + " ".join(f"{d['falsi_allarmi_normali'][g]:8.1%}"
                                                   for d in c["per_quantile_estremo"].values()))
        print(f"  calibrazione         " + " ".join(f"{d['falsi_allarmi_calibrazione']:8.1%}"
                                                   for d in c["per_quantile_estremo"].values()))
        if "orizzonte" in r:
            o = r["orizzonte"]
            sf = o["solo_fuori_rotta"]
            print(f"fuori rotta (orizzonte {o['minuti']} min = {o['passi']} passi, {o['traiettorie']} traiettorie, "
                  f"cancello SOG >= {o['sog_cancello']:g} nodi, soglia {o['soglia']:.2f} = quantile {o['quantile']:g} "
                  f"di {o['n_punti']} punti di calibrazione), da solo:")
            print("  " + "  ".join(f"{a} {sf['rilevate'][a]:.1%}" for a in ANOMALIE)
                  + "   | normali " + "  ".join(f"{g} {v:.1%}" for g, v in sf["falsi_allarmi_normali"].items())
                  + f"  calibrazione {sf['falsi_allarmi_calibrazione']:.1%}")
            print("  punti valutati dal punto {}: ".format(INIZIO)
                  + "  ".join(f"{a} {o['punti_valutati'][a]:.0%}" for a in ANOMALIE))
            print("rilevamento completo di oggi: a contrario oppure punto estremo (non dopo un buco nel segnale) "
                  "oppure fuori rotta, per quantile")
            pq = o["per_quantile_estremo"]
            print(f"  {'anomalia':20s} " + " ".join(f"{q:>8s}" for q in pq))
            for a in ANOMALIE:
                print(f"  {a:20s} " + " ".join(f"{d['rilevate'][a]:8.1%}" for d in pq.values()))
            for g in g_norm:
                print(f"  normali {g:12s} " + " ".join(f"{d['falsi_allarmi_normali'][g]:8.1%}" for d in pq.values()))
            print(f"  calibrazione         " + " ".join(f"{d['falsi_allarmi_calibrazione']:8.1%}" for d in pq.values()))
            print(f"  estremi dopo un buco " + " ".join(f"{d['normali_con_estremi_dopo_un_buco']:8.1%}"
                                                      for d in pq.values()) + "   (normali, non contati)")

    ris["secondi"] = round(time.time() - t0, 1)
    with open(out_dir / "test_anomalie.json", "w") as f:
        json.dump(ris, f, indent=2, ensure_ascii=False)
    print(f"\n[FATTO] {ris['secondi']} s — risultati in {out_dir / 'test_anomalie.json'}")


if __name__ == "__main__":
    main()
