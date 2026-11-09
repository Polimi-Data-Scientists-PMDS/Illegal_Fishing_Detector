"""Falsi allarmi e anomalie perse dal rilevatore della v9c 36, per tipo di nave (misura 3).

Stesso rilevatore e stessi punteggi del resoconto (§10.11–10.12): "buchi a parte + orizzonte"
(orizzonte 30 min, cancello SOG >= 2 nodi, soglia al quantile 5e-4), semi 0–3, come in
storico_8_9_novembre/buchi.py. I punteggi sono quelli salvati da rilevatore_fuso.py --calcola.
Ogni sequenza del test ha la sua nave (sequenze_mmsi_test.npz, stesso ordine di sequenze_grezze)
e quindi il tipo (navi.csv).

  python esperimenti/falsi_per_tipo.py [--dati CARTELLA_CON_I_PUNTEGGI] [--modello 300s_v9c_36_best]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUI = Path(__file__).resolve().parent
REPO = QUI.parent
sys.path.insert(0, str(QUI / "storico_8_9_novembre"))
sys.path.insert(0, str(QUI))
import rilevatore_fuso as rf  # noqa: E402
from sequenze_extra import CATEGORIA_DI, CATEGORIE  # noqa: E402

EXTRA = REPO / "dataset_dnmk" / "dataset_pulito" / "300s_extra"
DATI = Path.home() / "codici" / "MARCS_lavoro_autonomo_scratchpad" / "rilevatore_dati"
inf, ta = rf.inf, rf.ta
fo = rf.til.FEATURE_ORDER
AN = ["salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]
INI = rf.INIZIO
BUCO = 900.0


def rileva_orizzonte(z, g=2, q=5e-4):
    """Come conferma_cancello.rileva (copiato: quel file esegue codice quando si importa)."""
    H = int(z["H"])
    G = lambda n: np.pad(z[f"sog_{n}"][:, :-H] >= g, ((0, 0), (H, 0)))
    v = np.isfinite(z["P_cal"]) & G("cal")
    t = np.quantile(z["P_cal"][v], q)
    out = {}
    for n in list(ta.ANOMALIE) + ["norm", "calm"]:
        with np.errstate(invalid="ignore"):
            out[n] = (np.isfinite(z[f"P_{n}"]) & (z[f"P_{n}"] < t) & G(n)) | z[f"A_{n}"]
    return out


def allarmi(z, d):
    """'buchi a parte + orizzonte' di buchi.py, per le anomalie e per le sequenze normali."""
    dt = {an: d.serie[an][..., fo.index("delta_t")] for an in ta.ANOMALIE}
    dt["norm"] = d.raw8[d.i_norm][..., fo.index("delta_t")]
    eps, t_estr = float(z["epsilon"]), float(z["t_estr"])
    Ao = rileva_orizzonte(z)
    out = {}
    for n in AN + ["norm"]:
        S, s, so = z[f"S_{n}"], z[f"s_{n}"], z[f"sog_{n}"]
        prima = np.concatenate([so[:, :1], so[:, :-1]], 1)
        C = S & ~((so < inf.SOG_FERMO_CONTRARIO) & (prima < inf.SOG_FERMO_CONTRARIO))
        with np.errstate(invalid="ignore"):
            E = S & (s < t_estr)
        contr = ta.contrario_matrice(inf, C, eps) > 0
        oggi_b = contr | (E & (dt[n] <= BUCO))
        out[n] = oggi_b | (Ao[n] & ~z[f"A_{n}"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dati", default=str(DATI))
    ap.add_argument("--modello", default="300s_v9c_36_best")
    a = ap.parse_args()
    dati = Path(a.dati)
    zt = np.load(EXTRA / "sequenze_mmsi_test.npz")
    navi = pd.read_csv(EXTRA / "navi.csv").set_index("MMSI")
    tipo = navi["tipo"].reindex(zt["mmsi"])
    cat_test = np.array([CATEGORIE.index(CATEGORIA_DI.get(t, "altro")) if isinstance(t, str) else 0 for t in tipo],
                        np.int8)
    lun_test = navi["lunghezza"].reindex(zt["mmsi"]).to_numpy(np.float32)
    righe = {"falsi_mov": [], "falsi_lente": [], "punti_falsi_mov": [], "presa": {an: [] for an in AN}}
    cat_norm_tutti, cat_prova_tutti, mov_tutti, lente_tutti = [], [], [], []
    lun_norm_tutti, lun_prova_tutti = [], []
    for seme in (0, 1, 2, 3):
        d = rf.prepara(seed=seme)
        assert len(d.raw8) == len(cat_test), (len(d.raw8), len(cat_test))
        z = np.load(dati / (a.modello + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
        A = allarmi(z, d)
        mov, lente = z["mov"], z["lente"]
        assert np.array_equal(mov, d.gruppi["movimento"][d.i_norm])
        cn, cp = cat_test[d.i_norm], cat_test[d.i_prova]
        cat_norm_tutti.append(cn)
        cat_prova_tutti.append(cp)
        lun_norm_tutti.append(lun_test[d.i_norm])
        lun_prova_tutti.append(lun_test[d.i_prova])
        mov_tutti.append(mov)
        lente_tutti.append(lente)
        righe["falsi_mov"].append(A["norm"].any(1))
        for an in AN:
            righe["presa"][an].append(A[an][:, INI:].any(1))
        print(f"seme {seme}: {len(cn)} normali ({mov.sum()} in movimento), {len(cp)} con anomalia; "
              f"falsi in movimento {A['norm'][mov].any(1).mean():.1%}", flush=True)
    cn, cp = np.concatenate(cat_norm_tutti), np.concatenate(cat_prova_tutti)
    mov, lente = np.concatenate(mov_tutti), np.concatenate(lente_tutti)
    falso = np.concatenate(righe["falsi_mov"])
    presa = {an: np.concatenate(v) for an, v in righe["presa"].items()}

    ris = {"modello": a.modello, "semi": 4, "per_categoria": {}}
    print(f"\n{'categoria':12s} {'normali mov':>11s} {'falsi mov':>9s} {'normali lente':>13s} {'falsi lente':>11s} | "
          f"{'con anomalia':>12s} " + " ".join(f"{x[:9]:>9s}" for x in AN), flush=True)

    def riga(nome, sel_n, sel_p):
        nm, nl, n_p = int((sel_n & mov).sum()), int((sel_n & lente).sum()), int(sel_p.sum())
        r = {"normali_movimento": nm, "falsi_movimento": float(falso[sel_n & mov].mean()) if nm else None,
             "falsi_movimento_n": int(falso[sel_n & mov].sum()),
             "normali_lente": nl, "falsi_lente": float(falso[sel_n & lente].mean()) if nl else None,
             "con_anomalia": n_p, "prese": {an: float(presa[an][sel_p].mean()) if n_p else None for an in AN}}
        f = lambda x: "    -" if x is None else f"{x:5.1%}"
        print(f"{nome:12s} {nm:11d} {f(r['falsi_movimento']):>9s} {nl:13d} {f(r['falsi_lente']):>11s} | {n_p:12d} "
              + " ".join(f"{f(r['prese'][an]):>9s}" for an in AN), flush=True)
        return r

    ris["tutte"] = riga("tutte", np.ones(len(cn), bool), np.ones(len(cp), bool))
    for c, nome in enumerate(CATEGORIE):
        ris["per_categoria"][nome] = riga(nome, cn == c, cp == c)
    # anche per lunghezza (le navi senza lunghezza a parte)
    ln, lp = np.concatenate(lun_norm_tutti), np.concatenate(lun_prova_tutti)
    ris["per_lunghezza"] = {}
    print("\nper lunghezza:", flush=True)
    for nome, a_, b_ in (("< 30 m", 0, 30), ("30-120 m", 30, 120), (">= 120 m", 120, 1e9)):
        with np.errstate(invalid="ignore"):
            ris["per_lunghezza"][nome] = riga(nome, (ln >= a_) & (ln < b_), (lp >= a_) & (lp < b_))
    ris["per_lunghezza"]["non nota"] = riga("non nota", ~np.isfinite(ln), ~np.isfinite(lp))
    altri = "" if dati.resolve() == DATI.resolve() else f"_{dati.name}"     # punteggi da un'altra cartella
    out = QUI / "risultati" / f"falsi_per_tipo_{a.modello}{altri}.json"
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"\n-> {out}", flush=True)


if __name__ == "__main__":
    main()
