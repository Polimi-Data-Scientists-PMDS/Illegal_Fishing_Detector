"""Soglie dell'orizzonte per tipo di nave, senza riallenare niente (dopo la misura 3, falsi_per_tipo.py).

Oggi la soglia del punteggio a orizzonte e' una sola: il quantile 5e-4 dei punti di calibrazione
che passano il cancello (SOG >= 2 alla partenza). Qui la soglia si calcola per gruppo di navi, con
i punti di calibrazione di quel gruppo, cosi' ogni gruppo ha la stessa quota di punti "strani":
dove le navi sono prevedibili (merci, cisterne) la soglia sale, dove no (pesca, servizio) scende.
Il rilevamento di oggi (ELBO) e i buchi a parte restano come sono.

  python esperimenti/soglie_per_tipo.py [--dati CARTELLA] [--modello 300s_v9c_36_best]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

QUI = Path(__file__).resolve().parent
sys.path.insert(0, str(QUI))
import falsi_per_tipo as ft  # noqa: E402

rf, ta, AN, INI = ft.rf, ft.ta, ft.AN, ft.INI
GRUPPI = {"altre": [0, 5, 6, 7], "pesca": [1], "merci e cisterne": [2, 3], "passeggeri": [4]}


def orizzonte(z, soglia_di, H, g=2):
    """Come falsi_per_tipo.rileva_orizzonte, con la soglia per sequenza (soglia_di[n]: (N,))."""
    G = lambda n: np.pad(z[f"sog_{n}"][:, :-H] >= g, ((0, 0), (H, 0)))
    out = {}
    for n in AN + ["norm"]:
        with np.errstate(invalid="ignore"):
            out[n] = (np.isfinite(z[f"P_{n}"]) & (z[f"P_{n}"] < soglia_di[n][:, None]) & G(n)) | z[f"A_{n}"]
    return out


def allarmi(z, d, Ao):
    """falsi_per_tipo.allarmi con l'orizzonte gia' calcolato."""
    fo = ft.fo
    dt = {an: d.serie[an][..., fo.index("delta_t")] for an in AN}
    dt["norm"] = d.raw8[d.i_norm][..., fo.index("delta_t")]
    eps, t_estr = float(z["epsilon"]), float(z["t_estr"])
    out = {}
    for n in AN + ["norm"]:
        S, s, so = z[f"S_{n}"], z[f"s_{n}"], z[f"sog_{n}"]
        prima = np.concatenate([so[:, :1], so[:, :-1]], 1)
        C = S & ~((so < ft.inf.SOG_FERMO_CONTRARIO) & (prima < ft.inf.SOG_FERMO_CONTRARIO))
        with np.errstate(invalid="ignore"):
            E = S & (s < t_estr)
        contr = ta.contrario_matrice(ft.inf, C, eps) > 0
        out[n] = contr | (E & (dt[n] <= ft.BUCO)) | (Ao[n] & ~z[f"A_{n}"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dati", default=str(ft.DATI))
    ap.add_argument("--modello", default="300s_v9c_36_best")
    a = ap.parse_args()
    zt = np.load(ft.EXTRA / "sequenze_mmsi_test.npz")
    navi = pd.read_csv(ft.EXTRA / "navi.csv").set_index("MMSI")
    tipo = navi["tipo"].reindex(zt["mmsi"])
    cat = np.array([ft.CATEGORIE.index(ft.CATEGORIA_DI.get(t, "altro")) if isinstance(t, str) else 0 for t in tipo])
    gruppo = np.zeros(len(cat), int)
    for k, (nome, cc) in enumerate(GRUPPI.items()):
        gruppo[np.isin(cat, cc)] = k
    varianti = {"una soglia (oggi)": None, "per gruppo, stesso q": "stesso"}
    qs = (5e-4, 7e-4, 1e-3)
    acc = {}
    for seme in (0, 1, 2, 3):
        d = rf.prepara(seed=seme)
        z = np.load(Path(a.dati) / (a.modello + ("" if seme == 0 else f"_seme{seme}") + ".npz"))
        H = int(z["H"])
        Gc = np.pad(z["sog_cal"][:, :-H] >= 2, ((0, 0), (H, 0)))
        v = np.isfinite(z["P_cal"]) & Gc
        g_cal, g_norm, g_prova = gruppo[d.i_cal], gruppo[d.i_norm], gruppo[d.i_prova]
        mov = z["mov"]
        for q in qs:
            for nome, tipo_v in varianti.items():
                if tipo_v is None:
                    t = np.quantile(z["P_cal"][v], q)
                    sd = {n: np.full(len(z[f"P_{n}"]), t) for n in AN + ["norm"]}
                else:
                    tg = np.array([np.quantile(z["P_cal"][v & (g_cal == k)[:, None]], q) for k in range(len(GRUPPI))])
                    sd = {n: tg[g_prova] for n in AN}
                    sd["norm"] = tg[g_norm]
                A = allarmi(z, d, orizzonte(z, sd, H))
                r = acc.setdefault((q, nome), {"falso": [], "gn": [], "presa": {an: [] for an in AN}, "gp": []})
                r["falso"].append(A["norm"][mov].any(1))
                r["gn"].append(g_norm[mov])
                r["gp"].append(g_prova)
                for an in AN:
                    r["presa"][an].append(A[an][:, INI:].any(1))
        print(f"seme {seme} fatto", flush=True)
    ris = {}
    nomi_g = list(GRUPPI)
    print(f"\n{'variante':34s} {'gruppo':17s} {'falsi mov':>9s} | " + " ".join(f"{x[:9]:>9s}" for x in AN), flush=True)
    for (q, nome), r in acc.items():
        f, gn, gp = np.concatenate(r["falso"]), np.concatenate(r["gn"]), np.concatenate(r["gp"])
        pr = {an: np.concatenate(v) for an, v in r["presa"].items()}
        chiave = f"q {q:g}, {nome}"
        ris[chiave] = {}
        for k, gnome in [(-1, "tutte")] + list(enumerate(nomi_g)):
            sn = np.ones(len(gn), bool) if k < 0 else gn == k
            sp = np.ones(len(gp), bool) if k < 0 else gp == k
            q_ = {"falsi_movimento": float(f[sn].mean()), **{an: float(pr[an][sp].mean()) for an in AN}}
            ris[chiave][gnome] = q_
            print(f"{chiave:34s} {gnome:17s} {q_['falsi_movimento']:8.1%} | "
                  + " ".join(f"{q_[an]:9.1%}" for an in AN), flush=True)
        print(flush=True)
    out = QUI / "risultati" / f"soglie_per_tipo_{a.modello}.json"
    out.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
    print(f"-> {out}", flush=True)


if __name__ == "__main__":
    main()
