"""Perche' con la finestra scorrevole i giri lenti si trovano meno?

Stessi 300 tratti di 96 punti di valutazione/confronto_finestre.py (seme 0), modello v3
migliore. I punteggi si calcolano una volta per modo (consecutive, scorrevole) con
inferenza_locale.rileva_anomalie_traccia; poi sospetti, punti estremi e a contrario si
rifanno qui con l'una o l'altra mappa di soglie (stessa logica di rileva_anomalie_traccia:
un controllo verifica che con le soglie del proprio modo il risultato sia identico).

Sospetto 1 (soglie): le soglie scorrevoli vengono da un punto per finestra (meno celle,
piu' punti con la soglia globale). Prova: incrocio punteggi x soglie (2 x 2).
Sospetto 2 (abitudine): con 31 punti di giri nella storia il modello prevede bene il
giro successivo. Prova: quota di sospetti e calo del punteggio rispetto alla stessa
traccia senza anomalia, punto per punto dall'inizio dei giri.
In piu': quota di sospetti per posizione nella finestra sui tratti normali (le soglie
consecutive mettono insieme punti con poca e tanta storia).
Non scrive niente nel repository.
"""

import json
import pickle
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import confronto_finestre as cf  # noqa: E402
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, sequenze_grezze  # noqa: E402
from test_anomalie import inserisci  # noqa: E402
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402

MODI = {"consecutive": False, "scorrevole": True}
PROVE = [("nessuna", None), ("giri_lenti", 32), ("giri_lenti", 48), ("salto", 48)]
SEED, K = 0, 16
QUI = Path(__file__).parent


def anomalie(o, soglie, max_dt):
    """sospetto / estremo / contrario / anomalia di rileva_anomalie_traccia, con altre soglie."""
    salto = o["salto_impossibile"].to_numpy(bool)
    d = o[~salto]
    punt = d["punteggio"].to_numpy(float)
    st = d["storia"].to_numpy(int)
    valutato = (d["esito_finestra"] == "ok").to_numpy()
    soglia = np.where(valutato, inf.soglia_per_punti(soglie, d["Latitude"].to_numpy(), d["Longitude"].to_numpy()),
                      np.nan)
    with np.errstate(invalid="ignore"):
        sosp = valutato & np.isfinite(punt) & (punt < soglia) & (st > inf.PASSI_RISCALDAMENTO)
        estr = sosp & (punt < soglie["estrema"])
    n = len(d)
    contr = np.zeros(n, bool)
    buchi = d["Timestamp"].diff().dt.total_seconds().to_numpy()
    tagli = [0] + np.flatnonzero(buchi > max_dt).tolist() + [n]
    for a, b in zip(tagli[:-1], tagli[1:]):
        if sosp[a:b].any():
            contr[a:b] = inf.contrario_detection(sosp[a:b].astype(int)) > 0
    out = {}
    for nome, v in (("sospetto", sosp), ("estremo", estr), ("contrario", contr)):
        w = np.zeros(len(o), bool)
        w[~salto] = v
        out[nome] = w
    out["anomalia"] = salto | out["estremo"] | out["contrario"]
    s = np.full(len(o), np.nan)
    s[~salto] = soglia
    out["soglia"] = s
    return out


def main():
    t0 = time.time()
    til.tf.random.set_seed(SEED)
    rng = np.random.default_rng(SEED)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, REPO / "valutazione" / "risultati" / "300s", T, max_dt)
    mask = mask.astype(np.float32)
    cal = (blocco < 4) & ~gruppi_sequenze(til, raw8, mask)["ormeggiate"]
    tratti = cf.tratti_di_prova(til, files[4:], 300, rng)
    L = cf.LUNGHEZZA
    print(f"{len(tratti)} tratti di {L} punti; soglie da {int(cal.sum())} finestre", flush=True)

    model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / "300s_v3"), "best")
    fo = list(conf["feature_order"])
    x_cal = inf.normalize_sequences(raw8[cal][..., [fo8.index(f) for f in fo]], stats, fo)
    soglie = {}
    with tempfile.TemporaryDirectory() as tmp:
        npz = Path(tmp) / "cal.npz"
        np.savez(npz, x=x_cal, mask=mask[cal])
        for modo, sc in MODI.items():
            ts = time.time()
            soglie[modo] = inf.soglie_da_validazione(model, conf, stats, str(npz), campioni=K, seed=SEED,
                                                     scorrevole=sc)
            s = soglie[modo]
            print(f"soglie {modo}: {s['n_punti']} punti, {len(s['celle'])} celle, globale {s['globale']:.2f}, "
                  f"estrema {s['estrema']:.2f} ({time.time() - ts:.0f} s)", flush=True)
    (QUI / "indaga_giri_soglie.json").write_text(json.dumps(soglie))

    uscite = {m: {} for m in MODI}
    for modo, sc in MODI.items():
        ts = time.time()
        for tipo, i0 in PROVE:
            uscite[modo][(tipo, i0)] = [
                inf.rileva_anomalie_traccia(inserisci(t, tipo, i0 or 16), model, conf, stats, soglie[modo],
                                            campioni=K, scorrevole=sc) for t in tratti]
        print(f"punteggi {modo}: {time.time() - ts:.0f} s", flush=True)
    with open(QUI / "indaga_giri_uscite.pkl", "wb") as f:
        pickle.dump({"uscite": uscite, "soglie": soglie}, f)

    # controllo: con le soglie del proprio modo si rifa' esattamente rileva_anomalie_traccia
    diversi = sum(int((anomalie(o, soglie[m], max_dt)["anomalia"] != o["anomalia"].to_numpy()).sum())
                  for m in MODI for lista in uscite[m].values() for o in lista)
    print(f"controllo ricalcolo: {diversi} punti diversi da rileva_anomalie_traccia (deve essere 0)")
    ris = {"controllo_punti_diversi": diversi, "n_tratti": len(tratti),
           "soglie": {m: {k: soglie[m][k] for k in ("n_punti", "globale", "estrema")} | {"celle": len(soglie[m]["celle"])}
                      for m in MODI}}

    # --- A: incrocio punteggi x soglie
    print("\nA) tratti con un'anomalia dall'inizio in poi ('nessuna' = falsi allarmi su tutto il tratto)")
    print("   [di cui trovati dall'a contrario / solo dal punto estremo]")
    combi = [(pm, sm) for pm in MODI for sm in MODI]
    print(f"   {'prova':16s}" + "".join(f"  punteggi {pm[:5]}/soglie {sm[:5]}".rjust(34) for pm, sm in combi))
    ris["incrocio"] = {}
    for tipo, i0 in PROVE:
        chiave = tipo if i0 is None else f"{tipo}@{i0}"
        celle = []
        for pm, sm in combi:
            tr, co, es = [], [], []
            for o in uscite[pm][(tipo, i0)]:
                a = anomalie(o, soglie[sm], max_dt)
                da = 0 if i0 is None else i0
                tr.append(a["anomalia"][da:].any())
                co.append(a["contrario"][da:].any())
                es.append(a["estremo"][da:].any() and not a["contrario"][da:].any())
            r = {"trovate": float(np.mean(tr)), "contrario": float(np.mean(co)), "solo_estremo": float(np.mean(es))}
            ris["incrocio"].setdefault(chiave, {})[f"{pm}|{sm}"] = r
            celle.append(f"{r['trovate']:.1%} [{r['contrario']:.0%}/{r['solo_estremo']:.0%}]")
        print(f"   {chiave:16s}" + "".join(c.rjust(34) for c in celle))

    # --- B: soglie applicate ai punti dei giri
    print("\nB) soglie applicate ai punti dopo l'inizio dei giri (giri_lenti@32)")
    ris["soglie_ai_giri"] = {}
    for sm in MODI:
        th, glob = [], []
        for o in uscite["scorrevole"][("giri_lenti", 32)]:
            a = anomalie(o, soglie[sm], max_dt)
            th.append(a["soglia"][32:])
            glob.append(np.isclose(a["soglia"][32:], soglie[sm]["globale"]))
        th, glob = np.concatenate(th), np.concatenate(glob)
        r = {"soglia_mediana": float(np.nanmedian(th)), "quota_con_soglia_globale": float(np.mean(glob))}
        ris["soglie_ai_giri"][sm] = r
        print(f"   soglie {sm:12s}: soglia mediana {r['soglia_mediana']:.2f}, "
              f"punti con la soglia globale {r['quota_con_soglia_globale']:.0%}")

    # --- C: punto per punto dall'inizio dei giri
    def curva(pm, sm, tipo, i0):
        S, D, P = [], [], []
        for o, on in zip(uscite[pm][(tipo, i0)], uscite[pm][("nessuna", None)]):
            if len(o) != L or len(on) != L:
                continue
            S.append(anomalie(o, soglie[sm], max_dt)["sospetto"][i0:])
            p, pn = o["punteggio"].to_numpy(float)[i0:], on["punteggio"].to_numpy(float)[i0:]
            P.append(p)
            D.append(pn - p)
        S, D, P = np.array(S, float), np.array(D), np.array(P)
        return {"n": len(S), "sospetti": S.mean(0).tolist(), "calo_mediano": np.nanmedian(D, 0).tolist(),
                "punteggio_mediano": np.nanmedian(P, 0).tolist()}

    print("\n   a contrario (epsilon 1e-9, p 0.1): sospetti minimi in un tratto di n punti: " + ", ".join(
        f"{ns}->{next(k for k in range(1, ns + 1) if inf.NFA(ns, k, inf.QUANTILE_SOSPETTO) < inf.CONTRARIO_EPSILON)}"
        for ns in (12, 16, 20, 24)))
    ris["curve"] = {}
    for tipo, i0 in (("giri_lenti", 32), ("giri_lenti", 48)):
        cv = {f"{pm}|{sm}": curva(pm, sm, tipo, i0) for pm, sm in
              (("consecutive", "consecutive"), ("scorrevole", "scorrevole"), ("scorrevole", "consecutive"))}
        ris["curve"][f"{tipo}@{i0}"] = cv
        print(f"\nC) {tipo}@{i0}: k = punti dall'inizio dei giri (con le consecutive la finestra riparte al "
              f"punto 64, k = {64 - i0})")
        print(f"   {'k':>7s} | {'consec.: sospetti  calo':>24s} | {'scorrev.: sospetti  calo':>25s} | "
              f"{'scorrev. con soglie consec.':>27s}")
        n = L - i0
        for b in range(0, n, 4):
            sl = slice(b, min(b + 4, n))
            c1, c2, c3 = cv["consecutive|consecutive"], cv["scorrevole|scorrevole"], cv["scorrevole|consecutive"]
            f = lambda c, k: float(np.mean(c[k][sl]))
            print(f"   {b:3d}-{min(b + 3, n - 1):<3d} | {f(c1, 'sospetti'):17.0%} {f(c1, 'calo_mediano'):6.1f} | "
                  f"{f(c2, 'sospetti'):18.0%} {f(c2, 'calo_mediano'):6.1f} | {f(c3, 'sospetti'):27.0%}")

    # --- D: tratti normali, quota di sospetti per posizione nella finestra
    print("\nD) tratti normali: quota di punti sospetti per punti di storia (ogni modo con le sue soglie)")
    ris["normali_per_storia"] = {}
    for m in MODI:
        st_all, so_all = [], []
        for o in uscite[m][("nessuna", None)]:
            a = anomalie(o, soglie[m], max_dt)
            ok = (o["esito_finestra"] == "ok").to_numpy() & (o["storia"].to_numpy() > inf.PASSI_RISCALDAMENTO)
            st_all.append(o["storia"].to_numpy()[ok])
            so_all.append(a["sospetto"][ok])
        st_all, so_all = np.concatenate(st_all), np.concatenate(so_all)
        gruppi = [(4, 7), (8, 15), (16, 23), (24, 31)]
        r = {f"{a}-{b}": float(so_all[(st_all >= a) & (st_all <= b)].mean()) if ((st_all >= a) & (st_all <= b)).any()
             else None for a, b in gruppi}
        r["tutti"] = float(so_all.mean())
        ris["normali_per_storia"][m] = r
        print(f"   {m:12s}: " + ", ".join(f"storia {k}: {v:.1%}" if v is not None else f"storia {k}: -"
                                         for k, v in r.items()))

    ris["secondi"] = round(time.time() - t0, 1)
    (QUI / "indaga_giri.json").write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"\nfatto in {ris['secondi']} s; risultati in {QUI / 'indaga_giri.json'}")


if __name__ == "__main__":
    main()
