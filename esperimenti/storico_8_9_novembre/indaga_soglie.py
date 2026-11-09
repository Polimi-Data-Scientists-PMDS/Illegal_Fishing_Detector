"""Correzione a): soglie per la finestra scorrevole fatte con tutti i punti che hanno almeno
H punti di storia nelle finestre di validazione (invece del solo ultimo punto delle finestre
piene). Si confrontano, sugli stessi 300 tratti di confronto_finestre.py e coi punteggi
della finestra scorrevole:
  - scorrevole attuale (solo l'ultimo punto delle finestre piene);
  - storia >= 8, >= 16, >= 24;
  - b) le soglie delle consecutive;
e come riferimento le finestre consecutive con le loro soglie.
Usa i punteggi salvati da indaga_giri.py (nessuna, giri_lenti@32/48, salto@48) e calcola
quelli delle altre prove (salto@32, velocita_incoerente, deviazione_90).
Sospetti / estremi / a contrario rifatti con indaga_giri.anomalie (controllo: 0 differenze).
Non scrive niente nel repository.
"""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import indaga_giri as ig  # noqa: E402  (mette anche i percorsi del repository)
from indaga_giri import REPO, cf, inf, til, inserisci  # noqa: E402
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, sequenze_grezze  # noqa: E402

STORIE = [8, 16, 24]
TUTTE = [("nessuna", None)] + [(t, i0) for t in cf.TIPI for i0 in cf.INIZI]


def main():
    t0 = time.time()
    til.tf.random.set_seed(ig.SEED)
    rng = np.random.default_rng(ig.SEED)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    with open(QUI / "indaga_giri_uscite.pkl", "rb") as f:
        salvato = pickle.load(f)
    uscite, soglie = salvato["uscite"], dict(salvato["soglie"])

    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, REPO / "valutazione" / "risultati" / "300s", T, max_dt)
    mask = mask.astype(np.float32)
    cal = (blocco < 4) & ~gruppi_sequenze(til, raw8, mask)["ormeggiate"]
    tratti = cf.tratti_di_prova(til, files[4:], 300, rng)
    uguali = all(np.allclose(t["Latitude"].to_numpy(), o["Latitude"].to_numpy())
                 for t, o in zip(tratti, uscite["consecutive"][("nessuna", None)]))
    print(f"{len(tratti)} tratti, uguali a quelli salvati: {uguali}", flush=True)
    assert uguali

    model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / "300s_v3"), "best")
    fo = list(conf["feature_order"])

    # punteggi delle prove che mancano
    ts = time.time()
    for modo, sc in ig.MODI.items():
        for tipo, i0 in TUTTE:
            if (tipo, i0) not in uscite[modo]:
                uscite[modo][(tipo, i0)] = [
                    inf.rileva_anomalie_traccia(inserisci(t, tipo, i0 or 16), model, conf, stats, soglie[modo],
                                                campioni=ig.K, scorrevole=sc) for t in tratti]
    print(f"punteggi delle altre prove: {time.time() - ts:.0f} s", flush=True)
    diversi = sum(int((ig.anomalie(o, soglie[m], max_dt)["anomalia"] != o["anomalia"].to_numpy()).sum())
                  for m in ig.MODI for lista in uscite[m].values() for o in lista)
    print(f"controllo ricalcolo: {diversi} punti diversi (deve essere 0)", flush=True)

    # soglie nuove: tutti i punti con storia >= H nelle finestre di validazione
    ts = time.time()
    x_cal = inf.normalize_sequences(raw8[cal][..., [fo8.index(f) for f in fo]], stats, fo)
    out = inf.punteggi_a_lotti(model, x_cal, mask[cal], ig.K)
    lat, lon = raw8[cal][:, 1:, fo8.index("Latitude")], raw8[cal][:, 1:, fo8.index("Longitude")]
    pos = np.arange(1, T)[None, :]                       # posizione nella finestra = punti di storia
    valido = mask[cal][:, 1:] > 0
    for H in STORIE:
        v = valido & (pos >= H)
        soglie[f"storia>={H}"] = inf.calcola_soglie(out["elbo"][v], lat[v], lon[v])
    print(f"soglie nuove: {time.time() - ts:.0f} s", flush=True)

    varianti = ["scorrevole"] + [f"storia>={H}" for H in STORIE] + ["consecutive"]
    print("\nmappe di soglie:")
    for s in varianti:
        d = soglie[s]
        print(f"  {s:12s}: {d['n_punti']:8d} punti, {len(d['celle']):5d} celle, globale {d['globale']:.2f}, "
              f"estrema {d['estrema']:.2f}")

    # valutazione
    colonne = [("consecutive", "consecutive")] + [("scorrevole", s) for s in varianti]
    nomi = ["CONSEC. (rif.)"] + [f"scorr+{s}" if s != "scorrevole" else "scorr. attuale" for s in varianti]
    nomi[-1] = "scorr+b) consec."
    ris = {"controllo": diversi, "soglie": {s: {"n_punti": soglie[s]["n_punti"], "celle": len(soglie[s]["celle"]),
                                                "globale": soglie[s]["globale"], "estrema": soglie[s]["estrema"]}
                                            for s in varianti}, "prove": {}}
    print("\ntratti con un'anomalia dall'inizio in poi ('nessuna' = falsi allarmi su tutto il tratto)")
    print(f"  {'prova':24s}" + "".join(f"{n:>17s}" for n in nomi))
    for tipo, i0 in TUTTE:
        chiave = tipo if i0 is None else f"{tipo}@{i0}"
        riga = []
        for (pm, sm), n in zip(colonne, nomi):
            da = 0 if i0 is None else i0
            v = float(np.mean([ig.anomalie(o, soglie[sm], max_dt)["anomalia"][da:].any()
                               for o in uscite[pm][(tipo, i0)]]))
            ris["prove"].setdefault(chiave, {})[n] = v
            riga.append(v)
        print(f"  {chiave:24s}" + "".join(f"{v:17.1%}" for v in riga))

    # punti sospetti sui tratti normali e soglia globale sui giri
    righe = {"sospetti sui normali": [], "  con storia >= 24": [], "giri@32 con soglia globale": []}
    for (pm, sm) in colonne:
        so, so24 = [], []
        for o in uscite[pm][("nessuna", None)]:
            a = ig.anomalie(o, soglie[sm], max_dt)
            st = o["storia"].to_numpy()
            ok = (o["esito_finestra"] == "ok").to_numpy() & (st > inf.PASSI_RISCALDAMENTO)
            so.append(a["sospetto"][ok])
            so24.append(a["sospetto"][ok & (st >= 24)])
        gl = [np.isclose(ig.anomalie(o, soglie[sm], max_dt)["soglia"][32:], soglie[sm]["globale"])
              for o in uscite[pm][("giri_lenti", 32)]]
        righe["sospetti sui normali"].append(float(np.concatenate(so).mean()))
        righe["  con storia >= 24"].append(float(np.concatenate(so24).mean()))
        righe["giri@32 con soglia globale"].append(float(np.concatenate(gl).mean()))
    print()
    for k, vals in righe.items():
        print(f"  {k:24s}" + "".join(f"{v:17.1%}" for v in vals))
        ris[k.strip()] = dict(zip(nomi, vals))

    ris["secondi"] = round(time.time() - t0, 1)
    (QUI / "indaga_soglie.json").write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    with open(QUI / "indaga_giri_uscite.pkl", "wb") as f:
        pickle.dump({"uscite": uscite, "soglie": soglie}, f)
    print(f"\nfatto in {ris['secondi']} s; risultati in {QUI / 'indaga_soglie.json'}")


if __name__ == "__main__":
    main()
