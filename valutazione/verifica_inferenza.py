"""MARCS — verifica dell'inferenza: confronto fra modelli (v1, v2, v3) sulle stesse sequenze.

Usa le funzioni di training/solo_training_locale (train_in_locale.py per i dati,
inferenza_locale.py per modello e previsioni) e misura, su sequenze di validazione
(navi mai viste in training), per ogni modello:

  1. loss (ricostruzione + KL) per gruppo di sequenze;
  2. tre punteggi per passo (piu' alto = piu' normale):
       - post  : log p(x_t | z dal posterior)       -> ha gia' visto il punto
       - elbo  : post - KL                           -> come GeoTrackNet, usato per le anomalie
       - prior : log media_k p(x_t | z_k dal prior)   -> previsione vera, prima di vedere il punto
  3. errore in km sul punto successivo: previsione dal prior contro due regole
     semplici ("resta ferma" e "va dritta alla stessa velocita'"); con dN/dE (v2) la
     posizione prevista e' il punto prima + lo spostamento previsto;
  4. proiezione di 12 passi (circa 1 h a 300 s) dopo 20 osservati, con e senza la
     storia, con gli errori nel formato di evaluate_prediction_accuracy del notebook
     (latitudine e longitudine in km, SOG in nodi, COG in gradi).

Le sequenze si costruiscono una volta sola (8 feature, finestre ormeggiate tenute ma
marcate) e ogni modello prende le sue feature, normalizzate con le sue statistiche.
Gruppi: "ormeggiate" (regola F1: entro 30 m e sotto 0,5 nodi), "lente" (non ormeggiate,
velocita' massima sotto 2 nodi: all'ancora, alla deriva, manovre), "movimento" (le altre).
I punteggi di modelli diversi non stanno sulla stessa scala (feature e pavimenti diversi):
si confrontano i gruppi dentro lo stesso modello.

Uso:
    python valutazione/verifica_inferenza.py                          # v1 epoca 40, v2 e v3 migliori
    python valutazione/verifica_inferenza.py --modelli 300s:40 300s_v2:best --max-seq 2000
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET_BASE = REPO / "dataset_dnmk" / "dataset_pulito"   # dentro il clone, fuori da iCloud
CHECKPOINT_BASE = REPO / "training" / "checkpoints"
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))

R_TERRA_M = 6_371_000.0
NODO_MS = 0.514444
SOG_LENTA = 2.0        # nodi: sotto questa velocita' massima una sequenza non ormeggiata e' "lenta"


# ----------------------------------------------------------------------------
# Dati
# ----------------------------------------------------------------------------
def sequenze_grezze(til, csv_files, out_dir, seq_len, max_dt):
    """Sequenze NON normalizzate (8 feature, FEATURE_ORDER del v2) dai CSV, con le
    finestre ormeggiate tenute e i salti impossibili tolti come nel training v3 (punti
    andata e ritorno fuori, finestre con un salto senza ritorno scartate): gli stessi dati
    per tutti i modelli. Si costruiscono blocco per blocco (i blocchi sono
    isolati anche nel training) con una cache per blocco, usata anche da test_anomalie.py.
    Ritorna (x, mask, blocco) con blocco = indice del file di ogni sequenza."""
    xs, ms, bs = [], [], []
    for b, f in enumerate(csv_files):
        firma = hashlib.sha1(json.dumps([os.path.basename(f), os.path.getsize(f), seq_len, max_dt,
                                         til.FEATURE_ORDER, til.V_MAX_IMPLICITA_NODI]).encode()).hexdigest()[:8]
        cache = out_dir / f"sequenze_{Path(f).stem}_{firma}.npz"
        if cache.exists():
            d = np.load(cache)
            x, m = d["x"], d["mask"]
            print(f"[DATI] {len(x)} sequenze dalla cache {cache.name}")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                os.symlink(f, os.path.join(tmp, os.path.basename(f)))
                x, m, _ = til.build_sequences_from_csvs(tmp, seq_len=seq_len, feature_order=til.FEATURE_ORDER,
                                                        max_delta_t_seconds=max_dt, drop_moored=False,
                                                        v_max_kn=til.V_MAX_IMPLICITA_NODI)
            np.savez(cache, x=x, mask=m)
        xs.append(x); ms.append(m); bs.append(np.full(len(x), b, dtype=np.int16))
    return np.concatenate(xs), np.concatenate(ms), np.concatenate(bs)


def gruppi_sequenze(til, raw, mask):
    """ormeggiata / lenta / movimento per sequenza (raw nell'ordine FEATURE_ORDER)."""
    fo = til.FEATURE_ORDER
    la, lo, sog = raw[..., fo.index("Latitude")], raw[..., fo.index("Longitude")], raw[..., fo.index("SOG")]
    orm = np.array([til.is_moored(la[i][mask[i] > 0], lo[i][mask[i] > 0], sog[i][mask[i] > 0])
                    for i in range(len(raw))])
    sog_max = np.where(mask > 0, sog, 0.0).max(1)
    lenta = ~orm & (sog_max < SOG_LENTA)
    return {"ormeggiate": orm, "lente": lenta, "movimento": ~orm & ~lenta}


# ----------------------------------------------------------------------------
# Misure
# ----------------------------------------------------------------------------
def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_TERRA_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def avanza_dritto(lat, lon, sog_kn, cog_sin, cog_cos, dt_s):
    """Regola 'va dritta alla stessa velocita'' (approssimazione piana, ok per pochi km)."""
    d = np.maximum(sog_kn, 0) * NODO_MS * dt_s
    norma = np.sqrt(cog_sin ** 2 + cog_cos ** 2) + 1e-9
    dn, de = d * cog_cos / norma, d * cog_sin / norma
    lat2 = lat + np.degrees(dn / R_TERRA_M)
    lon2 = lon + np.degrees(de / (R_TERRA_M * np.cos(np.radians(lat))))
    return lat2, lon2


def cog_gradi(cog_sin, cog_cos):
    return np.degrees(np.arctan2(cog_sin, cog_cos)) % 360.0


def descr(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "media": float(v.mean()), "mediana": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def errori_formato_notebook(vero, lat, lon, sog, cog):
    """Come evaluate_prediction_accuracy del notebook, lat/lon in km.
    vero: dict con lat, lon, sog, cog (gradi) veri; gli altri: valori previsti (N,)."""
    km = np.pi / 180 * R_TERRA_M / 1000
    d = np.abs(cog - vero["cog"])
    return {"distanza_km": descr(haversine_m(vero["lat"], vero["lon"], lat, lon) / 1000),
            "lat_km": descr(np.abs(lat - vero["lat"]) * km),
            "lon_km": descr(np.abs(lon - vero["lon"]) * km * np.cos(np.radians(vero["lat"]))),
            "sog_nodi": descr(np.abs(sog - vero["sog"])),
            "cog_gradi": descr(np.minimum(d, 360 - d))}


def loss_per_sequenza(model, x, mask, batch):
    """Ricostruzione e KL medie per passo valido, per sequenza (1 estrazione, come in training)."""
    rec, kl = [], []
    for s in range(0, len(x), batch):
        o = model(x[s:s + batch], seq_mask=mask[s:s + batch], training=False)
        vm = mask[s:s + batch, 1:]
        n = vm.sum(1) + 1e-8
        rec.append(-(np.asarray(o["log_p_x_given_z"]) * vm).sum(1) / n)
        kl.append((np.asarray(o["kl"]) * vm).sum(1) / n)
    return np.concatenate(rec), np.concatenate(kl)


def valuta_modello(inf, nome, model, conf, stats, raw8, mask, gruppi, fo8, args):
    """Tutte le misure per un modello. raw8: sequenze grezze nell'ordine FEATURE_ORDER."""
    fo = list(conf["feature_order"])
    idx = [fo8.index(f) for f in fo]
    raw = raw8[..., idx].astype(np.float64)
    x = inf.normalize_sequences(raw8[..., idx], stats, fo)
    T, D = x.shape[1], x.shape[2]
    iLa, iLo, iS = fo.index("Latitude"), fo.index("Longitude"), fo.index("SOG")
    iCs, iCc, iDt = fo.index("COG_sin"), fo.index("COG_cos"), fo.index("delta_t")
    r = {"feature_order": fo, "model_tag": conf.get("model_tag")}

    # 1. loss per gruppo
    rec, kl = loss_per_sequenza(model, x, mask, args.batch)
    r["loss"] = {g: {"loss": float((rec + kl)[sel].mean()), "ricostruzione": float(rec[sel].mean()),
                     "kl": float(kl[sel].mean()), "n": int(sel.sum())}
                 for g, sel in gruppi.items() if sel.any()}

    # 2. punteggi per passo
    out = inf.punteggi_a_lotti(model, x, mask, args.campioni, args.batch)
    valido = (mask[:, 1:] > 0) & (mask[:, :-1] > 0)
    gs = {g: valido & np.repeat(sel[:, None], T - 1, 1) for g, sel in gruppi.items()}
    r["punteggi_per_passo"] = {k: {g: descr(out[k][sel]) for g, sel in gs.items()}
                               for k in ("post", "elbo", "prior")}

    # 3. punto successivo
    rp = inf.denormalizza(out["pred_prior"], stats, fo)
    vero, prec = raw[:, 1:], raw[:, :-1]
    lat_p, lon_p = inf.posizioni_previste(prec.reshape(-1, D), rp.reshape(-1, 1, D), fo)
    lat_p, lon_p = lat_p.reshape(len(x), T - 1), lon_p.reshape(len(x), T - 1)
    err = {"modello": haversine_m(vero[..., iLa], vero[..., iLo], lat_p, lon_p) / 1000}
    if "dN" in fo:   # per confronto: la posizione assoluta prevista direttamente
        err["modello_da_lat_lon"] = haversine_m(vero[..., iLa], vero[..., iLo], rp[..., iLa], rp[..., iLo]) / 1000
    err["regola_ferma"] = haversine_m(vero[..., iLa], vero[..., iLo], prec[..., iLa], prec[..., iLo]) / 1000
    la, lo = avanza_dritto(prec[..., iLa], prec[..., iLo], prec[..., iS], prec[..., iCs], prec[..., iCc], vero[..., iDt])
    err["regola_dritta"] = haversine_m(vero[..., iLa], vero[..., iLo], la, lo) / 1000
    naviga = valido & ~np.repeat(gruppi["ormeggiate"][:, None], T - 1, 1) & (prec[..., iS] >= 2.0)
    r["errore_km_punto_dopo"] = {g: {k: descr(v[sel]) for k, v in err.items()}
                                 for g, sel in list(gs.items()) + [("in_navigazione_>=2nodi", naviga)]}

    # 4. proiezione di 12 passi dopo 20 osservati, sequenze piene in navigazione
    N_ST, N_FU = 20, 12
    pieno = (mask.min(1) > 0) & gruppi["movimento"] & (raw[:, N_ST - 1, iS] >= 2.0)
    if pieno.any():
        xs, rs_ = x[pieno], raw[pieno]
        fin = rs_[:, N_ST - 1 + N_FU]
        verof = {"lat": fin[:, iLa], "lon": fin[:, iLo], "sog": fin[:, iS], "cog": cog_gradi(fin[:, iCs], fin[:, iCc])}
        dt_tot = rs_[:, N_ST:N_ST + N_FU, iDt].sum(1)
        ult = rs_[:, N_ST - 1]
        proietta = inf.funzioni_inferenza(model, args.campioni)["proietta"]
        rp4 = {"n": int(pieno.sum()), "minuti_reali": descr(dt_tot / 60)}
        for metodo, cs in (("con_storia", True), ("senza_storia", False)):
            p = np.concatenate([np.asarray(proietta(xs[s:s + args.batch], N_ST, N_FU, cs))
                                for s in range(0, len(xs), args.batch)], 0)
            pf = inf.denormalizza(p, stats, fo)
            la_f, lo_f = inf.posizioni_previste(ult, pf, fo)
            rp4[metodo] = errori_formato_notebook(verof, la_f[:, -1], lo_f[:, -1], pf[:, -1, iS],
                                                  cog_gradi(pf[:, -1, iCs], pf[:, -1, iCc]))
        # v5: previsione centrale (medoide delle traiettorie, previsione_centrale) invece della media
        la_f, lo_f, ul = [], [], []
        for s in range(0, len(xs), args.batch):
            pk = inf.denormalizza(np.asarray(proietta(xs[s:s + args.batch], N_ST, N_FU, True, True)), stats, fo)
            la_s, lo_s, j = inf.previsione_centrale(ult[s:s + args.batch], pk, fo)
            la_f.append(la_s[:, -1]); lo_f.append(lo_s[:, -1])
            ul.append(pk[j[:, -1], np.arange(len(j)), -1])                       # passo scelto (b, D)
        ul = np.concatenate(ul, 0)
        rp4["con_storia_centrale"] = errori_formato_notebook(verof, np.concatenate(la_f), np.concatenate(lo_f),
                                                             ul[:, iS], cog_gradi(ul[:, iCs], ul[:, iCc]))
        cog_u = cog_gradi(ult[:, iCs], ult[:, iCc])
        la, lo = avanza_dritto(ult[:, iLa], ult[:, iLo], ult[:, iS], ult[:, iCs], ult[:, iCc], dt_tot)
        rp4["regola_dritta"] = errori_formato_notebook(verof, la, lo, ult[:, iS], cog_u)
        rp4["regola_ferma"] = errori_formato_notebook(verof, ult[:, iLa], ult[:, iLo], ult[:, iS], cog_u)
        r["proiezione_12_passi"] = rp4
    return r


def stampa_modello(nome, r):
    print(f"\n==================== {nome} ({r['model_tag']}, {len(r['feature_order'])} feature)")
    print("[LOSS per gruppo] " + " | ".join(f"{g} {v['loss']:.2f} (n {v['n']})" for g, v in r["loss"].items()))
    print("[PUNTEGGI per passo, mediana] (piu' alto = piu' normale)")
    for k, v in r["punteggi_per_passo"].items():
        print(f"  {k:6s} " + "  ".join(f"{g} {d['mediana']:8.2f}" for g, d in v.items() if d["n"]))
    print("[ERRORE sul punto dopo, km — mediana (media)]")
    for g, v in r["errore_km_punto_dopo"].items():
        print(f"  {g}")
        for k, d in v.items():
            if d["n"]:
                print(f"    {k:22s} {d['mediana']:8.3f} ({d['media']:.3f})")
    if "proiezione_12_passi" in r:
        p = r["proiezione_12_passi"]
        print(f"[PROIEZIONE 12 passi dopo 20] {p['n']} sequenze in navigazione, "
              f"tempo reale mediano {p['minuti_reali']['mediana']:.0f} min — mediana degli errori")
        print(f"  {'metodo':16s} {'distanza km':>11s} {'lat km':>8s} {'lon km':>8s} {'SOG nodi':>9s} {'COG gradi':>10s}")
        for k in ("con_storia", "con_storia_centrale", "senza_storia", "regola_dritta", "regola_ferma"):
            if k not in p:
                continue
            e = p[k]
            print(f"  {k:16s} {e['distanza_km']['mediana']:11.2f} {e['lat_km']['mediana']:8.2f} "
                  f"{e['lon_km']['mediana']:8.2f} {e['sog_nodi']['mediana']:9.2f} {e['cog_gradi']['mediana']:10.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cadenza", type=int, default=300)
    ap.add_argument("--file", nargs="+", default=None,
                    help="CSV di validazione (default: tutti i block_ della cadenza, dentro il clone)")
    ap.add_argument("--modelli", nargs="+", default=None,
                    help="cartella:pesi, es. 300s:40 300s_v2:best (default: <cadenza>s:40 <cadenza>s_v2:best "
                         "<cadenza>s_v3:best)")
    ap.add_argument("--campioni", type=int, default=16, help="estrazioni K per prior/elbo/proiezione")
    ap.add_argument("--max-seq", type=int, default=20000, help="sequenze di validazione usate (0 = tutte)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPO / "valutazione" / "risultati"))
    args = ap.parse_args()
    if args.file is None:
        args.file = sorted(str(p) for p in (DATASET_BASE / f"{args.cadenza}s" / "validation").glob("block_*.csv"))
        if not args.file:
            raise SystemExit(f"nessun CSV di validazione in {DATASET_BASE / f'{args.cadenza}s' / 'validation'}")
    args.file = [str(Path(f).resolve()) for f in args.file]   # i symlink temporanei vogliono percorsi assoluti
    if args.modelli is None:
        args.modelli = [f"{args.cadenza}s:40", f"{args.cadenza}s_v2:best", f"{args.cadenza}s_v3:best"]

    t0 = time.time()
    out_dir = Path(args.out) / f"{args.cadenza}s"
    out_dir.mkdir(parents=True, exist_ok=True)

    import train_in_locale as til
    import inferenza_locale as inf
    til.tf.random.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    raw8, mask, _ = sequenze_grezze(til, args.file, out_dir, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS)
    n_tot = len(raw8)
    if args.max_seq and n_tot > args.max_seq:
        idx = np.sort(rng.choice(n_tot, args.max_seq, replace=False))
        raw8, mask = raw8[idx], mask[idx]
    mask = mask.astype(np.float32)
    gruppi = gruppi_sequenze(til, raw8, mask)
    print(f"\n[DATI] {len(raw8)} sequenze di validazione (su {n_tot}) — " +
          ", ".join(f"{g} {sel.mean():.1%}" for g, sel in gruppi.items()))
    ris = {"n_seq": int(len(raw8)), "n_seq_totali": int(n_tot), "file": args.file, "campioni_K": args.campioni,
           "quote_gruppi": {g: float(sel.mean()) for g, sel in gruppi.items()}, "modelli": {}}

    for spec in args.modelli:
        cartella, pesi = spec.split(":")
        ck = CHECKPOINT_BASE / cartella
        if not (ck / "normalization_stats.json").exists():
            print(f"[SALTO] {spec}: checkpoint non trovato in {ck}")
            continue
        model, conf, stats = inf.carica_modello(str(ck), pesi)
        r = valuta_modello(inf, spec, model, conf, stats, raw8, mask, gruppi, til.FEATURE_ORDER, args)
        ris["modelli"][spec] = r
        stampa_modello(spec, r)

    # tabella di confronto
    print("\n==================== CONFRONTO (mediane)")
    print(f"{'modello':16s} {'elbo orm.':>9s} {'elbo lente':>10s} {'elbo mov.':>9s} "
          f"{'punto dopo km':>13s} {'dritta km':>9s} {'1 h km':>7s} {'1 h centr.':>10s} {'dritta 1 h':>10s}")
    for spec, r in ris["modelli"].items():
        e = r["punteggi_per_passo"]["elbo"]
        nd = r["errore_km_punto_dopo"]["in_navigazione_>=2nodi"]
        p = r.get("proiezione_12_passi", {})
        print(f"{spec:16s} {e['ormeggiate'].get('mediana', np.nan):9.2f} {e['lente'].get('mediana', np.nan):10.2f} "
              f"{e['movimento'].get('mediana', np.nan):9.2f} {nd['modello']['mediana']:13.3f} "
              f"{nd['regola_dritta']['mediana']:9.3f} "
              f"{p.get('con_storia', {}).get('distanza_km', {}).get('mediana', np.nan):7.2f} "
              f"{p.get('con_storia_centrale', {}).get('distanza_km', {}).get('mediana', np.nan):10.2f} "
              f"{p.get('regola_dritta', {}).get('distanza_km', {}).get('mediana', np.nan):10.2f}")

    ris["secondi"] = round(time.time() - t0, 1)
    with open(out_dir / "verifica_inferenza.json", "w") as f:
        json.dump(ris, f, indent=2, ensure_ascii=False)
    print(f"\n[FATTO] {ris['secondi']} s — risultati in {out_dir / 'verifica_inferenza.json'}")


if __name__ == "__main__":
    main()
