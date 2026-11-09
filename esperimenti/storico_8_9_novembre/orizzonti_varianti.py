"""Perche' il modello sbaglia piu' della regola "va dritta" quando la nave va dritta?

Stessi tratti di orizzonti.py (seme 0, 3000 tratti di 96 punti in navigazione, 20 di storia).
Modi diversi di ricavare la previsione dallo stesso modello:
  A  attuale: 16 traiettorie con il latente estratto a caso dal prior, media delle posizioni
  B  "piu' probabile": latente = media del prior (e del posterior nella storia), 1 traiettoria
  C  mediana delle 16 posizioni di A (lat e lon separate)
  D  una sola traiettoria estratta a caso (la prima delle 16 di A)
  E  da A: posizione integrando SOG, COG e delta_t previsti (invece di dN, dE)
  F  da B: come E
Per ogni modo: errore (mediana, media, p90) a vari orizzonti, quota di casi meglio della regola,
e sulle navi che tengono la rotta (COG entro 15 gradi): errore lungo la rotta (velocita') e di
lato (direzione), e rapporto fra spostamento previsto e vero.
Non scrive niente nel repository.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import orizzonti as oz  # noqa: E402  (mette anche i percorsi del repository)
from orizzonti import CHECKPOINT_BASE, DATASET_BASE, avanza_dritto, haversine_m, inf, til  # noqa: E402

ORIZZ = [3, 6, 12, 24, 48, 76]
R = 6371000.0
NODO = 1852.0 / 3600.0


def proietta_tutte(model, K, n_storia, n_futuro, media_z, tempi_veri=False):
    """tempi_veri (solo v5): ai passi futuri la base usa il delta_t vero (x[:, n_storia:]),
    cioe' la previsione 'dove sara' all'ora del prossimo ping', come la regola; e in ingresso
    al passo dopo va l'intervallo vero al posto di quello previsto."""
    cell = model.cell
    if tempi_veri:
        D = len(cell.base_indici)
        m_dt = til.tf.one_hot(cell.base_indici["delta_t"], D, dtype=til.tf.float32)

    @til.tf.function(reduce_retracing=True)
    def f(x):
        tf = til.tf
        xr = tf.tile(x, [K, 1, 1])
        (h, c), lat_enc = cell.get_initial_state(tf.shape(xr)[0])
        for t in range(1, n_storia):
            xpe = cell.data_feat_extractor(xr[:, t - 1])
            xte = cell.data_feat_extractor(xr[:, t])
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            prior = cell.prior(rnn_out)
            post = cell.approx_posterior(rnn_out, xte, prior_mu=prior.loc)
            lat_enc = cell.latent_feat_extractor(post.mean() if media_z else post.sample())
        x_prev = xr[:, n_storia - 1]
        out = []
        for s in range(n_futuro):
            xpe = cell.data_feat_extractor(x_prev)
            rnn_out, (h, c) = cell.rnn_cell(tf.concat([xpe, lat_enc], -1), states=[h, c])
            pr = cell.prior(rnn_out)
            lp = cell.latent_feat_extractor(pr.mean() if media_z else pr.sample())
            x_t = xr[:, n_storia + s] if tempi_veri else None    # usa solo la colonna delta_t
            x_prev = cell.generativa(lp, rnn_out, x_prev, x_t).mean()
            if tempi_veri:          # l'ora del ping si conosce: in ingresso al passo dopo va l'intervallo vero
                x_prev = x_prev * (1.0 - m_dt) + x_t * m_dt
            lat_enc = lp
            out.append(x_prev)
        o = tf.stack(out, 1)
        return tf.reshape(o, [K, -1, n_futuro, o.shape[-1]])
    return f


def integra_sog_cog(lat0, lon0, pf, fo):
    """Posizioni sommando SOG * delta_t lungo la COG previste a ogni passo."""
    n = pf.shape[1]
    lat = np.empty(pf.shape[:2]); lon = np.empty(pf.shape[:2])
    la, lo = lat0.astype(np.float64), lon0.astype(np.float64)
    for k in range(n):
        d = np.maximum(pf[:, k, fo.index("SOG")], 0) * NODO * np.maximum(pf[:, k, fo.index("delta_t")], 0)
        s, c = pf[:, k, fo.index("COG_sin")], pf[:, k, fo.index("COG_cos")]
        nn = np.sqrt(s ** 2 + c ** 2) + 1e-9
        la_new = la + np.degrees(d * c / nn / R)
        lo = lo + np.degrees(d * s / nn / (R * np.cos(np.radians(0.5 * (la + la_new)))))
        la = la_new
        lat[:, k], lon[:, k] = la, lo
    return lat, lon


def lungo_e_lato(lat0, lon0, lat_v, lon_v, lat_p, lon_p):
    """Errore lungo la direzione vera dello spostamento (positivo = previsto troppo avanti) e di lato."""
    k = np.cos(np.radians(lat0))
    vn, ve = np.radians(lat_v - lat0) * R, np.radians(lon_v - lon0) * R * k
    pn, pe = np.radians(lat_p - lat0) * R, np.radians(lon_p - lon0) * R * k
    L = np.hypot(vn, ve) + 1e-9
    un, ue = vn / L, ve / L
    lungo = (pn * un + pe * ue) - L
    lato = -pn * ue + pe * un
    rapporto = np.hypot(pn, pe) / L
    return lungo / 1000, lato / 1000, rapporto


def main():
    t0 = time.time()
    spec = sys.argv[1] if len(sys.argv) > 1 else "300s_v3:best"
    til.tf.random.set_seed(oz.SEED)
    rng = np.random.default_rng(oz.SEED)
    fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
    tr, _ = oz.tratti_lunghi(files, rng)
    raw = np.stack([til.window_to_raw_sequence(t.iloc[:T], T, fo8, max_dt, drop_moored=False)[0] for t in tr])
    lat = np.stack([t["Latitude"].to_numpy(float) for t in tr])
    lon = np.stack([t["Longitude"].to_numpy(float) for t in tr])
    cog = np.stack([t["COG"].to_numpy(float) for t in tr])
    tau = np.stack([(t["Timestamp"] - t["Timestamp"].iloc[oz.N_ST - 1]).dt.total_seconds().to_numpy() for t in tr])
    u = oz.N_ST - 1
    ult = raw[:, u]
    iS, iCs, iCc = fo8.index("SOG"), fo8.index("COG_sin"), fo8.index("COG_cos")

    cartella, pesi = spec.split(":")
    model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
    fo = list(conf["feature_order"])
    idx = [fo8.index(f) for f in fo]
    x = inf.normalize_sequences(raw[..., idx], stats, fo)
    ult_m = ult[:, idx]

    def gira(K, media_z):
        f = proietta_tutte(model, K, oz.N_ST, oz.N_FU, media_z)
        p = np.concatenate([np.asarray(f(til.tf.constant(x[s:s + 128]))) for s in range(0, len(x), 128)], 1)
        return inf.denormalizza(p, stats, fo)          # (K, N, n, D)

    ts = time.time()
    pA = gira(16, False)
    pB = gira(1, True)[0]
    print(f"{len(tr)} tratti; proiezioni in {time.time() - ts:.0f} s", flush=True)
    posA = [inf.posizioni_previste(ult_m, pA[k], fo) for k in range(16)]
    laA = np.stack([p[0] for p in posA]); loA = np.stack([p[1] for p in posA])     # (16, N, n)
    modi = {
        "A attuale (media di 16)": (laA.mean(0), loA.mean(0)),
        "B piu' probabile": inf.posizioni_previste(ult_m, pB, fo),
        "C mediana di 16": (np.median(laA, 0), np.median(loA, 0)),
        "D una sola estrazione": (laA[0], loA[0]),
        "E da SOG/COG (media 16)": integra_sog_cog(lat[:, u], lon[:, u], pA.mean(0), fo),
        "F da SOG/COG (piu' prob.)": integra_sog_cog(lat[:, u], lon[:, u], pB, fo),
    }
    ris = {"modello": spec, "n": len(tr), "orizzonti": {}}
    print(f"\n{spec}: errore in km (mediana / media / p90) e casi in cui il modo batte la regola 'va dritta'")
    print(f"  {'modo':26s}" + "".join(f"{f'{k} passi':>24s}" for k in ORIZZ))
    righe_regola = []
    regole = {}
    for k in ORIZZ:
        j = u + k
        la_r, lo_r = avanza_dritto(lat[:, u], lon[:, u], ult[:, iS], ult[:, iCs], ult[:, iCc], tau[:, j])
        regole[k] = haversine_m(lat[:, j], lon[:, j], la_r, lo_r) / 1000
        righe_regola.append(f"{np.median(regole[k]):6.2f} {regole[k].mean():6.2f} {np.percentile(regole[k], 90):6.1f}"
                            f"     ")
    print(f"  {'regola va dritta':26s}" + "".join(f"{r:>24s}" for r in righe_regola))
    for nome, (la_p, lo_p) in modi.items():
        celle = []
        for k in ORIZZ:
            j = u + k
            e = haversine_m(lat[:, j], lon[:, j], la_p[:, k - 1], lo_p[:, k - 1]) / 1000
            meglio = float(np.mean(e < regole[k]))
            ris["orizzonti"].setdefault(k, {})[nome] = {"mediana": float(np.median(e)), "media": float(e.mean()),
                                                        "p90": float(np.percentile(e, 90)), "meglio": meglio}
            celle.append(f"{np.median(e):6.2f} {e.mean():6.2f} {np.percentile(e, 90):6.1f} {meglio:3.0%}")
        print(f"  {nome:26s}" + "".join(f"{c:>24s}" for c in celle))

    print("\nnavi che tengono la rotta (COG entro 15 gradi): mediane di errore lungo la rotta "
          "(+ = previsto troppo avanti), di lato (valore assoluto) e spostamento previsto / vero")
    for k in (12, 48):
        j = u + k
        d_cog = np.abs(cog[:, j] - cog[:, u]) % 360
        s = np.minimum(d_cog, 360 - d_cog) <= 15
        la_r, lo_r = avanza_dritto(lat[:, u], lon[:, u], ult[:, iS], ult[:, iCs], ult[:, iCc], tau[:, j])
        print(f"  {k} passi ({s.sum()} navi):")
        tutte = dict(modi)
        tutte["regola va dritta"] = (la_r[:, None].repeat(k, 1), lo_r[:, None].repeat(k, 1))
        for nome, (la_p, lo_p) in tutte.items():
            lu, la_, ra = lungo_e_lato(lat[s, u], lon[s, u], lat[s, j], lon[s, j], la_p[s, k - 1], lo_p[s, k - 1])
            ris.setdefault("rotta_tenuta", {}).setdefault(k, {})[nome] = {
                "lungo_mediano_km": float(np.median(lu)), "lato_mediano_km": float(np.median(np.abs(la_))),
                "rapporto_spostamento": float(np.median(ra))}
            print(f"    {nome:26s} lungo {np.median(lu):+6.2f}  lato {np.median(np.abs(la_)):5.2f}  "
                  f"previsto/vero {np.median(ra):4.2f}")
        sog_v = np.median(tr[0]["SOG"]) if False else None   # (non usato)
    # velocita' prevista lungo i passi contro la vera (tutte le navi)
    sp = {"vera": [float(np.median([t["SOG"].iloc[u + k] for t in tr])) for k in ORIZZ],
          "A": [float(np.median(pA.mean(0)[:, k - 1, fo.index("SOG")])) for k in ORIZZ],
          "B": [float(np.median(pB[:, k - 1, fo.index("SOG")])) for k in ORIZZ]}
    ris["sog_mediana"] = sp
    print("\nSOG mediana (nodi) al passo " + ", ".join(str(k) for k in ORIZZ))
    for n_, v in sp.items():
        print(f"  {n_:5s}: " + ", ".join(f"{a:5.2f}" for a in v))
    ris["secondi"] = round(time.time() - t0, 1)
    out = QUI / f"orizzonti_varianti_{cartella}.json"
    out.write_text(json.dumps(ris, indent=2, ensure_ascii=False))
    print(f"\nfatto in {ris['secondi']} s; risultati in {out}")


if __name__ == "__main__":
    main()
