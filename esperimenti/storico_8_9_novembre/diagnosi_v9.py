"""Perche' la v9 ha l'ELBO peggiore? Ipotesi: la base gira anche la COG del punto nuovo del giro
dello SPOSTAMENTO (direzione dello spostamento t -> t+1 meno COG_t), ma la COG del punto nuovo
cambia d'altro (COG_t+1 - COG_t). Su una nave dritta con corrente laterale la COG resta uguale ma
lo spostamento e' sempre un po' di lato: girare la COG e' un errore sistematico.

Sui punti di validazione (coppie consecutive, SOG >= 1 nodo), errori angolari:
  COG nuova      contro: COG_t (v5) | COG_t + giro spostamento (v9 di ora) | COG_t + giro COG (tabella a parte)
  spostamento    contro: COG_t (v5) | COG_t + giro spostamento
E la regola in previsione con due tabelle: spostamento lungo COG + giro spostamento, COG nuova =
COG + giro COG (stesse finestre di regola_corrente.py).
"""

import json
import sys
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import regola_corrente as rc  # noqa: E402

PAR = {"settori": 32, "griglie": [0.02, 0.05, 0.1], "k": 10.0, "n_min": 5}


def coppie(raw, m, sog_min=1.0, spost_min=30.0):
    ok = m[:, :-1] & m[:, 1:]
    g = lambda f, a, b: raw[f][:, a:b][ok]
    lat, lon, sog = g("Latitude", 0, -1), g("Longitude", 0, -1), g("SOG", 0, -1)
    cog = np.arctan2(g("COG_sin", 0, -1), g("COG_cos", 0, -1))
    cog1 = np.arctan2(g("COG_sin", 1, None), g("COG_cos", 1, None))
    dn, de = g("dN", 1, None), g("dE", 1, None)
    t = (sog >= sog_min) & (np.hypot(dn, de) >= spost_min)
    return {k: v[t].astype(np.float64) for k, v in
            dict(lat=lat, lon=lon, cog=cog, cog1=cog1, disp=np.arctan2(de, dn)).items()}


def tabelle(c, S, griglie):
    """Due tabelle per (casella, settore): giro dello spostamento e giro della COG."""
    sett = rc.settore(c["cog"], S)
    out = []
    for p in griglie:
        k = rc.chiavi(c["lat"], c["lon"], p, sett, S)
        u, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        r = {"passo": p, "chiavi": u, "n": n}
        for nome, ang in (("sp", c["disp"] - c["cog"]), ("cog", c["cog1"] - c["cog"])):
            r[nome] = np.arctan2(np.bincount(inv, np.sin(ang)), np.bincount(inv, np.cos(ang)))
        out.append(r)
    return out


def giri(tab, lat, lon, cog, S, k_att, n_min):
    sett = rc.settore(cog, S)
    d_sp, d_cog = np.zeros(len(lat)), np.zeros(len(lat))
    fatto = np.zeros(len(lat), dtype=bool)
    for t in tab:
        kk = rc.chiavi(lat, lon, t["passo"], sett, S)
        j = np.clip(np.searchsorted(t["chiavi"], kk), 0, len(t["chiavi"]) - 1)
        trov = (t["chiavi"][j] == kk) & (t["n"][j] >= n_min) & ~fatto
        a = t["n"][j[trov]] / (t["n"][j[trov]] + k_att)
        d_sp[trov] = t["sp"][j[trov]] * a
        d_cog[trov] = t["cog"][j[trov]] * a
        fatto |= trov
    return d_sp, d_cog


def err(a, b):
    return np.abs(np.angle(np.exp(1j * (a - b))))


def main():
    conf = json.loads((rc.V3 / "config.json").read_text())
    stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
    raw_t, m_t = rc.carica_raw(rc.V3 / "sequences.npz", fo, stats, campi)
    tab = tabelle(coppie(raw_t, m_t), PAR["settori"], PAR["griglie"])
    del raw_t, m_t
    raw, m = rc.carica_raw(QUI / "v6_dati" / "sequences_validation_12000.npz", fo, stats, campi)
    c = coppie(raw, m)
    d_sp, d_cog = giri(tab, c["lat"], c["lon"], c["cog"], PAR["settori"], PAR["k"], PAR["n_min"])
    print(f"punti di validazione: {len(c['lat']):,}", flush=True)
    print("errore angolare (mediana / media / radice dei quadrati medi, gradi):")
    for nome, vero, prev in (("COG nuova  <- COG_t (v5)", c["cog1"], c["cog"]),
                             ("COG nuova  <- COG_t + giro spostamento (v9)", c["cog1"], c["cog"] + d_sp),
                             ("COG nuova  <- COG_t + giro COG", c["cog1"], c["cog"] + d_cog),
                             ("spostamento <- COG_t (v5)", c["disp"], c["cog"]),
                             ("spostamento <- COG_t + giro spostamento (v9)", c["disp"], c["cog"] + d_sp)):
        e = np.degrees(err(vero, prev))
        print(f"  {nome:46s} {np.median(e):6.2f} {e.mean():6.2f} {np.sqrt((e ** 2).mean()):6.2f}", flush=True)
    print(f"giro medio |spostamento| {np.degrees(np.abs(d_sp)).mean():.2f} gradi, |COG| {np.degrees(np.abs(d_cog)).mean():.2f} gradi")

    # regola in previsione con due tabelle
    t0, H = 19, 12
    sog = raw["SOG"]
    ok = m[:, t0:t0 + H + 1].min(1) & (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    r = {f: a[ok] for f, a in raw.items()}
    vn = np.cumsum(r["dN"][:, t0 + 1:t0 + H + 1], 1)
    ve = np.cumsum(r["dE"][:, t0 + 1:t0 + H + 1], 1)
    for modo in ("una tabella (v9 di ora)", "due tabelle", "solo spostamento, COG ferma"):
        lat, lon = r["Latitude"][:, t0].astype(np.float64), r["Longitude"][:, t0].astype(np.float64)
        cog = np.arctan2(r["COG_sin"][:, t0], r["COG_cos"][:, t0]).astype(np.float64)
        v = np.maximum(r["SOG"][:, t0], 0) * rc.NODO
        pn = pe = 0.0
        E = []
        for s in range(H):
            a_sp, a_cog = giri(tab, lat, lon, cog, PAR["settori"], PAR["k"], PAR["n_min"])
            if modo.startswith("una"):
                cog = cog + a_sp
                rotta = cog
            elif modo == "due tabelle":
                rotta = cog + a_sp
                cog = cog + a_cog
            else:
                rotta = cog + a_sp
            passo = v * r["delta_t"][:, t0 + 1 + s]
            dn, de = passo * np.cos(rotta), passo * np.sin(rotta)
            pn, pe = pn + dn, pe + de
            lat = lat + np.degrees(dn / rc.R)
            lon = lon + np.degrees(de / (rc.R * np.cos(np.radians(lat))))
            E.append(np.hypot(pn - vn[:, s], pe - ve[:, s]))
        E = np.stack(E, 1)
        print(f"regola, {modo:28s}: 6 passi {np.median(E[:, 5]):5.0f} m, 12 passi {np.median(E[:, 11]):5.0f} m", flush=True)


if __name__ == "__main__":
    main()
