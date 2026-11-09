"""Regola "segui la corrente": una previsione senza rete che sa dove le navi girano.

Dai dati di training (sequenze 300 s della v3, solo navi in movimento) si conta, per ogni
casella piccola e per ogni settore di direzione (16 settori da 22,5 gradi), di quanto gira in
media una nave nel passo successivo:
    delta = direzione dello spostamento t -> t+1  meno  COG al punto t
(media come vettore unitario: delta medio = atan2(media sin, media cos)).
In previsione la nave parte dalla posizione vera con la sua SOG e COG; a ogni passo guarda la
casella dove si trova e il settore della sua direzione, gira del delta medio di quella casella
(attenuato con n / (n + k): con pochi punti gira poco) e avanza di SOG * dt (tempo vero).
Dove la casella fine ha meno di n_min punti si usa una casella piu' grande; dove nessuna ne
ha abbastanza la nave va dritta. Su una corsia dritta il delta medio e' circa 0, quindi la
regola coincide con "va dritta"; all'imbocco di un porto o attorno a un capo gira.

Esempio: una nave diretta a nord-est entra nella casella davanti a Skagen dove le navi dirette
a nord-est girano in media di 12 gradi a sinistra per passo: la regola la fa girare anche lei.

Prova: stesse finestre di validazione della prova v6/v7 (12.000 sequenze, partenza al punto 19,
navi in navigazione: 7.389 finestre), errore a 6 e 12 passi contro "va dritta"; a parte le
finestre dove la nave vera gira (direzione finale lontana piu' di 30 gradi dalla COG iniziale).
Nessuna rete e niente TensorFlow: si fa in pochi minuti.

  python regola_corrente.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
V3 = REPO / "training" / "checkpoints" / "300s_v3"
R = 6371000.0
NODO = 1852.0 / 3600.0
SETTORI = 16


def carica_raw(percorso, fo, stats, campi):
    d = np.load(percorso)
    x, m = d["x"], d["mask"] > 0
    out = {f: x[..., fo.index(f)] * stats[f]["std"] + stats[f]["mean"] for f in campi}
    return out, m


def settore(ang, S=SETTORI):
    return (np.floor(np.mod(ang, 2 * np.pi) / (2 * np.pi / S)).astype(np.int64)) % S


def chiavi(lat, lon, passo, sett, S=SETTORI):
    iy = np.floor(lat / passo).astype(np.int64) + 100000
    ix = np.floor(lon / passo).astype(np.int64) + 100000
    return (iy * 1000000 + ix) * S + sett


def costruisci(passi_griglia, sog_min=1.0, spost_min=30.0, S=SETTORI, dati=None):
    conf = json.loads((V3 / "config.json").read_text())
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos")
    raw, m = dati if dati is not None else carica_raw(V3 / "sequences.npz", fo, stats, campi)
    ok = m[:, :-1] & m[:, 1:]
    sog1 = raw["SOG"][:, 1:][ok]
    lat, lon = raw["Latitude"][:, :-1][ok], raw["Longitude"][:, :-1][ok]
    sog = raw["SOG"][:, :-1][ok]
    cog = np.arctan2(raw["COG_sin"][:, :-1][ok], raw["COG_cos"][:, :-1][ok])
    dn, de = raw["dN"][:, 1:][ok], raw["dE"][:, 1:][ok]
    del ok
    tieni = (sog >= sog_min) & (np.hypot(dn, de) >= spost_min)
    lat, lon, cog, dn, de, sog, sog1 = (a[tieni].astype(np.float64) for a in (lat, lon, cog, dn, de, sog, sog1))
    lr = np.log(np.clip(np.maximum(sog1, 0.1) / sog, 0.5, 2.0))    # cambio di velocita' (log del rapporto)
    delta = np.arctan2(de, dn) - cog
    c, s = np.cos(delta), np.sin(delta)
    sett = settore(cog, S)
    tabelle = []
    for p in passi_griglia:
        k = chiavi(lat, lon, p, sett, S)
        u, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        tabelle.append({"passo": p, "S": S, "chiavi": u, "n": n, "lr": np.bincount(inv, lr) / n,
                        "c": np.bincount(inv, c) / n, "s": np.bincount(inv, s) / n})
        print(f"  griglia {p} gradi: {len(u):,} caselle-settore, mediana {np.median(n):.0f} punti, "
              f"con almeno 20 punti {np.mean(n >= 20):.0%}", flush=True)
    print(f"  punti usati {len(lat):,}", flush=True)
    return tabelle


def cerca(tab, lat, lon, sett, n_min):
    """delta medio, consistenza R e n della casella piu' fine con almeno n_min punti (0 se nessuna)."""
    d = np.zeros(len(lat))
    lr = np.zeros(len(lat))
    Rr = np.zeros(len(lat))
    nn = np.zeros(len(lat))
    fatto = np.zeros(len(lat), dtype=bool)
    for t in tab:
        k = chiavi(lat, lon, t["passo"], settore(sett, t["S"]), t["S"])
        j = np.clip(np.searchsorted(t["chiavi"], k), 0, len(t["chiavi"]) - 1)
        trov = (t["chiavi"][j] == k) & (t["n"][j] >= n_min) & ~fatto
        d[trov] = np.arctan2(t["s"][j[trov]], t["c"][j[trov]])
        Rr[trov] = np.hypot(t["s"][j[trov]], t["c"][j[trov]])
        nn[trov] = t["n"][j[trov]]
        lr[trov] = t["lr"][j[trov]]
        fatto |= trov
    return d, Rr, nn, lr


def prevedi(tab, lat0, lon0, sog0, cog0, dt, k_att=20.0, n_min=10, usa_R=False, vel=False):
    """Posizioni previste (N, H, 2) in metri nord/est dal punto di partenza."""
    N, H = dt.shape
    lat, lon, cog = lat0.astype(np.float64).copy(), lon0.astype(np.float64).copy(), cog0.astype(np.float64).copy()
    v = np.maximum(sog0, 0) * NODO
    pn, pe = np.zeros(N), np.zeros(N)
    out = np.zeros((N, H, 2))
    for s in range(H):
        d, Rr, n, lr = cerca(tab, lat, lon, cog, n_min)
        peso = n / (n + k_att) * (Rr if usa_R else 1.0)
        cog = cog + d * peso
        if vel:
            v = v * np.exp(lr * n / (n + k_att))
        passo = v * dt[:, s]
        dn, de = passo * np.cos(cog), passo * np.sin(cog)
        pn += dn
        pe += de
        lat = lat + np.degrees(dn / R)
        lon = lon + np.degrees(de / (R * np.cos(np.radians(lat))))
        out[:, s, 0], out[:, s, 1] = pn, pe
    return out


def main():
    t0, H = 19, 12
    conf = json.loads((V3 / "config.json").read_text())
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    fo = list(conf["feature_order"])
    campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
    raw, m = carica_raw(QUI / "v6_dati" / "sequences_validation_12000.npz", fo, stats, campi)
    sog = raw["SOG"]
    ok = m[:, t0:t0 + H + 1].min(1) & (sog[:, t0] >= 2) & (np.median(sog[:, t0:t0 + H + 1], 1) >= 2)
    r = {f: a[ok] for f, a in raw.items()}
    print(f"finestre in navigazione: {ok.sum()}", flush=True)
    dt = r["delta_t"][:, t0 + 1:t0 + H + 1].astype(np.float64)
    vera = np.stack([np.cumsum(r["dN"][:, t0 + 1:t0 + H + 1], 1), np.cumsum(r["dE"][:, t0 + 1:t0 + H + 1], 1)], -1)
    cog0 = np.arctan2(r["COG_sin"][:, t0], r["COG_cos"][:, t0])
    # nave che gira: direzione dell'ultimo spostamento lontana piu' di 30 gradi dalla COG di partenza
    ultimo = np.arctan2(r["dE"][:, t0 + H], r["dN"][:, t0 + H])
    gira = np.abs(np.angle(np.exp(1j * (ultimo - cog0)))) > np.radians(30)
    print(f"finestre dove la nave gira (> 30 gradi): {gira.sum()}", flush=True)
    args = (r["Latitude"][:, t0], r["Longitude"][:, t0], r["SOG"][:, t0], cog0, dt)

    def errori(P):
        return np.hypot(P[..., 0] - vera[..., 0], P[..., 1] - vera[..., 1])

    E_dritta = errori(prevedi([], *args))
    ris = {"n": int(ok.sum()), "n_gira": int(gira.sum()), "varianti": {}}

    def riga(nome, E):
        q = {}
        for p in (6, 12):
            q[f"err_{p}"] = float(np.median(E[:, p - 1]))
            q[f"err_gira_{p}"] = float(np.median(E[gira, p - 1]))
            q[f"meglio_{p}"] = float(np.mean(E[:, p - 1] < E_dritta[:, p - 1]))
            q[f"p90_{p}"] = float(np.percentile(E[:, p - 1], 90))
        ris["varianti"][nome] = q
        print(f"{nome:34s} 6 passi {q['err_6']:5.0f} m (girano {q['err_gira_6']:5.0f}, p90 {q['p90_6']:5.0f}, "
              f"meglio {q['meglio_6']:.0%}) | 12 passi {q['err_12']:5.0f} m (girano {q['err_gira_12']:5.0f}, "
              f"p90 {q['p90_12']:5.0f}, meglio {q['meglio_12']:.0%})", flush=True)

    riga("va dritta", E_dritta)
    tc = time.time()
    camp = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos")
    dati = carica_raw(V3 / "sequences.npz", fo, stats, camp)
    print(f"dati di training caricati ({time.time() - tc:.0f} s)", flush=True)
    passi_tutti = [0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5]
    for S in (8, 16, 32):
        print(f"tabelle con {S} settori:", flush=True)
        tutte = costruisci(passi_tutti, S=S, dati=dati)
        for griglie in ([0.02, 0.1], [0.03, 0.1], [0.02, 0.05, 0.1], [0.02, 0.1, 0.5], [0.03, 0.2], [0.05, 0.2]):
            tab = [t for t in tutte if t["passo"] in griglie]
            for k_att, n_min, vel in ((5, 5, False), (10, 5, False), (5, 5, True)):
                riga(f"S{S} {griglie} k{k_att} n{n_min}{' vel' if vel else ''}",
                     errori(prevedi(tab, *args, k_att, n_min, False, vel)))
    (QUI / sys.argv[1] if len(sys.argv) > 1 else QUI / "regola_corrente.json").write_text(json.dumps(ris, indent=1))


if __name__ == "__main__":
    main()
