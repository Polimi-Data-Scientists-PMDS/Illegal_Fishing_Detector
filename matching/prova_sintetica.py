"""
Prova dell'abbinamento su traffico AIS vero con rilevamenti SAR simulati.

Finche' non ci sono i rilevamenti SAR veri, si misura l'abbinamento cosi':
  1. a un istante scelto (passaggio simulato del satellite) si prende la posizione di ogni
     nave AIS nell'area: e' la verita';
  2. il "rilevamento SAR" di ogni nave e' quella posizione spostata come farebbe il radar:
     errore casuale di posizione e spostamento in azimut dovuto alla velocita' radiale;
  3. a una parte delle navi si toglie l'AIS (navi "scure") e si aggiungono rilevamenti
     falsi in punti a caso;
  4. si lancia abbina.py e si conta quante navi vengono riconosciute, sbagliate, perse.

E' una prova del software su traffico realistico (densita' dei porti, navi vicine),
non dell'accuratezza sul SAR vero: qui il SAR vede tutte le navi e la verita' viene
dallo stesso AIS usato per l'abbinamento, quindi i numeri sono ottimistici.

Uso (dalla radice del repo):
    python3 matching/prova_sintetica.py --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz
    python3 matching/prova_sintetica.py --ais ... --istanti 2025-07-01T05:30:00Z --quota-scure 0.2 --seme 3
"""

import argparse
import bisect
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import abbina as ab  # noqa: E402

# Passaggi tipici di Sentinel-1 sulla Danimarca: discendente ~05:30 UTC, ascendente ~17:00 UTC
ISTANTI_DEFAULT = ["2025-07-01T05:30:00Z", "2025-07-01T17:00:00Z"]
BBOX_SAR = (7.0, 53.0, 15.0, 57.0)          # regione "denmark" della pipeline SAR
ROTTA_SATELLITE = {"ascendente": 350.0, "discendente": 190.0}
INCIDENZA_GRADI = 35.0                      # angolo di incidenza medio in modalita' IW


def rilevamento_simulato(lat, lon, sog_ms, cog, rotta_sat, rng, sigma_m, doppler_s):
    """Posizione in cui il SAR vedrebbe la nave: errore casuale + spostamento in azimut.
    Sentinel-1 guarda a destra: la direzione di vista e' la rotta del satellite + 90 gradi."""
    vista = math.radians(rotta_sat + 90.0)
    rotta = math.radians(cog)
    v_radiale = sog_ms * math.cos(rotta - vista) * math.sin(math.radians(INCIDENZA_GRADI))
    lat, lon = ab.sposta(lat, lon, rotta_sat, -doppler_s * v_radiale)
    lat, lon = ab.sposta(lat, lon, rng.uniform(0, 360), abs(rng.gauss(0, sigma_m)))
    return lat, lon


GRUPPI_DENSITA = ("isolata", "1-3 navi entro 1 km", "porto: >3 navi entro 1 km")


def vicine_entro(posizioni, raggio_m=1000.0):
    """Per ogni chiave, quante altre posizioni (lat, lon) ci sono entro raggio_m (griglia di ~1 km)."""
    passo = raggio_m / 111_000
    griglia = {}
    for k, (lat, lon) in posizioni.items():
        griglia.setdefault((int(lat // passo), int(lon // (passo * 2))), []).append(k)
    out = {}
    for k, (lat, lon) in posizioni.items():
        gi, gj = int(lat // passo), int(lon // (passo * 2))
        n = 0
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for q in griglia.get((gi + di, gj + dj), ()):
                    if q != k and ab.distanza_m(lat, lon, *posizioni[q]) <= raggio_m:
                        n += 1
        out[k] = n
    return out


def gruppo_densita(n):
    return GRUPPI_DENSITA[0] if n == 0 else GRUPPI_DENSITA[1] if n <= 3 else GRUPPI_DENSITA[2]


def esito(riga):
    """Esito di un rilevamento simulato rispetto alla verita' scritta nella riga."""
    vera, stato = riga["vero_mmsi"], riga["stato"]
    if not vera:
        return "falso", ("riconosciuto_senza_ais" if stato == "senza_ais" else f"{stato}_a_una_nave")
    if riga["vera_scura"]:
        return "scure", ("riconosciuta_senza_ais" if stato == "senza_ais" else f"{stato}_a_un'altra_nave")
    if stato in ("abbinata", "ambigua"):
        return "con_ais", f"{stato}_{'giusta' if riga['mmsi'] == vera else 'sbagliata'}"
    return "con_ais", f"{stato}_persa"


def percentuali(c):
    n = sum(c.values())
    return {"totale": n, **{k: f"{v} ({100 * v / n:.1f}%)" for k, v in sorted(c.items())}} if n else {"totale": 0}


def prova(tracce, istanti, p, quota_scure=0.1, n_falsi=30, sigma_m=100.0, bbox=BBOX_SAR, seme=0):
    rng = random.Random(seme)
    ovest, sud, est, nord = bbox
    rilevamenti, verita = [], {}
    for k, istante in enumerate(istanti):
        t = ab.epoca(istante)
        verso = "discendente" if int(ab.iso(t)[11:13]) < 12 else "ascendente"
        scena = f"sim_{k}_{verso}"
        vere = {}
        for mmsi, tr in sorted(tracce.items()):
            s = ab.stima_posizione(tr, t, p)
            if s is None or s.metodo != "interpolata":   # verita' solo dove la posizione e' affidabile
                continue
            if not (sud <= s.lat <= nord and ovest <= s.lon <= est):
                continue
            i = bisect.bisect_left(tr.tempi, t)
            cog = next((m.cog for m in tr.messaggi[max(0, i - 1):i + 1] if m.cog is not None and m.cog < 360), 0.0)
            vere[mmsi] = (s, cog)
        densita = vicine_entro({m: (s.lat, s.lon) for m, (s, _) in vere.items()})
        for mmsi, (s, cog) in vere.items():
            lat, lon = rilevamento_simulato(s.lat, s.lon, s.sog_ms, cog, ROTTA_SATELLITE[verso], rng,
                                            sigma_m, p.doppler_s)
            did = f"{scena}_{mmsi}"
            rilevamenti.append(ab.Rilevamento(did, scena, t - 12, t + 12, lon, lat))
            verita[did] = (mmsi, densita[mmsi], round(s.sog_ms / ab.NODO_MS, 1))
        for j in range(n_falsi):
            did = f"{scena}_falso{j}"
            rilevamenti.append(ab.Rilevamento(did, scena, t - 12, t + 12, rng.uniform(ovest, est), rng.uniform(sud, nord)))
            verita[did] = ("", "", "")

    navi = sorted({m for m, _, _ in verita.values() if m})
    scure = set(rng.sample(navi, round(quota_scure * len(navi))))
    tracce_visibili = {m: tr for m, tr in tracce.items() if m not in scure}
    righe = ab.abbina(rilevamenti, tracce_visibili, p)

    totali = {"con_ais": Counter(), "scure": Counter(), "falso": Counter()}
    per_densita = {g: {"con_ais": Counter(), "scure": Counter()} for g in GRUPPI_DENSITA}
    for r in righe:
        vera, vicine, sog = verita[r["detect_id"]]
        r.update(vero_mmsi=vera, vera_scura=vera in scure, navi_vere_entro_1km=vicine, vera_sog_nodi=sog)
        gruppo, e = esito(r)
        totali[gruppo][e] += 1
        if vera:
            per_densita[gruppo_densita(vicine)][gruppo][e] += 1

    return {
        "istanti": istanti, "seme": seme, "quota_scure": quota_scure, "falsi_per_scena": n_falsi,
        "errore_posizione_sigma_m": sigma_m,
        "rilevamenti": len(rilevamenti), "navi_ais_nell_area": len(navi), "navi_scure": len(scure),
        "totale": {"navi_con_ais": percentuali(totali["con_ais"]), "navi_scure": percentuali(totali["scure"]),
                   "rilevamenti_falsi": percentuali(totali["falso"])},
        "per_densita": {g: {"navi_con_ais": percentuali(c["con_ais"]), "navi_scure": percentuali(c["scure"])}
                        for g, c in per_densita.items()},
        "parametri": asdict(p),
    }, righe


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prova dell'abbinamento con rilevamenti SAR simulati su AIS vero.")
    ap.add_argument("--ais", required=True, nargs="+")
    ap.add_argument("--istanti", nargs="+", default=ISTANTI_DEFAULT, help="passaggi simulati del satellite (UTC)")
    ap.add_argument("--quota-scure", type=float, default=0.1, help="frazione di navi senza AIS (default 0.1)")
    ap.add_argument("--falsi", type=int, default=30, help="rilevamenti falsi per scena (default 30)")
    ap.add_argument("--sigma-m", type=float, default=100.0, help="errore di posizione del SAR (default 100 m)")
    ap.add_argument("--seme", type=int, default=0)
    for nome, val in asdict(ab.Parametri()).items():
        ap.add_argument("--" + nome.replace("_", "-"), type=float, default=val, help=f"parametro di abbina.py (default {val})")
    ap.add_argument("--uscita", default=None, help="cartella dove scrivere risultati e abbinamenti (facoltativa)")
    a = ap.parse_args(argv)

    p = ab.Parametri(**{k: getattr(a, k) for k in asdict(ab.Parametri())})
    passaggi = [ab.Rilevamento(str(k), str(k), ab.epoca(i), ab.epoca(i), 0, 0) for k, i in enumerate(a.istanti)]
    ovest, sud, est, nord = BBOX_SAR
    tracce = ab.leggi_ais(a.ais, ab.finestre_scene(passaggi, p.margine_s), (ovest - 1, sud - 1, est + 1, nord + 1))
    risultato, righe = prova(tracce, a.istanti, p, a.quota_scure, a.falsi, a.sigma_m, seme=a.seme)
    print(json.dumps({k: v for k, v in risultato.items() if k != "parametri"}, indent=2, ensure_ascii=False))
    if a.uscita:
        ab.scrivi(righe, a.uscita, risultato)


if __name__ == "__main__":
    main()
