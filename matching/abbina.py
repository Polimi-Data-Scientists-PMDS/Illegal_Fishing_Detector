"""
Abbinamento fra rilevamenti SAR (Sentinel-1) e navi AIS.

Per ogni scena SAR si stima dove era ogni nave AIS a meta' dell'acquisizione e si
associa ogni rilevamento alla nave piu' vicina, se e' dentro una tolleranza che tiene
conto di:
  - errore di posizione del SAR e dell'AIS (raggio_base_m);
  - spostamento in azimut delle navi in movimento nell'immagine SAR (effetto Doppler):
    una nave con velocita' radiale v appare spostata lungo la traccia del satellite di
    circa (R/V) * v, con R/V ~ 115 s per Sentinel-1. La velocita' radiale e' al massimo
    SOG * sin(incidenza), con incidenza ~ 30-45 gradi in modalita' IW: senza la rotta del
    satellite si usa il caso peggiore, doppler_s * SOG con doppler_s = 115 * sin(37) ~ 70 s;
  - durata della scena (il rilevamento puo' essere in qualunque istante della finestra);
  - eta' del dato AIS usato per la stima.

Le coppie si assegnano una a una, dalla piu' sicura (distanza / tolleranza piu'
piccola). Ogni rilevamento finisce in uno di questi stati:
  abbinata   una sola nave compatibile, o la migliore e' nettamente piu' vicina delle altre
  ambigua    abbinata alla migliore, ma un'altra nave e' compatibile quasi quanto lei
  contesa    c'erano navi compatibili, ma sono gia' state abbinate a rilevamenti migliori
             (spesso un doppione SAR della stessa nave, per esempio un'ambiguita' in azimut)
  senza_ais  nessuna nave AIS compatibile: candidata nave "scura" (AIS spento o assente)
"senza_ais" non e' una prova: la nave puo' non essere obbligata all'AIS, essere fuori dalla
copertura dei ricevitori, o il rilevamento puo' essere un falso positivo del SAR. La colonna
navi_ais_vicine dice quante navi AIS c'erano entro raggio_vicine_m (copertura della zona).

Ingressi:
  SAR: CSV con detect_id, scene_id, start_time, end_time, detect_lon, detect_lat
       (le colonne della vista `vessels` della pipeline SAR; tempi UTC)
  AIS: CSV (anche .gz) di matching/prepara_ais.py

Uso (dalla radice del repo):
    python3 matching/abbina.py --sar vessels_20250701.csv \\
        --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz --uscita risultati/20250701

Uscita: abbinamenti.csv (una riga per rilevamento) e riassunto.json.
Solo libreria standard.
"""

import argparse
import bisect
import csv
import gzip
import json
import math
import os
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

R_TERRA_M = 6371008.8
NODO_MS = 1852.0 / 3600.0
COLONNE_SAR = ("detect_id", "scene_id", "start_time", "end_time", "detect_lon", "detect_lat")


@dataclass
class Parametri:
    margine_s: float = 900.0         # AIS letto prima e dopo ogni scena
    max_buco_interp_s: float = 600.0  # interpolazione solo fra messaggi distanti al massimo cosi'
    max_eta_s: float = 600.0         # stima da un solo messaggio se non piu' vecchio di cosi'
    raggio_base_m: float = 500.0     # errore di posizione SAR + AIS
    doppler_s: float = 70.0          # (R/V) * sin(incidenza): spostamento in azimut per m/s di SOG
    incertezza_ms: float = 1.0       # errore in piu' per ogni secondo di stima da un messaggio solo
    max_vel_nodi: float = 50.0       # sopra questa velocita' implicita l'interpolazione non si usa
    rapporto_ambiguo: float = 1.5    # seconda nave entro 1.5 volte il punteggio della prima: ambigua
    raggio_vicine_m: float = 20000.0  # per contare le navi AIS vicine (copertura)


@dataclass
class Rilevamento:
    detect_id: str
    scene_id: str
    inizio: float
    fine: float
    lon: float
    lat: float

    @property
    def meta(self):
        return 0.5 * (self.inizio + self.fine)

    @property
    def semidurata(self):
        return 0.5 * (self.fine - self.inizio)


@dataclass
class Messaggio:
    t: float
    lat: float
    lon: float
    sog: float | None
    cog: float | None


@dataclass
class Traccia:
    mmsi: str
    tipo_nave: str = ""
    lunghezza: str = ""
    messaggi: list = field(default_factory=list)
    tempi: list = field(default_factory=list)

    def chiudi(self):
        """Ordina per tempo e toglie i doppioni (stesso istante: stesso messaggio da piu' stazioni)."""
        self.messaggi.sort(key=lambda m: m.t)
        unici = []
        for m in self.messaggi:
            if unici and unici[-1].t == m.t:
                continue
            unici.append(m)
        self.messaggi = unici
        self.tempi = [m.t for m in unici]


# ── tempo e geometria ──────────────────────────────────────────────────────────

def epoca(s):
    """ISO 8601 (con 'Z', '+00:00' o senza fuso = UTC; anche con spazio) -> secondi dall'epoca."""
    s = s.strip().replace(" ", "T")
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    d = datetime.fromisoformat(s)
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def distanza_m(lat1, lon1, lat2, lon2):
    f1, f2 = math.radians(lat1), math.radians(lat2)
    df, dl = f2 - f1, math.radians(lon2 - lon1)
    a = math.sin(df / 2) ** 2 + math.cos(f1) * math.cos(f2) * math.sin(dl / 2) ** 2
    return 2 * R_TERRA_M * math.asin(min(1.0, math.sqrt(a)))


def sposta(lat, lon, rotta_gradi, metri):
    """Punto a `metri` da (lat, lon) lungo la rotta (approssimazione locale, va bene sotto ~50 km)."""
    r = math.radians(rotta_gradi)
    dlat = metri * math.cos(r) / R_TERRA_M
    dlon = metri * math.sin(r) / (R_TERRA_M * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)


def numero(s):
    s = (s or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


# ── lettura ────────────────────────────────────────────────────────────────────

def apri(path):
    return gzip.open(path, "rt", newline="") if str(path).endswith(".gz") else open(path, newline="")


def leggi_sar(path):
    with apri(path) as f:
        r = csv.DictReader(f)
        mancanti = [c for c in COLONNE_SAR if c not in (r.fieldnames or [])]
        if mancanti:
            raise SystemExit(f"{path}: mancano le colonne {mancanti}")
        out, visti = [], set()
        for n, row in enumerate(r, start=2):
            try:
                d = Rilevamento(row["detect_id"], row["scene_id"], epoca(row["start_time"]),
                                epoca(row["end_time"]), float(row["detect_lon"]), float(row["detect_lat"]))
            except ValueError as e:
                raise SystemExit(f"{path}, riga {n}: {e}")
            if d.fine < d.inizio:
                raise SystemExit(f"{path}, riga {n}: end_time prima di start_time")
            if d.detect_id in visti:
                raise SystemExit(f"{path}, riga {n}: detect_id ripetuto {d.detect_id}")
            visti.add(d.detect_id)
            out.append(d)
    return out


def finestre_scene(rilevamenti, margine_s):
    """[(inizio, fine)] delle scene allargate del margine, unite se si sovrappongono."""
    per_scena = defaultdict(list)
    for d in rilevamenti:
        per_scena[d.scene_id].append(d)
    intervalli = sorted((min(d.inizio for d in ds) - margine_s, max(d.fine for d in ds) + margine_s)
                        for ds in per_scena.values())
    uniti = []
    for a, b in intervalli:
        if uniti and a <= uniti[-1][1]:
            uniti[-1][1] = max(uniti[-1][1], b)
        else:
            uniti.append([a, b])
    return uniti


def leggi_ais(paths, finestre=None, bbox=None):
    """Tracce per MMSI dai CSV di prepara_ais.py, solo dentro le finestre di tempo e il bbox."""
    inizi = [a for a, _ in finestre] if finestre else None
    tracce = {}
    for path in paths:
        with apri(path) as f:
            for row in csv.DictReader(f):
                t = epoca(row["timestamp"])
                if finestre:
                    i = bisect.bisect_right(inizi, t) - 1
                    if i < 0 or t > finestre[i][1]:
                        continue
                lat, lon = float(row["lat"]), float(row["lon"])
                if bbox and not (bbox[1] <= lat <= bbox[3] and bbox[0] <= lon <= bbox[2]):
                    continue
                tr = tracce.get(row["mmsi"])
                if tr is None:
                    tr = tracce[row["mmsi"]] = Traccia(row["mmsi"])
                tr.tipo_nave = row.get("tipo_nave") or tr.tipo_nave
                tr.lunghezza = row.get("lunghezza") or tr.lunghezza
                tr.messaggi.append(Messaggio(t, lat, lon, numero(row.get("sog")), numero(row.get("cog"))))
    for tr in tracce.values():
        tr.chiudi()
    return tracce


# ── stima della posizione ──────────────────────────────────────────────────────

@dataclass
class Stima:
    lat: float
    lon: float
    sog_ms: float   # velocita' usata per la tolleranza
    eta_s: float    # distanza in tempo dal messaggio AIS piu' vicino
    metodo: str     # interpolata | da_rotta | fermo


def stima_posizione(tr, t, p):
    """Dove era la nave all'istante t: interpolazione fra due messaggi vicini, altrimenti
    proiezione dal messaggio piu' vicino con velocita' e rotta (o posizione ferma senza)."""
    i = bisect.bisect_left(tr.tempi, t)
    prima = tr.messaggi[i - 1] if i > 0 else None
    dopo = tr.messaggi[i] if i < len(tr.messaggi) else None
    if dopo is not None and dopo.t == t:
        return Stima(dopo.lat, dopo.lon, (dopo.sog or 0.0) * NODO_MS, 0.0, "interpolata")

    if prima and dopo and dopo.t - prima.t <= p.max_buco_interp_s:
        dt = dopo.t - prima.t
        v = distanza_m(prima.lat, prima.lon, dopo.lat, dopo.lon) / dt
        if v <= p.max_vel_nodi * NODO_MS:
            f = (t - prima.t) / dt
            sogs = [m.sog for m in (prima, dopo) if m.sog is not None]
            sog_ms = max(v, (sum(sogs) / len(sogs)) * NODO_MS if sogs else 0.0)
            return Stima(prima.lat + f * (dopo.lat - prima.lat), prima.lon + f * (dopo.lon - prima.lon),
                         sog_ms, min(t - prima.t, dopo.t - t), "interpolata")

    vicini = [m for m in (prima, dopo) if m is not None and abs(m.t - t) <= p.max_eta_s]
    if not vicini:
        return None
    m = min(vicini, key=lambda m: abs(m.t - t))
    dt = t - m.t                         # positivo: si proietta in avanti; negativo: indietro
    sog_ms = (m.sog or 0.0) * NODO_MS
    if m.sog and m.cog is not None and m.sog >= 0.5 and m.cog < 360:
        lat, lon = sposta(m.lat, m.lon, m.cog, sog_ms * dt)
        return Stima(lat, lon, sog_ms, abs(dt), "da_rotta")
    return Stima(m.lat, m.lon, sog_ms, abs(dt), "fermo")


def tolleranza_m(stima, semidurata_s, p):
    return (p.raggio_base_m
            + p.doppler_s * stima.sog_ms
            + semidurata_s * stima.sog_ms
            + p.incertezza_ms * (stima.eta_s if stima.metodo != "interpolata" else 0.0))


# ── abbinamento ────────────────────────────────────────────────────────────────

def abbina_scena(rilevamenti, tracce, p):
    """Abbina i rilevamenti di una scena alle navi AIS. Rende una riga (dict) per rilevamento."""
    t = sum(d.meta for d in rilevamenti) / len(rilevamenti)
    semidurata = max(d.semidurata for d in rilevamenti) + max(abs(d.meta - t) for d in rilevamenti)
    stime = {}
    for mmsi, tr in tracce.items():
        s = stima_posizione(tr, t, p)
        if s is not None:
            stime[mmsi] = s

    # candidati: (punteggio, detect_id, mmsi, distanza, tolleranza)
    candidati = defaultdict(list)
    vicine = defaultdict(int)
    piu_vicina = {}
    gradi_lat = p.raggio_vicine_m / 111_000
    for d in rilevamenti:
        gradi_lon = gradi_lat / max(0.1, math.cos(math.radians(d.lat)))
        for mmsi, s in stime.items():
            if abs(s.lat - d.lat) > gradi_lat or abs(s.lon - d.lon) > gradi_lon:
                continue
            dist = distanza_m(d.lat, d.lon, s.lat, s.lon)
            if dist <= p.raggio_vicine_m:
                vicine[d.detect_id] += 1
                if dist < piu_vicina.get(d.detect_id, (math.inf,))[0]:
                    piu_vicina[d.detect_id] = (dist, mmsi)
            tol = tolleranza_m(s, semidurata, p)
            if dist <= tol:
                candidati[d.detect_id].append((dist / tol, d.detect_id, mmsi, dist, tol))

    coppie = sorted(c for cs in candidati.values() for c in cs)
    preso_det, preso_nave = {}, set()
    for c in coppie:
        _, det, mmsi, _, _ = c
        if det in preso_det or mmsi in preso_nave:
            continue
        preso_det[det] = c
        preso_nave.add(mmsi)

    righe = []
    for d in rilevamenti:
        cs = sorted(candidati.get(d.detect_id, []))
        scelta = preso_det.get(d.detect_id)
        riga = {
            "detect_id": d.detect_id, "scene_id": d.scene_id, "tempo_scena": iso(t),
            "detect_lat": round(d.lat, 6), "detect_lon": round(d.lon, 6),
            "stato": "", "mmsi": "", "distanza_m": "", "tolleranza_m": "", "metodo": "", "eta_ais_s": "",
            "sog_nodi": "", "tipo_nave": "", "lunghezza": "",
            "n_candidati": len(cs), "secondo_mmsi": "", "secondo_distanza_m": "",
            "navi_ais_vicine": vicine.get(d.detect_id, 0),
            "nave_ais_piu_vicina_m": round(piu_vicina[d.detect_id][0]) if d.detect_id in piu_vicina else "",
        }
        if scelta:
            punteggio, _, mmsi, dist, tol = scelta
            altri = [c for c in cs if c[2] != mmsi]
            ambigua = bool(altri) and altri[0][0] < p.rapporto_ambiguo * max(punteggio, 1e-9)
            s, tr = stime[mmsi], tracce[mmsi]
            riga.update(stato="ambigua" if ambigua else "abbinata", mmsi=mmsi, distanza_m=round(dist),
                        tolleranza_m=round(tol), metodo=s.metodo, eta_ais_s=round(s.eta_s),
                        sog_nodi=round(s.sog_ms / NODO_MS, 1), tipo_nave=tr.tipo_nave, lunghezza=tr.lunghezza)
            if altri:
                riga.update(secondo_mmsi=altri[0][2], secondo_distanza_m=round(altri[0][3]))
        elif cs:
            riga.update(stato="contesa", secondo_mmsi=cs[0][2], secondo_distanza_m=round(cs[0][3]))
        else:
            riga["stato"] = "senza_ais"
        righe.append(riga)
    return righe


def abbina(rilevamenti, tracce, p=None):
    p = p or Parametri()
    per_scena = defaultdict(list)
    for d in rilevamenti:
        per_scena[d.scene_id].append(d)
    righe = []
    for scena in sorted(per_scena, key=lambda s: min(d.inizio for d in per_scena[s])):
        righe.extend(abbina_scena(per_scena[scena], tracce, p))
    return righe


def riassunto(righe, p, ingressi):
    conti = defaultdict(int)
    for r in righe:
        conti[r["stato"]] += 1
    return {
        "rilevamenti": len(righe),
        "stati": dict(sorted(conti.items())),
        "scene": len({r["scene_id"] for r in righe}),
        "navi_abbinate": len({r["mmsi"] for r in righe if r["mmsi"]}),
        "parametri": asdict(p),
        "ingressi": ingressi,
    }


def scrivi(righe, cartella, info):
    os.makedirs(cartella, exist_ok=True)
    with open(os.path.join(cartella, "abbinamenti.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(righe[0].keys()) if righe else ["detect_id"])
        w.writeheader()
        w.writerows(righe)
    with open(os.path.join(cartella, "riassunto.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Abbina i rilevamenti SAR alle navi AIS.")
    ap.add_argument("--sar", required=True, help="CSV dei rilevamenti SAR")
    ap.add_argument("--ais", required=True, nargs="+", help="CSV AIS di prepara_ais.py (.csv o .csv.gz)")
    ap.add_argument("--uscita", required=True, help="cartella di uscita")
    for nome, val in asdict(Parametri()).items():
        ap.add_argument("--" + nome.replace("_", "-"), type=float, default=val, help=f"default {val}")
    a = ap.parse_args(argv)
    p = Parametri(**{k: getattr(a, k) for k in asdict(Parametri())})

    rilevamenti = leggi_sar(a.sar)
    if not rilevamenti:
        raise SystemExit(f"{a.sar}: nessun rilevamento")
    gradi = 1.0
    bbox = (min(d.lon for d in rilevamenti) - gradi, min(d.lat for d in rilevamenti) - gradi,
            max(d.lon for d in rilevamenti) + gradi, max(d.lat for d in rilevamenti) + gradi)
    tracce = leggi_ais(a.ais, finestre_scene(rilevamenti, p.margine_s), bbox)
    righe = abbina(rilevamenti, tracce, p)
    info = riassunto(righe, p, {"sar": a.sar, "ais": a.ais, "navi_ais_lette": len(tracce)})
    scrivi(righe, a.uscita, info)
    print(json.dumps({k: info[k] for k in ("rilevamenti", "scene", "stati", "navi_abbinate")}, indent=2))


if __name__ == "__main__":
    main()
