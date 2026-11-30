"""PMDS Illegal Fishing Detector — preparatore dati per la Demo UI unificata (SAR + AIS + MARCS).

Usa SOLO la libreria standard di Python (3.10+): non richiede TensorFlow o PostGIS per girare.

Modalita' d'uso (dalla radice del repository):

1) Dati reali da Oracle/PostGIS + pipeline matching di Pietro:
    python demo_ui/prepara_dati_demo.py \
        --abbinamenti matching/risultati/20250701/anomalie_rilevamenti.csv \
        --anomalie-punti matching/risultati/20250701/anomalie_punti.csv \
        --previsioni matching/risultati/20250701/previsioni_marcs.json \
        --infrastrutture sar_export/stable_infrastructure.csv \
        --out demo_ui/data/demo_bundle.json

   --previsioni (da matching/previsioni_rilevamenti.py) porta le previsioni VRNN vere sulle
   tracce dei rilevamenti abbinati: con questo file le tracce di validazione del visore non
   servono e non vengono incluse.

2) Modalita' demo pre-presentazione (usa le 20 tracce reali MARCS gia' nel repo + scena SAR
   realistica in acque danesi con effetto Doppler, dark vessels e parchi eolici/piattaforme):
    python demo_ui/prepara_dati_demo.py \
        --demo-da-visore visore/visore_inferenza.html \
        --out demo_ui/data/demo_bundle.json

Scrive sia `demo_bundle.json` (per Cloudflare Pages / web server) sia `demo_bundle.js`
(fallback per apertura diretta via doppio clic su `demo_ui/index.html` senza server).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import re
import time
from pathlib import Path

EARTH_R = 6_371_000.0
NODO_MS = 1852.0 / 3600.0
DOPPLER_S = 70.0
INCIDENZA_GRADI = 35.0
ROTTA_SAT_DESC = 190.0  # Sentinel-1 passaggio discendente tipico sulla Danimarca

# Parchi eolici offshore e piattaforme reali nelle acque danesi / Mare del Nord / Baltico
# (usati solo in modalita' --demo-da-visore finche' non si importa stable_infrastructure.csv da PostGIS)
INFRA_CLUSTERS_DEMO = [
    ("Horns Rev 1 (Wind Farm)", 55.485, 7.840, 42, 0.045, 0.065, "wind_farm"),
    ("Horns Rev 2 (Wind Farm)", 55.600, 7.580, 46, 0.040, 0.060, "wind_farm"),
    ("Horns Rev 3 (Wind Farm)", 55.702, 7.680, 32, 0.035, 0.055, "wind_farm"),
    ("Anholt Offshore Wind", 56.600, 11.210, 52, 0.075, 0.055, "wind_farm"),
    ("Kriegers Flak (Wind Farm)", 55.020, 12.900, 40, 0.055, 0.085, "wind_farm"),
    ("Rødsand / Nysted Wind", 54.545, 11.690, 38, 0.035, 0.080, "wind_farm"),
    ("Vesterhav Nord / Syd", 56.340, 8.020, 26, 0.095, 0.025, "wind_farm"),
    ("Middelgrunden / Lillgrund", 55.580, 12.760, 24, 0.065, 0.045, "wind_farm"),
    ("Samsø / Tunø Knob", 55.880, 10.560, 18, 0.045, 0.045, "wind_farm"),
    ("Danish North Sea Platforms (Tyra / Dan / Halfdan)", 55.620, 4.950, 22, 0.180, 0.350, "platform"),
    ("Baltic 1 / Arkona / Wikinger", 54.820, 14.080, 34, 0.080, 0.140, "wind_farm"),
]

# Candidate dark vessels realistiche (acque aperte / margini corridoi / zone pesca Skagerrak & Mare del Nord)
DARK_VESSELS_DEMO = [
    ("S1A_DK_DARK_001", 57.582, 8.985, 19, 4120, "Skagerrak · alta copertura AIS"),
    ("S1A_DK_DARK_002", 55.945, 7.420, 14, 6850, "Mare del Nord · margine zona pesca"),
    ("S1A_DK_DARK_003", 57.765, 10.940, 26, 2340, "Kattegat nord · vicino rotta Skagen"),
    ("S1A_DK_DARK_004", 54.865, 14.480, 11, 5290, "Mar Baltico · a sud di Bornholm"),
    ("S1A_DK_DARK_005", 56.510, 7.110, 9, 8410, "Mare del Nord · acque aperte"),
    ("S1A_DK_DARK_006", 55.340, 15.320, 16, 3760, "Baltico orientale · vicino Bornholm"),
    ("S1A_DK_DARK_007", 57.190, 11.460, 22, 2910, "Kattegat centrale · zona Anholt"),
]

VALUTAZIONE_DEFAULT = {
    "modello": "training/checkpoints/300s",
    "prese": {
        "velocita_incoerente": 0.954,
        "salto": 0.903,
        "giri_lenti": 0.669,
        "deviazione_90": 0.650,
    },
    "falsi_movimento": 0.028,
    "falsi_lente": 0.002,
    "errore_30m_modello": 503,
    "errore_30m_regola": 594,
    "errore_1h_modello": 1382,
    "errore_1h_regola": 2195,
    "errore_1h_p90_modello": 8039,
    "errore_1h_p90_regola": 13475,
    "meglio_1h": 0.662,
    "sar_benchmark_20250701": {
        "area": "Danimarca (7–15°E, 53–57°N)",
        "data": "2025-07-01",
        "scene": 8,
        "rilevamenti_grezzi": 2143,
        "infrastrutture_stabili": 1750,
        "navi_sar": 876,
    },
}


def apri_testo(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return open(path, "r", encoding="utf-8-sig", newline="")


def float_o_none(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def int_o_none(v):
    x = float_o_none(v)
    return int(round(x)) if x is not None else None


def bool_da_csv(v) -> bool:
    return str(v).strip().lower() in ("true", "1", "t", "yes", "si", "s")


def sposta(lat: float, lon: float, rotta_gradi: float, dist_m: float) -> tuple[float, float]:
    h = math.radians(rotta_gradi)
    dlat = (dist_m * math.cos(h) / EARTH_R) * 180.0 / math.pi
    dlon = (dist_m * math.sin(h) / (EARTH_R * math.cos(math.radians(lat)))) * 180.0 / math.pi
    return lat + dlat, lon + dlon


def distanza_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    f1, f2 = math.radians(lat1), math.radians(lat2)
    df, dl = f2 - f1, math.radians(lon2 - lon1)
    a = math.sin(df / 2) ** 2 + math.cos(f1) * math.cos(f2) * math.sin(dl / 2) ** 2
    return 2.0 * EARTH_R * math.asin(min(1.0, math.sqrt(a)))


def estrai_visore(path: Path) -> dict:
    """Estrae l'oggetto JSON `const D = ...;` generato da visore/crea_visore.py."""
    testo = path.read_text(encoding="utf-8")
    m = re.search(r"const D = (\{.*?\});\s*\n", testo, flags=re.DOTALL)
    if not m:
        m = re.search(r"const D = (\{.*\});", testo)
    if not m:
        raise SystemExit(f"[ERRORE] Impossibile trovare `const D = ...;` in {path}")
    return json.loads(m.group(1))


def stato_da_riga_marcs(row: dict) -> str:
    buco = bool_da_csv(row.get("buco_segnale", ""))
    if bool_da_csv(row.get("salto_impossibile", "")):
        return "x"
    if bool_da_csv(row.get("estremo", "")) and not buco:
        return "e"
    if bool_da_csv(row.get("fuori_rotta", "")):
        return "f"
    if bool_da_csv(row.get("anomalia", "")):
        return "a"
    if buco:
        return "b"
    if bool_da_csv(row.get("sospetto", "")):
        return "s"
    if str(row.get("esito_finestra", "")).strip() == "ormeggiata":
        return "m"
    storia = int_o_none(row.get("storia")) or 0
    if float_o_none(row.get("punteggio")) is not None and storia > 3:
        return "o"
    return "-"


def carica_infrastrutture_csv(path: Path) -> list[dict]:
    """Legge un export CSV da PostGIS (`stable_infrastructure`: infra_id, region, n_windows, lon, lat o geom WKT)."""
    out = []
    with apri_testo(path) as f:
        for idx, row in enumerate(csv.DictReader(f), 1):
            lat = float_o_none(row.get("lat") or row.get("detect_lat") or row.get("latitude") or row.get("y"))
            lon = float_o_none(row.get("lon") or row.get("detect_lon") or row.get("longitude") or row.get("x"))
            if (lat is None or lon is None) and row.get("geom"):
                m = re.search(r"POINT\s*\(\s*([-\d.]+)\s+([-\d.]+)\s*\)", row["geom"], flags=re.I)
                if m:
                    lon, lat = float(m.group(1)), float(m.group(2))
            if lat is None or lon is None:
                continue
            out.append({
                "id": str(row.get("infra_id") or row.get("detect_id") or f"INFRA_{idx:04d}"),
                "lat": round(lat, 5),
                "lon": round(lon, 5),
                "n_windows": int_o_none(row.get("n_windows")) or 4,
                "label": str(row.get("label") or row.get("region") or "Struttura offshore fissa"),
                "kind": str(row.get("kind") or "infrastructure"),
            })
    return out


def carica_anomalie_punti_csv(path: Path) -> dict[str, dict]:
    """Legge `anomalie_punti.csv` prodotto da matching/anomalie_rilevamenti.py e raggruppa per detect_id."""
    per_det: dict[str, list[dict]] = {}
    with apri_testo(path) as f:
        for row in csv.DictReader(f):
            det = str(row.get("detect_id") or "").strip()
            if not det:
                continue
            per_det.setdefault(det, []).append(row)

    tracce_extra = {}
    for det, righe in per_det.items():
        righe.sort(key=lambda r: str(r.get("Timestamp", "")))
        t0_str = str(righe[0].get("Timestamp", ""))
        lat, lon, sog, cog, punt, soglia, orizz, ts_list = [], [], [], [], [], [], [], []
        stati = []
        # Parsing timestamp ISO semplificato in secondi relativi
        from datetime import datetime

        def parse_ts(s: str) -> float:
            s = s.strip().replace(" ", "T").replace("Z", "")
            return datetime.fromisoformat(s).timestamp()

        t0_sec = parse_ts(t0_str) if t0_str else 0.0
        for r in righe:
            la = float_o_none(r.get("Latitude"))
            lo = float_o_none(r.get("Longitude"))
            if la is None or lo is None:
                continue
            lat.append(round(la, 5))
            lon.append(round(lo, 5))
            sog.append(round(float_o_none(r.get("SOG")) or 0.0, 1))
            cog.append(int(round(float_o_none(r.get("COG")) or 0.0)))
            p = float_o_none(r.get("punteggio"))
            sg = float_o_none(r.get("soglia"))
            oz = float_o_none(r.get("punteggio_orizzonte"))
            punt.append(round(p, 1) if p is not None else None)
            soglia.append(round(sg, 1) if sg is not None else None)
            orizz.append(round(oz, 1) if oz is not None else None)
            stati.append(stato_da_riga_marcs(r))
            try:
                ts_list.append(int(round(parse_ts(str(r.get("Timestamp", ""))) - t0_sec)))
            except ValueError:
                ts_list.append(len(ts_list) * 300)

        if not lat:
            continue
        sog_sorted = sorted(sog)
        sog_med = sog_sorted[len(sog_sorted) // 2]
        ore = round((ts_list[-1] - ts_list[0]) / 3600.0, 1) if len(ts_list) > 1 else 0.0
        tracce_extra[det] = {
            "mmsi": int_o_none(righe[0].get("MMSI")) or 0,
            "giorno": t0_str[:10],
            "inizio": t0_str[:19],
            "ore": ore,
            "sog_mediana": sog_med,
            "tipo": "veloce" if sog_med >= 6.0 else "lenta",
            "scenari": {
                "nessuna": {
                    "i0": None,
                    "t": ts_list,
                    "lat": lat,
                    "lon": lon,
                    "sog": sog,
                    "cog": cog,
                    "modelli": {
                        "300s": {
                            "punt": punt,
                            "soglia": soglia,
                            "orizz": orizz,
                            "stato": "".join(stati),
                            "orig": [],
                            "pla": "",
                            "plo": "",
                            "pt": "",
                            "vla": "",
                            "vlo": "",
                            "err": [],
                        }
                    },
                }
            },
        }
    return tracce_extra


def costruisci_demo_da_visore(visore: dict, seed: int = 42) -> dict:
    """Genera una scena SAR + Matching coerente ancorata alle 20 tracce reali MARCS del visore."""
    rng = random.Random(seed)
    tracce = visore["tracce"]

    # 1. Infrastrutture fisse realistiche nelle acque danesi (parchi eolici + piattaforme Mare del Nord)
    infrastrutture = []
    infra_id = 1
    for nome, clat, clon, count, rlat, rlon, kind in INFRA_CLUSTERS_DEMO:
        for _ in range(count):
            la = clat + rng.uniform(-rlat, rlat)
            lo = clon + rng.uniform(-rlon, rlon)
            infrastrutture.append({
                "id": f"INF_{infra_id:04d}",
                "lat": round(la, 5),
                "lon": round(lo, 5),
                "n_windows": rng.choice([3, 4, 4, 4]),
                "label": nome,
                "kind": kind,
            })
            infra_id += 1

    # 2. Rilevamenti SAR per le 20 navi reali MARCS (simulando il passaggio Sentinel-1 con effetto Doppler)
    rilevamenti = []
    vista = math.radians(ROTTA_SAT_DESC + 90.0)
    for ti, tr in enumerate(tracce):
        sc = tr["scenari"]["nessuna"]
        m = sc["modelli"][visore["modelli"][0]]
        n = len(sc["lat"])
        # Scegli un punto interessante vicino al centro (o vicino alle anomalie reali se presenti)
        anom_idx = [i for i, c in enumerate(m["stato"]) if c in "aefx"]
        if anom_idx:
            pi = anom_idx[len(anom_idx) // 2]
        else:
            pi = n // 2

        ais_lat = sc["lat"][pi]
        ais_lon = sc["lon"][pi]
        sog_kn = sc["sog"][pi]
        cog_deg = sc["cog"][pi]
        sog_ms = max(sog_kn, 0.0) * NODO_MS
        v_rad = sog_ms * math.cos(math.radians(cog_deg) - vista) * math.sin(math.radians(INCIDENZA_GRADI))
        # Spostamento Doppler in azimut + rumore radar
        d_lat, d_lon = sposta(ais_lat, ais_lon, ROTTA_SAT_DESC, -DOPPLER_S * v_rad)
        d_lat, d_lon = sposta(d_lat, d_lon, rng.uniform(0, 360), abs(rng.gauss(0, 35.0)))

        dist = round(distanza_m(ais_lat, ais_lon, d_lat, d_lon))
        eta_s = rng.randint(4, 95)
        tol = round(180.0 + DOPPLER_S * sog_ms + 12.5 * sog_ms + 0.5 * eta_s * max(sog_ms, 2.0))
        tol = max(tol, dist + 90)

        # Calcolo metriche MARCS reali dalla traccia
        stato_str = m["stato"]
        n_anom = sum(c in "aefx" for c in stato_str)
        n_fuori = stato_str.count("f")
        n_salti = stato_str.count("x")
        n_buchi = stato_str.count("b")
        # Anomalie entro +-1 ora dal passaggio simulato (12 punti a 300 s)
        vicino = [i for i in range(max(0, pi - 12), min(n, pi + 13)) if stato_str[i] in "aefx"]
        margini = [
            round(p - sg, 2)
            for p, sg in zip(m["punt"], m["soglia"])
            if p is not None and sg is not None
        ]
        margine_min = min(margini) if margini else None

        stato_match = "ambigua" if ti in (4, 14) else "abbinata"
        secondo_mmsi = str(tracce[(ti + 1) % len(tracce)]["mmsi"]) if stato_match == "ambigua" else ""
        secondo_dist = round(dist * 1.28 + 45) if stato_match == "ambigua" else None

        rilevamenti.append({
            "detect_id": f"S1A_DK_{ti + 1:03d}",
            "scene_id": "S1A_IW_GRDH_1SDV_20250701T053112_DK",
            "tempo_scena": tr["inizio"][:10] + "T05:31:12Z",
            "detect_lat": round(d_lat, 5),
            "detect_lon": round(d_lon, 5),
            "ais_lat": round(ais_lat, 5),
            "ais_lon": round(ais_lon, 5),
            "ais_point_idx": pi,
            "stato": stato_match,
            "mmsi": str(tr["mmsi"]),
            "track_index": ti,
            "distanza_m": dist,
            "tolleranza_m": tol,
            "metodo": "interpolazione" if eta_s < 45 else "proiezione",
            "eta_ais_s": eta_s,
            "sog_nodi": round(sog_kn, 1),
            "cog_gradi": int(cog_deg),
            "tipo_nave": "Fishing" if tr["tipo"] == "lenta" else "Cargo / Tanker",
            "lunghezza": rng.randint(18, 42) if tr["tipo"] == "lenta" else rng.randint(85, 195),
            "n_candidati": 2 if stato_match == "ambigua" else 1,
            "secondo_mmsi": secondo_mmsi,
            "secondo_distanza_m": secondo_dist,
            "navi_ais_vicine": rng.randint(8, 34),
            "nave_ais_piu_vicina_m": dist,
            "esito_marcs": "valutata",
            "anomalie_traccia": n_anom,
            "anomalie_vicino_passaggio": len(vicino),
            "fuori_rotta": n_fuori,
            "salti_impossibili": n_salti,
            "buchi_segnale": n_buchi,
            "punteggio_meno_soglia_min": margine_min,
            "buco_ais_al_passaggio_min": round(rng.uniform(0.3, 4.8), 1) if n_anom == 0 else round(rng.uniform(6.5, 22.0), 1),
            "nota_zona": "Traccia reale di validazione MARCS abbinata a rilevamento SAR simulato (modello Doppler Sentinel-1)",
        })

    # 3. Aggiungi 2 rilevamenti "contesa" (es. ambiguita' azimut / doppione SAR vicino a navi veloci)
    for idx_cont, base_i in enumerate((2, 8), 1):
        base = rilevamenti[base_i]
        c_lat, c_lon = sposta(base["detect_lat"], base["detect_lon"], ROTTA_SAT_DESC, 320.0 * idx_cont)
        rilevamenti.append({
            "detect_id": f"S1A_DK_CONT_{idx_cont:02d}",
            "scene_id": base["scene_id"],
            "tempo_scena": base["tempo_scena"],
            "detect_lat": round(c_lat, 5),
            "detect_lon": round(c_lon, 5),
            "ais_lat": None,
            "ais_lon": None,
            "ais_point_idx": None,
            "stato": "contesa",
            "mmsi": "",
            "track_index": None,
            "distanza_m": None,
            "tolleranza_m": base["tolleranza_m"],
            "metodo": "",
            "eta_ais_s": None,
            "sog_nodi": None,
            "cog_gradi": None,
            "tipo_nave": "",
            "lunghezza": None,
            "n_candidati": 1,
            "secondo_mmsi": base["mmsi"],
            "secondo_distanza_m": base["distanza_m"] + 290,
            "navi_ais_vicine": base["navi_ais_vicine"],
            "nave_ais_piu_vicina_m": base["distanza_m"] + 290,
            "esito_marcs": None,
            "anomalie_traccia": 0,
            "anomalie_vicino_passaggio": 0,
            "fuori_rotta": 0,
            "salti_impossibili": 0,
            "buchi_segnale": 0,
            "punteggio_meno_soglia_min": None,
            "buco_ais_al_passaggio_min": None,
            "nota_zona": "Probabile eco/ambiguita' SAR contesa con una nave gia' abbinata meglio",
        })

    # 4. Aggiungi candidate Dark Vessels (`senza_ais`)
    for det_id, dlat, dlon, vicine, piu_vic_m, nota in DARK_VESSELS_DEMO:
        rilevamenti.append({
            "detect_id": det_id,
            "scene_id": "S1A_IW_GRDH_1SDV_20250701T053112_DK",
            "tempo_scena": "2025-07-01T05:31:12Z",
            "detect_lat": dlat,
            "detect_lon": dlon,
            "ais_lat": None,
            "ais_lon": None,
            "ais_point_idx": None,
            "stato": "senza_ais",
            "mmsi": "",
            "track_index": None,
            "distanza_m": None,
            "tolleranza_m": None,
            "metodo": "",
            "eta_ais_s": None,
            "sog_nodi": None,
            "cog_gradi": None,
            "tipo_nave": "",
            "lunghezza": None,
            "n_candidati": 0,
            "secondo_mmsi": "",
            "secondo_distanza_m": None,
            "navi_ais_vicine": vicine,
            "nave_ais_piu_vicina_m": piu_vic_m,
            "esito_marcs": None,
            "anomalie_traccia": 0,
            "anomalie_vicino_passaggio": 0,
            "fuori_rotta": 0,
            "salti_impossibili": 0,
            "buchi_segnale": 0,
            "punteggio_meno_soglia_min": None,
            "buco_ais_al_passaggio_min": None,
            "nota_zona": nota,
        })

    return {
        "meta": {
            "modalita": "demo_ibrida",
            "titolo": "Danimarca · Scena Demo SAR + 20 Tracce MARCS Reali",
            "sottotitolo": "Tracce, previsioni VRNN e punteggi MARCS reali (validazione 300s) integrati con scena SAR Sentinel-1 e infrastrutture offshore danesi.",
            "creato": time.strftime("%Y-%m-%d %H:%M"),
            "regione": "denmark",
            "bbox": [4.5, 54.2, 16.5, 58.3],
        },
        "benchmark": VALUTAZIONE_DEFAULT,
        "infrastrutture": infrastrutture,
        "rilevamenti": rilevamenti,
        "marcs": visore,
    }


def costruisci_da_reali(
    abbinamenti_path: Path,
    anomalie_punti_path: Path | None,
    infra_path: Path | None,
    visore_path: Path | None,
    previsioni_path: Path | None = None,
) -> dict:
    """Costruisce il bundle dai CSV reali di Pietro (`matching/`) e Tito (`sar/`)."""
    previsioni = {}
    if previsioni_path:
        with apri_testo(previsioni_path) as f:
            prev = json.load(f)
        previsioni = {str(t.pop("detect_id")): t for t in prev.pop("tracce")}
        visore = {**prev, "tracce": []}
    else:
        visore = estrai_visore(visore_path) if visore_path and visore_path.exists() else None
    visore = visore or {
        "modelli": ["300s"],
        "pesi": {"300s": "best"},
        "test": ["nessuna"],
        "scala": 1e4,
        "orizzonti_s": [1800, 3600, 7200],
        "n_futuro": 24,
        "n_ventaglio": 6,
        "orizzonte": {"300s": {"soglia": -111.0, "minuti": 30, "sog_cancello": 2.0}},
        "buco_s": 900.0,
        "creato": time.strftime("%Y-%m-%d %H:%M"),
        "tracce": [],
    }

    tracce_extra = carica_anomalie_punti_csv(anomalie_punti_path) if anomalie_punti_path else {}
    mmsi_to_visore_idx = {str(t["mmsi"]): i for i, t in enumerate(visore["tracce"])}
    tracce = list(visore["tracce"])

    rilevamenti = []
    lats, lons = [], []
    with apri_testo(abbinamenti_path) as f:
        for row in csv.DictReader(f):
            dlat = float_o_none(row.get("detect_lat"))
            dlon = float_o_none(row.get("detect_lon"))
            if dlat is None or dlon is None:
                continue
            lats.append(dlat)
            lons.append(dlon)
            det_id = str(row.get("detect_id", "")).strip()
            mmsi = str(row.get("mmsi", "")).strip()
            stato = str(row.get("stato", "senza_ais")).strip()

            track_idx = None
            ais_lat, ais_lon, ais_pi = None, None, None
            if det_id in previsioni:
                track_idx = len(tracce)
                tracce.append(previsioni[det_id])
            elif det_id in tracce_extra:
                track_idx = len(tracce)
                tracce.append(tracce_extra[det_id])
            elif mmsi and mmsi in mmsi_to_visore_idx:
                track_idx = mmsi_to_visore_idx[mmsi]

            if track_idx is not None:
                sc = tracce[track_idx]["scenari"]["nessuna"]
                if sc["lat"]:
                    # Punto AIS piu' vicino geograficamente al rilevamento SAR
                    ais_pi = min(
                        range(len(sc["lat"])),
                        key=lambda i: distanza_m(dlat, dlon, sc["lat"][i], sc["lon"][i]),
                    )
                    ais_lat = sc["lat"][ais_pi]
                    ais_lon = sc["lon"][ais_pi]

            rilevamenti.append({
                "detect_id": det_id,
                "scene_id": str(row.get("scene_id", "")).strip(),
                "tempo_scena": str(row.get("tempo_scena", "")).strip(),
                "detect_lat": round(dlat, 5),
                "detect_lon": round(dlon, 5),
                "ais_lat": round(ais_lat, 5) if ais_lat is not None else None,
                "ais_lon": round(ais_lon, 5) if ais_lon is not None else None,
                "ais_point_idx": ais_pi,
                "stato": stato,
                "mmsi": mmsi,
                "track_index": track_idx,
                "distanza_m": int_o_none(row.get("distanza_m")),
                "tolleranza_m": int_o_none(row.get("tolleranza_m")),
                "metodo": str(row.get("metodo", "")).strip(),
                "eta_ais_s": int_o_none(row.get("eta_ais_s")),
                "sog_nodi": float_o_none(row.get("sog_nodi")),
                "cog_gradi": None,
                "tipo_nave": str(row.get("tipo_nave", "")).strip(),
                "lunghezza": float_o_none(row.get("lunghezza")),
                "n_candidati": int_o_none(row.get("n_candidati")) or 0,
                "secondo_mmsi": str(row.get("secondo_mmsi", "")).strip(),
                "secondo_distanza_m": int_o_none(row.get("secondo_distanza_m")),
                "navi_ais_vicine": int_o_none(row.get("navi_ais_vicine")) or 0,
                "nave_ais_piu_vicina_m": int_o_none(row.get("nave_ais_piu_vicina_m")),
                "esito_marcs": str(row.get("esito_marcs", "")).strip() or None,
                "anomalie_traccia": int_o_none(row.get("anomalie_traccia")) or 0,
                "anomalie_vicino_passaggio": int_o_none(row.get("anomalie_vicino_passaggio")) or 0,
                "fuori_rotta": int_o_none(row.get("fuori_rotta")) or 0,
                "salti_impossibili": int_o_none(row.get("salti_impossibili")) or 0,
                "buchi_segnale": int_o_none(row.get("buchi_segnale")) or 0,
                "punteggio_meno_soglia_min": float_o_none(row.get("punteggio_meno_soglia_min")),
                "buco_ais_al_passaggio_min": float_o_none(row.get("buco_ais_al_passaggio_min")),
                "nota_zona": "",
            })

    infrastrutture = carica_infrastrutture_csv(infra_path) if infra_path else []
    visore["tracce"] = tracce
    bbox = [min(lons), min(lats), max(lons), max(lats)] if lats else [7.0, 53.0, 15.0, 57.0]

    return {
        "meta": {
            "modalita": "reale",
            "titolo": f"Dati Reali SAR + AIS + MARCS ({abbinamenti_path.name})",
            "sottotitolo": "Export diretto da PostGIS / Sentinel-1 + pipeline matching SAR-AIS + anomalie MARCS.",
            "creato": time.strftime("%Y-%m-%d %H:%M"),
            "regione": "denmark",
            "bbox": [round(x, 3) for x in bbox],
        },
        "benchmark": VALUTAZIONE_DEFAULT,
        "infrastrutture": infrastrutture,
        "rilevamenti": rilevamenti,
        "marcs": visore,
    }


def scrivi_bundle(bundle: dict, out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    testo = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False)
    out_json.write_text(testo, encoding="utf-8")
    out_js = out_json.with_suffix(".js")
    out_js.write_text(f"window.__DEMO_DATA__ = {testo};\n", encoding="utf-8")
    print(
        f"Scritto {out_json} ({out_json.stat().st_size / 1e6:.2f} MB) + {out_js.name}: "
        f"{len(bundle['rilevamenti'])} rilevamenti SAR, "
        f"{len(bundle['infrastrutture'])} infrastrutture, "
        f"{len(bundle['marcs']['tracce'])} tracce MARCS."
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepara il bundle JSON/JS per la Demo UI unificata SAR+AIS+MARCS.")
    ap.add_argument("--demo-da-visore", type=Path, help="Costruisce il bundle demo da visore/visore_inferenza.html")
    ap.add_argument("--abbinamenti", type=Path, help="abbinamenti.csv o anomalie_rilevamenti.csv di matching/")
    ap.add_argument("--anomalie-punti", type=Path, help="anomalie_punti.csv di matching/anomalie_rilevamenti.py")
    ap.add_argument("--previsioni", type=Path, help="previsioni_marcs.json di matching/previsioni_rilevamenti.py")
    ap.add_argument("--infrastrutture", type=Path, help="Export CSV di stable_infrastructure da PostGIS")
    ap.add_argument("--visore", type=Path, help="Opzionale: visore_inferenza.html per arricchire tracce/previsioni")
    ap.add_argument("--seme", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("demo_ui/data/demo_bundle.json"))
    args = ap.parse_args(argv)

    if args.abbinamenti:
        bundle = costruisci_da_reali(args.abbinamenti, args.anomalie_punti, args.infrastrutture, args.visore,
                                     args.previsioni)
    elif args.demo_da_visore:
        visore = estrai_visore(args.demo_da_visore)
        bundle = costruisci_demo_da_visore(visore, seed=args.seme)
    else:
        ap.error("Specifica --demo-da-visore oppure --abbinamenti")

    scrivi_bundle(bundle, args.out)


if __name__ == "__main__":
    main()
