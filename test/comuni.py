"""Aiuti comuni dei test MARCS: percorsi, moduli del progetto e dati finti (tracce, statistiche, tabella
corrente, modello con pesi a caso)."""

import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
for _p in ("training/solo_training_locale", "inferenza", "valutazione"):
    if str(REPO / _p) not in sys.path:
        sys.path.insert(0, str(REPO / _p))

import inferenza_locale as inf  # noqa: E402
import train_in_locale as til  # noqa: E402
from tabella_corrente import leggi_tabella_corrente, salva_tabella_corrente  # noqa: E402

tf = til.tf
FO = til.FEATURE_ORDER
NODO_MS = til.NODO_MS
M_PER_GRADO = np.pi / 180 * til.EARTH_RADIUS_M
MODELLO_DIR = REPO / "training" / "checkpoints" / "300s"        # il modello del repository
NB_PATH = REPO / "training" / "colab" / "MARCS_colab.ipynb"


def c_e_il_modello():
    """True se il modello del repository e' nel repository (pesi, config, statistiche e tabella)."""
    return all((MODELLO_DIR / f).exists() for f in ("weights/weights_best.weights.h5", "config.json",
                                                     "normalization_stats.json", "tabella_corrente.npz"))


def traccia(n, lat0=55.5, lon0=11.0, sog=10.0, cog=0.0, dt=300, mmsi=1, inizio="2024-03-20 00:00:00"):
    """Traccia dritta a velocita' e rotta costanti, un punto ogni dt secondi."""
    t = pd.Timestamp(inizio) + pd.to_timedelta(np.arange(n) * dt, unit="s")
    d = np.arange(n) * sog * NODO_MS * dt
    lat = lat0 + np.degrees(d * np.cos(np.radians(cog)) / til.EARTH_RADIUS_M)
    lon = lon0 + np.degrees(d * np.sin(np.radians(cog)) / (til.EARTH_RADIUS_M * np.cos(np.radians(lat0))))
    return pd.DataFrame({"MMSI": mmsi, "Timestamp": t, "Latitude": lat, "Longitude": lon,
                         "SOG": float(sog), "COG": float(cog)})


def nave_ferma(n, raggio_m, sog, lat0=57.44, lon0=10.54, seed=0, mmsi=2):
    """Punti sparsi entro raggio_m metri da un centro, con SOG costante."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    r = raggio_m * np.sqrt(rng.uniform(0, 1, n)) * 0.95
    df = traccia(n, lat0, lon0, 0.0, 0.0, mmsi=mmsi)
    df["Latitude"] = lat0 + np.degrees(r * np.cos(a) / til.EARTH_RADIUS_M)
    df["Longitude"] = lon0 + np.degrees(r * np.sin(a) / (til.EARTH_RADIUS_M * np.cos(np.radians(lat0))))
    df["SOG"] = float(sog)
    return df


def stats_finte():
    """Statistiche plausibili per le 8 feature (da sequenze sintetiche)."""
    xs, ms = [], []
    for sog, cog in [(10, 0), (12, 90), (5, 200), (20, 300), (0.3, 45)]:
        x, m, _ = til.window_to_raw_sequence(traccia(32, sog=sog, cog=cog), 32, FO, 3600, False)
        xs.append(x)
        ms.append(m)
    with contextlib.redirect_stdout(io.StringIO()):
        return til.compute_stats_from_sequences(np.stack(xs), np.stack(ms), FO)


def chiave(lat, lon, cog_gradi, passo, S=32):
    """Chiave casella-settore come la calcola la cella (float32 come TensorFlow)."""
    f = np.float32
    sett = int(np.floor((cog_gradi % 360) / (360 / S))) % S
    iy = int(np.floor(f(lat) / f(passo))) + 100000
    ix = int(np.floor(f(lon) / f(passo))) + 100000
    return (iy * 1000000 + ix) * S + sett


def tabella(celle=(), passo=0.02, S=32):
    """Tabella corrente a mano. celle: (lat, lon, cog, giro dello spostamento, giro della COG), in gradi.
    Vuota: nessun giro (la base e' "va dritta")."""
    righe = sorted((chiave(la, lo, c, passo, S), np.radians(gs), np.radians(gc)) for la, lo, c, gs, gc in celle)
    return {"S": S, "parametri": {"sog_giro": [1.0, 2.0]},
            "livelli": [{"passo": passo, "chiavi": np.array([r[0] for r in righe], np.int64),
                         "d": np.array([r[1] for r in righe], np.float32),
                         "dc": np.array([r[2] for r in righe], np.float32)}]}


def conf_finta(stats, tab):
    """config.json del modello (come la scrive il training), passata per JSON."""
    return json.loads(json.dumps(til.model_config_dict(til.cfg, stats, tab)))


def modello_finto(stats=None, tab=None, seme=5):
    """(model, conf, stats, tab): il modello con pesi a caso, statistiche finte e tabella vuota."""
    stats = stats or stats_finte()
    tab = tab if tab is not None else tabella()
    conf = conf_finta(stats, tab)
    return til.build_model_from_config(conf, random_seed=seme, tabella_corrente=tab), conf, stats, tab


def salva_cartella(cartella, model, conf, stats, tab):
    """Cartella di checkpoint come quella del training: pesi, config, statistiche e tabella."""
    os.makedirs(os.path.join(cartella, "weights"), exist_ok=True)
    model.save_weights(os.path.join(cartella, "weights", "weights_best.weights.h5"))
    with open(os.path.join(cartella, "config.json"), "w") as f:
        json.dump(conf, f)
    with open(os.path.join(cartella, "normalization_stats.json"), "w") as f:
        json.dump(stats, f)
    salva_tabella_corrente(tab, os.path.join(cartella, "tabella_corrente.npz"))
