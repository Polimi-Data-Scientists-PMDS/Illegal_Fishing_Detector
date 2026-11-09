"""Regola 'va dritta' sul passo dopo: con il tempo vero del ping dopo e con il delta_t del passo prima."""
import sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import orizzonti as oz
oz.MAX_TRATTI = 3000
from orizzonti import DATASET_BASE, avanza_dritto, haversine_m, til
fo8, T, max_dt = til.FEATURE_ORDER, til.cfg.seq_len, til.MAX_DELTA_T_SECONDS
files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
tr, _ = oz.tratti_lunghi(files, np.random.default_rng(0))
u = oz.N_ST - 1
lat = np.stack([t["Latitude"].to_numpy(float) for t in tr]); lon = np.stack([t["Longitude"].to_numpy(float) for t in tr])
sog = np.stack([t["SOG"].to_numpy(float) for t in tr]); cog = np.radians(np.stack([t["COG"].to_numpy(float) for t in tr]))
ts = np.stack([(t["Timestamp"] - t["Timestamp"].iloc[0]).dt.total_seconds().to_numpy() for t in tr])
for nome, dt in (("tempo vero", ts[:, u + 1] - ts[:, u]), ("delta_t del passo prima", ts[:, u] - ts[:, u - 1]),
                 ("300 s fissi", np.full(len(tr), 300.0))):
    la, lo = avanza_dritto(lat[:, u], lon[:, u], sog[:, u], np.sin(cog[:, u]), np.cos(cog[:, u]), dt)
    e = haversine_m(lat[:, u + 1], lon[:, u + 1], la, lo)
    print(f"{nome:26s} mediana {np.median(e):5.0f} m  media {e.mean():5.0f}  p90 {np.percentile(e, 90):5.0f}")
