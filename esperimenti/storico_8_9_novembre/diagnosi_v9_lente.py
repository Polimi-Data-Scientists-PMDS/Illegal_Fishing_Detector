"""Errore della COG nuova per fascia di SOG, su tutte le coppie di validazione (anche lente)."""
import json, sys
from pathlib import Path
import numpy as np
QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import regola_corrente as rc
import diagnosi_v9 as dv
conf = json.loads((rc.V3 / "config.json").read_text())
stats = json.loads((rc.V3 / "normalization_stats.json").read_text())
fo = list(conf["feature_order"])
campi = ("Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t")
raw_t, m_t = rc.carica_raw(rc.V3 / "sequences.npz", fo, stats, campi)
tab = dv.tabelle(dv.coppie(raw_t, m_t), 32, [0.02, 0.05, 0.1])
del raw_t, m_t
raw, m = rc.carica_raw(QUI / "v6_dati" / "sequences_validation_12000.npz", fo, stats, campi)
ok = m[:, :-1] & m[:, 1:]
g = lambda f, a, b: raw[f][:, a:b][ok].astype(np.float64)
lat, lon, sog = g("Latitude", 0, -1), g("Longitude", 0, -1), g("SOG", 0, -1)
cog = np.arctan2(g("COG_sin", 0, -1), g("COG_cos", 0, -1))
cog1 = np.arctan2(g("COG_sin", 1, None), g("COG_cos", 1, None))
d_sp, d_cog = dv.giri(tab, lat, lon, cog, 32, 10.0, 5)
print(f"coppie: {len(lat):,}")
print("fascia SOG      quota   |giro sp| medio  COG nuova: err. medio v5 / v9 / giro COG   (gradi)   COG uguale alla precedente")
for a, b in ((0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 100)):
    s = (sog >= a) & (sog < b)
    e5 = np.degrees(dv.err(cog1[s], cog[s]))
    e9 = np.degrees(dv.err(cog1[s], cog[s] + d_sp[s]))
    ec = np.degrees(dv.err(cog1[s], cog[s] + d_cog[s]))
    print(f"  {a:>4}-{b:<4}   {s.mean():6.1%}   {np.degrees(np.abs(d_sp[s])).mean():8.2f}        "
          f"{e5.mean():6.2f} / {e9.mean():6.2f} / {ec.mean():6.2f}      mediane {np.median(e5):.2f} / {np.median(e9):.2f} / {np.median(ec):.2f}"
          f"   {np.mean(e5 < 0.01):.0%}")
