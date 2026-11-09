"""Quanto e' basso il punteggio del singolo punto anomalo rispetto ai punti normali?"""
import sys, types
from pathlib import Path
import numpy as np
REPO = Path("/Users/wax/codici/Illegal_Fishing_Detector")
sys.path.insert(0, str(REPO / "training" / "solo_training_locale")); sys.path.insert(0, str(REPO / "valutazione"))
import test_anomalie as ta
from verifica_inferenza import gruppi_sequenze, sequenze_grezze
import train_in_locale as til, inferenza_locale as inf
pesi = sys.argv[1] if len(sys.argv) > 1 else "2"
ck = REPO / "training/checkpoints/300s_v2"
out_dir = Path("/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad/smoke_out/300s")
files = sorted(str(p.resolve()) for p in (REPO / "dataset_dnmk/dataset_pulito/300s/validation").glob("block_*.csv"))
raw8, mask, blocco = sequenze_grezze(til, files, out_dir, 32, til.MAX_DELTA_T_SECONDS)
mask = mask.astype(np.float32); g = gruppi_sequenze(til, raw8, mask)
rng = np.random.default_rng(0); fo8 = til.FEATURE_ORDER
non_orm = ~g["ormeggiate"]
i_cal = np.sort(rng.choice(np.flatnonzero((blocco < 4) & non_orm), 5000, replace=False))
pieni = (mask.min(1) > 0) & g["movimento"] & (raw8[:, 15, fo8.index("SOG")] >= 2)
i_p = np.sort(rng.choice(np.flatnonzero((blocco >= 4) & pieni), 400, replace=False))
model, conf, stats = inf.carica_modello(str(ck), pesi)
args = types.SimpleNamespace(campioni=8, batch=256)
def punteggi(r, m):
    x = inf.normalize_sequences(r, stats, fo8)
    e = inf.punteggi_a_lotti(model, x, m, 8, 256)["elbo"]
    s = np.full(m.shape, np.nan); s[:, 1:] = np.where(m[:, 1:] > 0, e, np.nan); return s
sc = punteggi(raw8[i_cal], mask[i_cal]); sc[:, :inf.PASSI_RISCALDAMENTO + 1] = np.nan
v = sc[np.isfinite(sc)]
print(f"punti normali di calibrazione: {v.size}")
for q in [1e-1, 1e-2, 1e-3, 1e-4]:
    print(f"  quantile {q:g}: {np.quantile(v, q):9.1f}")
print(f"  minimo: {v.min():.1f}")
seq_min = np.nanmin(sc, 1)
for q in [1e-3, 1e-4, 1e-5]:
    t = np.quantile(v, q); print(f"  sequenze di calibrazione con almeno un punto sotto il quantile {q:g}: {(seq_min < t).mean():.2%}")
m1 = np.ones((len(i_p), 32), np.float32)
for a in ["nessuna", "salto", "velocita_incoerente", "giri_lenti", "deviazione_90"]:
    r = ta.sequenze_con_anomalia(til, raw8[i_p], a, 32, til.MAX_DELTA_T_SECONDS)
    s = punteggi(r, m1)
    mn = np.nanmin(s[:, ta.INIZIO:], 1)
    print(f"{a:20s} punteggio al punto 16: mediana {np.nanmedian(s[:, 16]):9.1f} | minimo dal 16, mediana {np.median(mn):9.1f}"
          + "".join(f" | <q{q:g} {(mn < np.quantile(v, q)).mean():.0%}" for q in [1e-3, 1e-4, 1e-5]))
