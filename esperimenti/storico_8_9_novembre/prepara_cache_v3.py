import sys
from pathlib import Path
REPO = Path("/Users/wax/codici/Illegal_Fishing_Detector")
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import train_in_locale as til
from verifica_inferenza import sequenze_grezze, DATASET_BASE
files = sorted(str(p.resolve()) for p in (DATASET_BASE / "300s" / "validation").glob("block_*.csv"))
x, m, b = sequenze_grezze(til, files, REPO / "valutazione" / "risultati" / "300s", til.cfg.seq_len, til.MAX_DELTA_T_SECONDS)
print("CACHE PRONTE", x.shape)
