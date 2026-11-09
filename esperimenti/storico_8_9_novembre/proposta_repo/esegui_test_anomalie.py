"""Lancia la copia di test_anomalie.py della proposta come se fosse nel repository (stesso REPO, stessi
dati), ma con train_in_locale e inferenza_locale della proposta. I risultati vanno in risultati_test/
(con i link alle cache delle sequenze del repository), non in valutazione/risultati del repository.

    python esegui_test_anomalie.py --modelli 300s_v9c_36:best --max-prova 1000 --max-normali 2000
"""
import sys
from pathlib import Path

QUI = Path(__file__).resolve().parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
sys.path.insert(0, str(QUI))
import train_in_locale  # noqa: E402,F401  (le copie della proposta restano in sys.modules)
import inferenza_locale  # noqa: E402,F401
assert Path(inferenza_locale.__file__).parent == QUI and Path(train_in_locale.__file__).parent == QUI

if "--out" not in sys.argv:
    sys.argv += ["--out", str(QUI / "risultati_test")]
codice = compile((QUI / "test_anomalie.py").read_text(encoding="utf-8"), str(QUI / "test_anomalie.py"), "exec")
exec(codice, {"__name__": "__main__", "__file__": str(REPO / "valutazione" / "test_anomalie.py")})
assert Path(sys.modules["inferenza_locale"].__file__).parent == QUI
