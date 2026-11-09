"""Rigenera training/colab/MARCS_colab.ipynb dai file .py di training/solo_training_locale/.

    python training/colab/genera_notebook.py

Il notebook e' la copia per Colab dello stesso codice (Pietro lo usa su Colab, in locale si usano i .py):
- le celle di codice delle funzioni sono i blocchi "# === [notebook: titolo] ===" dei sei file, nell'ordine
  in cui si importano (dati, tabella_corrente, modello, allenamento, train_in_locale, inferenza_locale).
  Un blocco va dal marcatore fino al marcatore dopo, a una riga "# =====" o a "if __name__";
- le sezioni si aprono con la docstring del file;
- le altre celle (configurazione con i percorsi su Drive, esecuzione, esempi, spiegazioni) sono scritte qui
  sotto.
Quindi il codice si cambia nei .py e poi si rilancia questo script: le modifiche fatte a mano nel notebook
si perdono. test/test_marcs.py (TestNotebook) controlla che funzioni e costanti siano uguali ai .py e che
le celle girino con tf_keras come su Colab.

Nelle celle il codice sta tutto nello stesso spazio dei nomi: nei blocchi niente nomi qualificati
(modulo.funzione) e niente nomi di primo livello ripetuti fra blocchi (lo script si ferma se ce ne sono).
"""
import ast
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODICE = REPO / "training" / "solo_training_locale"
NB = REPO / "training" / "colab" / "MARCS_colab.ipynb"
MODULI = ["dati", "tabella_corrente", "modello", "allenamento", "train_in_locale", "inferenza_locale"]
MARCATORE = re.compile(r"^# === \[notebook: (.+)\] ===$")


def blocchi(percorso):
    """{titolo: testo} dei blocchi marcati di un file."""
    out, cur, buf = {}, None, []
    for riga in percorso.read_text(encoding="utf-8").splitlines():
        m = MARCATORE.match(riga)
        if m or riga.startswith("# =====") or riga.startswith("if __name__"):
            if cur is not None:
                out[cur] = "\n".join(buf).strip("\n")
            cur, buf = (m.group(1), []) if m else (None, [])
            continue
        if cur is not None:
            buf.append(riga)
    if cur is not None:
        out[cur] = "\n".join(buf).strip("\n")
    return out


def docstring(percorso):
    return ast.get_docstring(ast.parse(percorso.read_text(encoding="utf-8")))


def costante(percorso, nome):
    """Testo del valore assegnato a nome nel file (es. MODEL_TAG = "v10c" -> '"v10c"')."""
    src = percorso.read_text(encoding="utf-8")
    for nodo in ast.parse(src).body:
        if isinstance(nodo, ast.Assign) and [getattr(t, "id", None) for t in nodo.targets] == [nome]:
            return ast.get_source_segment(src, nodo.value)
    raise KeyError(nome)


B = {m: blocchi(CODICE / f"{m}.py") for m in MODULI}
TIL = CODICE / "train_in_locale.py"
CADENCE_SEC, MODEL_TAG = costante(TIL, "CADENCE_SEC"), costante(TIL, "MODEL_TAG")


# ============================================================ celle scritte a mano
INTESTAZIONE = f"""# MARCS - VRNN Training (Colab)

Versione Colab di `training/solo_training_locale/` (training e anomaly detection). Pipeline CSV: legge direttamente i `block_*_clean_<N>s.csv` prodotti da `MARCS_dataset_colab.ipynb`, niente SQLite.
Il codice e' **duplicato** dai file `.py` (stesse funzioni: un test controlla che siano uguali); cambiano solo dipendenze, mount di Drive e percorsi, **tutti su Google Drive** cosi' sopravvivono ai disconnect del runtime. Il notebook si rigenera dai `.py` con `python training/colab/genera_notebook.py`: il codice si cambia nei `.py`, non qui.

**Prerequisiti**
1. Runtime con GPU: *Runtime -> Cambia tipo di runtime -> GPU*.
2. Aver gia' eseguito `MARCS_dataset_colab.ipynb` (output in `DRIVE_BASE/dataset/dataset_pulito/{{N}}s/{{training,validation}}/block_*.csv`).
3. La cadenza che vuoi allenare (30, 60, 90, ..., 300) deve esistere sotto `dataset_pulito/{{N}}s/training/` (e `validation/`).
4. Per le varianti con il tipo di nave (v10, v10b, v10c): la cartella `dataset_dnmk/dataset_pulito/300s_extra/` del repo (`sequenze_extra_training.npz`, `sequenze_extra_validation.npz`, `navi.csv`; si fa in locale dai file AIS grezzi) copiata su Drive in `dataset/dataset_pulito/300s_extra/`, e le sequenze della v3 in `checkpoints/300s_v3/`: le colonne della nave sono nello stesso ordine di quelle sequenze.

**Il codice**, una sezione per file, nello stesso ordine:

| File | Cosa fa |
|---|---|
| `dati.py` | dai CSV alle sequenze: feature, filtri (navi ormeggiate, salti impossibili), statistiche, colonne della nave |
| `tabella_corrente.py` | la tabella "dove e di quanto girano le navi" in ogni casella di mare (base del modello dalla v9) |
| `modello.py` | la VRNN del codice iniziale con intorno la base "va dritta", la tabella, la fiducia e la nave |
| `allenamento.py` | perdita (ELBO + perdita a piu' passi), validazione, errori di previsione, ciclo delle epoche |
| `train_in_locale.py` | configurazione, varianti del modello, opzioni da terminale e `main` |
| `inferenza_locale.py` | punteggi, soglie, rilevamento delle anomalie, funzioni di Pietro corrette |

**Le versioni del modello (v3 ... v10c) sono varianti dello stesso codice**: la tabella `VARIANTI` dice quali pezzi accende ognuna, e la variante si sceglie con le stesse opzioni dello script da terminale (cella "Esecuzione del training"). La variante di default e' la {MODEL_TAG.strip('"')}. Cosa fa ogni pezzo, perche' e quanto aiuta: `documentazione.md` nel repo.

La parte di **anomaly detection** (in fondo) usa le funzioni di `inferenza_locale.py`: le funzioni di Pietro hanno gli stessi nomi ma sono corrette, e gli esempi girano su dati veri di validazione."""

LOCALE = """> ## NOTA — dati su Drive (Colab) vs. disco locale
>
> Qui i `block_*_clean_<N>s.csv` e le sequenze stanno su Drive. Su Colab Drive passa da un mount FUSE **lento**: la costruzione delle sequenze dai CSV ne risente, ma si fa una volta sola (`sequences.npz` e `sequences_validation.npz` restano su Drive e si riusano a ogni epoca e alla sessione dopo).
>
> Per leggere le sequenze piu' in fretta si possono copiare sul disco locale del runtime (`/content`, SSD veloce) e passare il percorso a `--sequenze` (va bene anche un percorso assoluto):
> ```python
> !cp -r "{CHECKPOINT_BASE}/{SEQUENZE}" /content/
> ARGOMENTI = ["--variante", MODEL_TAG, "--sequenze", f"/content/{SEQUENZE}"]
> ```
> Pesi, statistiche e log restano su Drive (nella cartella del modello), cosi' il training resta ripristinabile.
>
> **Contro:** `/content` e' effimero (si svuota a ogni disconnessione del runtime), quindi la copia va rifatta alla sessione dopo.
>
> **Massima velocita' in assoluto:** girare tutto in locale fuori da Colab con `train_in_locale.py`, che usa il disco locale (nessun overhead Drive/FUSE).

---

### Procedura: training in locale con `train_in_locale.py` (Mac)

**1. Attiva l'ambiente** (dalla cartella del progetto):
```bash
cd ~/codici/Illegal_Fishing_Detector   # cartella del clone, fuori da iCloud
source ~/codici/venv_marcs/bin/activate   # venv fuori da iCloud
```

**2. Installa le dipendenze** (solo la prima volta):
```bash
pip install --upgrade pip
pip install -r requirements.txt tf-keras
# in locale lo script gira con Keras 3 (niente TF_USE_LEGACY_KERAS); qui su Colab invece si usa tf_keras
```

**3. Lancia il training** scegliendo la variante con le opzioni (elenco completo con `--help`):
```bash
python training/solo_training_locale/train_in_locale.py --variante v10c --sequenze 300s_v3
```
Senza opzioni allena la variante `MODEL_TAG` (in cima a `train_in_locale.py`) alla cadenza `CADENCE_SEC`, e costruisce le sequenze dai CSV se mancano. Le varianti con il tipo di nave (v10, v10b, v10c) vogliono `--sequenze 300s_v3`, perche' le colonne della nave sono allineate a quelle sequenze. I comandi usati per i modelli in `training/checkpoints` sono in `documentazione.md`.

**4. Riprendere o allenare di piu':** se nella cartella del modello c'e' `last_epoch.json`, lo stesso comando riprende dall'epoca dopo. Per allenare oltre `--epoche` rilancia con un numero piu' alto; per ripartire da zero usa un'altra `--cartella`. Lo stop anticipato (`--pazienza`) puo' fermarlo prima.

**5. Output** in `training/checkpoints/<cartella>/` (default `<cadenza>s_<variante>`): `weights/weights_epochNNN.weights.h5`, `weights/weights_best.weights.h5` (epoca migliore in validazione), `last_epoch.json`, `config.json` (serve per ricostruire il modello), `normalization_stats.json`, `tabella_corrente.npz` (dalla v9), `dati_usati.json` (sequenze, comando e commit del codice), `training_log.csv`.

**6. Verifiche** (dalla cartella del repo): `python -m unittest discover -s test` (test unitari, compreso il confronto con questo notebook), `python valutazione/test_anomalie.py` (anomalie inserite)."""

IMPORT = """import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # DEVE stare prima di importare tensorflow

from google.colab import drive
drive.mount('/content/drive')

import argparse
import datetime
import gc
import glob
import json
import math
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_probability as tfp

warnings.filterwarnings("ignore", category=UserWarning, module="keras")
tfd = tfp.distributions

print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))"""

CONFIGURAZIONE = f"""# ============================================================
# CONFIGURAZIONE (Colab): gli stessi nomi di train_in_locale.py, con i percorsi su Google Drive.
# In locale la radice e' la cartella del repository, qui la cartella marcs su Drive.
# ============================================================
CADENCE_SEC = {CADENCE_SEC}   # cadenza dei dati di default (30 / 60 / ... / 300 s); da terminale --cadenza
MODEL_TAG = {MODEL_TAG}  # variante di default (--variante): vedi VARIANTI piu' sotto

DRIVE_BASE      = "/content/drive/MyDrive/marcs"
REPO_DIR        = DRIVE_BASE
DATASET_BASE    = f"{{DRIVE_BASE}}/dataset/dataset_pulito"
CHECKPOINT_BASE = f"{{DRIVE_BASE}}/checkpoints"
CSV_INPUT_DIR = f"{{DATASET_BASE}}/{{CADENCE_SEC}}s/training"
CSV_VALID_DIR = f"{{DATASET_BASE}}/{{CADENCE_SEC}}s/validation"

# Colonne della nave delle sequenze (v10): la cartella 300s_extra del repo copiata su Drive
CARTELLA_COLONNE_NAVE = DATASET_BASE + "/{{cadenza}}s_extra"

# Sequenze normalizzate e statistiche (cartella in CHECKPOINT_BASE): quelle della v3, a cui sono allineate
# le colonne della nave. Se non ci sono, main() le costruisce dai CSV.
SEQUENZE = f"{{CADENCE_SEC}}s_v3"

# Modello allenato in "Esecuzione del training" (main lo salva in CHECKPOINT_BASE/<cadenza>s_<variante>)
# e usato dall'anomaly detection
CHECKPOINT_DIR = f"{{CHECKPOINT_BASE}}/{{CADENCE_SEC}}s_{{MODEL_TAG}}"
WEIGHTS_DIR    = f"{{CHECKPOINT_DIR}}/weights"
NPY_VALID_PATH = f"{{CHECKPOINT_BASE}}/{{SEQUENZE}}/sequences_validation.npz"

print(f"Cadenza:    {{CADENCE_SEC}}s")
print(f"Input CSV:  {{CSV_INPUT_DIR}}")
print(f"Validation: {{CSV_VALID_DIR}}")
print(f"Sequenze:   {{CHECKPOINT_BASE}}/{{SEQUENZE}}")
print(f"Modello:    {{CHECKPOINT_DIR}}")"""

ESECUZIONE_MD = """## Esecuzione del training

Le stesse opzioni dello script da terminale (`python training/solo_training_locale/train_in_locale.py --help`): `ARGOMENTI` e' la riga di comando senza il nome dello script. Esempi:
- `["--variante", "v10c", "--sequenze", "300s_v3"]`: la v10c da zero;
- `["--variante", "v10c", "--da", "300s_v9c_36", "--sequenze", "300s_v3", "--lr", "5e-5", "--epoche", "12", "--pazienza", "3", "--lr-pazienza", "2", "--cartella", "300s_v10c"]`: la v10c come fine-tuning della v9c 36;
- `["--variante", "v3"]`: la rete del codice iniziale con i fix v2-v3 (costruisce le sequenze dai CSV);
- `["--variante", "v10c", "--sequenze", "300s_v3", "--max-sequenze", "2000", "--epoche", "1", "--cartella", "prova"]`: prova veloce che tutto giri.

I pesi vanno su Drive dopo ogni epoca: se il runtime si disconnette, rilanciando la cella il training riprende dall'ultima (`last_epoch.json`)."""

ESECUZIONE = """ARGOMENTI = ["--variante", MODEL_TAG, "--sequenze", SEQUENZE]
stato = main(ARGOMENTI)"""

AD_NAVE = """**Tipo di nave (modelli v10).** I modelli con le colonne della nave ricevono a ogni punto anche il tipo (pesca, merci, passeggeri...) e la lunghezza della nave. Le funzioni di rilevamento e di previsione hanno l'argomento `nave`: per esempio `colonne_nave_da_ais("Fishing", 24.0)` per un peschereccio di 24 m. Negli esempi le colonne vengono da `navi.csv` (`leggi_navi`, una riga per MMSI); se la nave non c'e' o non si passa niente, la nave e' "sconosciuta", come nel training le navi senza tipo nei file AIS. I modelli senza colonne ignorano l'argomento."""

AD_CARICA = """# Modello da usare: quello allenato qui sopra (weights_best = epoca migliore in validazione).
# Un altro modello: carica_modello(f"{CHECKPOINT_BASE}/<cartella>", "best"), per esempio la v3 con
# carica_modello(f"{CHECKPOINT_BASE}/{CADENCE_SEC}s_v3", "best") o il v1 con
# carica_modello(f"{CHECKPOINT_BASE}/{CADENCE_SEC}s", 40)
model, conf, stats = carica_modello(CHECKPOINT_DIR, "best")
FO = conf["feature_order"]
print("Feature:", FO, "| colonne della nave:", bool(colonne_nave_config(conf)))"""

EX_DATI = """# Un blocco di validazione: navi mai viste in training
valid_blocks = list_block_files(CSV_VALID_DIR)
df_valid = pd.read_csv(valid_blocks[-1], usecols=["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"],
                       dtype=DTYPE_MAP, parse_dates=["Timestamp"])
print(f"{os.path.basename(valid_blocks[-1])}: {len(df_valid)} righe, {df_valid.MMSI.nunique()} navi")

# Navi con piu' punti in movimento (sopra 3 nodi)
navi = df_valid[df_valid.SOG > 3].groupby("MMSI").size().sort_values(ascending=False).index[:5].tolist()
print("Navi per gli esempi:", navi)

# Tipo e lunghezza delle navi (servono ai modelli v10): {MMSI: colonne della nave} da navi.csv, vuoto se
# il file non c'e' (allora le navi sono "sconosciute")
NAVI = leggi_navi(CADENCE_SEC)
for mmsi in navi:
    c = NAVI.get(mmsi)
    print(f"  MMSI {mmsi}: " + ("sconosciuta" if c is None else
                                f"{CATEGORIE[int(np.argmax(c[1:1 + len(CATEGORIE)]))]}"))"""

EX_RILEVA = """# Rilevamento sulla traccia intera di alcune navi
for mmsi in navi:
    r = rileva_anomalie_traccia(df_valid[df_valid.MMSI == mmsi], model, conf, stats, soglie, nave=NAVI.get(mmsi))
    print(f"MMSI {mmsi}: {len(r)} punti | ormeggiati {(r.esito_finestra == 'ormeggiata').sum()} | "
          f"salti impossibili {int(r.salto_impossibile.sum())} | sospetti {int(r.sospetto.sum())} | "
          f"estremi {int(r.estremo.sum())} | fuori rotta {int(r.fuori_rotta.sum())} | "
          f"buchi nel segnale {int(r.buco_segnale.sum())} | anomali {int(r.anomalia.sum())}")"""

EX_INSERITA = """traccia = df_valid[df_valid.MMSI == navi[0]].sort_values("Timestamp").reset_index(drop=True)
i0 = len(traccia) // 2
i1 = i0 + 2 * 3600 // CADENCE_SEC
traccia_mod = traccia.copy()
traccia_mod.loc[i0:i1, "SOG"] += 10.0

r_mod = rileva_anomalie_traccia(traccia_mod, model, conf, stats, soglie, nave=NAVI.get(navi[0]))
dentro = (r_mod.index >= i0) & (r_mod.index <= i1)
print(f"Nel tratto modificato: {int(r_mod.anomalia[dentro].sum())} punti anomali su {int(dentro.sum())}; "
      f"fuori: {int(r_mod.anomalia[~dentro].sum())} su {int((~dentro).sum())}")
# zoom sul tratto modificato (4 ore prima e dopo): i punti cerchiati sono quelli con la SOG cambiata
vicino = slice(max(i0 - 48, 0), i1 + 48)
mappa_anomalie(r_mod.iloc[vicino], f"MMSI {navi[0]}: SOG +10 nodi fra i punti {i0} e {i1}", evidenzia=dentro[vicino])"""

EX_DETECT = """# detect_anomaly_future_prediction: il punto vero dopo la storia, e lo stesso punto spostato di 5 km
contesto = traccia.iloc[i:i + 20]
futuro = traccia.iloc[i + 20:i + 21].copy()
print("Punto vero anomalo?", detect_anomaly_future_prediction(contesto, futuro, model, stats, FO, conf=conf,
                                                              soglie=soglie, nave=NAVI.get(navi[1])))
futuro_spostato = futuro.copy()
futuro_spostato["Latitude"] += 0.045                            # circa 5 km a nord
print("Punto spostato di 5 km anomalo?",
      detect_anomaly_future_prediction(contesto, futuro_spostato, model, stats, FO, conf=conf, soglie=soglie,
                                       nave=NAVI.get(navi[1])))"""

EX_ACCURATEZZA = """# Accuratezza della previsione a 1 ora su navi vere (fino a 300 finestre), contro "va dritta"
prediction_results = evaluate_prediction_accuracy(
    df_full_data=df_valid[df_valid.MMSI.isin(df_valid.MMSI.unique()[:300])],
    model=model,
    normalization_stats=stats,
    feature_order=FO,
    cadence_sec=CADENCE_SEC,
    prediction_lookahead_hours=1,
    conf=conf,
    navi=NAVI,
)"""

TEST_MD = """# Test

- Test unitari: `python -m unittest discover -s test` dalla cartella del repo (con la venv del progetto). Controllano anche che le funzioni e le costanti di questo notebook siano uguali a quelle dei `.py` e che le celle girino con tf_keras come su Colab, dando gli stessi numeri dello script locale.
- Il notebook si rigenera dai `.py` con `python training/colab/genera_notebook.py`.
- Confronto v1, v2 e v3 sulle stesse sequenze di validazione: `python valutazione/verifica_inferenza.py`.
- Anomalie inserite (salto, velocita' incoerente, giri lenti, deviazione): `python valutazione/test_anomalie.py`."""

# Celle rimaste com'erano nel notebook (setup, spiegazione dell'anomaly detection, funzioni di Pietro
# per il grafico, esempi)
SETUP_MD = r'''## Setup (dipendenze + Drive)'''

PIP = r'''# Dipendenze: tensorflow-probability non e' preinstallato su Colab.
# tf-keras + TF_USE_LEGACY_KERAS=1 servono perche' TFP richiede Keras 2
# (TensorFlow >= 2.16 usa Keras 3 di default e romperebbe l'import di TFP).
!pip install -q tensorflow-probability tf-keras'''

SMOKE_MD = r'''### Verifica ambiente (smoke test) - esegui dopo l'install'''

SMOKE = r'''# Smoke test: le importazioni e l'ambiente funzionano?
import os
import tensorflow as tf
import tensorflow_probability as tfp
tfd = tfp.distributions

# Con TF_USE_LEGACY_KERAS=1, tf.keras punta al pacchetto legacy tf_keras (Keras 2)
# che non espone __version__ allo stesso path: leggiamo la versione in modo sicuro.
try:
    import tf_keras
    keras_ver = tf_keras.__version__
except Exception:
    keras_ver = getattr(tf.keras, "__version__", "?")

print("TF_USE_LEGACY_KERAS:", os.environ.get("TF_USE_LEGACY_KERAS"))
print("TensorFlow         :", tf.__version__)
print("TF-Probability     :", tfp.__version__)
print("Keras (tf.keras)   :", keras_ver, "(atteso 2.x per TFP)")
print("modulo tf.keras    :", tf.keras.__name__, "(deve contenere 'tf_keras' = Keras 2)")
print("GPU                :", tf.config.list_physical_devices('GPU') or "NESSUNA (CPU)")

# prova rapida: TFP + tf.keras devono rispondere senza errori
d = tfd.Normal(loc=0.0, scale=1.0)
_ = d.log_prob(0.5)
_ = tfd.kl_divergence(d, d)
_ = tf.keras.layers.LSTMCell(4)
print("\n[OK] tensorflow, tensorflow_probability e tf.keras funzionano.")'''

AD_INTRO = r'''---
# Anomaly detection

Come funziona, in parole semplici (schema di GeoTrackNet):
1. **Punteggio di ogni punto.** Il modello legge la traccia punto per punto, con la sua memoria, e dice quanto il punto nuovo e' "normale" dato quello che e' venuto prima (ELBO del passo: piu' alto = piu' normale). Esempio: una nave che va dritta a 12 nodi e al punto dopo e' 1 km piu' avanti prende un punteggio alto; se dichiara 12 nodi ma si e' spostata di 5 km, il punteggio crolla.
2. **Soglia della zona.** Un punto e' *sospetto* se il suo punteggio sta sotto il 10% piu' basso dei punteggi normali della sua cella di 0,1 gradi (circa 11 x 6 km). Le soglie si calcolano sulle navi di validazione e si salvano in `soglie.json`.
3. **A contrario.** Un punto sospetto da solo non basta (1 su 10 lo e' per caso). Diventa *anomalia* un tratto con troppi sospetti vicini perche' sia un caso: il numero di falsi allarmi atteso (NFA) deve stare sotto `epsilon` (1e-9 come GeoTrackNet: con un punto sospetto su 10 per caso servono circa 12 sospetti di fila, o quasi). Il codice di Pietro usava 0,0091: con il modello v2 dava allarmi sul 7,5% delle sequenze normali, con 1e-9 sullo 0,7%. L'a contrario guarda i sospetti di tutta la traccia.
4. **Punto estremo.** Alcune anomalie toccano un punto solo: una nave che salta di colpo 3 km e poi prosegue normale da li'. L'a contrario non le vede (un sospetto isolato non basta), ma il punteggio di quel punto e' bassissimo. Per questo un punto e' *anomalia* anche da solo se sta sotto la soglia *estrema*: lo 0,1% piu' basso di tutti i punteggi normali (`QUANTILE_ESTREMO`).

5. **Salti impossibili.** Prima del punteggio escono i punti in cui la nave salta lontano a piu' di 50 nodi e poi torna dov'era (`V_MAX_IMPLICITA_NODI`): sono errori AIS, o posizioni falsificate. Il modello non li vede (dal v3 non ci sono neanche nel training) e nel risultato restano al loro posto come *anomalia* per regola (`salto_impossibile`, senza punteggio).

**Finestra scorrevole.** Il modello e' stato allenato su finestre di 32 punti che partono a memoria vuota. Ogni punto della traccia viene giudicato con la finestra che finisce proprio su di lui: il punto 33 con i punti 2-33, il punto 34 con i punti 3-34, e cosi' via. Cosi' ogni punto ha 31 punti di storia (2 ore e mezza a 300 s), come l'ultimo passo delle finestre del training, e non ci sono punti "ciechi": con finestre consecutive (0-31, 32-63...) la memoria ripartiva da zero a ogni taglio e i primi punti di ogni finestra non potevano dare allarmi (`FINESTRE_SCORREVOLI = False` per tornare a quel modo, solo per confronto). Le soglie vengono dai punti di validazione con almeno 16 punti di storia (`STORIA_MIN_SOGLIE`), che hanno una storia simile: prendere solo l'ultimo punto delle finestre piene dava troppi pochi punti per zona e, per esempio, faceva perdere meta' dei giri in tondo. Restano senza allarmi solo i primi punti della traccia e quelli subito dopo un buco di piu' di un'ora, dove la storia non c'e' (colonna `storia`).

Le finestre di navi **ormeggiate** non vengono valutate (escono marcate "ormeggiata").

Rispetto al codice di Pietro incollato qui prima (stessi nomi, ma corretti):
- `predict_nth_future_point`: prima partiva dal **solo ultimo punto** a memoria vuota e l'indice `predicted_means[0, n]` usciva dall'array; ora il modello legge tutta la storia, prende il passo giusto e (con dN/dE) ricostruisce la posizione sommando gli spostamenti previsti;
- `detect_anomaly_future_prediction`: prima confrontava la previsione con una soglia di 3 deviazioni standard, che per la posizione non scattava mai; ora usa il punteggio del punto: anomalo se sotto la soglia estrema (sotto quella della cella e' solo sospetto);
- `evaluate_prediction_accuracy`: ora gira su dati veri, per nave, e confronta col metodo semplice "va dritta alla stessa velocita'";
- la funzione `detect_anomalies_for_sequence` non esisteva: al suo posto c'e' `rileva_anomalie_traccia`;
- l'a contrario usava `reduce` e `op` senza importarli e la cella era duplicata.

Le stesse funzioni sono in `training/solo_training_locale/inferenza_locale.py` (un test controlla che siano uguali).'''

ORIZZONTE_MD = r'''## Punteggio a orizzonte

Dove doveva essere la nave secondo il modello 30 minuti prima? Trova giri lenti e virate che passo per passo sembrano normali. Conta solo se allora la nave andava ad almeno 2 nodi.'''

PIETRO_MD = r'''## Funzioni di Pietro, corrette

Stessi nomi e stessi primi argomenti di prima; in piu' `conf` (la configurazione del modello) e, per `detect_anomaly_future_prediction`, `soglie`.'''

PIETRO_DENORM_MD = r'''### Funzione Helper per la Denormalizzazione

Questa funzione è utile per riconvertire le feature normalizzate (output del modello) alla loro scala originale per una migliore interpretabilità, soprattutto per la visualizzazione.'''

PIETRO_DENORM = r'''import numpy as np
import pandas as pd

def denormalize_features(normalized_features_array, feature_order, normalization_stats):
    """
    Denormalizes a single normalized feature vector (numpy array) back to original scale.

    Args:
        normalized_features_array (np.ndarray): A 1D numpy array of normalized features.
        feature_order (list): The order of features in the array.
        normalization_stats (dict): Dictionary containing 'mean' and 'std' for each feature.

    Returns:
        pd.Series: Denormalized features as a pandas Series.
    """
    denormalized = {}
    for i, feature_name in enumerate(feature_order):
        norm_val = normalized_features_array[i] # This should be a float or np.nan from model output
        stats = normalization_stats.get(feature_name)
        if stats and 'mean' in stats and 'std' in stats:
            mean = stats['mean']
            std = stats['std']
            try:
                denormalized[feature_name] = (norm_val * std) + mean
            except TypeError: # Catch potential issues if norm_val is not numeric
                denormalized[feature_name] = np.nan
        else:
            # If stats are missing, assign the normalized value (which should be numeric or nan)
            denormalized[feature_name] = norm_val

    # Special handling for COG_sin and COG_cos if they were used to reconstruct COG
    if 'COG_sin' in denormalized and 'COG_cos' in denormalized:
        cog_sin = denormalized['COG_sin']
        cog_cos = denormalized['COG_cos']
        if pd.isna(cog_sin) or pd.isna(cog_cos): # Handle NaN for COG components
            denormalized['COG'] = np.nan
        else:
            try:
                cog_rad = np.arctan2(cog_sin, cog_cos)
                denormalized['COG'] = np.degrees(cog_rad) % 360 # Ensure 0-360 range
            except TypeError:
                denormalized['COG'] = np.nan
    else:
        denormalized['COG'] = np.nan # If sin/cos are not in feature_order, then COG can't be computed

    # Ensure essential keys for plotting are present, even if NaN
    for key in ['Latitude', 'Longitude', 'delta_t']:
        if key not in denormalized:
            denormalized[key] = np.nan

    return pd.Series(denormalized)

print("Funzione `denormalize_features` definita.")'''

PIETRO_PLOT_MD = r'''### Funzione per la Visualizzazione della Serie Temporale e Predizione

Questa funzione traccia il contesto storico e il punto predetto su un grafico 2D (Longitudine vs Latitudine), includendo una label con il `delta_t` predetto.'''

PIETRO_PLOT = r'''import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd # Ensure pandas is imported for pd.isna
import numpy as np # Ensure numpy is imported for np.nan

def plot_time_series(
    ais_context_df,
    predicted_point_denormalized, # pd.Series with denormalized features
    nth_point_index,
    title="Predizione Rotta AIS"
):
    """
    Traccia la serie temporale AIS di contesto e il punto predetto.

    Args:
        ais_context_df (pd.DataFrame): DataFrame contenente la traccia AIS storica (non normalizzata).
        predicted_point_denormalized (pd.Series): Serie con le feature denormalizzate del punto predetto.
        nth_point_index (int): L'indice del punto futuro predetto (es. 1 per il primo, 2 per il secondo).
        title (str): Titolo del grafico.
    """
    plt.figure(figsize=(10, 8))
    sns.set_style("whitegrid")

    # Plot del contesto
    plt.plot(
        ais_context_df["Longitude"],
        ais_context_df["Latitude"],
        marker='o',
        linestyle='-',
        color='blue',
        label='Contesto storico',
        alpha=0.7
    )

    # Plot del punto di partenza della predizione (ultimo punto del contesto)
    last_context_point = ais_context_df.iloc[-1]
    plt.plot(
        last_context_point["Longitude"],
        last_context_point["Latitude"],
        marker='s',
        markersize=10,
        color='green',
        label='Punto di partenza (X0)'
    )

    # Plot del punto predetto
    # Use .get() with np.nan default to handle potential missing keys or None values safely
    pred_lon = predicted_point_denormalized.get("Longitude", np.nan)
    pred_lat = predicted_point_denormalized.get("Latitude", np.nan)
    pred_delta_t = predicted_point_denormalized.get("delta_t", np.nan)

    # Only plot if Longitude and Latitude are valid numbers
    if not pd.isna(pred_lon) and not pd.isna(pred_lat):
        plt.plot(
            pred_lon,
            pred_lat,
            marker='*',
            markersize=15,
            color='red',
            label=f'Punto predetto ({nth_point_index}° futuro)'
        )

        # Aggiungi etichetta con delta_t al punto predetto
        # Converti delta_t in minuti o ore per una migliore leggibilità
        if not pd.isna(pred_delta_t):
            if pred_delta_t >= 3600: # ore
                dt_label = f" +{pred_delta_t / 3600:.1f}h"
            elif pred_delta_t >= 60: # minuti
                dt_label = f" +{pred_delta_t / 60:.1f}min"
            else: # secondi
                dt_label = f" +{pred_delta_t:.0f}s"
        else:
            dt_label = " +?.?s" # Handle NaN delta_t gracefully

        plt.text(
            pred_lon,
            pred_lat,
            f'  {dt_label}', # Spazio iniziale per separare marker e testo
            color='red',
            fontsize=12,
            ha='left',
            va='center'
        )
    else:
        print(f"Skipping plot of predicted point due to invalid (NaN/None) Longitude or Latitude: Lon={pred_lon}, Lat={pred_lat}")

    plt.title(title)
    plt.xlabel("Longitudine")
    plt.ylabel("Latitudine")
    plt.legend()
    plt.grid(True)
    plt.gca().set_aspect('equal', adjustable='box') # Per mantenere le proporzioni Lat/Lon
    plt.show()

print("Funzione `plot_time_series` definita.")'''

EX_SOGLIE_MD = r'''### Soglie per cella

Si calcolano una volta sola dai punteggi delle sequenze di validazione salvate dal training (`sequences_validation.npz`, senza le ormeggiate; con le finestre scorrevoli i punti che hanno almeno `STORIA_MIN_SOGLIE` = 16 punti di storia, con tutte le sequenze: un paio di minuti su un portatile) e si salvano in `soglie.json` accanto ai pesi (si ricalcolano se i pesi sono piu' recenti del file o se sono cambiati i parametri `QUANTILE_SOSPETTO`, `CELLA_GRADI`, `MIN_PUNTI_CELLA`, `QUANTILE_ESTREMO`, `FINESTRE_SCORREVOLI`, `STORIA_MIN_SOGLIE`). Ci sono le soglie per cella (10%, punto sospetto) e la soglia estrema (0,1%, punto anomalo anche da solo).

Nota: qui le soglie usano tutte le navi di validazione, comprese quelle degli esempi sotto. La misura pulita dei falsi allarmi e delle anomalie trovate e' in `valutazione/test_anomalie.py`, che calcola le soglie su 4 blocchi e prova sugli altri 2.'''

EX_SOGLIE = r'''SOGLIE_PATH = os.path.join(CHECKPOINT_DIR, "soglie.json")
PESI_BEST = os.path.join(WEIGHTS_DIR, "weights_best.weights.h5")
soglie = None
if os.path.exists(SOGLIE_PATH):
    with open(SOGLIE_PATH) as f:
        soglie = json.load(f)
    # si ricalcolano se sono vecchie (senza soglia estrema), calcolate con altri parametri
    # o prima degli ultimi pesi
    parametri = {"quantile": QUANTILE_SOSPETTO, "cella_deg": CELLA_GRADI, "min_punti": MIN_PUNTI_CELLA,
                 "quantile_estremo": QUANTILE_ESTREMO, "scorrevole": FINESTRE_SCORREVOLI,
                 "storia_min": STORIA_MIN_SOGLIE if FINESTRE_SCORREVOLI else PASSI_RISCALDAMENTO + 1}
    orizzonte = None if ORIZZONTE_MINUTI is None else {
        "minuti": ORIZZONTE_MINUTI, "traiettorie": ORIZZONTE_TRAIETTORIE, "sog_cancello": SOG_CANCELLO_ORIZZONTE,
        "quantile": QUANTILE_ORIZZONTE}
    vecchio = soglie.get("orizzonte")
    if vecchio is not None and orizzonte is not None:
        vecchio = {k: vecchio.get(k) for k in orizzonte}
    if ("estrema" not in soglie or any(soglie.get(k) != v for k, v in parametri.items()) or vecchio != orizzonte
            or (os.path.exists(PESI_BEST) and os.path.getmtime(SOGLIE_PATH) < os.path.getmtime(PESI_BEST))):
        soglie = None
    else:
        print("Soglie caricate da", SOGLIE_PATH)
if soglie is None:
    t0 = time.time()
    soglie = soglie_da_validazione(model, conf, stats, NPY_VALID_PATH)
    with open(SOGLIE_PATH, "w") as f:
        json.dump(soglie, f, indent=1)
    print(f"Soglie calcolate in {time.time() - t0:.0f} s e salvate in {SOGLIE_PATH}")
print(f"soglia globale {soglie['globale']:.2f}, {len(soglie['celle'])} celle con soglia propria "
      f"(su {soglie['n_punti']} punti), soglia estrema {soglie['estrema']:.2f}")
if "orizzonte" in soglie:
    print(f"soglia a orizzonte {soglie['orizzonte']['soglia']:.1f} (su {soglie['orizzonte']['n_punti']} punti)")'''

EX_MAPPA = r'''import matplotlib.pyplot as plt

def mappa_anomalie(r, titolo, evidenzia=None):
    """Traccia di una nave: punti normali, sospetti, anomali, ormeggiati e salti impossibili.
    evidenzia: maschera dei punti da cerchiare (es. il tratto modificato a mano).
    La mappa inquadra la traccia senza i salti impossibili (che possono stare a centinaia di km)."""
    plt.figure(figsize=(9, 8))
    salto = r.salto_impossibile.to_numpy(dtype=bool)
    plt.plot(r.Longitude[~salto], r.Latitude[~salto], "-", color="lightgray", zorder=1)
    ok = r.esito_finestra == "ok"
    gruppi = [("normale", ok & ~r.sospetto & ~r.anomalia, "tab:blue", 8),
              ("sospetto", ok & r.sospetto & ~r.anomalia, "tab:orange", 20),
              ("anomalia", ok & r.anomalia, "tab:red", 30),
              ("ormeggiata (non valutata)", r.esito_finestra == "ormeggiata", "gray", 8),
              ("salto impossibile (anomalia)", salto, "black", 40)]
    for nome, sel, col, s in gruppi:
        plt.scatter(r.Longitude[sel], r.Latitude[sel], s=s, color=col, label=f"{nome} ({int(sel.sum())})", zorder=2)
    if evidenzia is not None:
        ev = np.asarray(evidenzia, dtype=bool)
        plt.scatter(r.Longitude.to_numpy()[ev], r.Latitude.to_numpy()[ev], s=80, facecolors="none",
                    edgecolors="black", label=f"tratto modificato ({int(ev.sum())})", zorder=3)
    if salto.any() and (~salto).any():
        lo, la = r.Longitude[~salto], r.Latitude[~salto]
        mx, my = 0.05 * (lo.max() - lo.min()) + 1e-3, 0.05 * (la.max() - la.min()) + 1e-3
        plt.xlim(lo.min() - mx, lo.max() + mx); plt.ylim(la.min() - my, la.max() + my)
    plt.title(titolo); plt.xlabel("Longitudine"); plt.ylabel("Latitudine")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))     # fuori dalla mappa: non copre la traccia
    plt.gca().set_aspect(1 / np.cos(np.radians(r.Latitude[~salto].mean())))
    plt.show()

r = rileva_anomalie_traccia(df_valid[df_valid.MMSI == navi[0]], model, conf, stats, soglie,
                            nave=NAVI.get(navi[0]))
mappa_anomalie(r, f"MMSI {navi[0]}: traccia vera")'''

EX_INSERITA_MD = r'''### Un'anomalia inserita a mano

Prendiamo la stessa nave e, per due ore a meta' traccia, facciamole dichiarare 10 nodi in piu' della velocita' vera (le posizioni restano quelle vere): e' una traccia incoerente, la nave dice di andare piu' veloce di quanto si sposta.'''

EX_PREVISIONE_MD = r'''### Previsione del punto futuro (`predict_nth_future_point`)

20 punti veri di storia, poi il modello prevede il 1° e il 12° punto dopo (a 300 s: 5 minuti e un'ora). Si confronta con il punto vero.'''

EX_PREVISIONE = r'''traccia = df_valid[df_valid.MMSI == navi[1]].sort_values("Timestamp").reset_index(drop=True)
mossa = traccia.SOG.rolling(32).min() > 2                       # tratto in movimento
i = int(np.flatnonzero(mossa.to_numpy())[0]) - 31 if mossa.any() else 0
contesto = traccia.iloc[i:i + 20]

for n in (1, 12):
    p = predict_nth_future_point(contesto, model, stats, FO, n, conf, nave=NAVI.get(navi[1]))
    pd_ = denormalize_features(p, FO, stats)
    vero = traccia.iloc[i + 20 + n - 1]
    km = np.hypot((pd_["Latitude"] - vero.Latitude) * 111.195,
                  (pd_["Longitude"] - vero.Longitude) * 111.195 * np.cos(np.radians(vero.Latitude)))
    print(f"{n}° punto: previsto ({pd_['Latitude']:.5f}, {pd_['Longitude']:.5f}), "
          f"vero ({vero.Latitude:.5f}, {vero.Longitude:.5f}) -> errore {km:.2f} km")

# Grafico con la funzione di Pietro (l'etichetta mostra il delta_t dell'ultimo passo previsto)
plot_time_series(contesto, pd_, 12, title=f"MMSI {navi[1]}: storia e 12° punto previsto")'''


# ============================================================ composizione
def righe(testo):
    r = testo.strip("\n").split("\n")
    return [x + "\n" for x in r[:-1]] + [r[-1]]


def cella_id(tipo, testo, i):
    return hashlib.md5(f"{i}|{tipo}|{testo}".encode("utf-8")).hexdigest()[:12]


def md(testo):
    return {"cell_type": "markdown", "metadata": {}, "source": righe(testo)}


def code(testo):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": righe(testo)}


usati = []


def blocco(modulo, titolo):
    usati.append((modulo, titolo))
    return code(B[modulo][titolo])


def sezione(modulo, titolo):
    return md(f"## {titolo} (`{modulo}.py`)\n\n" + docstring(CODICE / f"{modulo}.py"))


def anomaly(titolo):
    return blocco("inferenza_locale", titolo)


CELLE = [
    md(INTESTAZIONE), md(LOCALE),
    md(SETUP_MD), code(PIP), code(IMPORT),
    md(SMOKE_MD), code(SMOKE),
    md("## Configurazione"), code(CONFIGURAZIONE),

    sezione("dati", "Dati"),
    blocco("dati", "costanti dei dati"),
    blocco("dati", "feature, ormeggio, statistiche"),
    blocco("dati", "lettura dei block"),
    blocco("dati", "finestre e sequenze"),
    blocco("dati", "colonne della nave (v10)"),

    sezione("tabella_corrente", "Tabella corrente"),
    blocco("tabella_corrente", "tabella corrente — costruzione"),
    blocco("tabella_corrente", "tabella corrente — file e ricerca"),

    sezione("modello", "Modello"),
    blocco("modello", "pavimento della sigma"),
    blocco("modello", "MLP e distribuzioni"),
    blocco("modello", "estrattore con la nave (v10)"),
    blocco("modello", "VRNNCell"),
    blocco("modello", "VRNN"),
    blocco("modello", "costruzione e caricamento del modello"),

    sezione("allenamento", "Allenamento"),
    blocco("allenamento", "perdita e passo di training"),
    blocco("allenamento", "errori di previsione"),
    blocco("allenamento", "ciclo delle epoche"),

    sezione("train_in_locale", "Configurazione, varianti e avvio"),
    blocco("train_in_locale", "Config"),
    blocco("train_in_locale", "varianti del modello"),
    blocco("train_in_locale", "configurazione salvata col modello"),
    blocco("train_in_locale", "preparazione di sequenze e tabella"),
    blocco("train_in_locale", "opzioni da terminale"),
    blocco("train_in_locale", "main"),
    md(ESECUZIONE_MD), code(ESECUZIONE),

    md(AD_INTRO.replace("\nRispetto al codice di Pietro", "\n" + AD_NAVE + "\n\nRispetto al codice di Pietro", 1)),
    md("## Parametri e caricamento del modello"),
    code("from functools import lru_cache, reduce\nimport operator as op\nimport warnings\n\n"
         + B["inferenza_locale"]["anomaly detection — parametri"]),
    anomaly("caricamento del modello"),
    code(AD_CARICA),
    md("## Finestre e punteggi con la storia"),
    anomaly("finestre dalla traccia di una nave"),
    anomaly("punteggi e previsioni con la storia"),
    md(ORIZZONTE_MD), anomaly("punteggio a orizzonte"),
    md("## Soglie per cella e a contrario"), anomaly("soglie per cella e a contrario"),
    md("## Rilevamento sulla traccia di una nave"), anomaly("rilevamento sulla traccia di una nave"),
    md(PIETRO_MD), anomaly("funzioni di Pietro, corrette"),
    md(PIETRO_DENORM_MD), code(PIETRO_DENORM),
    md(PIETRO_PLOT_MD), code(PIETRO_PLOT),

    md("## Esempi su dati veri (validazione)"),
    code(EX_DATI),
    md(EX_SOGLIE_MD), code(EX_SOGLIE),
    md("### Rilevamento su alcune navi"), code(EX_RILEVA), code(EX_MAPPA),
    md(EX_INSERITA_MD), code(EX_INSERITA),
    md(EX_PREVISIONE_MD), code(EX_PREVISIONE),
    md("### Il punto futuro e' anomalo? (`detect_anomaly_future_prediction`)"), code(EX_DETECT),
    md("### Accuratezza della previsione (`evaluate_prediction_accuracy`)"), code(EX_ACCURATEZZA),
    md(TEST_MD),
]
usati.append(("inferenza_locale", "anomaly detection — parametri"))


# ============================================================ controlli
def nomi_di_primo_livello(testo):
    """Funzioni, classi e variabili definite al primo livello di una cella."""
    out = set()
    for nodo in ast.parse(testo).body:
        if isinstance(nodo, (ast.FunctionDef, ast.ClassDef)):
            out.add(nodo.name)
        elif isinstance(nodo, (ast.Assign, ast.AnnAssign)):
            for t in (nodo.targets if isinstance(nodo, ast.Assign) else [nodo.target]):
                out |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
    return out


# ogni blocco dei .py finisce nel notebook, una volta sola
tutti = [(m, t) for m in MODULI for t in B[m]]
mancano = sorted(set(tutti) - set(usati))
doppi = sorted({u for u in usati if usati.count(u) > 1})
assert not mancano and not doppi, f"blocchi non usati {mancano} o usati due volte {doppi}"

# nessun nome di primo livello definito in due blocchi diversi (nel notebook l'ultimo coprirebbe il primo)
chi = {}
for m, t in usati:
    for nome in nomi_di_primo_livello(B[m][t]):
        chi.setdefault(nome, []).append(f"{m}.py [{t}]")
ripetuti = {n: c for n, c in chi.items() if len(c) > 1}
assert not ripetuti, f"nomi definiti in piu' blocchi: {ripetuti}"

# le celle scritte qui non ridefiniscono funzioni e classi dei blocchi
for c in CELLE:
    if c["cell_type"] == "code":
        testo = "".join(c["source"])
        if not any(testo == B[m][t] for m, t in usati):
            testo_py = "\n".join(r for r in testo.splitlines() if not r.lstrip().startswith(("!", "%")))
            coperti = {n for n in nomi_di_primo_livello(testo_py) if n in chi} - {"DRIVE_BASE"}
            permessi = {"CADENCE_SEC", "MODEL_TAG", "REPO_DIR", "DATASET_BASE", "CHECKPOINT_BASE", "CSV_INPUT_DIR",
                        "CSV_VALID_DIR", "CARTELLA_COLONNE_NAVE"} | set(nomi_di_primo_livello(
                            B["inferenza_locale"]["anomaly detection — parametri"]))
            assert not coperti - permessi, f"una cella scritta a mano ridefinisce {coperti - permessi}"

for i, c in enumerate(CELLE):
    c["metadata"]["id"] = cella_id(c["cell_type"], "".join(c["source"]), i)
nb = {"cells": CELLE,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"scritto {NB.relative_to(REPO)}: {len(CELLE)} celle, {len(usati)} blocchi da {len(MODULI)} file "
      f"(variante di default {MODEL_TAG})")
