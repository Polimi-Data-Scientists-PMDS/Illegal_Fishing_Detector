"""Rigenera training/colab/MARCS_colab.ipynb dai file .py del training e dell'inferenza.

    python training/colab/genera_notebook.py

Il notebook e' la copia per Colab dello stesso codice (in locale si usano i .py):
- le celle di codice delle funzioni sono i blocchi "# === [notebook: titolo] ===" dei file, nell'ordine in
  cui si importano: dati, tabella_corrente, modello, allenamento, train_in_locale
  (training/solo_training_locale) e inferenza_locale (inferenza). Un blocco va dal marcatore fino al
  marcatore dopo, a una riga "# =====" o a "if __name__";
- le sezioni si aprono con la docstring del file;
- le altre celle (configurazione con i percorsi su Drive, esecuzione, esempi, spiegazioni) sono scritte qui
  sotto.
Quindi il codice si cambia nei .py e poi si rilancia questo script: le modifiche fatte a mano nel notebook
si perdono. test/test_notebook.py controlla che funzioni e costanti siano uguali ai .py e che le celle
girino con tf_keras come su Colab.

Nelle celle il codice sta tutto nello stesso spazio dei nomi: nei blocchi niente nomi qualificati
(modulo.funzione) e niente nomi di primo livello ripetuti fra blocchi (lo script si ferma se ce ne sono).
"""
import ast
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NB = REPO / "training" / "colab" / "MARCS_colab.ipynb"
TRAINING = REPO / "training" / "solo_training_locale"
MODULI = {"dati": TRAINING, "tabella_corrente": TRAINING, "modello": TRAINING, "allenamento": TRAINING,
          "train_in_locale": TRAINING, "inferenza_locale": REPO / "inferenza"}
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


def file_del_modulo(modulo):
    return MODULI[modulo] / f"{modulo}.py"


def docstring(modulo):
    return ast.get_docstring(ast.parse(file_del_modulo(modulo).read_text(encoding="utf-8")))


def costante(percorso, nome):
    """Testo del valore assegnato a nome nel file (es. CADENCE_SEC = 300 -> '300')."""
    src = percorso.read_text(encoding="utf-8")
    for nodo in ast.parse(src).body:
        if isinstance(nodo, ast.Assign) and [getattr(t, "id", None) for t in nodo.targets] == [nome]:
            return ast.get_source_segment(src, nodo.value)
    raise KeyError(nome)


B = {m: blocchi(file_del_modulo(m)) for m in MODULI}
TIL = file_del_modulo("train_in_locale")
CADENCE_SEC, MODEL_TAG = costante(TIL, "CADENCE_SEC"), costante(TIL, "MODEL_TAG")


# ============================================================ celle scritte a mano
INTESTAZIONE = """# MARCS — VRNN per le anomalie nelle tracce AIS (Colab)

Il codice di `training/solo_training_locale/` (training) e di `inferenza/inferenza_locale.py` (anomaly detection) in un notebook per Colab. Legge i `block_*_clean_<N>s.csv` prodotti da `dataset_dnmk/colab/MARCS_dataset_colab.ipynb`; dati, sequenze e modelli stanno su Google Drive, cosi' sopravvivono alle disconnessioni del runtime.

Il codice e' **copiato uguale** dai file `.py` (un test controlla che funzioni e costanti siano le stesse); cambiano solo dipendenze, mount di Drive e percorsi. Il notebook si rigenera dai `.py` con `python training/colab/genera_notebook.py`: il codice si cambia nei `.py`, non qui.

**Prerequisiti**
1. Runtime con GPU: *Runtime -> Cambia tipo di runtime -> GPU*.
2. I CSV puliti su Drive in `DRIVE_BASE/dataset/dataset_pulito/<N>s/{training,validation}/block_*.csv` (da `MARCS_dataset_colab.ipynb`).
3. Per usare il modello allenato del repository senza rifare il training: la cartella `training/checkpoints/300s` del repository copiata su Drive in `DRIVE_BASE/checkpoints/300s` (pesi, `config.json`, `normalization_stats.json`, `tabella_corrente.npz`, `soglie.json`).

**Il codice**, una sezione per file, nello stesso ordine:

| File | Cosa fa |
|---|---|
| `dati.py` | dai CSV alle sequenze: feature, filtri (navi ormeggiate, salti impossibili), statistiche |
| `tabella_corrente.py` | la tabella "dove e di quanto girano le navi" in ogni casella di mare |
| `modello.py` | la VRNN con la base "va dritta", la tabella corrente e la fiducia |
| `allenamento.py` | perdita (ELBO + perdita a piu' passi), validazione, errori di previsione, ciclo delle epoche |
| `train_in_locale.py` | configurazione, opzioni da terminale e `main` |
| `inferenza_locale.py` | punteggi, soglie, rilevamento delle anomalie, previsione del punto futuro |"""

LOCALE = """> ## Nota — dati su Drive
>
> Su Colab Drive passa da un mount FUSE **lento**: la costruzione delle sequenze dai CSV ne risente, ma si fa una volta sola (`sequences.npz` e `sequences_validation.npz` restano su Drive nella cartella del modello e si riusano a ogni epoca e alla sessione dopo).
>
> Per leggere le sequenze piu' in fretta si possono copiare sul disco locale del runtime (`/content`, effimero: si svuota a ogni disconnessione) e passare il percorso a `--sequenze` (va bene anche un percorso assoluto):
> ```python
> !mkdir -p /content/sequenze && cp "{CHECKPOINT_BASE}/300s_nuovo/sequences.npz" "{CHECKPOINT_BASE}/300s_nuovo/sequences_validation.npz" "{CHECKPOINT_BASE}/300s_nuovo/normalization_stats.json" /content/sequenze/
> ARGOMENTI = ["--sequenze", "/content/sequenze"]
> ```
> Pesi, statistiche e log restano su Drive (nella cartella del modello), cosi' il training resta ripristinabile.

**In locale** (fuori da Colab, il modo piu' veloce) lo stesso training si lancia dalla cartella del repository con `python training/solo_training_locale/train_in_locale.py` (opzioni con `--help`). In locale gli script girano con Keras 3; qui su Colab si usa tf_keras (`TF_USE_LEGACY_KERAS=1`), che serve a TensorFlow Probability. I pesi salvati in un modo si leggono anche nell'altro (`carica_pesi`)."""

IMPORT = """import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"  # DEVE stare prima di importare tensorflow

from google.colab import drive
drive.mount('/content/drive')

import argparse
import datetime
import gc
import glob
import hashlib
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
CADENCE_SEC = {CADENCE_SEC}   # cadenza dei dati di default (secondi); da terminale --cadenza
MODEL_TAG = {MODEL_TAG}   # nome del modello (scritto in config.json)

DRIVE_BASE      = "/content/drive/MyDrive/marcs"
REPO_DIR        = DRIVE_BASE
DATASET_BASE    = f"{{DRIVE_BASE}}/dataset/dataset_pulito"
CHECKPOINT_BASE = f"{{DRIVE_BASE}}/checkpoints"

# Modello usato dall'anomaly detection: quello del repository (training/checkpoints/300s copiata su Drive).
# Per quello allenato qui sotto: f"{{CHECKPOINT_BASE}}/{{CADENCE_SEC}}s_nuovo" (o la cartella data con --cartella)
MODELLO_DIR   = f"{{CHECKPOINT_BASE}}/{{CADENCE_SEC}}s"
CSV_VALID_DIR = f"{{DATASET_BASE}}/{{CADENCE_SEC}}s/validation"   # navi mai viste in training, per gli esempi

print(f"Dati:    {{DATASET_BASE}}/{{CADENCE_SEC}}s")
print(f"Modelli: {{CHECKPOINT_BASE}}")
print(f"Modello per l'anomaly detection: {{MODELLO_DIR}}")"""

ESECUZIONE_MD = """## Esecuzione del training

Le stesse opzioni dello script da terminale (`python training/solo_training_locale/train_in_locale.py --help`): `ARGOMENTI` e' la riga di comando senza il nome dello script. Esempi:
- `[]`: il modello da zero in `checkpoints/<cadenza>s_nuovo`, con le sequenze costruite dai CSV la prima volta;
- `["--sequenze", "300s"]`: con le sequenze gia' fatte della cartella `checkpoints/300s`, se ci sono;
- `["--max-sequenze", "2000", "--epoche", "1", "--cartella", "prova"]`: prova veloce che tutto giri.

I pesi vanno su Drive dopo ogni epoca: se il runtime si disconnette, rilanciando la cella il training riprende dall'ultima (`last_epoch.json`). Il training completo dura fino a 100 epoche (stop anticipato dopo 6 epoche senza miglioramento in validazione)."""

ESECUZIONE = """ARGOMENTI = []
stato = main(ARGOMENTI)"""

AD_INTRO = r'''---
# Anomaly detection

Come funziona, in parole semplici (schema di GeoTrackNet):
1. **Punteggio di ogni punto.** Il modello legge la traccia punto per punto, con la sua memoria, e dice quanto il punto nuovo e' "normale" dato quello che e' venuto prima (ELBO del passo: piu' alto = piu' normale). Esempio: una nave che va dritta a 12 nodi e al punto dopo e' 1 km piu' avanti prende un punteggio alto; se dichiara 12 nodi ma si e' spostata di 5 km, il punteggio crolla.
2. **Soglia della zona.** Un punto e' *sospetto* se il suo punteggio sta sotto il 10% piu' basso dei punteggi normali della sua cella di 0,1 gradi (circa 11 x 6 km). Le soglie si calcolano sulle navi di validazione e si salvano in `soglie.json` accanto ai pesi.
3. **A contrario.** Un punto sospetto da solo non basta (1 su 10 lo e' per caso). Diventa *anomalia* un tratto con troppi sospetti vicini perche' sia un caso: il numero di falsi allarmi atteso (NFA) deve stare sotto `epsilon` = 1e-9, come GeoTrackNet (con un punto sospetto su 10 per caso servono circa 12 sospetti di fila, o quasi). L'a contrario guarda i sospetti di tutta la traccia, pezzo per pezzo fra due buchi di piu' di un'ora; i punti con la nave quasi ferma (lei e il punto prima sotto 1 nodo, `SOG_FERMO_CONTRARIO`) non contano, perche' le loro posizioni ballano e i punteggi sono bassi anche quando va tutto bene.
4. **Punto estremo.** Alcune anomalie toccano un punto solo: una nave che salta di colpo 3 km e poi prosegue normale da li'. L'a contrario non le vede, ma il punteggio di quel punto e' bassissimo. Per questo un punto e' *anomalia* anche da solo se sta sotto la soglia *estrema*: lo 0,1% piu' basso di tutti i punteggi normali (`QUANTILE_ESTREMO`). Se arriva dopo un buco nel segnale di piu' di 15 minuti (`BUCO_SEGNALE_S`) e' segnalato a parte (`buco_segnale`) e non come anomalia: senza ping la nave ha fatto strada e il punto nuovo e' lontano dalla previsione anche se va tutto bene.
5. **Fuori rotta.** Dal punto di 30 minuti prima il modello estrae 16 traiettorie: se la nave vera e' lontana da dove il modello la aspettava, rispetto a quanto e' largo il ventaglio delle traiettorie, il punto e' *fuori rotta* (punteggio a orizzonte sotto lo 0,05% dei punteggi normali), quindi anomalia. Conta solo se 30 minuti prima la nave andava ad almeno 2 nodi. Trova giri lenti e virate che passo per passo sembrano normali.
6. **Salti impossibili.** Prima del punteggio escono i punti in cui la nave salta lontano a piu' di 50 nodi e poi torna dov'era (`V_MAX_IMPLICITA_NODI`): sono errori AIS, o posizioni falsificate. Il modello non li vede (non ci sono neanche nel training) e nel risultato restano al loro posto come *anomalia* (`salto_impossibile`, senza punteggio).

**Finestra scorrevole.** Il modello e' allenato su finestre di 32 punti che partono a memoria vuota. Ogni punto della traccia viene giudicato con la finestra che finisce proprio su di lui: il punto 33 con i punti 2-33, il punto 34 con i punti 3-34, e cosi' via. Cosi' ogni punto ha 31 punti di storia (2 ore e mezza a 300 s), come l'ultimo passo delle finestre del training. Le soglie vengono dai punti di validazione con almeno 16 punti di storia (`STORIA_MIN_SOGLIE`). Restano senza allarmi solo i primi punti della traccia e quelli subito dopo un buco di piu' di un'ora, dove la storia non c'e' (colonna `storia`). Con `FINESTRE_SCORREVOLI = False` le finestre sono invece consecutive (0-31, 32-63...), con lo stesso taglio del training.

Le finestre di navi **ormeggiate** non vengono valutate (escono marcate "ormeggiata").

Le stesse funzioni sono in `inferenza/inferenza_locale.py` (un test controlla che siano uguali); da terminale `inferenza/rileva_anomalie.py` fa il rilevamento su un CSV di tracce.'''

AD_CARICA = """# Modello per l'anomaly detection (MODELLO_DIR, nella configurazione in alto): weights_best = epoca migliore
# in validazione; carica_modello(cartella, N) prende l'epoca N, se nella cartella ci sono i suoi pesi
model, conf, stats = carica_modello(MODELLO_DIR, "best")
FO = conf["feature_order"]
print("Feature:", FO)"""

ORIZZONTE_MD = r'''## Punteggio a orizzonte

Dove doveva essere la nave secondo il modello 30 minuti prima? Trova giri lenti e virate che passo per passo sembrano normali. Conta solo se allora la nave andava ad almeno 2 nodi.'''

PREVISIONE_FUNZIONI_MD = r'''## Previsione del punto futuro e accuratezza

- `predict_nth_future_point`: il punto n passi dopo la storia;
- `detect_anomaly_future_prediction`: il punto futuro vero e' anomalo? (punteggio del punto contro le soglie);
- `evaluate_prediction_accuracy`: errore della previsione su dati veri, accanto alla regola "va dritta alla stessa velocita'".'''

DENORM_MD = r'''### Denormalizzazione di un punto previsto

`denormalize_features` riporta un vettore di feature normalizzate (l'uscita di `predict_nth_future_point`) alla scala originale e ricostruisce la COG dal seno e dal coseno.'''

DENORM = r'''import numpy as np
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

PLOT_MD = r'''### Grafico della previsione

`plot_time_series` disegna la storia (Longitudine-Latitudine) e il punto previsto, con un'etichetta che mostra il `delta_t` previsto.'''

PLOT = r'''import matplotlib.pyplot as plt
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

EX_DATI = """# Un blocco di validazione: navi mai viste in training
valid_blocks = list_block_files(CSV_VALID_DIR)
df_valid = pd.read_csv(valid_blocks[-1], usecols=["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"],
                       dtype=DTYPE_MAP, parse_dates=["Timestamp"])
print(f"{os.path.basename(valid_blocks[-1])}: {len(df_valid)} righe, {df_valid.MMSI.nunique()} navi")

# Navi con piu' punti in movimento (sopra 3 nodi)
navi = df_valid[df_valid.SOG > 3].groupby("MMSI").size().sort_values(ascending=False).index[:5].tolist()
print("Navi per gli esempi:", navi)"""

EX_SOGLIE_MD = r'''### Soglie

`soglie_del_modello` legge `soglie.json` dalla cartella del modello (il modello del repository ce l'ha gia'). Se il file manca, o e' stato fatto con altri pesi o con altri parametri, le soglie si calcolano dai punteggi delle sequenze di validazione salvate dal training (`sequences_validation.npz` nella cartella del modello; qualche minuto) e si salvano. Ci sono le soglie per cella (10%, punto sospetto), la soglia estrema (0,1%, punto anomalo anche da solo) e la soglia a orizzonte (0,05%, punto fuori rotta).

Nota: le soglie usano tutte le navi di validazione, comprese quelle degli esempi sotto. La misura pulita dei falsi allarmi e delle anomalie trovate e' in `valutazione/valuta_modello.py`, che calcola le soglie su 4 blocchi e prova sugli altri 2.'''

EX_SOGLIE = """# Per un modello allenato con --sequenze le sequenze di validazione sono in quella cartella:
# soglie_del_modello(..., npz_path=f"{CHECKPOINT_BASE}/<cartella>/sequences_validation.npz")
soglie = soglie_del_modello(model, conf, stats, MODELLO_DIR, "best")
print(f"soglia globale {soglie['globale']:.2f}, {len(soglie['celle'])} celle con soglia propria "
      f"(su {soglie['n_punti']} punti), soglia estrema {soglie['estrema']:.2f}")
if "orizzonte" in soglie:
    print(f"soglia a orizzonte {soglie['orizzonte']['soglia']:.1f} (su {soglie['orizzonte']['n_punti']} punti)")"""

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

r = rileva_anomalie_traccia(df_valid[df_valid.MMSI == navi[0]], model, conf, stats, soglie)
mappa_anomalie(r, f"MMSI {navi[0]}: traccia vera")'''

EX_RILEVA = """# Rilevamento sulla traccia intera di alcune navi
for mmsi in navi:
    r = rileva_anomalie_traccia(df_valid[df_valid.MMSI == mmsi], model, conf, stats, soglie)
    print(f"MMSI {mmsi}: {len(r)} punti | ormeggiati {(r.esito_finestra == 'ormeggiata').sum()} | "
          f"salti impossibili {int(r.salto_impossibile.sum())} | sospetti {int(r.sospetto.sum())} | "
          f"estremi {int(r.estremo.sum())} | fuori rotta {int(r.fuori_rotta.sum())} | "
          f"buchi nel segnale {int(r.buco_segnale.sum())} | anomali {int(r.anomalia.sum())}")"""

EX_INSERITA_MD = r'''### Un'anomalia inserita a mano

Prendiamo la stessa nave e, per due ore a meta' traccia, facciamole dichiarare 10 nodi in piu' della velocita' vera (le posizioni restano quelle vere): e' una traccia incoerente, la nave dice di andare piu' veloce di quanto si sposta.'''

EX_INSERITA = """traccia = df_valid[df_valid.MMSI == navi[0]].sort_values("Timestamp").reset_index(drop=True)
i0 = len(traccia) // 2
i1 = i0 + 2 * 3600 // CADENCE_SEC
traccia_mod = traccia.copy()
traccia_mod.loc[i0:i1, "SOG"] += 10.0

r_mod = rileva_anomalie_traccia(traccia_mod, model, conf, stats, soglie)
dentro = (r_mod.index >= i0) & (r_mod.index <= i1)
print(f"Nel tratto modificato: {int(r_mod.anomalia[dentro].sum())} punti anomali su {int(dentro.sum())}; "
      f"fuori: {int(r_mod.anomalia[~dentro].sum())} su {int((~dentro).sum())}")
# zoom sul tratto modificato (4 ore prima e dopo): i punti cerchiati sono quelli con la SOG cambiata
vicino = slice(max(i0 - 48, 0), i1 + 48)
mappa_anomalie(r_mod.iloc[vicino], f"MMSI {navi[0]}: SOG +10 nodi fra i punti {i0} e {i1}", evidenzia=dentro[vicino])"""

EX_PREVISIONE_MD = r'''### Previsione del punto futuro (`predict_nth_future_point`)

20 punti veri di storia, poi il modello prevede il 1° e il 12° punto dopo (a 300 s: 5 minuti e un'ora). Si confronta con il punto vero.'''

EX_PREVISIONE = """traccia = df_valid[df_valid.MMSI == navi[1]].sort_values("Timestamp").reset_index(drop=True)
mossa = traccia.SOG.rolling(32).min() > 2                       # tratto in movimento
i = int(np.flatnonzero(mossa.to_numpy())[0]) - 31 if mossa.any() else 0
contesto = traccia.iloc[i:i + 20]

for n in (1, 12):
    p = predict_nth_future_point(contesto, model, stats, FO, n, conf)
    pd_ = denormalize_features(p, FO, stats)
    vero = traccia.iloc[i + 20 + n - 1]
    km = np.hypot((pd_["Latitude"] - vero.Latitude) * 111.195,
                  (pd_["Longitude"] - vero.Longitude) * 111.195 * np.cos(np.radians(vero.Latitude)))
    print(f"{n}° punto: previsto ({pd_['Latitude']:.5f}, {pd_['Longitude']:.5f}), "
          f"vero ({vero.Latitude:.5f}, {vero.Longitude:.5f}) -> errore {km:.2f} km")

# Grafico della storia e del 12° punto previsto (l'etichetta mostra il delta_t dell'ultimo passo previsto)
plot_time_series(contesto, pd_, 12, title=f"MMSI {navi[1]}: storia e 12° punto previsto")"""

EX_DETECT = """# detect_anomaly_future_prediction: il punto vero dopo la storia, e lo stesso punto spostato di 5 km
contesto = traccia.iloc[i:i + 20]
futuro = traccia.iloc[i + 20:i + 21].copy()
print("Punto vero anomalo?", detect_anomaly_future_prediction(contesto, futuro, model, stats, FO, conf=conf,
                                                              soglie=soglie))
futuro_spostato = futuro.copy()
futuro_spostato["Latitude"] += 0.045                            # circa 5 km a nord
print("Punto spostato di 5 km anomalo?",
      detect_anomaly_future_prediction(contesto, futuro_spostato, model, stats, FO, conf=conf, soglie=soglie))"""

EX_ACCURATEZZA = """# Accuratezza della previsione a 1 ora su navi vere (fino a 300 finestre), contro "va dritta"
prediction_results = evaluate_prediction_accuracy(
    df_full_data=df_valid[df_valid.MMSI.isin(df_valid.MMSI.unique()[:300])],
    model=model,
    normalization_stats=stats,
    feature_order=FO,
    cadence_sec=CADENCE_SEC,
    prediction_lookahead_hours=1,
    conf=conf,
)"""

TEST_MD = """# Test e valutazione

- Test: `python -m unittest discover -s test` dalla cartella del repository. Controllano anche che funzioni e costanti di questo notebook siano uguali a quelle dei `.py` e che le celle girino con tf_keras come su Colab, dando gli stessi numeri dello script locale.
- Il notebook si rigenera dai `.py` con `python training/colab/genera_notebook.py`.
- Valutazione del modello (anomalie inserite, falsi allarmi, errori di previsione): `python valutazione/valuta_modello.py`."""

SETUP_MD = r'''## Setup (dipendenze + Drive)'''

PIP = r'''# Dipendenze: tensorflow-probability non e' preinstallato su Colab.
# tf-keras + TF_USE_LEGACY_KERAS=1 servono perche' TFP richiede Keras 2
# (TensorFlow >= 2.16 usa Keras 3 di default e romperebbe l'import di TFP).
!pip install -q tensorflow-probability tf-keras'''

SMOKE_MD = r'''### Verifica dell'ambiente (dopo l'installazione)'''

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
    return md(f"## {titolo} (`{modulo}.py`)\n\n" + docstring(modulo))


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

    sezione("tabella_corrente", "Tabella corrente"),
    blocco("tabella_corrente", "tabella corrente — costruzione"),
    blocco("tabella_corrente", "tabella corrente — file e ricerca"),

    sezione("modello", "Modello"),
    blocco("modello", "pavimento della sigma"),
    blocco("modello", "MLP e distribuzioni"),
    blocco("modello", "VRNNCell"),
    blocco("modello", "VRNN"),
    blocco("modello", "costruzione e caricamento del modello"),

    sezione("allenamento", "Allenamento"),
    blocco("allenamento", "perdita e passo di training"),
    blocco("allenamento", "errori di previsione"),
    blocco("allenamento", "ciclo delle epoche"),

    sezione("train_in_locale", "Configurazione e avvio del training"),
    blocco("train_in_locale", "Config"),
    blocco("train_in_locale", "configurazione salvata col modello"),
    blocco("train_in_locale", "preparazione di sequenze e tabella"),
    blocco("train_in_locale", "opzioni da terminale"),
    blocco("train_in_locale", "main"),
    md(ESECUZIONE_MD), code(ESECUZIONE),

    md(AD_INTRO),
    md("## Parametri e caricamento del modello"),
    code("from functools import lru_cache, reduce\nimport operator as op\n\n"
         + B["inferenza_locale"]["anomaly detection — parametri"]),
    anomaly("caricamento del modello"),
    code(AD_CARICA),
    md("## Finestre e punteggi con la storia"),
    anomaly("finestre dalla traccia di una nave"),
    anomaly("punteggi e previsioni con la storia"),
    md(ORIZZONTE_MD), anomaly("punteggio a orizzonte"),
    md("## Soglie per cella e a contrario"), anomaly("soglie per cella e a contrario"),
    md("## Rilevamento sulla traccia di una nave"), anomaly("rilevamento sulla traccia di una nave"),
    md(PREVISIONE_FUNZIONI_MD), anomaly("previsione del punto futuro e accuratezza"),
    md(DENORM_MD), code(DENORM),
    md(PLOT_MD), code(PLOT),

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

# le celle scritte qui non ridefiniscono funzioni, classi e costanti dei blocchi
for c in CELLE:
    if c["cell_type"] == "code":
        testo = "".join(c["source"])
        if not any(testo == B[m][t] for m, t in usati):
            testo_py = "\n".join(r for r in testo.splitlines() if not r.lstrip().startswith(("!", "%")))
            coperti = {n for n in nomi_di_primo_livello(testo_py) if n in chi}
            permessi = set(nomi_di_primo_livello(B["inferenza_locale"]["anomaly detection — parametri"]))
            assert not coperti - permessi, f"una cella scritta a mano ridefinisce {coperti - permessi}"

for i, c in enumerate(CELLE):
    c["metadata"]["id"] = cella_id(c["cell_type"], "".join(c["source"]), i)
nb = {"cells": CELLE,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"scritto {NB.relative_to(REPO)}: {len(CELLE)} celle, {len(usati)} blocchi da {len(MODULI)} file")
