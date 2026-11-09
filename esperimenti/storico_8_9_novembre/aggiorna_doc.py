import io
P = "/Users/wax/codici/Illegal_Fishing_Detector/documentazione.md"
t = io.open(P, encoding="utf-8").read()

def sost(vecchio, nuovo):
    global t
    n = t.count(vecchio)
    assert n == 1, (n, vecchio[:80])
    t = t.replace(vecchio, nuovo)

# --- indice: nuova sezione 14
sost("- [13. Riferimenti rapidi nel codice](#13-riferimenti-rapidi-nel-codice)\n",
     "- [13. Riferimenti rapidi nel codice](#13-riferimenti-rapidi-nel-codice)\n"
     "- [14. Inferenza, anomalie e verifica (v2)](#14-inferenza-anomalie-e-verifica-v2)\n")

# --- 2. architettura: versione v2
sost("""**Parametrizzazione cadenza**: una sola leva `CADENCE_SEC` (30 / 60 / ... / 300s)
determina input CSV e cartella di checkpoint. Modelli a cadenze diverse
convivono in cartelle isolate.
""", """**Parametrizzazione cadenza**: una sola leva `CADENCE_SEC` (30 / 60 / ... / 300s)
determina input CSV e cartella di checkpoint. Modelli a cadenze diverse
convivono in cartelle isolate.

**Versione v2** (ramo `guglielmo`, progetto e motivi in `PROGETTO_V2.md`): navi
ormeggiate fuori dal training, spostamento in metri (`dN`, `dE`) fra le feature,
pavimento fisico della sigma, clipping globale, validazione a ogni epoca con
stop anticipato, `config.json` salvato col modello, inferenza che usa la storia,
soglie per cella + a contrario, test. Il modello v2 vive in
`training/checkpoints/300s_v2`, il v1 resta in `training/checkpoints/300s`.
""")

# --- 3. quick start
sost("""```bash
source venv_arm/bin/activate

# 1) Dataset (una volta sola)
cd dataset_dnmk/locale && python3 download_ais.py && python3 clean_ais.py && python3 merge_ais.py && python3 resample.py
cd ../..

# 2) Training (cambia CADENCE_SEC in train_in_locale.py, poi lancia)
python3 training/solo_training_locale/train_in_locale.py
```

Pesi finali in `training/checkpoints/<CADENCE_SEC>s/weights/`. Tutto idempotente.
""", """```bash
source ~/codici/venv_marcs/bin/activate   # venv fuori da iCloud (vedi §11)

# 1) Dataset (una volta sola)
cd dataset_dnmk/locale && python3 download_ais.py && python3 clean_ais.py && python3 merge_ais.py && python3 resample.py
cd ../..

# 2) Training (CADENCE_SEC e MODEL_TAG in cima a train_in_locale.py, poi lancia)
python3 training/solo_training_locale/train_in_locale.py

# 3) Verifica: test, confronto v1/v2, anomalie inserite (§14)
python3 -m unittest discover -s test
python3 valutazione/verifica_inferenza.py
python3 valutazione/test_anomalie.py
```

Pesi in `training/checkpoints/<CADENCE_SEC>s_<MODEL_TAG>/weights/`:
`weights_epochNNN.weights.h5` per ogni epoca e `weights_best.weights.h5` per
l'epoca migliore in validazione. Tutto idempotente: se il training si ferma,
rilanciando riprende dall'ultima epoca salvata.

Repository, venv e dati stanno **fuori da iCloud** (`~/codici/...`): iCloud
sposta e duplica i file mentre git e il training li usano.
""")

# --- 4. struttura
sost("""ais_model/
├── documentazione.md               questo documento
├── requirements.txt
│
├── training/                       PIPELINE TRAINING
│   ├── solo_training_locale/
│   │   └── train_in_locale.py
│   ├── colab/
│   │   └── MARCS_colab.ipynb
│   └── checkpoints/                OUTPUT del training (per cadenza)
│       └── <CADENCE>s/
│           ├── normalization_stats.json
│           ├── sequences.npz
│           ├── training_log.csv
│           ├── last_epoch.json
│           └── weights/weights_epochNNN.weights.h5
│""", """Illegal_Fishing_Detector/
├── documentazione.md               questo documento
├── PROGETTO_V2.md                  fix della v2: problemi misurati, fix, criteri, risultati
├── requirements.txt
│
├── training/                       PIPELINE TRAINING
│   ├── solo_training_locale/
│   │   ├── train_in_locale.py      dati + modello + training
│   │   └── inferenza_locale.py     inferenza, soglie, a contrario, funzioni di Pietro
│   ├── colab/
│   │   └── MARCS_colab.ipynb       stesse funzioni dei due script, copiate uguali
│   └── checkpoints/                OUTPUT del training (fuori da git)
│       ├── 300s/                   modello v1 (6 feature, senza config.json)
│       └── <CADENCE>s_<MODEL_TAG>/ es. 300s_v2
│           ├── config.json         feature, statistiche, pavimenti sigma, iperparametri
│           ├── normalization_stats.json
│           ├── dataset_info_{training,validation}.json   finestre tenute/scartate
│           ├── sequences.npz, sequences_validation.npz
│           ├── training_log.csv    loss di training e di validazione per epoca
│           ├── last_epoch.json     per riprendere (anche epoca migliore e learning rate)
│           ├── soglie.json         soglie per cella (scritte dal notebook)
│           └── weights/weights_epochNNN.weights.h5 + weights_best.weights.h5
│
├── valutazione/                    VERIFICA DEI MODELLI
│   ├── verifica_inferenza.py       v1 contro v2: loss per gruppo, punto dopo, previsione a 1 h
│   ├── test_anomalie.py            soglie + a contrario su anomalie inserite a mano
│   └── risultati/<CADENCE>s/       json dei risultati (+ sequenze in cache .npz, fuori da git)
│
├── test/
│   └── test_marcs.py               test unitari (unittest) di script, inferenza e notebook
│""")

# --- 6. pipeline training: feature
sost("""**Input al modello**: sequenze `(N, seq_len=32, 6_features)` normalizzate
z-score, con maschera `(N, seq_len)` per indicare i passi reali vs. padding.

**6 feature** per ogni ping:
- `Latitude, Longitude` (z-score)
- `SOG` (z-score)
- `COG_sin, COG_cos` (decomposizione angolare → z-score)
- `delta_t` (secondi dal ping precedente della stessa nave → z-score)
""", """**Input al modello**: sequenze `(N, seq_len=32, 8_features)` normalizzate
z-score, con maschera `(N, seq_len)` per indicare i passi reali vs. padding.

**8 feature** per ogni ping (v2, `FEATURE_ORDER`):
- `Latitude, Longitude` (z-score)
- `dN, dE` (metri percorsi verso nord e verso est dal ping prima → z-score)
- `SOG` (z-score)
- `COG_sin, COG_cos` (decomposizione angolare → z-score)
- `delta_t` (secondi dal ping precedente della stessa nave → z-score)

Il v1 aveva 6 feature (senza `dN`, `dE`: `FEATURE_ORDER_V1`). Perché lo
spostamento: la posizione assoluta è normalizzata su tutta la Danimarca
(1 deviazione standard ≈ 130 km), quindi un errore di 1 km pesa quasi zero
nella loss; lo spostamento in 5 minuti ha una scala di qualche km.

`dN`, `dE` e `delta_t` si misurano dal ping prima: al primo ping della finestra
valgono 0 e restano fuori dalle statistiche (`FEATURES_FROM_PREVIOUS`).
""")

# --- 6.3 path derivati
sost("""```python
CSV_INPUT_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/training"
CHECKPOINT_DIR = f"{CHECKPOINT_BASE}/{CADENCE_SEC}s"
NPY_PATH       = f"{CHECKPOINT_DIR}/sequences.npz"
STATS_PATH     = f"{CHECKPOINT_DIR}/normalization_stats.json"
WEIGHTS_DIR    = f"{CHECKPOINT_DIR}/weights"
LOG_PATH       = f"{CHECKPOINT_DIR}/training_log.csv"
```
""", """```python
MODEL_TAG      = "v2"     # versione del modello: cartella separata dal v1
CSV_INPUT_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/training"
CSV_VALID_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/validation"
CHECKPOINT_DIR = f"{CHECKPOINT_BASE}/{CADENCE_SEC}s_{MODEL_TAG}"
WEIGHTS_DIR    = f"{CHECKPOINT_DIR}/weights"
STATS_PATH     = f"{CHECKPOINT_DIR}/normalization_stats.json"
CONFIG_PATH    = f"{CHECKPOINT_DIR}/config.json"
NPY_PATH       = f"{CHECKPOINT_DIR}/sequences.npz"
NPY_VALID_PATH = f"{CHECKPOINT_DIR}/sequences_validation.npz"
LOG_PATH       = f"{CHECKPOINT_DIR}/training_log.csv"
```
""")

# --- 6.4 funzioni
sost("""- **`compute_stats_from_csvs(csv_dir, FEATURE_ORDER, max_delta_t_seconds)`** —
  media/std streaming per le 6 feature. Per `delta_t` resetta
  `prev_mmsi/prev_ts` al cambio block (i 6 blocchi sono periodi separati e non
  vanno mai ricuciti tra loro) **e applica lo stesso filtro
  `max_delta_t_seconds` di `build_sequences_from_csvs`** — altrimenti `std`
  di `delta_t` esplode per i gap notturni / AIS-spento e la feature collassa a
  una costante dopo z-score (vedi §12 Troubleshooting).
- **`build_sequences_from_csvs(csv_dir, stats, npy_path, seq_len, max_delta_t_seconds)`** —
  costruisce sequenze `(N, seq_len, features)` + mask. Buffer per MMSI
  accumulato per ogni nave, drain quando raggiunge `seq_len`. **Flush + reset
  del buffer al cambio block** (no ricuciture cross-periodo).
  Filtro `max_delta_t_seconds = 3600`: sequenze con gap > 1h vengono scartate.
- **`train_from_npy(npy_path, trainer, epochs, ...)`** — training vero. Carica
  `sequences.npz`, shuffle per epoch, salva pesi dopo ogni epoch, scrive log e
  `last_epoch.json`. **Resume automatico** all'epoch successivo.
""", """- **`build_features_for_chunk(df)`** — dalle colonne dei CSV alle feature:
  `COG_sin/COG_cos`, `delta_t`, `dN/dE` in metri dal ping prima.
- **`is_moored(lat, lon, sog)`** — `True` se la finestra è di una nave
  **ormeggiata**: tutti i punti entro `MOORED_RADIUS_M = 30` m dalla posizione
  mediana e SOG sempre sotto `MOORED_SOG_MAX = 0.5` nodi (§10).
- **`window_to_raw_sequence(df, seq_len, feature_order, ...)`** — una finestra
  di ping → sequenza grezza `(seq_len, features)` + mask; lo stesso taglio si
  usa in training e in inferenza.
- **`build_sequences_from_csvs(csv_dir, seq_len, feature_order, max_delta_t_seconds, chunksize, drop_moored)`** —
  costruisce le sequenze **grezze** `(N, seq_len, features)` + mask e i
  conteggi `{"ok", "vuota", "gap", "ormeggiata"}`. Buffer per MMSI, drain
  quando raggiunge `seq_len`. **Flush + reset del buffer al cambio block** (no
  ricuciture cross-periodo). Scarta le finestre con un gap > 1h
  (`max_delta_t_seconds = 3600`) e, con `drop_moored=True`, quelle ormeggiate.
- **`compute_stats_from_sequences(x_raw, mask, feature_order)`** — media/std
  sulle sequenze **già filtrate** (stesse finestre che vede il modello: niente
  gap, niente ormeggiate). Sostituisce `compute_stats_from_csvs` del v1.
- **`prepare_npz(csv_dir, npy_path, stats, ...)`** — sequenze grezze →
  statistiche (solo se `stats` è `None`, cioè per il training) → normalizzate
  → `.npz`. La validazione usa le statistiche del training.
- **`sigma_floor_normalized(stats, feature_order)`** — pavimento della sigma del
  generativo da unità fisiche (`SIGMA_FLOOR_PHYS`: 500 m per Lat/Lon, 10 m per
  dN/dE, 0.1 nodi per SOG, 0.01 per COG, 5 s per delta_t) a unità normalizzate.
  Impedisce al modello di "barare" stringendo la sigma sotto il rumore del dato.
- **`train_from_npy(npy_path, trainer, epochs, ..., valid_npy_path, early_stop_patience, lr_patience, lr_min)`** —
  training vero. Shuffle per epoca, a ogni epoca loss di validazione
  (`evaluate_npy`), `weights_best` quando migliora, learning rate dimezzato dopo
  `lr_patience` epoche senza miglioramento, stop dopo `early_stop_patience`.
  Salva pesi dopo ogni epoca, scrive log e `last_epoch.json`. **Resume
  automatico** all'epoca successiva (con epoca migliore e learning rate).
- **`model_config_dict` / `load_model_config` / `build_model_from_config`** —
  `config.json` col modello: feature, statistiche, pavimenti di sigma, filtro
  ormeggio, iperparametri. Chi carica il modello lo ricostruisce da lì, senza
  ricopiare a mano le costanti (per il v1, che non ha `config.json`, valgono i
  suoi valori storici).
""")

# --- 6.5 modello
sost("""- **Trainer**: `VRNNTrainer.train_step` `@tf.function`, grad-clip 5.0,
  Adam `lr=1e-4`.
- **Config default**: `data_dim=6, seq_len=32, batch=32, latent=32, epochs=20`.
""", """- **Generativo**: Normale con sigma ≥ pavimento fisico per feature
  (`generative_sigma_min` in `config.json`); prior e posterior con
  `latent_sigma_min = 1e-4`.
- **Trainer**: `VRNNTrainer.train_step` `@tf.function`, clipping **globale** 5.0
  (`tf.clip_by_global_norm`), Adam `lr=1e-4`; `eval_step` per la validazione.
- **Config default**: `data_dim=8, seq_len=32, batch=32, latent=32, epochs=40`
  (massimo, con stop anticipato).
""")

# --- 6.6 flusso
sost("""```
1. carica config (CADENCE_SEC + path derivati)
2. resume: legge last_epoch.json se esiste
3. STEP 1/3: compute_stats_from_csvs   → normalization_stats.json
4. STEP 2/3: build modello (+ load pesi se resume)
5. STEP 2b:  build_sequences_from_csvs → sequences.npz (una volta sola)
6. STEP 3/3: train_from_npy (loop epoch, salva pesi + log)
```
""", """```
1. carica config (CADENCE_SEC, MODEL_TAG + path derivati)
2. resume: legge last_epoch.json se esiste
3. STEP 1/3: prepare_npz(training)    → sequences.npz + normalization_stats.json
             prepare_npz(validazione) → sequences_validation.npz (stats del training)
             (una volta sola; i conteggi in dataset_info_*.json)
4. config.json (feature, statistiche, pavimenti sigma, iperparametri)
5. STEP 2/3: build_model_from_config (+ load pesi se resume)
6. STEP 3/3: train_from_npy (loop epoche, validazione, weights_best, stop anticipato)
```
""")

# --- 6.7 filtro
sost("""Costante globale in cima al file di training (locale + Colab), passata
**simmetricamente** a `compute_stats_from_csvs` *e* a
`build_sequences_from_csvs`. Le due funzioni devono usare lo stesso valore: se
non lo fanno, la `std` di `delta_t` calcolata dal primo include gap che il
secondo poi scarta, e dopo z-score `delta_t` diventa praticamente costante
(≈ -0.04 nelle sequenze normalizzate, vs. la `std ≈ 1.0` attesa).
""", """Costante globale in cima al file di training (locale + Colab). Nel v1 andava
passata **simmetricamente** a `compute_stats_from_csvs` *e* a
`build_sequences_from_csvs`: se non lo facevano, la `std` di `delta_t`
includeva gap poi scartati e dopo z-score `delta_t` diventava praticamente
costante. Nel v2 il problema non si pone: le statistiche si calcolano sulle
sequenze già filtrate (`compute_stats_from_sequences`).
""")

# --- 6.8 output
sost("""```
training/checkpoints/<N>s/
├── normalization_stats.json    media/std delle 6 feature
├── sequences.npz               sequenze (N, seq_len, features) + mask
├── training_log.csv            epoch, loss, recon_loss, kl_loss, steps, time
├── last_epoch.json             {"last_epoch": N, "loss": ...} (per resume)
└── weights/
    └── weights_epochNNN.weights.h5  (uno per epoch)
```
""", """```
training/checkpoints/<N>s_<MODEL_TAG>/
├── config.json                 tutto quello che serve per ricostruire il modello
├── normalization_stats.json    media/std delle 8 feature
├── dataset_info_training.json  finestre tenute / scartate (gap, ormeggiate)
├── dataset_info_validation.json
├── sequences.npz               sequenze di training (N, seq_len, features) + mask
├── sequences_validation.npz    sequenze di validazione
├── training_log.csv            epoch, loss, recon/kl, steps, time, val_loss, val_recon/kl, learning_rate
├── last_epoch.json             ultima epoca, epoca migliore, learning rate (per resume)
└── weights/
    ├── weights_epochNNN.weights.h5  (uno per epoca)
    └── weights_best.weights.h5      (epoca migliore in validazione)
```
""")

# --- 7 tabella
sost("""| `data_dim` | 6 | numero di feature per ping (Lat, Lon, SOG, COG_sin, COG_cos, delta_t) | mai (struttura del modello) |""",
     """| `data_dim` | 8 | numero di feature per ping (`len(FEATURE_ORDER)`: Lat, Lon, dN, dE, SOG, COG_sin, COG_cos, delta_t) | mai (struttura del modello) |""")
sost("""| `encoded_data_size` | 32 | dim dell'embedding delle 6 feature (post `data_feat_extractor`) | accoppia con latent_size |""",
     """| `encoded_data_size` | 32 | dim dell'embedding delle 8 feature (post `data_feat_extractor`) | accoppia con latent_size |""")
sost("""| `grad_clip_norm` | 5.0 | norma massima del gradiente (clipping) | proteggi da esplosione gradienti in RNN; mantieni così |
| `epochs` | 20 | numero di epoch totali del training | alza per riprendere oltre il checkpoint corrente |
""", """| `grad_clip_norm` | 5.0 | norma massima del gradiente, **globale** su tutti i pesi (`tf.clip_by_global_norm`) | proteggi da esplosione gradienti in RNN; mantieni così |
| `epochs` | 40 | numero massimo di epoche (di solito si ferma prima: stop anticipato) | alza per riprendere oltre il checkpoint corrente |
| `early_stop_patience` | 6 | epoche senza miglioramento in validazione → stop | alza se la validazione è rumorosa |
| `lr_patience` | 3 | epoche senza miglioramento → learning rate / 2 | |
| `lr_min` | 1e-5 | learning rate minimo dopo i dimezzamenti | |
| `val_batch_size` | 512 | batch per la loss di validazione | abbassa se la RAM non basta |
| `latent_sigma_min` | 1e-4 | sigma minima di prior e posterior (il generativo usa `SIGMA_FLOOR_PHYS`) | |
""")
sost("""**Quanti step per epoch?** Dipende dalle sequenze totali:
`steps = floor(N_sequenze / batch_size)`.
""", """**Quanti step per epoch?** Dipende dalle sequenze totali:
`steps = floor(N_sequenze / batch_size)`. Per il v2 a 300s: 392.797 sequenze
→ 12.274 step, circa 7 minuti per epoca su Mac Apple Silicon (CPU).

Costanti fuori da `Config` (in cima allo script, salvate in `config.json`):
`MOORED_RADIUS_M = 30`, `MOORED_SOG_MAX = 0.5`, `SIGMA_FLOOR_PHYS`,
`MAX_DELTA_T_SECONDS = 3600`, `FEATURE_ORDER`.
""")

# --- 9 stato
sost("""- ✅ Normalizzazione `delta_t` coerente tra calcolo statistiche e
  costruzione sequenze

### Da fare

1. **Allenare il modello sui 6 periodi** alla cadenza scelta
2. **(Opzionale) Riconoscimento trawler** come modulo specializzato
""", """- ✅ Normalizzazione `delta_t` coerente tra calcolo statistiche e
  costruzione sequenze
- ✅ Modello v1 allenato a 300s (`training/checkpoints/300s`, 40 epoche;
  migliore all'epoca 22, instabile dopo)
- ✅ v2 (ramo `guglielmo`): fix F1–F8 di `PROGETTO_V2.md`, modello in
  `training/checkpoints/300s_v2`, inferenza e anomalie in
  `inferenza_locale.py` e nel notebook, verifica in `valutazione/`, test in
  `test/` (risultati in `PROGETTO_V2.md`, sezione "Risultati")

### Da fare

1. **(Opzionale) Riconoscimento trawler** come modulo specializzato
""")
sost("""- **Navi ferme** nel training: vedi sezione 10
""", """- **Navi ferme** nel training: decisa nel v2 (sezione 10)
""")

# --- 10 navi ferme
sost("""Default attuale: **nessun filtro a monte**, le navi ferme entrano tutte nel
training.
""", """Nel v1: **nessun filtro a monte**, le navi ferme entravano tutte nel
training. **Nel v2 si tolgono solo le ormeggiate** (filtro F1, `is_moored`):
una finestra di 32 ping esce da training, statistiche e validazione se tutti i
punti stanno entro 30 m dalla posizione mediana e la SOG resta sempre sotto 0.5
nodi. Le navi all'ancora (che girano attorno all'ancora per decine o centinaia
di metri) e i pescherecci lenti restano. In inferenza le finestre ormeggiate
non si valutano: escono marcate `"ormeggiata"`. Sul training a 300s il filtro
toglie 417.234 finestre e ne tiene 392.797 (`dataset_info_training.json`).
I pro e i contro qui sotto sono quelli che hanno portato alla scelta.
""")
sost("""### Protocollo di verifica

Il punto si decide in **fase di validazione**, non a priori:
""", """### Protocollo di verifica

Fatto con `valutazione/verifica_inferenza.py` (§14), che separa ormeggiate,
lente e in movimento. Il protocollo di partenza era:
""")

# --- 11 requisiti
sost("""Senza queste due righe, l'import di TFP fallisce con "Keras 3 is incompatible".
""", """Senza queste due righe, l'import di TFP fallisce con "Keras 3 is incompatible".

**Come gira oggi** (verificato sul ramo `guglielmo`):
- **Locale**: venv `~/codici/venv_marcs` (Python 3.11, TensorFlow 2.21,
  Keras 3.14, tf-keras 2.21, tensorflow-probability 0.24, numpy 1.26, pandas,
  matplotlib, h5py). Gli script girano **con Keras 3** (senza
  `TF_USE_LEGACY_KERAS`); `tf-keras` deve solo essere installato per TFP.
- **Colab**: il notebook usa `tf-keras` con `TF_USE_LEGACY_KERAS=1`.
- **Pesi compatibili fra i due**: il file `.weights.h5` è lo stesso, cambia
  solo il nome del gruppo interno (`cell/...` con Keras 3,
  `layers/vrnn_cell/...` con tf-keras). `carica_pesi` in
  `inferenza_locale.py` (e nel notebook) li rinomina quando serve, in tutte e
  due le direzioni; un test lo controlla.
""")

# --- 12 troubleshooting: crash
sost("""**Workaround attuale**: fermarsi prima del crash. Tenere `Config.epochs ≤ 25`
e usare i pesi della miglior epoch (tipicamente 20-22).
""", """**Workaround del v1**: fermarsi prima del crash. Tenere `Config.epochs ≤ 25`
e usare i pesi della miglior epoch (tipicamente 20-22).

**Nel v2** sono attivi i punti 2 e 4 dell'elenco sopra più il dimezzamento del
learning rate: clipping globale, validazione a ogni epoca con
`weights_best`, learning rate / 2 dopo 3 epoche senza miglioramento, stop dopo 6.
""")
sost("""### Pesi non si caricano (`KeyError` o shape mismatch)

I pesi sono salvati per **architettura**: se cambi `latent_size`, `seq_len`,
ecc., i pesi salvati non sono più compatibili. Devi riallenare da zero o
caricare solo i pesi di una sotto-architettura compatibile.
""", """### Pesi non si caricano (`KeyError` o shape mismatch)

I pesi sono salvati per **architettura**: se cambi `latent_size`, `seq_len`,
ecc., i pesi salvati non sono più compatibili. Devi riallenare da zero o
caricare solo i pesi di una sotto-architettura compatibile. Per costruire il
modello giusto usare `build_model_from_config(load_model_config(cartella))`:
v1 (6 feature) e v2 (8 feature) hanno architetture diverse.

Se l'errore è `Layer 'lstm_cell_1' expected 3 variables, but received 0`, i
pesi sono stati salvati con l'altro Keras (Keras 3 in locale, tf-keras su
Colab): caricarli con `carica_pesi` di `inferenza_locale.py` (§11).

### Il training si pianta con `missing 1 required positional argument: 'loss_module'`

È successo modificando `train_in_locale.py` **mentre il training girava**:
`tf.function` rilegge il file sorgente quando traccia le funzioni, e se le
righe si sono spostate prende il codice sbagliato. Non modificare lo script
durante un training; rilanciando riprende dall'ultima epoca salvata.
""")

# --- 13 riferimenti
sost("""| Filtro temporale | `MAX_DELTA_T_SECONDS` |
| Path checkpoint | `CHECKPOINT_BASE` |
| Config hyperparameter | `class Config` (dataclass) |
| Lista block | `list_block_files` |
| Iterator chunked | `iter_block_chunks` |
| Stats streaming | `compute_stats_from_csvs` |
| Build sequences | `build_sequences_from_csvs` |
| Modello | `VRNNCell`, `VRNN` |
| Loss ELBO | `VRNNLossModule` |
| Trainer | `VRNNTrainer` |
| Loop training | `train_from_npy` |
""", """| Versione modello | `MODEL_TAG` (in cima) |
| Filtro temporale | `MAX_DELTA_T_SECONDS` |
| Filtro ormeggio | `MOORED_RADIUS_M`, `MOORED_SOG_MAX`, `is_moored` |
| Feature | `FEATURE_ORDER`, `build_features_for_chunk` |
| Pavimento sigma | `SIGMA_FLOOR_PHYS`, `sigma_floor_normalized` |
| Path checkpoint | `CHECKPOINT_BASE` |
| Config hyperparameter | `class Config` (dataclass) |
| Lista block | `list_block_files` |
| Iterator chunked | `iter_block_chunks` |
| Build sequences | `build_sequences_from_csvs`, `window_to_raw_sequence` |
| Statistiche | `compute_stats_from_sequences` |
| Sequenze → npz | `prepare_npz` |
| Modello | `VRNNCell`, `VRNN` |
| Loss ELBO | `VRNNLossModule` |
| Trainer | `VRNNTrainer` |
| Loop training + validazione | `train_from_npy`, `evaluate_npy` |
| config.json | `model_config_dict`, `load_model_config`, `build_model_from_config` |

### Inferenza (`training/solo_training_locale/inferenza_locale.py`)

| Cosa | Nome |
|---|---|
| Parametri | `PASSI_RISCALDAMENTO`, `QUANTILE_SOSPETTO`, `CELLA_GRADI`, `MIN_PUNTI_CELLA`, `CONTRARIO_EPSILON` |
| Caricare un modello | `carica_modello`, `carica_pesi` |
| Traccia → finestre | `finestre_da_traccia` |
| Punteggi e previsioni | `crea_funzioni_inferenza`, `funzioni_inferenza`, `punteggi_a_lotti`, `posizioni_previste` |
| Soglie | `calcola_soglie`, `soglie_da_validazione`, `soglia_per_punti` |
| A contrario | `contrario_detection`, `NFA` |
| Rilevamento su una nave | `rileva_anomalie_traccia` |
| Funzioni di Pietro corrette | `predict_nth_future_point`, `detect_anomaly_future_prediction`, `evaluate_prediction_accuracy` |
""")
sost("""| Config (`CADENCE_SEC`, `MAX_DELTA_T_SECONDS`, `DRIVE_BASE`) | 8 |
| Pipeline dati | 11-15 |
| Modello | 18-20 |
| Loss + Trainer | 22-24 |
| Main esecuzione | 26-32 |
""", """| Config (`CADENCE_SEC`, `MODEL_TAG`, `DRIVE_BASE`, costanti v2) | 8-9 |
| Pipeline dati | 11-14 |
| Modello | 17-19 |
| Loss + Trainer | 21, 23 |
| config.json | 25 |
| Esecuzione del training | 27-33 |
| Inferenza, soglie, a contrario, funzioni di Pietro | 36-47 |
| Esempi su dati veri | 53-66 |

Le celle con codice degli script sono **copiate uguali** dai blocchi
`# === [notebook: ...] ===` di `train_in_locale.py` e `inferenza_locale.py`;
`test/test_marcs.py` controlla che non divergano.
""")

# --- 14 nuova sezione in fondo
t = t.rstrip("\n") + """

---

## 14. Inferenza, anomalie e verifica (v2)

### Come si usa il modello su una nave

```python
from inferenza_locale import carica_modello, soglie_da_validazione, rileva_anomalie_traccia

model, conf, stats = carica_modello("training/checkpoints/300s_v2", "best")
soglie = soglie_da_validazione(model, conf, stats,
                               "training/checkpoints/300s_v2/sequences_validation.npz")
df = rileva_anomalie_traccia(df_nave, model, conf, stats, soglie)
# una riga per ping: esito_finestra, punteggio, soglia, sospetto, anomalia
```

Cosa succede, in breve:
1. **Finestre** (`finestre_da_traccia`): la traccia si spezza ai gap > 1 h e si
   taglia in finestre di 32 ping, come nel training. Le finestre ormeggiate
   non si valutano.
2. **Punteggio per ping**: quanto il modello si aspettava quel ping avendo visto
   tutti quelli prima (ELBO del passo, come GeoTrackNet). Basso = strano. I
   primi `PASSI_RISCALDAMENTO = 3` ping di ogni finestra non danno allarmi (il
   modello non ha ancora storia).
3. **Soglia per cella**: per ogni cella di 0.1° (≈ 11 × 6 km) il 10° percentile
   dei punteggi di navi normali in validazione (`calcola_soglie`); le celle con
   meno di 50 ping usano la soglia globale. Un ping sotto soglia è **sospetto**.
4. **A contrario** (`contrario_detection`, metodo di GeoTrackNet): un ping
   sospetto da solo non basta; diventa **anomalia** solo se i sospetti sono
   troppo fitti per essere caso (NFA < `epsilon`). Esempio: con p = 0.1 un
   sospetto ogni tanto è normale, 8 di fila su 10 no.

Previsione del futuro: `predict_nth_future_point` legge **tutta la storia** e
poi genera n passi (il v1 del notebook partiva dal solo ultimo punto). Nel v2 la
posizione prevista si ricostruisce sommando gli spostamenti `dN/dE` previsti.

### Verifica e test

| Comando | Cosa controlla | Risultati |
|---|---|---|
| `python -m unittest discover -s test` | feature, filtro ormeggio, statistiche, pavimento sigma, config, inferenza con la storia, a contrario, soglie, funzioni di Pietro, notebook uguale agli script e caricabile con tf-keras | a schermo |
| `python valutazione/verifica_inferenza.py` | v1 contro v2 su 20.000 sequenze di validazione: loss per gruppo (ormeggiate / lente / in movimento), errore sul punto dopo, previsione a 1 h con e senza storia, contro la regola "va dritta" | `valutazione/risultati/300s/verifica_inferenza.json` |
| `python valutazione/test_anomalie.py` | soglie dai blocchi di validazione di marzo–settembre, prova su novembre e gennaio con anomalie inserite a mano (salto di 3 km, velocità incoerente, giri lenti, deviazione di 90°): falsi allarmi e anomalie trovate | `valutazione/risultati/300s/test_anomalie.json` |

Le sequenze per la verifica stanno in cache in `valutazione/risultati/300s/`
(`sequenze_block_*.npz`, fuori da git): la prima esecuzione le costruisce dai
CSV, le successive le riusano.
"""
io.open(P, "w", encoding="utf-8").write(t)
print("ok", len(t.splitlines()), "righe")
