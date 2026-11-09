# MARCS — Maritime Activity Recognition & Correlation System

Sistema di **anomaly detection su traiettorie AIS** basato su un modello
generativo VRNN (Variational Recurrent Neural Network, VAE su LSTM). Il modello
impara i pattern di movimento normali delle navi e segnala traiettorie
incoerenti rispetto al comportamento appreso.

## Indice

- [1. Cosa fa il sistema](#1-cosa-fa-il-sistema)
- [2. Architettura tecnica](#2-architettura-tecnica)
- [3. Quick start](#3-quick-start)
- [4. Struttura del repository](#4-struttura-del-repository)
- [5. Pipeline dataset](#5-pipeline-dataset)
- [6. Pipeline training](#6-pipeline-training)
- [7. Hyperparameter](#7-hyperparameter)
- [8. Loss ELBO](#8-loss-elbo)
- [9. Stato attuale](#9-stato-attuale)
- [10. Navi ferme nel training](#10-navi-ferme-nel-training)
- [11. Requisiti tecnici](#11-requisiti-tecnici)
- [12. Troubleshooting](#12-troubleshooting)
- [13. Riferimenti rapidi nel codice](#13-riferimenti-rapidi-nel-codice)
- [14. Inferenza, anomalie e verifica (v2 e v3)](#14-inferenza-anomalie-e-verifica-v2-e-v3)

---

## 1. Cosa fa il sistema

Il modello impara a riconoscere i **pattern di movimento delle navi** analizzando
sequenze di dati AIS (posizione, velocità, direzione, intervalli temporali tra i
ping). Una volta allenato, svolge due funzioni:

**1. Valutare la plausibilità di una traiettoria.** Data una sequenza di ping
AIS, il modello calcola quanto quella traiettoria sia coerente con i pattern
appresi. Una traiettoria con velocità incompatibili, cambi di rotta bruschi o
posizioni geograficamente improbabili riceve un punteggio di plausibilità basso.

**2. Proiettare la traiettoria futura.** Dato un contesto di ping, il modello
predice come la nave si sarebbe mossa in un periodo successivo. È il fondamento
del **rilevamento anomalie**: se una nave sparisce dall'AIS e riappare in una
posizione molto diversa da quella proiettata, il sistema segnala l'incoerenza.

### Rilevamento anomalie — caso d'uso

Una nave naviga verso nord, spegne l'AIS per un'ora e riappare 50 km a est in
una zona di pesca: il modello segnala l'incoerenza tra traiettoria prevista e
reale. La segnalazione non è una certezza di attività illecita, è un
**indicatore che qualcosa è cambiato durante il periodo senza AIS** e che la
nave merita attenzione.

Casi tipici di applicazione: cargo che spegne l'AIS e riappare in zona di pesca
con pattern diversi; trasferimenti ship-to-ship invisibili al sistema;
deviazioni significative dalla rotta dichiarata.

---

## 2. Architettura tecnica

Il modello è una variante adattata di GeoTrackNet (VRNN su LSTM) implementata in
**TensorFlow 2 + tensorflow-probability**.

**Pipeline dati ottimizzata per memoria limitata**: legge i CSV streaming
ordinati per `(MMSI, Timestamp)`, costruisce sequenze direttamente in `.npz`,
nessun database intermedio. Supporta resume dei checkpoint per riprendere
training interrotti.

**Parametrizzazione cadenza**: una sola leva `CADENCE_SEC` (30 / 60 / ... / 300s)
determina input CSV e cartella di checkpoint. Modelli a cadenze diverse
convivono in cartelle isolate.

**Versione v2** (ramo `guglielmo`, progetto e motivi in `PROGETTO_V2.md`): navi
ormeggiate fuori dal training, spostamento in metri (`dN`, `dE`) fra le feature,
pavimento fisico della sigma, clipping globale, validazione a ogni epoca con
stop anticipato, `config.json` salvato col modello, inferenza che usa la storia,
soglie per cella + a contrario, test. Il modello v2 vive in
`training/checkpoints/300s_v2`, il v1 resta in `training/checkpoints/300s`.

**Versione v3**: il v2 con in più il filtro dei **salti impossibili** (punti in
cui la nave salta a più di 50 nodi e poi torna dov'era: errori AIS). Nel training
quei punti escono e le finestre con un salto che resta si scartano; in inferenza
escono prima del modello e restano segnalati come anomalia. Vive in
`training/checkpoints/300s_v3`; motivi e risultati in `PROGETTO_V2.md`.

**Performance indicative**: per le versioni 210s / 300s, ~5-20 minuti per epoch
(GPU Apple Silicon via `tensorflow-metal`, oppure T4 su Colab). Cadenze più
fini hanno più sequenze per epoch e quindi tempi più lunghi.

---

## 3. Quick start

```bash
source ~/codici/venv_marcs/bin/activate   # venv fuori da iCloud (vedi §11)

# 1) Dataset (una volta sola; ogni script ha --help con tutte le opzioni, vedi §5.3)
python3 dataset_dnmk/locale/download_ais.py
python3 dataset_dnmk/locale/clean_ais.py --intervallo 30 --salti togli --v-max 50
python3 dataset_dnmk/locale/merge_ais.py
python3 dataset_dnmk/locale/resample.py --cadenze 300   # senza --cadenze: tutte da 60 a 300 s

# 2) Training (CADENCE_SEC e MODEL_TAG in cima a train_in_locale.py, poi lancia)
python3 training/solo_training_locale/train_in_locale.py

# 3) Verifica: test, confronto v1/v2/v3, anomalie inserite (§14)
python3 -m unittest discover -s test
python3 valutazione/verifica_inferenza.py
python3 valutazione/test_anomalie.py
python3 valutazione/confronto_finestre.py
```

Pesi in `training/checkpoints/<CADENCE_SEC>s_<MODEL_TAG>/weights/`:
`weights_epochNNN.weights.h5` per ogni epoca e `weights_best.weights.h5` per
l'epoca migliore in validazione. Tutto idempotente: se il training si ferma,
rilanciando riprende dall'ultima epoca salvata.

Repository, venv e dati stanno **fuori da iCloud** (`~/codici/...`): iCloud
sposta e duplica i file mentre git e il training li usano.

### Scarica il dataset già pronto (opzionale)

Per evitare la rigenerazione completa, il `dataset_pulito/` è disponibile sul
Drive del team:

➡️ [Drive — dataset_pulito](https://drive.google.com/drive/folders/13CB-a9pAqpm21MTyDUgA5IoqazkytKER)

Scaricare ed estrarre dentro `dataset_dnmk/dataset_pulito/`. Il modello e la
pipeline di training si aspettano questa struttura esatta:

```
dataset_dnmk/dataset_pulito/
├── 30s/{training,validation}/
└── {60..300}s/{training,validation}/
```

---

## 4. Struttura del repository

```
Illegal_Fishing_Detector/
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
│       └── <CADENCE>s_<MODEL_TAG>/ es. 300s_v2, 300s_v3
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
│   ├── verifica_inferenza.py       v1, v2, v3: loss per gruppo, punto dopo, previsione a 1 h
│   ├── test_anomalie.py            soglie + a contrario su anomalie inserite a mano
│   ├── confronto_finestre.py       finestre consecutive contro finestra scorrevole
│   └── risultati/<CADENCE>s/       json dei risultati (+ sequenze in cache .npz, fuori da git)
│
├── test/
│   ├── test_marcs.py               test unitari (unittest) di script, inferenza e notebook
│   ├── test_v9c_orizzonte.py       test della v9c (base corrente, fiducia), del punteggio a orizzonte e dei buchi
│   └── test_pipeline_dati.py       test della pipeline dati (filtro dei salti, giorno finto end-to-end, opzioni)
│
└── dataset_dnmk/                   PIPELINE DATASET
    ├── locale/
    │   ├── download_ais.py         STEP 1
    │   ├── clean_ais.py            STEP 2
    │   ├── merge_ais.py            STEP 2.5
    │   └── resample.py             STEP 3
    ├── colab/
    │   └── MARCS_dataset_colab.ipynb   (self-contained, tutti gli step)
    ├── dataset_completo/           INPUT raw
    └── dataset_pulito/             OUTPUT
        ├── 30s/{training,validation}/  6 block per split (base)
        └── {60..300}s/{training,validation}/  derivati dal 30s
```

**Simmetria**: `training/` e `dataset_dnmk/` hanno la stessa struttura interna
(cartelle `locale/` con script Python, `colab/` con notebook). Cosa fai in
locale fai in Colab, con cambiamenti minimi (path + install).

---

## 5. Pipeline dataset

Costruisce un dataset di sequenze AIS pulite, ordinate e stagionalmente
rappresentative, in formato CSV pronto per essere consumato dalla pipeline di
training **senza passaggio intermedio per SQLite**.

L'invariante chiave: i file finali (`block_*_clean_<N>s.csv`) sono **ordinati
per `(MMSI, Timestamp)`** e contengono solo navi con almeno 32 ping. Questa
proprietà permette al training di costruire le sequenze in streaming, una nave
alla volta, senza database.

### 5.1 Glossario AIS

Per chi parte da zero. Se conosci già AIS/MMSI/SOG/COG salta a 5.2.

- **AIS** (Automatic Identification System): sistema VHF di trasmissione
  automatica di dati di navigazione, obbligatorio per navi commerciali sopra
  certe stazze. Trasmette ogni 2-10 secondi (in movimento) o ogni 3-6 minuti
  (in sosta).
- **MMSI** (Maritime Mobile Service Identity): identificativo univoco a 9
  cifre di una nave/stazione AIS. Le prime 3 cifre (MID) identificano lo
  stato di bandiera (es. `219xxxxxx` = Danimarca, `247xxxxxx` = Italia).
- **Timestamp**: istante di trasmissione del ping. Nel dataset finale è in
  formato ISO `YYYY-MM-DD HH:MM:SS` (UTC).
- **Latitude / Longitude**: coordinate geografiche WGS-84 in gradi decimali.
  Le acque danesi cadono in `[50,62]° N × [0,20]° E`.
- **SOG** (Speed Over Ground): velocità rispetto al fondo in **nodi marini**
  (1 nodo = 1.852 km/h). 0 = nave ferma; > 50 = errore di trasmissione (le
  navi commerciali raramente superano 25-30 nodi).
- **COG** (Course Over Ground): direzione di moto rispetto al fondo in
  **gradi** (0 = Nord, 90 = Est, 180 = Sud, 270 = Ovest). I valori 360 o 511
  sono sentinella "non disponibile".
- **Class A / Class B**: due classi di transponder AIS. Class A = obbligatorio
  per navi commerciali grandi; Class B = volontario per piccoli pescherecci,
  diporto, lavoro costiero.
- **AtoN** (Aids to Navigation): boe, fari, segnaletica AIS — non sono navi.
- **Base Station**: stazione di terra che trasmette posizione AIS — non è una
  nave.
- **Decimazione**: ridurre la frequenza di campionamento tenendo 1 ping ogni
  N secondi. NON interpolazione: si scartano ping in eccesso, mai inventati.

### 5.2 Sorgente e composizione dei dati

Dati AIS storici del **Danish Maritime Authority** (`http://aisdata.ais.dk`),
file giornalieri `aisdk-YYYY-MM-DD.csv`. Si tengono solo navi vere
(Class A + B); sono scartati Base Station, AtoN, SAR (segnali fissi o non marittimi).

**Composizione tipica per tipo di segnale** (campione di un giorno, ~20.7M righe):

| Tipo di mobile | Esempio righe | Cos'è |
|---|---|---|
| **Class A** | ~18.8M | navi commerciali obbligate AIS (cargo, tanker, pesca) — **tenute** |
| **Class B** | ~432k | navi piccole / da pesca con AIS volontario — **tenute** |
| Base Station | ~1.2M | stazioni a terra, coordinate fisse — scartate |
| AtoN | ~267k | boe, fari, segnaletica — fisse per definizione — scartate |
| SAR Airborne | ~5k | elicotteri/aerei di soccorso — scartati |
| SAR Transponder | ~75 | segnalatori d'emergenza — scartati |

#### Strategia stagionale (6 periodi)

Il dataset deve coprire la variabilità reale di tutto l'anno, evitando di
allenare su una sola finestra isolata. Le rotte di pesca non sono statiche:
variano per migrazioni stagionali dei banchi ittici, fermi biologici, meteo.

| Periodo | Stato operativo | Motivazione |
|---|---|---|
| **2025-01-13 → 22** | routine invernale | pesca profonda, meteo avverso → rotte corte ripetitive |
| **2024-03-20 → 31** | fermo biologico merluzzo | flotte rilocate, rotte forzate |
| **2024-05-01 → 12** | riapertura post-fermo | massima varietà spaziale |
| **2024-07-10 → 20** | picco estivo | massima densità operativa |
| **2024-09-20 → 30** | migrazione autunnale | vettori opposti all'estate |
| **2024-11-01 → 10** | pre-inverno | attività eterogenea in contrazione |

#### Colonne tenute (6 su 25)

`Timestamp, MMSI, Latitude, Longitude, SOG, COG`. Solo geometria della rotta.

### 5.3 Pipeline (4 step)

Tutti gli step sono **idempotenti** (skippano file già completi) e usano
**scrittura atomica** (`.inprogress` + `os.replace`). Esistono in due forme:
- **locale**: 4 script Python in `locale/`
- **Colab**: 1 notebook self-contained in `colab/`

#### STEP 1 — `download_ais.py`

Scarica i 66 file giornalieri zippati dal portale DMA, estrae i CSV, elimina
gli ZIP. Salta i file già presenti. Con `--periodo INIZIO FINE` (ripetibile)
scarica solo quei giorni; con `--pulisci` lancia poi `clean_ais.py`, passandogli
le opzioni della pulizia scritte sulla stessa riga (es. `--salti no`).

Output: `dataset_completo/aisdk-YYYY-MM-DD.csv`.

#### STEP 2 — `clean_ais.py`

Per ogni daily, in streaming a chunk da 1M righe:

| Filtro | Cosa fa | Tipo |
|---|---|---|
| `dropna` Timestamp/MMSI/Lat/Lon | scarta righe senza campi essenziali | errore |
| solo `Type of mobile ∈ {Class A, Class B}` | tiene solo navi vere | selezione |
| `0 ≤ SOG ≤ 50` | scarta velocità impossibili (sentinella 102.3); **lo 0 resta** (navi ferme tenute) | errore |
| `COG ∈ [0, 360)` | scarta 360/511 = sentinella "non disponibile" | errore |
| `Lat ∈ [50, 62] × Lon ∈ [0, 20]`, no `(0, 0)` | scarta errori GPS / null-island | errore |
| **decimazione a 30s** | 1 ping ogni ≥ 30s per nave | campionamento |
| **salti impossibili** (v3) | toglie il punto in cui la nave, per arrivarci e ripartire, avrebbe dovuto superare 50 nodi, mentre i due vicini sono coerenti fra loro (es. un punto allo Stretto di Dover in mezzo a una traccia a Skagen). Primo e ultimo punto del giorno: basta il loro passo, se quello dopo è normale. Non tocca i salti senza ritorno né due punti sbagliati di fila. Stessa funzione del training (`punti_impossibili`), solo sulle navi che hanno almeno un passo troppo veloce | errore |
| `min_points = 10` | scarta navi con < 10 ping nel singolo giorno | selezione |
| arrotondamento float32 | Lat/Lon 6 dec, COG/SOG 1 dec | ottimizzazione |
| **split training/validation** | hash `md5(MMSI) % 1000 < 200 → validation` | organizzazione |

Output: `dataset_pulito/30s/{training,validation}/aisdk-YYYY-MM-DD_clean_30s.csv`
(un CSV per giorno per split).

**Split deterministico via hash**: una nave o sta tutta in training o tutta in
validation → niente leakage. Stesso lato su tutte le cadenze e periodi.

> **Perché i salti si tolgono qui a 30s e non dopo?** Se a 30s nessun passo
> supera 50 nodi, nemmeno un passo più lungo dopo la decimazione può superarli
> (è la somma dei passi brevi): il resample non crea salti nuovi. Il training
> applica comunque lo stesso filtro (dati puliti prima della v3) e scarta le
> finestre con salti rimasti.

#### STEP 2.5 — `merge_ais.py`

Accorpa i daily in **blocchi contigui di giorni**:

- `MAX_GAP_DAYS = 2`: gap ≤ 2 giorni → stesso blocco; oltre → nuovo blocco
- **concat senza header** dei daily in un file temporaneo
- **external sort** via comando Unix (`sort -t, -k2,2n -k1,1`, RAM-bounded a 256 MB) → ordina per `(MMSI, Timestamp)`
- **single-pass filter** `MIN_POINTS_BLOCK = 32`: scarta navi con < 32 ping nel blocco intero
- **scrittura atomica** (`.inprogress` → `os.replace`)

Output: `dataset_pulito/30s/{training,validation}/block_<start>_to_<end>_clean_30s.csv`.

**6 blocchi per split** (uno per ogni periodo, separati da gap di settimane).
Ogni blocco è internamente ordinato per `(MMSI, Timestamp)` — tutta la traccia
di una nave è contigua e cronologica.

> **Perché `MIN_POINTS_BLOCK = 32`?** È il valore di `seq_len` del training:
> una nave con meno di 32 ping nel blocco non può produrre nemmeno una
> sequenza non-paddata.
>
> **Perché external sort Unix e non `pandas.sort_values`?** Un block da 12
> giorni a 30s = 25-30 M righe, ~1.5 GB di DataFrame: sta a stento in RAM su
> 8 GB. Il comando `sort` di Unix è RAM-bounded (`-S 256M`) e usa file
> temporanei su disco. Inoltre `LC_ALL=C` rende il sort byte-deterministico.

#### STEP 3 — `resample.py`

Dai block 30s deriva le cadenze `60, 90, 120, 150, 180, 210, 240, 270, 300 s`
per **decimazione streaming line-by-line** (niente pandas, niente sort: l'input
è già ordinato dal merge). Parser timestamp manuale via `calendar.timegm` (~10×
più veloce di `strptime`).

Per ogni file e ogni cadenza target: single pass che tiene 1 ping ogni
`≥ cadence` secondi per nave, riapplica `MIN_POINTS = 32` sulla cadenza derivata.

Output: `dataset_pulito/<N>s/{training,validation}/block_*_clean_<N>s.csv`.

> **Perché derivare dal 30s** invece di ri-pulire i grezzi per ogni cadenza? Il
> 30s è la granularità più fine: da lì le altre si ottengono in modo esatto
> (±30s) e veloce. Si pulisce una volta sola.
>
> **Perché decimazione e non interpolazione?** Si tengono ping realmente
> osservati, nessuna posizione inventata.

#### Opzioni da terminale

Si lanciano dalla radice del repo; `--help` elenca tutto. Senza opzioni fanno
quello di prima, e le forme vecchie funzionano ancora (`clean_ais.py 30`,
`clean_ais.py --folder DIR`, `merge_ais.py 60`, `resample.py 60 120 300`,
`download_ais.py --clean`).

| Script | Opzione | Default | Cosa fa |
|---|---|---|---|
| `download_ais.py` | `--periodo INIZIO FINE` | i 6 periodi di `PERIODS` | giorni da scaricare (AAAA-MM-GG, inclusi); si può ripetere |
| | `--grezzi DIR` | `dataset_dnmk/dataset_completo` | dove mettere i CSV grezzi |
| | `--pulisci` (o `--clean`) | no | dopo il download lancia `clean_ais.py`; le opzioni sconosciute a download passano alla pulizia, e vengono controllate prima di scaricare |
| `clean_ais.py` | `--intervallo N` | 30 | un punto ogni N secondi per nave |
| | `--salti togli\|no` | `togli` | filtro dei salti impossibili acceso o spento |
| | `--v-max NODI` | 50 | velocità implicita massima del filtro dei salti |
| | `--sog-max NODI` | 50 | SOG dichiarata massima |
| | `--min-punti N` | 10 | navi con meno punti nel giorno escono |
| | `--cartella DIR` (o `--folder`) / `--file F` | `dataset_completo` | cosa pulire: tutta la cartella o un giorno solo |
| | `--pulito DIR` | `dataset_dnmk/dataset_pulito` | dove scrivere |
| | `--rifai` | no | rielabora anche i giorni già puliti |
| `merge_ais.py` | `--intervallo N` | 30 | cadenza dei file da unire |
| | `--min-punti N` | 32 | navi con meno punti nel blocco escono (come `seq_len`) |
| | `--max-buco-giorni N` | 2 | giorni distanti al massimo N stanno nello stesso blocco |
| | `--pulito DIR`, `--rifai` | | come sopra |
| `resample.py` | `--cadenze N [N ...]` | 60 90 … 300 | cadenze da produrre |
| | `--base N` | 30 | cadenza dei blocchi di partenza |
| | `--min-punti N` | 32 | navi con meno punti nella cadenza nuova escono |
| | `--pulito DIR`, `--rifai` | | come sopra |

Esempi:

```bash
# solo marzo 2024, pulito senza filtro dei salti, per confronto
python3 dataset_dnmk/locale/download_ais.py --periodo 2024-03-20 2024-03-31 --pulisci --salti no --pulito /percorso/pulito_senza_salti
# filtro dei salti piu' severo (40 nodi) su dati gia' scaricati, rifacendo tutto
python3 dataset_dnmk/locale/clean_ais.py --v-max 40 --rifai
python3 dataset_dnmk/locale/merge_ais.py --rifai
python3 dataset_dnmk/locale/resample.py --cadenze 300 --rifai
```

> **Attenzione al checkpoint**: ogni step salta i file che esistono già. Se si
> cambiano i filtri della pulizia bisogna dare `--rifai` a tutti e tre gli step
> (pulizia, merge, resample), altrimenti merge e resample tengono i blocchi
> vecchi. Nel notebook Colab del dataset le stesse impostazioni sono costanti
> nella cella dello STEP 2 (`SALTI`, `V_MAX_IMPLICITA_NODI`, `RIFAI`).

### 5.4 Formato dei file finali

Header riga 1:
```
Timestamp,MMSI,Latitude,Longitude,SOG,COG
```

Esempio righe:
```
2024-03-20 02:45:45,5,55.244293,11.085652,7.5,149.0
2024-03-20 02:51:35,5,55.233784,11.095583,7.3,152.5
2024-03-20 03:22:15,5,55.179363,11.068823,7.3,210.9
```

| Colonna | Tipo | Significato | Range tipico |
|---|---|---|---|
| Timestamp | ISO `YYYY-MM-DD HH:MM:SS` | istante del ping AIS | dentro il blocco temporale del periodo |
| MMSI | int64 | id univoco nave | 9 cifre tipiche (es. `219xxxxxx` = Danimarca) |
| Latitude | float32, 6 dec | gradi N | 50.0 – 62.0 |
| Longitude | float32, 6 dec | gradi E | 0.0 – 20.0 |
| SOG | float32, 1 dec | Speed Over Ground (nodi) | 0.0 – 50.0 |
| COG | float32, 1 dec | Course Over Ground (gradi) | 0.0 – 359.9 |

**Ordinamento garantito**: tutte le righe della stessa nave sono contigue e
cronologicamente crescenti.

### 5.5 Inventario

| Cadenza | training | validation |
|---|---|---|
| **30s**  | 19 GB / 6 block | 4.6 GB / 6 block |
| 60s  | 5.5 GB / 6 block | 1.3 GB / 6 block |
| 90s  | 4.0 GB / 6 block | 997 MB / 6 block |
| 120s | 3.3 GB | 833 MB |
| 150s | 2.8 GB | 720 MB |
| 180s | 2.3 GB | 590 MB |
| 210s | 1.9 GB | 492 MB |
| 240s | 1.8 GB | 453 MB |
| 270s | 1.7 GB | 420 MB |
| 300s | 1.5 GB | 394 MB |

Totale `dataset_pulito/` ≈ 50 GB.

### 5.6 Quale cadenza scegliere

Ogni cadenza implica un **orizzonte temporale** diverso:
`orizzonte = seq_len × cadenza`. Con `seq_len = 32`:

| Cadenza | Orizzonte | Caso d'uso |
|---|---|---|
| **30s**  | 16 min | manovre fini, ingresso/uscita porto |
| **60s**  | 32 min | navigazione costiera, manovre di traffico |
| **120s** | 64 min | navigazione di transito, primo rilevamento AIS-off |
| **180s** | 1h36m | navigazione oceanica regolare |
| **240s** | 2h08m | tracking su orizzonte di ore |
| **300s** | 2h40m | rilevamento anomalie su gap lunghi |

**Suggerimenti operativi**:
- Per **anomaly detection di AIS-off** (caso principale): preferisci cadenze
  grosse (120-300s).
- Per **manovre/comportamento fine**: cadenze 30-60s.
- **Allena su più cadenze in parallelo**: le cartelle checkpoint sono isolate.

Trade-off: cadenze fini = più ping = più sequenze = training più lungo ma
modello più ricco. Cadenze grosse = meno sequenze, training rapido, ma ogni
ping rappresenta più tempo (più "salto" da prevedere).

---

## 6. Pipeline training

Allena un **VRNN** (Variational RNN, VAE ricorrente su LSTM) a modellare la
distribuzione di sequenze AIS.

**Input al modello**: sequenze `(N, seq_len=32, 8_features)` normalizzate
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

**Output**: pesi che parametrizzano la distribuzione condizionale del prossimo
ping data la storia. Usabili per (a) plausibilità di una traiettoria osservata,
(b) campionamento della traiettoria futura.

### 6.1 Pipeline simmetrica locale + Colab

`solo_training_locale/train_in_locale.py` e `colab/MARCS_colab.ipynb`: stesse
funzioni, stessa logica, stessi nomi file. Cambiano solo install dipendenze
(TF preinstallato in locale; `pip install` su Colab) e path
(cartella del repository, calcolata dal percorso dello script, vs.
`/content/drive/MyDrive/marcs/...`).

### 6.2 Input

I `block_*_clean_<N>s.csv` prodotti dalla pipeline dataset. Già **ordinati per
`(MMSI, Timestamp)`** e **filtrati con `MIN_POINTS = 32`**.

### 6.3 Parametrizzazione: una sola leva

```python
CADENCE_SEC = 30   # 30 / 60 / 90 / 120 / 150 / 180 / 210 / 240 / 270 / 300
```

Da questa riga derivano automaticamente:

```python
MODEL_TAG      = "v3"     # versione del modello: cartella separata da v1 e v2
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

→ Training a cadenze diverse vivono in cartelle isolate, niente sovrascritture.

### 6.4 Funzioni di pipeline dati

- **`list_block_files(csv_dir)`** — sorted glob dei `block_*_clean_*.csv` nella
  cartella scelta.
- **`iter_block_chunks(csv_dir, chunksize)`** — generator che yields
  `(path, chunk_df)`. Il chiamante sa quando cambia il block (cambio path).
- **`build_features_for_chunk(df)`** — dalle colonne dei CSV alle feature:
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

### 6.5 Modello: VRNN

- **Cell**: `VRNNCell` con `LSTMCell(rnn_hidden=64)` + prior/posterior/generative
  come `ConditionalNormalDistribution` (MLP `[64, 64]` per layer).
- **Loss**: ELBO `−recon + β·KL` (`β=1.0`), `normalize_by_valid_steps` con la mask.
- **Generativo**: Normale con sigma ≥ pavimento fisico per feature
  (`generative_sigma_min` in `config.json`); prior e posterior con
  `latent_sigma_min = 1e-4`.
- **Base del generativo** (`base_generativa` in `config.json`; v1–v3 senza):
  il generativo parte da una previsione semplice del punto nuovo e la rete
  impara solo la correzione.
  - v4 `"dritta"` e v5 `"dritta_tempo"` (`VRNNCell.media_base`): la regola
    "va dritta", con SOG e COG uguali e spostamento = SOG × tempo lungo la
    COG. La v5 usa il tempo vero del ping nuovo. Esempio: 10 nodi verso est
    in 300 s danno 1543 m a est.
  - v9c (`media_base_corrente`): la nave segue la "corrente" delle rotte. La
    tabella `tabella_corrente.npz`, salvata accanto ai pesi e letta da
    `carica_modello`, dà per ogni casella (0,02 / 0,05 / 0,1 gradi) e
    direzione (32 settori di COG) di quanto girano in media le navi a ogni
    passo. Esempio: nave a 10 nodi diretta a 40 gradi, in una casella dove
    il giro medio è −8 gradi: il punto nuovo va 1543 m lungo 32 gradi. Sotto
    1 nodo il giro non conta, sopra 2 nodi conta tutto.
  - v9c, **fiducia** (`fiducia_corrente`): la rete decide punto per punto
    quanto fidarsi della tabella (0 = va dritta, 1 = segue la tabella), con
    un numero per posizione e spostamento e uno per la COG. Nelle previsioni
    la fiducia è fissa a 1 (`fiducia_previsione`).
  - La v9c già allenata si carica e si usa con questi script e con il
    notebook. Allenarla con `train_in_locale.py` o su Colab non si può
    ancora (resoconto, §10.12, punto 4).
- **Trainer**: `VRNNTrainer.train_step` `@tf.function`, clipping **globale** 5.0
  (`tf.clip_by_global_norm`), Adam `lr=1e-4`; `eval_step` per la validazione.
- **Config default**: `data_dim=8, seq_len=32, batch=32, latent=32, epochs=40`
  (massimo, con stop anticipato).

Tempo indicativo per epoch: 5-20 minuti per le versioni 210s / 300s, cadenze
più fini richiedono più tempo.

### 6.6 Flusso di esecuzione

```
1. carica config (CADENCE_SEC, MODEL_TAG + path derivati)
2. resume: legge last_epoch.json se esiste
3. STEP 1/3: prepare_npz(training)    → sequences.npz + normalization_stats.json
             prepare_npz(validazione) → sequences_validation.npz (stats del training)
             (una volta sola; i conteggi in dataset_info_*.json)
4. config.json (feature, statistiche, pavimenti sigma, iperparametri)
5. STEP 2/3: build_model_from_config (+ load pesi se resume)
6. STEP 3/3: train_from_npy (loop epoche, validazione, weights_best, stop anticipato)
```

### 6.7 Filtro `MAX_DELTA_T_SECONDS = 3600`

Costante globale in cima al file di training (locale + Colab). Nel v1 andava
passata **simmetricamente** a `compute_stats_from_csvs` *e* a
`build_sequences_from_csvs`: se non lo facevano, la `std` di `delta_t`
includeva gap poi scartati e dopo z-score `delta_t` diventava praticamente
costante. Nel v2 il problema non si pone: le statistiche si calcolano sulle
sequenze già filtrate (`compute_stats_from_sequences`).

Durante la costruzione delle sequenze, una sequenza viene **scartata** se al
suo interno c'è un gap temporale `delta_t > 3600s = 1h` tra due ping
consecutivi della stessa nave. Motivo: il modello impara la dinamica
**continua** di una nave; un buco di un'ora introduce un "salto" che non
corrisponde a movimento reale.

### 6.8 Output del training

Tutto sotto `training/checkpoints/` (parametrizzato per cadenza):

```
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

Tutto isolato per cadenza: 30s e 60s convivono senza conflitti.

---

## 7. Hyperparameter

Tutti definiti nella dataclass `Config` (cella 9 del notebook /
`train_in_locale.py`).

| Parametro | Default | Cosa fa | Quando modificarlo |
|---|---|---|---|
| `data_dim` | 8 | numero di feature per ping (`len(FEATURE_ORDER)`: Lat, Lon, dN, dE, SOG, COG_sin, COG_cos, delta_t) | mai (struttura del modello) |
| `seq_len` | 32 | lunghezza di ogni sequenza in input. A 30s/ping = 16 min di traiettoria; a 300s = 2h40m | per orizzonti più ampi alza (es. 64) |
| `batch_size` | 32 | quanti esempi processati insieme per ogni step di gradiente | alza per GPU più potenti (64, 128) |
| `latent_size` | 32 | dimensione della variabile latente `z` del VAE | più grande = più capacità ma più rischio di overfitting / KL collapse |
| `rnn_hidden_size` | 64 | dimensione dello stato nascosto dell'LSTM | tipicamente proporzionale a seq_len |
| `fcnet_hidden_sizes` | (64, 64) | 2 layer MLP da 64 unità per prior/posterior/generative/feature-extractor | più strati/larghezza = più capacità rappresentativa |
| `encoded_data_size` | 32 | dim dell'embedding delle 8 feature (post `data_feat_extractor`) | accoppia con latent_size |
| `encoded_latent_size` | 32 | dim dell'embedding della latente (post `latent_feat_extractor`) | idem |
| `generative_class` | `"normal"` | distribuzione output: Normale (continua) o Bernoulli (discreta) | mantieni `"normal"` per coordinate continue |
| `learning_rate` | 1e-4 | step di Adam | abbassa (5e-5) se la loss esplode; alza (3e-4) se cala lentamente |
| `beta` | 1.0 | peso del termine KL nella loss ELBO | < 1 favorisce ricostruzione, > 1 forza disentanglement (β-VAE) |
| `grad_clip_norm` | 5.0 | norma massima del gradiente, **globale** su tutti i pesi (`tf.clip_by_global_norm`) | proteggi da esplosione gradienti in RNN; mantieni così |
| `epochs` | 40 | numero massimo di epoche (di solito si ferma prima: stop anticipato) | alza per riprendere oltre il checkpoint corrente |
| `early_stop_patience` | 6 | epoche senza miglioramento in validazione → stop | alza se la validazione è rumorosa |
| `lr_patience` | 3 | epoche senza miglioramento → learning rate / 2 | |
| `lr_min` | 1e-5 | learning rate minimo dopo i dimezzamenti | |
| `val_batch_size` | 512 | batch per la loss di validazione | abbassa se la RAM non basta |
| `latent_sigma_min` | 1e-4 | sigma minima di prior e posterior (il generativo usa `SIGMA_FLOOR_PHYS`) | |
| `print_every` | 50 | ogni quanti step stampare metriche live | cosmetico |
| `seed` | 42 | seed RNG (TF + numpy + shuffle) | per riproducibilità; cambia per ensembling |
| `chunksize` | 5_000_000 | righe per chunk in `pd.read_csv` durante stats e build_sequences | abbassa se la RAM esplode |

**Quanti step per epoch?** Dipende dalle sequenze totali:
`steps = floor(N_sequenze / batch_size)`. Per il v2 a 300s: 392.797 sequenze
→ 12.274 step, circa 7 minuti per epoca su Mac Apple Silicon (CPU).

Costanti fuori da `Config` (in cima allo script, salvate in `config.json`):
`MOORED_RADIUS_M = 30`, `MOORED_SOG_MAX = 0.5`, `SIGMA_FLOOR_PHYS`,
`MAX_DELTA_T_SECONDS = 3600`, `FEATURE_ORDER`.

---

## 8. Loss ELBO

Il VRNN ottimizza l'**ELBO** (Evidence Lower Bound) ad ogni passo `t` della
sequenza. Formula in pratica (sommata sui passi validi):

```
ELBO = E_q[log p(x_t | z_t, h_{t-1})]    ← reconstruction (RECON)
     − KL(q(z_t | x_t, h_{t-1}) || p(z_t | h_{t-1}))    ← KL
```

Il loop di training **minimizza** `-ELBO`, ovvero:

```
loss = -recon + β · kl
```

| Componente | Cosa rappresenta | Buon valore |
|---|---|---|
| **recon** (`log_p_x_given_z`) | quanto la distribuzione predetta dal modello assegna probabilità al **vero** prossimo ping `x_t`. Maggiore è meglio. | Cresce nel tempo (verso 0 o positivo). |
| **kl** (`kl_divergence`) | distanza tra il posterior `q(z|x)` (con info dal futuro) e il prior `p(z)` (senza). Misura quanto il modello "usa" la latente. | Cresce all'inizio poi stabilizza. Se va a 0 = **KL collapse**. |
| **loss totale** | `-recon + β·kl` | Decresce nel tempo (è quello che il training minimizza). |

**`normalize_by_valid_steps = True`**: invece di sommare la loss su tutti i
`(batch × seq_len)` punti — incluso il padding finto — la divide per il numero
di **passi validi** (dove `mask=1`). Garantisce loss confrontabile tra batch.

**β = 1.0**: standard VAE. Con `β > 1` si forza la latente a essere più
"regolarizzata" (β-VAE). Con `β < 1` si penalizza meno la latente e si
privilegia la ricostruzione fedele.

### Format di `training_log.csv`

Una riga per epoch, append-only:

| Colonna | Esempio | Significato |
|---|---|---|
| `epoch` | 7 | epoch completata |
| `loss` | -2.83 | `-recon + β·kl` medio sull'epoch (più negativo = meglio) |
| `recon_loss` | -3.20 | `-recon` medio (più negativo = meglio) |
| `kl_loss` | 0.37 | `kl` medio (deve essere > 0, idealmente 0.5-5) |
| `steps` | 13854 | step totali completati nell'epoch |
| `epoch_time_min` | 4.32 | tempo wall-clock dell'epoch in minuti |
| `timestamp` | `2026-05-21 14:32:18` | quando l'epoch è finita |

---

## 9. Stato attuale

### Completato

- ✅ Pipeline dataset: 6 periodi stagionali × 10 cadenze × 2 split (~50 GB)
- ✅ Pipeline training su CSV streaming (locale + Colab simmetrici)
- ✅ Parametrizzazione `CADENCE_SEC` come unica leva
- ✅ Notebook Colab self-contained per dataset + training
- ✅ Normalizzazione `delta_t` coerente tra calcolo statistiche e
  costruzione sequenze
- ✅ Modello v1 allenato a 300s (`training/checkpoints/300s`, 40 epoche;
  migliore all'epoca 22, instabile dopo)
- ✅ v2 (ramo `guglielmo`): fix F1–F8 di `PROGETTO_V2.md`, modello in
  `training/checkpoints/300s_v2`, inferenza e anomalie in
  `inferenza_locale.py` e nel notebook, verifica in `valutazione/`, test in
  `test/` (risultati in `PROGETTO_V2.md`, sezione "Risultati")

### Da fare

1. **(Opzionale) Riconoscimento trawler** come modulo specializzato

### Decisioni aperte

- **Quale cadenza** privilegiare nel modello principale: 30s per manovre fini,
  120-300s per detection su orizzonti di ore (AIS spento)
- **Tutte le navi vs. solo trawler**: tenuto su "tutte le navi"; il modulo
  trawler-only resta una feature aggiuntiva
- **Navi ferme** nel training: decisa nel v2 (sezione 10)

---

## 10. Navi ferme nel training

L'audit delle sequenze prodotte dalla pipeline mostra che **~53% delle sequenze
sono di navi completamente ferme** (Lat+Lon costanti per tutti i 32 step,
SOG ≈ 0). Sono prevalentemente:
- navi all'ormeggio nei porti danesi
- navi all'ancora in rada
- pescherecci in standby tra una battuta e l'altra

Nel v1: **nessun filtro a monte**, le navi ferme entravano tutte nel
training. **Nel v2 si tolgono solo le ormeggiate** (filtro F1, `is_moored`):
una finestra di 32 ping esce da training, statistiche e validazione se tutti i
punti stanno entro 30 m dalla posizione mediana e la SOG resta sempre sotto 0.5
nodi. Le navi all'ancora (che girano attorno all'ancora per decine o centinaia
di metri) e i pescherecci lenti restano. In inferenza le finestre ormeggiate
non si valutano: escono marcate `"ormeggiata"`. Sul training a 300s il filtro
toglie 417.234 finestre e ne tiene 392.797 (`dataset_info_training.json`).
I pro e i contro qui sotto sono quelli che hanno portato alla scelta.

### Pro del tenerle

1. **Il "fermo" è parte del comportamento reale**. Una nave in porto è
   genuinamente ferma; un peschereccio che pesca a strascico è genuinamente
   lento/quasi-fermo. Rimuovere queste sequenze dal training significa che il
   modello non saprà più che "essere fermi in certe posizioni è normale" →
   falsi positivi su navi in porto.

2. **Il contesto spaziale fa la differenza.** Il modello impara implicitamente
   che "in queste coordinate (porto X) è normale stare fermi" — utile per
   anomaly detection geografica.

3. **Una nave ferma in mezzo al mare** (es. peschereccio sui banchi di pesca)
   ha Lat/Lon molto diverse da una in porto, quindi nello spazio delle feature
   normalizzate è una sequenza distinta. Filtrare tutte le navi ferme
   significherebbe perdere anche questo segnale.

### Contro

1. **L'ELBO aggregata diventa inaffidabile come metrica**. Quando il 53% del
   training è il task triviale "predici lo stesso punto", la loss media scende
   facile e non riflette la qualità del modello sul 47% di sequenze in
   movimento (quello che serve davvero per detection).

2. **Allocazione di capacità**. LSTM `hidden=64` + MLP `[64, 64]` sono finiti:
   se metà del segnale di gradiente viene dal pattern banale, il modello vi
   alloca capacità a discapito delle manovre.

3. **Possibile bias verso il "fermo"**. Una nave in movimento lieve potrebbe
   ricevere score di plausibilità più bassi del dovuto perché il prior appreso
   è skewed verso lo statico.

### Protocollo di verifica

Fatto con `valutazione/verifica_inferenza.py` (§14), che separa ormeggiate,
lente e in movimento. Il protocollo di partenza era:

- Calcolare metriche separate su due popolazioni: sequenze "ferme" (Lat+Lon
  costanti in tutti 32 step) vs. sequenze "in movimento". Loss / AUROC /
  precision-recall per ciascuna.
- Se sul subset in movimento il modello performa bene → la scelta corrente è
  giusta.
- Se invece sul subset in movimento è scarso → ribilanciare il training.
  Opzioni: (a) sottocampionare le sequenze ferme (es. tenere solo 20%),
  (b) sampler bilanciato a livello di batch (50% ferme / 50% in movimento),
  (c) filtro `SOG_max ≥ 0.5` solo se la nave è in mare aperto.

---

## 11. Requisiti tecnici

### Software (requirements.txt)

```
tensorflow>=2.15
tensorflow-probability>=0.23
numpy>=1.24
pandas>=2.0
```

**Vincolo importante**: TensorFlow ≥ 2.16 usa Keras 3 di default, ma
TensorFlow-Probability richiede Keras 2. Soluzione:

```bash
pip install tf-keras                  # installa Keras 2 separato
export TF_USE_LEGACY_KERAS=1          # forza TF a usare Keras 2
```

Senza queste due righe, l'import di TFP fallisce con "Keras 3 is incompatible".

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

### Hardware

| | Locale (Mac Apple Silicon) | Colab |
|---|---|---|
| **Python** | ≥ 3.10 | 3.10+ (Colab default) |
| **GPU** | `tensorflow-metal` (opzionale, accelera ~3-5×) | T4 / V100 / A100 |
| **RAM** | 16 GB sufficienti | 12-25 GB |
| **Disco** | ~50 GB liberi per `dataset_pulito/` | Drive ~100 GB |

Tempo indicativo per epoch (versioni 210s / 300s): 5-20 minuti. Cadenze più
fini richiedono più tempo. Su CPU il training è ~5× più lento.

---

## 12. Troubleshooting

### Download fallisce (server DMA giù / 404)

`download_ais.py` salta automaticamente i CSV già presenti. Se un download
fallisce a metà:
1. Rilancia `python3 download_ais.py` — riprende dal primo file mancante.
2. Se il server è completamente giù, riprova più tardi. La directory
   `dataset_completo/` può contenere file `.zip` orfani:
   ```bash
   find dataset_completo -name '*.zip' -delete
   ```
3. Per scaricare manualmente un singolo giorno mancante: vai su
   `http://aisdata.ais.dk/<anno>/aisdk-YYYY-MM-DD.zip`.

### CSV grezzo corrotto (clean salta con OSError)

`clean_ais.py` ha un `try/except OSError` che logga e salta il file
problematico — non blocca la pipeline. Cancella il file corrotto in
`dataset_completo/` e rilancia `download_ais.py` per riscaricarlo.

### `merge_ais.py` esce con "comando sort non trovato"

`merge_ais.py` usa `sort` di Unix. Su macOS/Linux è preinstallato. Su Windows
serve WSL o GnuWin32.

### File `.inprogress` orfani dopo kill -9

```bash
find dataset_pulito -name '*.inprogress' -delete
```
Poi rilancia lo script.

### "GPU non trovata" / training su CPU lentissimo (Mac)

```bash
pip install tensorflow-metal
python3 -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# Atteso: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

Se ancora niente: `tensorflow-metal` richiede macOS 12+, Apple Silicon, e TF
specifico. Controlla compatibilità versione su
`developer.apple.com/metal/tensorflow-plugin/`.

### `ImportError: Keras 3 is incompatible with TensorFlow Probability`

```bash
pip install tf-keras
export TF_USE_LEGACY_KERAS=1
```

L'export va messo **prima** dell'import di TF.

### "Nessun block_*.csv trovato in ..."

Il dataset per quella cadenza non esiste ancora. Esegui prima `merge_ais.py`
+ `resample.py`.

### Loss `NaN` / esplode

Controlla:
1. `normalization_stats.json` ha valori sensati (std > 0 per ogni feature)
2. `learning_rate` non troppo alto: prova `5e-5`
3. `grad_clip_norm = 5.0` attivo (è il default)
4. C'è qualche feature con valori anomali nei block? rigenera stats:
   `rm STATS_PATH && rilancia`

### `delta_t` collassato a una costante dopo z-score

**Sintomo**: in `sequences.npz` la colonna `delta_t` (indice 5) ha `std ≈ 0.02`
nei valori normalizzati (invece di ~1.0), e `range ≈ [-0.07, +0.39]`. Tutta la
feature temporale viene "vista" dal modello come una colonna quasi costante →
sta usando 5 feature invece di 6.

**Causa**: `compute_stats_from_csvs` calcola media/std di `delta_t` sui CSV
grezzi senza filtri, includendo gap notturni / AIS-spento all'interno dello
stesso block (es. nave ferma per 8h). Quei valori giganti (decine di migliaia
di secondi) dominano lo `std`, che esplode a ~7945s. Poi
`build_sequences_from_csvs` scarta le sequenze con `dt > 3600s`, ma le stats
restano gonfiate → tutti i `delta_t` reali (200-1000s) normalizzati a ~-0.04.

**Fix**: passare lo stesso `max_delta_t_seconds = MAX_DELTA_T_SECONDS`
(costante definita in cima al file) anche a `compute_stats_from_csvs`. Con il
fix `mean ≈ 230s, std ≈ 150s`, e i `delta_t` normalizzati si spaziano da -1.5
(primo ping) a +20 (gap di 50min).

**Come accorgersene**:
```python
import numpy as np
d = np.load("training/checkpoints/<N>s/sequences.npz")
print("delta_t std normalizzato:", d["x"][:,:,5].std())   # deve essere ~1, non ~0.02
```

### KL collapse (`kl_loss → 0`)

Il modello ignora la latente. Possibili rimedi:
1. Abbassa `β` (es. 0.1) per le prime epoch, poi rialza ("KL annealing")
2. Aumenta `latent_size`
3. Riduci capacità della rete generativa (`fcnet_hidden_sizes` più piccolo)

### Crash del training nelle epoch tarde

**Sintomo**: il training raggiunge il best loss intorno a epoch 20-25, poi
degrada lentamente per 3-5 epoch, e a un certo punto la loss salta bruscamente
verso valori molto peggiori. Dopo il crash il modello recupera parzialmente ma
non torna mai al best precedente.

**Pattern**: KL term che cresce monotonamente → posterior che si stacca
progressivamente dal prior fino a un batch sfortunato che fa esplodere il
gradient.

**Causa probabile**: la pipeline attuale non ha nessuno dei meccanismi
standard di stabilizzazione su orizzonti lunghi:
1. `learning_rate=1e-4` **costante** (nessun scheduler)
2. `β=1.0` **costante** (nessun KL annealing)
3. `grad_clip_norm` applicato **per-tensore** invece che globale
   (`tf.clip_by_norm` invece di `tf.clip_by_global_norm`)
4. Nessun early stopping su val loss
5. Nessun weight decay

**Workaround del v1**: fermarsi prima del crash. Tenere `Config.epochs ≤ 25`
e usare i pesi della miglior epoch (tipicamente 20-22).

**Nel v2** sono attivi i punti 2 e 4 dell'elenco sopra più il dimezzamento del
learning rate: clipping globale, validazione a ogni epoca con
`weights_best`, learning rate / 2 dopo 3 epoche senza miglioramento, stop dopo 6.

**Fix strutturali da valutare in futuro** (in ordine di impatto atteso):
1. LR scheduler (es. cosine decay `1e-4 → 1e-6` su tutte le epoch)
2. `tf.clip_by_global_norm(grads, 5.0)` invece di clip per-tensore
3. KL annealing: `β = min(1.0, epoch / 10.0)`
4. Early stopping con patience=5 su val_loss

### `last_epoch.json` esiste ma `cfg.epochs == last_epoch` → niente training

Lo script vede che hai già completato tutte le epoch programmate. Alza
`Config.epochs` per riprendere dal punto in cui eri.

### RAM esplode durante `build_sequences_from_csvs`

Abbassa `chunksize` in Config (default 5_000_000 → prova 1_000_000).

### Pesi non si caricano (`KeyError` o shape mismatch)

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

### Spazio disco esaurito a metà pipeline dataset

Stime: `dataset_completo/` ≈ 80 GB (raw unzippato), `dataset_pulito/` ≈ 50 GB.
Servono ~130 GB liberi. Se hai poco spazio:
1. Cancella i daily intermedi (`aisdk-*_clean_30s.csv`) **dopo** che
   `merge_ais.py` è completato.
2. Sposta `dataset_completo/` su un disco esterno e indicalo con
   `--grezzi DIR` (download) e `--cartella DIR` (pulizia).

### Resample richiede tutti i 30s ma vuoi solo alcune cadenze

```bash
python3 dataset_dnmk/locale/resample.py --cadenze 60 120 300   # solo queste cadenze
```

---

## 13. Riferimenti rapidi nel codice

### Training (`training/solo_training_locale/train_in_locale.py`)

| Cosa | Nome |
|---|---|
| Cadenza | `CADENCE_SEC` (in cima) |
| Versione modello | `MODEL_TAG` (in cima) |
| Filtro temporale | `MAX_DELTA_T_SECONDS` |
| Filtro ormeggio | `MOORED_RADIUS_M`, `MOORED_SOG_MAX`, `is_moored` |
| Salti impossibili (v3) | `V_MAX_IMPLICITA_NODI`, `punti_impossibili`, `maschera_punti_impossibili` |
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
| Base del generativo (v4, v5, v9c) | `base_generativa`, `VRNNCell.media_base`, `media_base_corrente`, `fiducia_corrente`, `fiducia_previsione` |
| Tabella corrente (v9c) | `leggi_tabella_corrente`, `salva_tabella_corrente` |
| Loss ELBO | `VRNNLossModule` |
| Trainer | `VRNNTrainer` |
| Loop training + validazione | `train_from_npy`, `evaluate_npy` |
| config.json | `model_config_dict`, `load_model_config`, `build_model_from_config` |

### Inferenza (`training/solo_training_locale/inferenza_locale.py`)

| Cosa | Nome |
|---|---|
| Parametri | `FINESTRE_SCORREVOLI`, `PASSI_RISCALDAMENTO`, `QUANTILE_SOSPETTO`, `CELLA_GRADI`, `MIN_PUNTI_CELLA`, `CONTRARIO_EPSILON`, `QUANTILE_ESTREMO`, `SOG_FERMO_CONTRARIO`, `BUCO_SEGNALE_S`, `ORIZZONTE_MINUTI`, `ORIZZONTE_TRAIETTORIE`, `SOG_CANCELLO_ORIZZONTE`, `QUANTILE_ORIZZONTE` |
| Caricare un modello | `carica_modello`, `carica_pesi` |
| Traccia → finestre | `finestre_scorrevoli` (default), `finestre_da_traccia` (consecutive) |
| Punteggi e previsioni | `crea_funzioni_inferenza`, `funzioni_inferenza`, `punteggi_a_lotti`, `posizioni_previste` |
| Soglie | `calcola_soglie`, `soglie_da_validazione`, `soglia_per_punti` |
| Punteggio a orizzonte | `FEATURE_ORIZZONTE`, `passi_orizzonte`, `crea_rollout_orizzonte`, `punteggi_orizzonte`, `soglia_orizzonte` |
| A contrario | `contrario_detection`, `NFA` |
| Rilevamento su una nave | `rileva_anomalie_traccia` |
| Funzioni di Pietro corrette | `predict_nth_future_point`, `detect_anomaly_future_prediction`, `evaluate_prediction_accuracy` |

### Training Colab (`training/colab/MARCS_colab.ipynb`)

| Cosa | Cella |
|---|---|
| Config (`CADENCE_SEC`, `MODEL_TAG`, `DRIVE_BASE`, costanti v2) | 8-9 |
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

### Dataset (`dataset_dnmk/locale/*.py`)

| Cosa | File:linea |
|---|---|
| Periodi del dataset | `download_ais.py:27` (`PERIODS`) |
| Bounding box geografico | `clean_ais.py:53-54` (`LAT_MIN/MAX`, `LON_MIN/MAX`) |
| Soglia velocità impossibili (SOG dichiarata) | `clean_ais.py:51` (`SOG_MAX`) |
| Salti impossibili (velocità implicita) | `clean_ais.py:61-62` (`SALTI`, `V_MAX_IMPLICITA_NODI`) |
| Frazione validation | `clean_ais.py:49` (`VAL_FRACTION`) |
| Cadenza base | `clean_ais.py:46` (`INTERVAL`) |
| Soglia gap blocchi | `merge_ais.py:58` (`MAX_GAP_DAYS`) |
| Soglia ping minimi blocco | `merge_ais.py:62` (`MIN_POINTS_BLOCK`) |
| Cadenze derivate | `resample.py:44` (`INTERVALS`) |
| Soglia ping minimi resample | `resample.py:49` (`MIN_POINTS`) |

Sono i valori di default: si cambiano anche da terminale, senza toccare i file
(vedi "Opzioni da terminale" in §5.3).

---

## 14. Inferenza, anomalie e verifica (v2 e v3)

### Come si usa il modello su una nave

```python
from inferenza_locale import carica_modello, soglie_da_validazione, rileva_anomalie_traccia

model, conf, stats = carica_modello("training/checkpoints/300s_v3", "best")
soglie = soglie_da_validazione(model, conf, stats,
                               "training/checkpoints/300s_v3/sequences_validation.npz")
df = rileva_anomalie_traccia(df_nave, model, conf, stats, soglie)
# una riga per ping: esito_finestra, storia, punteggio, soglia, sospetto, estremo,
# buco_segnale, punteggio_orizzonte, fuori_rotta, salto_impossibile, anomalia
```

Cosa succede, in breve:
1. **Finestre** (`finestre_da_traccia`): prima escono i **punti impossibili**
   (`punti_impossibili`, v3): ping in cui la nave salta lontano a più di
   `V_MAX_IMPLICITA_NODI = 50` nodi e poi torna dov'era, per esempio da Skagen
   allo Stretto di Dover e ritorno in 10 minuti. Sono errori AIS o posizioni
   falsificate: il modello non li vede e nel risultato restano al loro posto come
   anomalia per regola (`salto_impossibile`, senza punteggio). Poi la traccia si
   spezza ai gap > 1 h e ogni ping riceve la **sua finestra**: i 32 ping che
   finiscono su di lui (`finestre_scorrevoli`, vedi "Finestra scorrevole" sotto).
   Le finestre ormeggiate non si valutano.
2. **Punteggio per ping**: quanto il modello si aspettava quel ping avendo visto
   tutti quelli prima nella sua finestra (ELBO del passo, come GeoTrackNet).
   Basso = strano. La colonna `storia` dice quanti ping c'erano prima: 31 di
   solito, meno solo a inizio traccia e dopo un buco. I ping con storia fino a
   `PASSI_RISCALDAMENTO = 3` non danno allarmi (il modello non ha ancora visto
   abbastanza).
3. **Soglia per cella**: per ogni cella di 0.1° (≈ 11 × 6 km) il 10° percentile
   dei punteggi di navi normali in validazione (`calcola_soglie`); le celle con
   meno di 50 ping usano la soglia globale. Un ping sotto soglia è **sospetto**.
4. **A contrario** (`contrario_detection`, metodo di GeoTrackNet): un ping
   sospetto da solo non basta; diventa **anomalia** solo se i sospetti sono
   troppo fitti per essere caso (NFA < `epsilon`). `CONTRARIO_EPSILON = 1e-9`
   come GeoTrackNet: con p = 0.1 servono 12 sospetti di fila (300 · 0.1¹² =
   3·10⁻¹⁰); 11 non bastano. Il codice di Pietro usava `epsilon = 0.0091` (lì
   bastavano 6 sospetti di fila): col modello v2 dava allarmi sul 7,5% delle
   sequenze normali, con 1e-9 sullo 0,7% (`valutazione/test_anomalie.py`).
   L'a contrario gira sui sospetti di tutta la traccia (pezzo per pezzo fra due
   buchi di tempo), non finestra per finestra: un tratto anomalo lungo più di 32
   punti resta un tratto solo.
   I ping con la nave quasi ferma (lui e il ping prima sotto
   `SOG_FERMO_CONTRARIO = 1.0` nodi, colonna `fermo`) non contano per l'a
   contrario: una nave ferma ha posizioni che ballano di qualche decina di metri
   e COG casuale, e i suoi sospetti si accumulano senza che ci sia niente di
   strano. Con la v5 i falsi allarmi sulle navi lente normali scendono dal 6,3%
   al 2,7%, senza perdere nessuna delle anomalie inserite (resoconto, §10.4).
   Esempio: un peschereccio fermo a 0,3 nodi per un'ora con 12 sospetti di fila
   non dà allarme; se uno di quei ping è estremo (punto 5) l'allarme resta.
   `None` spegne la regola.
5. **Punto estremo** (F7b): alcune anomalie toccano un punto solo (una nave
   che salta di colpo 3 km e poi prosegue normale). L'a contrario non le vede,
   ma il punteggio di quel punto è bassissimo: sotto la soglia **estrema**
   (`QUANTILE_ESTREMO = 1e-3`, lo 0,1% più basso di tutti i punteggi normali;
   scelto con `test_anomalie.py`: salti di 3 km trovati nel 74% dei casi)
   il punto è anomalia anche da solo (colonna `estremo`).
   **Buco nel segnale**: un punto estremo che arriva dopo più di
   `BUCO_SEGNALE_S = 900` secondi senza ping (colonna `buco_segnale`) non è
   un'anomalia di movimento. Esempio: il ping arriva dopo 40 minuti e intanto
   la nave ha girato; il modello lo trova lontanissimo da dove la aspettava.
   Toglie circa 1,3 punti di falsi allarmi (resoconto, §10.11). Per l'a
   contrario il punto conta lo stesso. `None` spegne la regola.
6. **Fuori rotta** (punteggio a orizzonte, `punteggi_orizzonte`): alcune
   anomalie sono lente, come una nave che comincia a girare in tondo, e
   passo per passo ogni punto sembra normale. Per ogni punto il modello
   riparte da `ORIZZONTE_MINUTI = 30` minuti prima (6 punti a 300 s) ed
   estrae `ORIZZONTE_TRAIETTORIE = 16` traiettorie fino al punto (con 8
   lo stesso punto poteva dare allarme o no a seconda dell'estrazione;
   con 16 il caso pesa meno e il calcolo dura il doppio). Il
   punteggio è −distanza dalla traiettoria centrale / (larghezza del
   ventaglio + 50 m). Sotto la soglia (`QUANTILE_ORIZZONTE = 5e-4` dei
   punteggi di validazione, `soglie["orizzonte"]`) il punto è **fuori
   rotta** (colonna `fuori_rotta`). Conta solo se 30 minuti prima la nave
   andava ad almeno `SOG_CANCELLO_ORIZZONTE = 2` nodi: le navi lente girano
   e si fermano spesso e davano quasi tutti i falsi allarmi. Esempio: una
   nave a 10 nodi comincia a girare in tondo; dopo 30 minuti il modello la
   aspetta 9,3 km avanti con un ventaglio largo 300 m, ma lei è entro 1 km
   dal punto di partenza: punteggio sotto −23. Con la v9c, da solo, trova
   circa il 40% dei giri lenti e il 55% delle virate di 90°, con mezzo punto
   di falsi allarmi in più (resoconto, §10.11). Serve un modello con
   Lat/Lon/dN/dE (`FEATURE_ORIZZONTE`, dalla v2 in poi) e la finestra
   scorrevole: con la v1 o con le finestre consecutive
   `soglie_da_validazione` lo salta da sola. `None` lo spegne.

`anomalia` = a contrario, oppure punto estremo che non è un buco nel segnale,
oppure fuori rotta, oppure salto impossibile.

Previsione del futuro: `predict_nth_future_point` legge **tutta la storia** e
poi genera n passi (il v1 del notebook partiva dal solo ultimo punto). Nel v2 la
posizione prevista si ricostruisce sommando gli spostamenti `dN/dE` previsti.

Il modello estrae K = 16 traiettorie possibili (`proietta(..., tutte=True)`).
Ora la previsione è la **traiettoria centrale**
(`previsione_centrale`): a ogni passo la posizione più vicina alle altre 15
(medoide). Prima era la media delle 16, che però sta indietro quando le
traiettorie si aprono a ventaglio: tre traiettorie di 10 km, una dritta e due
aperte di 60°, hanno la media a 6,7 km. Misurato su 1.000 tratti a 300 s (v3):
errore mediano a 1 h 2,70 km contro 3,21; dopo 4 h, su una nave dritta, la
previsione fa l'87% della strada vera contro il 78%. `predict_nth_future_point`
ed `evaluate_prediction_accuracy` hanno l'opzione `centrale=True` (default);
con `centrale=False` tornano alla media. I dettagli sono nel resoconto
(`RESOCONTO_LAVORO_AUTONOMO.md`, punto 7).

### Finestra scorrevole

Il modello legge al massimo 32 ping alla volta (`seq_len`), poi la sua memoria
riparte da zero. Su una traccia lunga ci sono due modi di tagliarla:

- **Finestre consecutive** (il vecchio modo, come nel training): ping 0-31,
  32-63, 64-95... Il ping 32 è il primo della sua finestra, quindi il modello lo
  giudica senza sapere niente di quello che la nave faceva un attimo prima. I
  primi 4 ping di ogni finestra (1 ping su 8: a 300 s sono 20 minuti ogni 2 ore
  e 40) non possono dare allarmi. Un'anomalia che comincia lì parte in ritardo.
- **Finestra scorrevole** (default, `FINESTRE_SCORREVOLI = True`): ogni ping ha
  la sua finestra, quella dei 32 ping che finiscono su di lui. Il ping 100 è
  giudicato con la finestra 69-100, il ping 101 con quella 70-101. Così ogni ping
  ha 31 ping di storia e non ci sono più punti ciechi, tranne a inizio traccia e
  dopo un buco di più di un'ora, dove la storia non c'è davvero. Ogni finestra
  è costruita come nel training (`window_to_raw_sequence`): lo controlla
  `TestFinestraScorrevole` in `test/test_marcs.py`.

Costo: una finestra per ping invece di una ogni 32. Le finestre di una traccia
vanno insieme a lotti, quindi il tempo non cresce di 32 volte ma di circa 10:
misurato con `confronto_finestre.py` (2.700 tratti di 96 ping, K = 16,
portatile) 287 s invece di 30 s, e 689 s invece di 68 s con il computer
occupato anche da un training.

Le **soglie** vanno calcolate con ping che hanno una storia simile a quella dei
ping giudicati: `soglie_da_validazione(..., scorrevole=True)` usa tutti i ping
validi delle finestre di validazione che hanno almeno `STORIA_MIN_SOGLIE = 16`
ping di storia; con `scorrevole=False` usa tutti i ping dopo il riscaldamento.
Prima (fino all'8 novembre 2026) con la finestra scorrevole si usava solo
l'ultimo ping delle finestre piene: un ping per finestra, circa 66.000 ping in
318 celle per `300s_v3`. Le celle con una soglia propria erano poche, il 75%
dei ping dei giri in tondo finiva sulla soglia globale (4,2, molto più bassa
delle soglie di cella, mediana 8,1) e i giri lenti trovati scendevano da circa
due terzi a un terzo. Con almeno 16 ping di storia i ping sono circa 1,08
milioni in 2.104 celle; la scelta fra 8, 16 e 24 è nel resoconto del lavoro
dell'8 novembre (`RESOCONTO_LAVORO_AUTONOMO.md`).
`soglie["scorrevole"]` e `soglie["storia_min"]` dicono con quale modo sono
state fatte: se `scorrevole` non è il modo del rilevamento,
`rileva_anomalie_traccia` lo segnala con un avviso (le soglie senza il campo,
fatte prima, contano come consecutive); il notebook le ricalcola se uno dei
due campi non torna. Le soglie usano tutte le finestre di validazione
(`max_seq=None`, circa 97.000 per `300s_v3`; un paio di minuti).

**I ping con meno storia sono svantaggiati?** Misurato su `300s_v2` (5.000
finestre di validazione piene, K = 8): soglia globale dall'ultimo ping = 6,77;
quota di ping sotto quella soglia per storia: 14,3% con 1 ping di storia,
11,5% con 2, 10,9% con 3, 10,1% con 4, poi fra 8,9% e 10,1% fino a 31 (10,0%).
Il punteggio cambia solo nei primi 3 ping, che il riscaldamento già esclude: da
4 ping di storia in poi la stessa soglia va bene per tutti.

Il vecchio modo resta disponibile (`scorrevole=False` in
`rileva_anomalie_traccia` e in `soglie_da_validazione`) per confrontarli:
`valutazione/confronto_finestre.py` inserisce le stesse anomalie di
`test_anomalie.py` proprio sul taglio fra due finestre consecutive (ping 32) e a
metà finestra (ping 48), su tratti di 96 ping di navi in movimento, e misura per
i due modi anomalie trovate, ritardo e falsi allarmi.

### Verifica e test

| Comando | Cosa controlla | Risultati |
|---|---|---|
| `python -m unittest discover -s test` | feature, filtro ormeggio, salti impossibili, statistiche, pavimento sigma, config, inferenza con la storia, a contrario, soglie, funzioni di Pietro, finestra scorrevole (finestre uguali a quelle del training, punteggio dell'ultimo ping, soglie dai ping con almeno 16 di storia, avviso se soglie e rilevamento usano modi diversi), notebook uguale agli script e caricabile con tf-keras; v9c: tabella corrente, fiducia, salvataggio e ricarica, notebook con tf-keras uguale allo script anche per v5 e v9c; punteggio a orizzonte: forme, inversione di rotta, soglia, cancello sulla SOG, buchi nel segnale, niente orizzonte per la v1 e con le finestre consecutive, valutazione uguale al rilevamento, stati dei punti nel visore (fuori rotta, buchi); pipeline dati: filtro dei salti uguale a training e notebook del dataset, un giorno AIS finto pulito-unito-ricampionato con e senza filtro, opzioni da terminale (anche le forme vecchie) | a schermo |
| `python valutazione/verifica_inferenza.py` | v1, v2 e v3 su 20.000 sequenze di validazione (senza salti impossibili, come nel training v3): loss per gruppo (ormeggiate / lente / in movimento), errore sul punto dopo, previsione a 1 h con e senza storia, contro la regola "va dritta" | `valutazione/risultati/300s/verifica_inferenza.json` |
| `python valutazione/test_anomalie.py` | soglie dai blocchi di validazione di marzo–settembre, prova su novembre e gennaio con anomalie inserite a mano (salto di 3 km, velocità incoerente, giri lenti, deviazione di 90°): falsi allarmi e anomalie trovate; con il punteggio a orizzonte anche il rilevamento completo (fuori rotta con il cancello sulla SOG, punti estremi dopo un buco nel segnale non contati). `--orizzonte-traiettorie` cambia il numero di traiettorie | `valutazione/risultati/300s/test_anomalie.json` |
| `python valutazione/visore_inferenza.py` | pagina HTML per vedere il modello all'opera su 20 tracce di novembre e gennaio (navi mai viste in training): punti colorati come li giudica il rilevamento (anche fuori rotta e buchi nel segnale), previsione delle 2 ore dopo da un punto scelto con il cursore (traiettoria centrale, 6 traiettorie estratte, regola "va dritta") contro la strada vera, punteggio punto per punto e a orizzonte e test con anomalie inserite a metà traccia. Soglie dai primi 4 blocchi, con il metodo della finestra scorrevole; per i modelli con dN/dE anche la soglia dell'orizzonte. Opzioni `--modelli` (default v9c 36 e v5) e `--tracce` | `valutazione/visore/visore_inferenza.html` (modello della pagina: `valutazione/visore/modello_pagina.html`) |
| `python valutazione/confronto_finestre.py` | finestre consecutive contro finestra scorrevole: soglie per ciascun modo dai primi 4 blocchi di validazione, anomalie inserite sul taglio fra due finestre (ping 32) e a metà finestra (ping 48) in tratti di 96 ping in movimento degli altri blocchi: anomalie trovate, ritardo, falsi allarmi | `valutazione/risultati/300s/confronto_finestre.json` |

Le sequenze per la verifica stanno in cache in `valutazione/risultati/300s/`
(`sequenze_block_*.npz`, fuori da git): la prima esecuzione le costruisce dai
CSV, le successive le riusano.
