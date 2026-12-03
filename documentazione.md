# Modello AIS — documentazione

Il modello AIS rileva anomalie nelle tracce AIS delle navi. Un modello generativo (VRNN, Variational Recurrent Neural Network) impara come si muovono normalmente le navi; un rilevatore usa il modello per dare un punteggio a ogni punto di una traccia e segnala i punti che il modello non si aspettava.

Per l'installazione e i comandi principali: [README.md](README.md).

## Indice

1. [Cosa fa il sistema](#1-cosa-fa-il-sistema)
2. [Pipeline del dataset](#2-pipeline-del-dataset)
3. [Sequenze e feature](#3-sequenze-e-feature)
4. [Il modello](#4-il-modello)
5. [Training](#5-training)
6. [Inferenza e rilevamento delle anomalie](#6-inferenza-e-rilevamento-delle-anomalie)
7. [Valutazione](#7-valutazione)
8. [Notebook Colab](#8-notebook-colab)
9. [Test](#9-test)
10. [Perché è fatto così](#10-perché-è-fatto-così)
11. [Requisiti](#11-requisiti)
12. [Problemi comuni](#12-problemi-comuni)

---

## 1. Cosa fa il sistema

Il modello legge la storia recente di una nave (fino a 31 punti AIS, uno ogni 5 minuti) e dà la distribuzione del punto dopo: dove sarà, a che velocità, con che rotta. Con questo fa due cose.

- **Punteggio di ogni punto.** Quanto il modello si aspettava quel punto, sapendo i punti prima. Un punto con velocità incoerente, una posizione che salta o una rotta che non torna riceve un punteggio basso.
- **Previsione.** Partendo da un punto, il modello genera i passi successivi e dice dove si aspetta la nave fra 30 minuti o un'ora.

Il rilevatore unisce le due cose. Esempio: una nave procede a 10 nodi verso nord e comincia a girare in tondo. Passo per passo ogni punto del giro sembra plausibile, ma 30 minuti dopo la nave è a 1 km da dove era, mentre il modello la aspettava 9 km più avanti. Il punto viene segnalato come "fuori rotta".

Una segnalazione non è una prova di attività illecita: dice che la nave si è comportata in modo diverso dalle navi normali in quella zona e merita uno sguardo.

---

## 2. Pipeline del dataset

Costruisce dai CSV AIS grezzi dei file puliti e ordinati, pronti per il training. Proprietà chiave dei file finali (`block_*_clean_<N>s.csv`): sono **ordinati per `(MMSI, Timestamp)`** e contengono solo navi con almeno 32 punti. Così il training costruisce le sequenze in streaming, una nave alla volta, senza database.

### 2.1 Glossario AIS

- **AIS** (Automatic Identification System): sistema VHF con cui le navi trasmettono in automatico i dati di navigazione; obbligatorio per le navi commerciali sopra una certa stazza.
- **MMSI**: identificativo a 9 cifre della nave. Le prime 3 cifre indicano la bandiera (es. `219xxxxxx` = Danimarca).
- **Timestamp**: istante del messaggio, formato `YYYY-MM-DD HH:MM:SS` (UTC).
- **Latitude / Longitude**: coordinate WGS-84 in gradi decimali.
- **SOG** (Speed Over Ground): velocità sul fondo in nodi (1 nodo = 1,852 km/h).
- **COG** (Course Over Ground): direzione del moto sul fondo in gradi (0 = nord, 90 = est). 360 vuol dire "non disponibile".
- **Class A / Class B**: i due tipi di transponder delle navi. Class A è quello obbligatorio per le navi commerciali grandi; Class B è volontario (pescherecci piccoli, diporto).
- **Decimazione**: tenere un punto ogni N secondi scartando quelli in eccesso. Non si interpola: nessun punto è inventato.

### 2.2 Sorgente dei dati

Dati AIS storici della **Danish Maritime Authority** (`http://aisdata.ais.dk`), un file al giorno `aisdk-YYYY-MM-DD.csv`. Si tengono solo le navi (Class A e Class B); escono stazioni di terra, boe e fari (AtoN) e mezzi di soccorso (SAR).

Sei periodi (66 giorni in tutto), scelti per coprire le stagioni (`PERIODS` in `download_ais.py`):

| Periodo | Stagione |
|---|---|
| 2025-01-13 → 22 | inverno: pesca profonda, rotte corte |
| 2024-03-20 → 31 | fermo biologico del merluzzo, cambio di zone |
| 2024-05-01 → 12 | riapertura, massima varietà di rotte |
| 2024-07-10 → 20 | picco estivo, alta densità |
| 2024-09-20 → 30 | migrazione autunnale |
| 2024-11-01 → 10 | pre-inverno, attività in calo |

Colonne tenute: `Timestamp, MMSI, Latitude, Longitude, SOG, COG`.

### 2.3 I quattro passi

Ogni passo salta i file già fatti e scrive in modo atomico (file `.inprogress` rinominato alla fine). La stessa pipeline è in `dataset_dnmk/locale/` (quattro script) e in `dataset_dnmk/colab/MARCS_dataset_colab.ipynb`.

**Passo 1 — `download_ais.py`.** Scarica i file giornalieri zippati, estrae i CSV e cancella gli zip. Uscita: `dataset_completo/aisdk-YYYY-MM-DD.csv`.

**Passo 2 — `clean_ais.py`.** Per ogni giorno, a blocchi da 1 milione di righe:

| Filtro | Cosa fa |
|---|---|
| campi essenziali | escono le righe senza Timestamp, MMSI, Latitude o Longitude |
| tipo di transponder | solo Class A e Class B |
| `0 ≤ SOG ≤ 50` | escono le velocità impossibili; le navi ferme (SOG 0) restano |
| `COG ∈ [0, 360)` | esce il valore "non disponibile" |
| `Lat ∈ [50, 62]`, `Lon ∈ [0, 20]`, niente `(0, 0)` | escono posizioni fuori dalla zona o nulle |
| decimazione a 30 s | un punto ogni almeno 30 s per nave |
| salti impossibili | esce il punto in cui la nave, per arrivarci e ripartire, dovrebbe superare 50 nodi mentre i due vicini sono coerenti fra loro (es. un punto nello Stretto di Dover in mezzo a una traccia a Skagen). Per il primo e l'ultimo punto del giorno basta il loro passo, se quello dopo è normale. La funzione è la stessa del training (`punti_impossibili`) |
| almeno 10 punti | escono le navi con meno di 10 punti nel giorno |
| arrotondamento | Lat/Lon a 6 decimali, SOG/COG a 1 decimale, float32 |
| training / validazione | `md5(MMSI) % 1000 < 200` → validazione (20%) |

La divisione per hash dell'MMSI mette ogni nave tutta in training o tutta in validazione, sempre dalla stessa parte su tutti i periodi e le cadenze. Uscita: `dataset_pulito/30s/{training,validation}/aisdk-YYYY-MM-DD_clean_30s.csv`.

**Passo 2.5 — `merge_ais.py`.** Unisce i giorni in blocchi di giorni contigui (due giorni con al massimo 2 giorni di distanza stanno nello stesso blocco), li ordina per `(MMSI, Timestamp)` con il `sort` di Unix (`sort -t, -k2,2n -k1,1`, memoria limitata a 256 MB, `LC_ALL=C`) e toglie le navi con meno di 32 punti nel blocco. Uscita: `dataset_pulito/30s/{training,validation}/block_<inizio>_to_<fine>_clean_30s.csv`, 6 blocchi per parte (uno per periodo).

**Passo 3 — `resample.py`.** Dai blocchi a 30 s ricava le altre cadenze (default 60, 90, …, 300 s) per decimazione, riga per riga (l'ingresso è già ordinato), e toglie di nuovo le navi con meno di 32 punti. Uscita: `dataset_pulito/<N>s/{training,validation}/block_*_clean_<N>s.csv`.

### 2.4 Opzioni da terminale

Senza opzioni gli script fanno la pipeline standard; `--help` le elenca tutte. Le forme posizionali funzionano (`clean_ais.py 30`, `merge_ais.py 60`, `resample.py 60 120 300`).

| Script | Opzione | Default | Cosa fa |
|---|---|---|---|
| `download_ais.py` | `--periodo INIZIO FINE` | i 6 periodi | giorni da scaricare (AAAA-MM-GG, inclusi); si può ripetere |
| | `--grezzi DIR` | `dataset_dnmk/dataset_completo` | dove mettere i CSV grezzi |
| | `--pulisci` (o `--clean`) | no | dopo il download lancia `clean_ais.py`; le opzioni della pulizia scritte sulla stessa riga passano a lei |
| `clean_ais.py` | `--intervallo N` | 30 | un punto ogni N secondi per nave |
| | `--salti togli\|no` | `togli` | filtro dei salti impossibili acceso o spento |
| | `--v-max NODI` | 50 | velocità massima del filtro dei salti (calcolata dalle posizioni) |
| | `--sog-max NODI` | 50 | SOG dichiarata massima |
| | `--min-punti N` | 10 | navi con meno punti nel giorno escono |
| | `--cartella DIR` (o `--folder`) / `--file F` | `dataset_completo` | cosa pulire: tutta la cartella o un giorno solo |
| | `--pulito DIR` | `dataset_dnmk/dataset_pulito` | dove scrivere |
| | `--rifai` | no | rielabora anche i giorni già puliti |
| `merge_ais.py` | `--intervallo N` | 30 | cadenza dei file da unire |
| | `--min-punti N` | 32 | navi con meno punti nel blocco escono |
| | `--max-buco-giorni N` | 2 | giorni distanti al massimo N stanno nello stesso blocco |
| | `--pulito DIR`, `--rifai` | | come sopra |
| `resample.py` | `--cadenze N [N ...]` | 60 90 … 300 | cadenze da produrre |
| | `--base N` | 30 | cadenza dei blocchi di partenza |
| | `--min-punti N` | 32 | navi con meno punti nella cadenza nuova escono |
| | `--pulito DIR`, `--rifai` | | come sopra |

Esempi:

```bash
# solo marzo 2024, pulito senza filtro dei salti, in un'altra cartella
python dataset_dnmk/locale/download_ais.py --periodo 2024-03-20 2024-03-31 --pulisci --salti no --pulito /percorso/pulito_senza_salti
# filtro dei salti piu' severo (40 nodi) su dati gia' scaricati, rifacendo tutto
python dataset_dnmk/locale/clean_ais.py --v-max 40 --rifai
python dataset_dnmk/locale/merge_ais.py --rifai
python dataset_dnmk/locale/resample.py --cadenze 300 --rifai
```

Ogni passo salta i file che esistono già: se si cambiano i filtri della pulizia bisogna dare `--rifai` a tutti e tre i passi (pulizia, merge, resample), altrimenti merge e resample tengono i blocchi vecchi. Nel notebook del dataset le stesse impostazioni sono costanti nella cella del passo 2 (`SALTI`, `V_MAX_IMPLICITA_NODI`, `RIFAI`).

### 2.5 Formato dei file finali

```
Timestamp,MMSI,Latitude,Longitude,SOG,COG
2024-03-20 02:45:45,5,55.244293,11.085652,7.5,149.0
2024-03-20 02:51:35,5,55.233784,11.095583,7.3,152.5
```

| Colonna | Tipo | Significato |
|---|---|---|
| Timestamp | `YYYY-MM-DD HH:MM:SS` | istante del messaggio (UTC) |
| MMSI | int64 | identificativo della nave |
| Latitude, Longitude | float32, 6 decimali | gradi; 50–62 N, 0–20 E |
| SOG | float32, 1 decimale | nodi, 0–50 |
| COG | float32, 1 decimale | gradi, 0–359,9 |

Tutte le righe della stessa nave sono contigue e in ordine di tempo.

### 2.6 Dimensioni e cadenze

| Cadenza | training | validazione |
|---|---|---|
| 30 s | 19 GB | 4,6 GB |
| 60 s | 5,5 GB | 1,3 GB |
| 120 s | 3,3 GB | 833 MB |
| 300 s | 1,5 GB | 394 MB |

Tutto `dataset_pulito/` occupa circa 50 GB; i grezzi in `dataset_completo/` circa 80 GB.

Una sequenza è di 32 punti, quindi la cadenza fissa quanto tempo copre: 16 minuti a 30 s, 2 ore e 40 minuti a 300 s. Il modello del repository usa **300 s**; il training accetta le altre cadenze con `--cadenza N`.

---

## 3. Sequenze e feature

Codice: `training/solo_training_locale/dati.py`. Le stesse funzioni servono a training, validazione, inferenza e valutazione.

**Feature di ogni punto** (`FEATURE_ORDER`, 8):

| Feature | Unità | Cosa è |
|---|---|---|
| `Latitude`, `Longitude` | gradi | posizione |
| `dN`, `dE` | metri | spostamento dal punto prima verso nord e verso est |
| `SOG` | nodi | velocità dichiarata |
| `COG_sin`, `COG_cos` | — | rotta dichiarata come seno e coseno (359° e 1° sono vicini) |
| `delta_t` | secondi | tempo dal punto prima |

Le feature si calcolano dentro ogni finestra: al primo punto della finestra `dN`, `dE` e `delta_t` valgono 0.

**Finestre.** Per ogni nave i punti si tagliano in finestre consecutive di `seq_len = 32` punti; l'ultima, più corta, si completa con righe di riempimento (maschera 0). Una finestra si scarta se:

- c'è un buco di più di un'ora fra due punti (`MAX_DELTA_T_SECONDS = 3600`): esito `gap`;
- la nave è ormeggiata: tutti i punti entro 30 m dalla posizione mediana e SOG sempre sotto 0,5 nodi (`is_moored`): esito `ormeggiata`;
- resta un passo più veloce di 50 nodi dopo aver tolto i punti impossibili isolati: esito `salto`.

Quante finestre ci sono nei dati a 300 s (`dataset_info_*.json` nella cartella del modello):

| | tenute | buco > 1 h | ormeggiate | salto | punti impossibili tolti |
|---|---|---|---|---|---|
| training | 392.144 | 92.416 | 417.413 | 448 | 369 |
| validazione | 96.885 | 25.112 | 102.241 | 143 | 85 |

**Normalizzazione.** z-score con media e deviazione standard di ogni feature, calcolate sui punti validi delle sequenze di training tenute (per `dN`, `dE` e `delta_t` senza il primo punto di ogni sequenza). Le statistiche sono in `normalization_stats.json`.

Uscite (nella cartella del modello): `sequences.npz` e `sequences_validation.npz` (array `x` di forma `(N, 32, 8)` e `mask` di forma `(N, 32)`), `normalization_stats.json`, `dataset_info_training.json`, `dataset_info_validation.json`. I due `.npz` (circa 320 MB) sono fuori da git. Il training li costruisce dai CSV la prima volta; per il modello del repository (servono alla valutazione degli errori di previsione e per ricalcolare le soglie) si costruiscono senza allenare così:

```bash
python -c "import sys; sys.path.insert(0, 'training/solo_training_locale'); import train_in_locale as t; t.sequenze('training/checkpoints/300s', 300, t.cfg)"
```

Escono uguali bit per bit a quelle usate per il modello, e lo stesso vale per statistiche e conteggi. Su un Mac con CPU ci vogliono circa 25 minuti.

---

## 4. Il modello

Codice: `modello.py` e `tabella_corrente.py` in `training/solo_training_locale/`.

### 4.1 La rete

La rete è quella di GeoTrackNet, una VRNN su LSTM:

- a ogni punto una **LSTM** (64 unità) legge il punto prima e la variabile latente;
- **latente** di dimensione 32, con prior e posterior normali;
- prior, posterior e **generativo** sono MLP (64, 64); il generativo dà la distribuzione normale di ogni feature del punto nuovo;
- 86.802 parametri.

### 4.2 Intorno alla rete

**Pavimento della sigma** (`SIGMA_FLOOR_PHYS`). La deviazione standard del generativo non scende sotto il rumore vero del dato:

| Feature | Pavimento |
|---|---|
| Latitude, Longitude | 500 m |
| dN, dE | 10 m |
| SOG | 0,1 nodi |
| COG_sin, COG_cos | 0,01 |
| delta_t | 5 s |

**Base "va dritta" con l'ora vera.** La media del punto nuovo parte dalla regola "stessa SOG e COG, spostamento = SOG × tempo", con il tempo vero del messaggio nuovo (quando il messaggio arriva il suo orario è noto). La rete aggiunge solo la correzione. Esempio: 10 nodi verso est, messaggio dopo 300 s: la base è 1543 m più a est, la rete dice di quanto la nave si discosta.

**Tabella corrente** (`tabella_corrente.py`, file `tabella_corrente.npz`). La base non va sempre dritta: segue quanto girano in media le navi passate nella stessa zona con la stessa direzione. Esempio: davanti a Skagen le navi dirette fra 33,75° e 45° girano in media di -8° ogni 5 minuti (seguono la rotta verso il Kattegat).

- Caselle di 0,02 / 0,05 / 0,1 gradi (circa 2, 5 e 10 km) e 32 settori di direzione da 11,25°.
- Per ogni casella-settore due giri medi: quello dello spostamento (direzione dello spostamento verso il punto dopo meno la COG di ora) e quello della COG (COG del punto dopo meno COG di ora). Sono diversi: con la corrente di lato la COG resta uguale ma lo spostamento va un po' di lato.
- Contano solo le navi in movimento: SOG ≥ 1 nodo e spostamento ≥ 30 m.
- Una casella-settore entra con almeno 5 punti e il giro si attenua con n / (n + 10): con 5 punti vale un terzo, con 90 punti il 90%.
- Si usa la casella più fine disponibile (0,02, poi 0,05, poi 0,1); se non c'è il giro è 0, cioè "va dritta".
- Il giro si applica gradualmente fra 1 e 2 nodi (`sog_giro`).
- La tabella non si allena: si costruisce una volta dalle sequenze di training e si salva accanto ai pesi.

**Fiducia.** La rete decide punto per punto quanto fidarsi della tabella: `base = va dritta + a × (tabella − va dritta)`, con `a = 1 + Dense(...)`. Il `Dense` parte da zero, quindi all'inizio la base segue la tabella del tutto. In previsione `a = 1`.

Tutto quello che serve per ricostruire il modello è in `config.json` (feature, dimensioni, pavimento, statistiche della base, parametri della tabella, perdita). `build_model_from_config(load_model_config(cartella))` lo ricostruisce; `carica_modello` in `inferenza/inferenza_locale.py` carica anche tabella e pesi.

---

## 5. Training

Codice: `allenamento.py` e `train_in_locale.py` in `training/solo_training_locale/`.

```bash
python training/solo_training_locale/train_in_locale.py                    # nuovo modello in training/checkpoints/300s_nuovo
python training/solo_training_locale/train_in_locale.py --sequenze 300s    # riusa sequenze e statistiche di 300s
python training/solo_training_locale/train_in_locale.py --sequenze 300s --max-sequenze 2000 --epoche 1 --cartella prova   # prova veloce
```

### 5.1 Perdita

**Perdita = ELBO + λ × perdita a più passi**, con λ = 1.

- **ELBO** (come GeoTrackNet): quanto il modello si aspettava ogni punto vero sapendo i punti prima (ricostruzione) più la KL fra posterior e prior del latente, con β = 1. Insegna il punto dopo.
- **Perdita a più passi:** dai punti 11 e 19 di ogni sequenza il modello prevede da solo i 12 passi dopo (1 ora a 300 s), con il latente medio, la fiducia fissa a 1 e le ore vere dei messaggi. A ogni passo si paga `log(1 + errore / 1 km)` sulla posizione. Esempio: errore a 1 ora di 1 km → log 2 = 0,69; di 3 km → log 4 = 1,39.

### 5.2 Impostazioni (`Config` in `train_in_locale.py`)

| Parametro | Valore |
|---|---|
| `seq_len` | 32 |
| `latent_size` | 32 |
| `rnn_hidden_size` | 64 |
| `fcnet_hidden_sizes` | (64, 64) |
| `learning_rate` | 1e-4 (Adam) |
| `batch_size` | 32 |
| `grad_clip_norm` | 5, sulla norma globale del gradiente |
| `epochs` | 100 al massimo |
| `lr_patience` | 3 epoche senza miglioramento → learning rate / 2 (minimo `lr_min` = 1e-5) |
| `early_stop_patience` | 6 epoche senza miglioramento → stop |
| `seed` | 42 |

A ogni epoca il training calcola ELBO e perdita a più passi su tutta la validazione e gli errori di previsione a 30 minuti e a 1 ora, contro la regola "va dritta", su 12.000 sequenze di validazione. Tiene la migliore epoca per `val_elbo + λ × val_passi` (`weights_best.weights.h5`).

### 5.3 Opzioni da terminale

| Opzione | Default | Cosa fa |
|---|---|---|
| `--cartella NOME` | `<cadenza>s_nuovo` | dove salvare, in `training/checkpoints` (anche un percorso) |
| `--cadenza N` | 300 | cadenza dei dati: CSV in `dataset_dnmk/dataset_pulito/<N>s` |
| `--sequenze CARTELLA` | la cartella del modello | dove stanno (o vanno costruite) sequenze e statistiche |
| `--epoche`, `--lr`, `--pazienza`, `--lr-pazienza`, `--lr-min`, `--batch`, `--seme` | `Config` | impostazioni del training |
| `--max-sequenze N` | tutte | solo le prime N sequenze di training e di validazione (prove) |

### 5.4 Uscite

Nella cartella del modello:

| File | Contenuto |
|---|---|
| `weights/weights_best.weights.h5` | pesi della migliore epoca in validazione |
| `weights/weights_epochNNN.weights.h5` | pesi di ogni epoca (fuori da git) |
| `config.json` | configurazione completa del modello |
| `normalization_stats.json` | media e deviazione standard delle feature |
| `tabella_corrente.npz` | tabella corrente |
| `training_log.csv` | una riga per epoca: perdite di training e validazione, errori di previsione del modello e della regola a 6 e 12 passi, learning rate, minuti |
| `last_epoch.json` | ultima epoca, learning rate, migliore valore e sua epoca, epoche senza miglioramento |
| `partenza.json` | validazione ed errori del modello prima della prima epoca |
| `dati_usati.json` | sequenze usate, comando, commit del codice, configurazione; una voce per ogni ripresa |
| `sequences.npz`, `sequences_validation.npz`, `dataset_info_*.json` | sequenze (§3) |
| `soglie.json` | soglie del rilevamento (§6), scritte dall'inferenza |

**Ripresa.** Se nella cartella c'è `last_epoch.json` il training riprende da lì: stessi pesi, learning rate e stato dello stop anticipato (i momenti di Adam ripartono da zero). Con `--epoche` più alto si continua un training finito.

### 5.5 Il modello del repository

`training/checkpoints/300s`: 100 epoche, migliore all'epoca 100 (`val_elbo` -18,335, `val_totale` -17,794; learning rate finale 1,25e-5). Circa 10 ore su un Mac con CPU (5-7 minuti per epoca). Comandi e commit sono in `dati_usati.json`. Il training non è riproducibile bit per bit: rifacendolo i numeri escono vicini ma non identici.

---

## 6. Inferenza e rilevamento delle anomalie

Codice: `inferenza/inferenza_locale.py`; da terminale `inferenza/rileva_anomalie.py`.

### 6.1 Da terminale

```bash
python inferenza/rileva_anomalie.py --csv tracce.csv --out risultato.csv
python inferenza/rileva_anomalie.py --csv tracce.csv --mmsi 209507000 304979000 --out risultato.csv
```

Il CSV di ingresso ha le colonne `MMSI, Timestamp, Latitude, Longitude, SOG, COG` e un punto alla cadenza del modello (300 s), come i file puliti della pipeline del dataset. Opzioni: `--modello` (cartella in `training/checkpoints` o percorso; default `300s`), `--pesi` (`best` o numero dell'epoca), `--mmsi` (solo queste navi), `--seme` (seme di TensorFlow, fissato per ogni nave: stesso seme, stessi risultati).

Uscita: le righe del CSV, ordinate per nave e ora, con in più:

| Colonna | Significato |
|---|---|
| `esito_finestra` | `ok`, `ormeggiata` (non valutata) o `salto` (punto impossibile, tolto prima del modello) |
| `storia` | punti di storia con cui il punto è giudicato (31 al massimo) |
| `punteggio`, `soglia` | punteggio del punto (più basso = più strano) e soglia della sua cella |
| `sospetto` | punteggio sotto la soglia |
| `estremo` | punteggio sotto la soglia estrema |
| `fermo` | il punto e quello prima sotto 1 nodo: il sospetto non conta per l'a contrario |
| `punteggio_orizzonte`, `fuori_rotta` | punteggio a orizzonte e se è sotto la sua soglia |
| `buco_segnale` | punto estremo dopo più di 15 minuti senza messaggi |
| `salto_impossibile` | punto oltre 50 nodi andata e ritorno |
| `anomalia` | il risultato |

A schermo, per ogni nave: punti, punti valutati, anomali (di cui fuori rotta e salti impossibili) e punti dopo un buco nel segnale. Tempo su un Mac con CPU: circa un minuto per 2000 punti.

### 6.2 Da Python

```python
import sys
sys.path.insert(0, "inferenza")
from inferenza_locale import carica_modello, soglie_del_modello, rileva_anomalie_traccia

model, conf, stats = carica_modello("training/checkpoints/300s", "best")
soglie = soglie_del_modello(model, conf, stats, "training/checkpoints/300s", "best")
df = rileva_anomalie_traccia(df_nave, model, conf, stats, soglie)   # df_nave: la traccia di UNA nave
```

`soglie_del_modello` legge `soglie.json` se è stato fatto con questi pesi (impronta sha1 del file) e con i parametri di oggi; altrimenti ricalcola le soglie da `sequences_validation.npz` (qualche minuto) e le salva. Il modello del repository ha già il suo `soglie.json`.

### 6.3 Come si giudica un punto

1. **Punti impossibili.** Prima del modello escono i punti in cui la nave salta lontano oltre 50 nodi e torna dov'era (`punti_impossibili`): errori AIS o posizioni falsificate. Nel risultato restano al loro posto come anomalia per regola (`salto_impossibile`, senza punteggio).
2. **Finestra scorrevole.** La traccia si spezza ai buchi di più di un'ora; ogni punto riceve la sua finestra, cioè i 32 punti che finiscono su di lui (`finestre_scorrevoli`). Esempio: il punto 100 è giudicato con la finestra 69–100, il punto 101 con la finestra 70–101. Ogni punto ha quindi 31 punti di storia, tranne a inizio traccia e dopo un buco. Le finestre ormeggiate non si valutano. Le finestre di una traccia vanno al modello insieme, a lotti.
3. **Punteggio.** ELBO del passo, come GeoTrackNet: quanto il modello si aspettava il punto avendo visto quelli prima. Con 16 campioni del latente. I punti con al massimo 3 punti di storia (`PASSI_RISCALDAMENTO`) non danno allarmi.
4. **Soglia per cella.** Per ogni cella di 0,1° (circa 11 × 6 km) la soglia è il 10° percentile dei punteggi dei punti di validazione con almeno 16 punti di storia (`STORIA_MIN_SOGLIE`). Le celle con meno di 50 punti usano la soglia globale. Un punto sotto la soglia è **sospetto**. Le soglie del modello del repository vengono da circa 1,49 milioni di punti in 2530 celle; la soglia globale è 7,57.
5. **A contrario** (`contrario_detection`, metodo di GeoTrackNet). Un sospetto da solo non basta. Per ogni tratto di al massimo 24 punti si calcola il numero di falsi allarmi atteso: `NFA = 300 × P(almeno k sospetti su n punti)`, con probabilità 0,1 di un sospetto per caso. Se `NFA < ε = 1e-9` tutto il tratto è anomalo. Esempio: servono circa 12 sospetti vicini (300 × 0,1¹² = 3·10⁻¹⁰). L'a contrario gira su tutta la traccia, pezzo per pezzo fra due buchi di più di un'ora. I punti con la nave quasi ferma (lui e il punto prima sotto 1 nodo, colonna `fermo`) non contano come sospetti.
6. **Punto estremo.** Un punto con punteggio sotto lo 0,1% di tutti i punteggi di validazione (soglia estrema -13,85) è anomalo anche da solo: un salto di posizione tocca un punto solo e l'a contrario non lo vede. Se però il punto arriva dopo più di 900 s senza messaggi è un **buco nel segnale** (`buco_segnale`), segnalato a parte e non contato come anomalia.
7. **Fuori rotta** (punteggio a orizzonte, `punteggi_orizzonte`). Per ogni punto il modello riparte da 30 minuti prima (6 punti a 300 s) ed estrae 16 traiettorie fino al punto. Il centro è la traiettoria in mezzo alle altre (medoide); la larghezza del ventaglio è la mediana delle distanze dal centro. `punteggio = − distanza(punto vero, centro) / (larghezza + 50 m)`. Il punto è **fuori rotta** se 30 minuti prima la nave andava ad almeno 2 nodi (il cancello) e il punteggio sta sotto lo 0,05% dei punteggi di validazione che passano il cancello (soglia -111,0).

**`anomalia`** = tratto anomalo a contrario, oppure punto estremo che non è un buco nel segnale, oppure fuori rotta, oppure salto impossibile.

I parametri sono costanti in cima a `inferenza_locale.py`:

| Costante | Valore | Cosa fa |
|---|---|---|
| `FINESTRE_SCORREVOLI` | True | una finestra per punto (False: finestre consecutive come nel training) |
| `PASSI_RISCALDAMENTO` | 3 | punti con poca storia che non danno allarmi |
| `STORIA_MIN_SOGLIE` | 16 | storia minima dei punti delle soglie |
| `QUANTILE_SOSPETTO` | 0,1 | quantile della soglia di cella |
| `CELLA_GRADI` | 0,1 | lato delle celle |
| `MIN_PUNTI_CELLA` | 50 | punti minimi per una soglia di cella |
| `CONTRARIO_EPSILON` | 1e-9 | soglia NFA |
| `QUANTILE_ESTREMO` | 1e-3 | quantile della soglia estrema |
| `SOG_FERMO_CONTRARIO` | 1,0 nodi | sotto: il punto non conta per l'a contrario (`None` spegne) |
| `ORIZZONTE_MINUTI` | 30 | orizzonte del punteggio fuori rotta (`None` spegne) |
| `ORIZZONTE_TRAIETTORIE` | 16 | traiettorie estratte per punto |
| `SOG_CANCELLO_ORIZZONTE` | 2,0 nodi | velocità minima 30 minuti prima |
| `QUANTILE_ORIZZONTE` | 5e-4 | quantile della soglia fuori rotta |
| `BUCO_SEGNALE_S` | 900 s | buco dopo cui un punto estremo non è anomalia (`None` spegne) |

Se si cambia un parametro delle soglie, `soglie_del_modello` se ne accorge e le ricalcola.

### 6.4 Previsione

- `predict_nth_future_point(df, model, stats, feature_order, n, conf=conf)`: il modello legge la storia (ultimi 32 punti) e genera n passi. La posizione si ottiene sommando gli spostamenti `dN`, `dE` previsti all'ultimo punto osservato. Con `centrale=True` (default) la previsione è la traiettoria centrale (medoide) di 16 traiettorie estratte; con `centrale=False` è la loro media.
- `evaluate_prediction_accuracy(...)`: errore della previsione a un'ora su finestre di una traccia, con grafico (`plot=True`).
- `detect_anomaly_future_prediction(...)`: dice se il punto futuro vero è anomalo dato il contesto. Il punto da solo è anomalo se sta sotto la soglia estrema; sotto la soglia della cella è solo sospetto.

---

## 7. Valutazione

```bash
python valutazione/valuta_modello.py                         # il modello del repository
python valutazione/valuta_modello.py --modello 300s_nuovo    # un altro modello
python valutazione/valuta_modello.py --semi 0                # piu' veloce: una sola estrazione
python valutazione/valuta_modello.py --solo rilevamento      # solo le anomalie inserite
```

Due misure, sempre sugli stessi dati, per confrontare modelli diversi. Uscita: `valutazione/risultati/valutazione_<cartella>_<pesi>.json` e tabelle a schermo.

### 7.1 Anomalie inserite

Dati: i blocchi di validazione (navi mai viste in training). Per ogni seme (`--semi`, default 0 1 2 3) si estraggono, sempre uguali per lo stesso seme:

- 20.000 sequenze dei primi 4 blocchi per le soglie;
- 1000 sequenze piene (32 punti) di navi in movimento degli altri 2 blocchi, in cui dal punto 16 si inserisce un'anomalia:
  - **salto**: la traccia si sposta di colpo 3 km a nord e continua da lì;
  - **velocità incoerente**: la SOG dichiarata sale di 10 nodi, le posizioni restano vere;
  - **giri lenti**: la nave gira in tondo (raggio 500 m, 3 nodi) con posizioni, SOG e COG coerenti;
  - **deviazione di 90°**: la nave vira di 90° e prosegue alla sua velocità (manovra plausibile: misura la sensibilità);
- 2000 sequenze normali degli altri 2 blocchi per i falsi allarmi;
- 1000 sequenze in movimento dei primi 4 blocchi per scegliere ε dell'a contrario (il più sensibile con al massimo l'1% di falsi allarmi).

Ogni sequenza passa dallo stesso percorso dei dati veri e dallo stesso rilevatore di `inferenza_locale.py`. Un'anomalia è presa se la sequenza ha almeno un punto anomalo dal punto 16 in poi. Differenze dal rilevamento sulle tracce: finestre di 32 punti invece di quelle scorrevoli, soglie calcolate sulle sequenze di calibrazione, 8 campioni del latente e 8 traiettorie (`--campioni`, `--traiettorie`).

### 7.2 Errori di previsione

La stessa misura che il training stampa a ogni epoca, su tutte le sequenze di validazione (`sequences_validation.npz` della cartella del modello, o `--sequenze`). Partenza al punto 19 (20 punti di storia), 12 passi (1 ora), latente medio, ore vere dei messaggi; solo le finestre in navigazione (SOG ≥ 2 nodi alla partenza e mediana ≥ 2 nodi dopo). Accanto, la regola "va dritta alla stessa velocità".

### 7.3 Risultati del modello del repository

Da `valutazione/risultati/valutazione_300s_best.json` (semi 0–3, ε = 1e-9 per tutti):

| Anomalia inserita (4000 sequenze) | Prese |
|---|---|
| salto di 3 km | 90,3% |
| velocità incoerente (+10 nodi) | 95,4% |
| giri lenti | 66,9% |
| deviazione di 90° | 65,0% |

Allarmi dal punto 16 sulle stesse sequenze senza l'anomalia: 2,35% (quanto delle anomalie "prese" si prenderebbe comunque).

| Falsi allarmi | |
|---|---|
| sequenze in movimento | 2,8% (197 su 7110) |
| sequenze lente (velocità massima sotto 2 nodi) | 0,2% (2 su 890) |

| Errore di previsione (59.023 finestre) | 30 minuti | 1 ora | 1 ora, 90° percentile |
|---|---|---|---|
| modello | 503 m | 1382 m | 8039 m |
| regola "va dritta" | 594 m | 2195 m | 13475 m |

A 1 ora il modello è meglio della regola nel 66% delle finestre.

Con lo stesso comando i numeri escono uguali: il seme di TensorFlow (`--seme-tf`, default 0) si fissa dopo aver caricato il modello, che si ricarica per ogni seme. Le sequenze dei blocchi si costruiscono la prima volta e restano in cache in `valutazione/risultati/cache` (fuori da git).

### 7.4 Visore

Una pagina HTML per guardare il modello all'opera su tracce vere, una per volta.

```bash
python visore/crea_visore.py                                 # il modello del repository, 20 tracce
python visore/crea_visore.py --tracce 10
python visore/crea_visore.py --modelli 300s 300s_nuovo       # due modelli a confronto (cartella[:pesi])
```

Lo script fa girare il modello una volta (circa 2 minuti con 20 tracce su un Mac con CPU) e scrive tutto dentro `visore/visore_inferenza.html`: si apre con un doppio clic, senza server. Serve internet: la libreria della mappa (Leaflet 1.9.4, da unpkg.com) e le tessere della mappa arrivano da lì, e senza Leaflet la pagina non parte (menù vuoti, niente mappa, pannello e grafici). La pagina è `visore/modello_pagina.html` con i dati al posto della riga `const D = __DATI__;`. Opzioni: `--tracce` (default 20), `--campioni` (campioni del latente e traiettorie estratte, default 16, almeno 6), `--seme` (scelta delle tracce e seme di TensorFlow, default 0: lo stesso comando dà la stessa pagina), `--out`.

**Tracce.** Navi dei blocchi di validazione, mai viste in training, una per nave: il pezzo più lungo fra due buchi di più di un'ora, da 120 a 288 punti (da 10 a 24 ore), senza salti impossibili e con SOG mediana di almeno 1 nodo. 3 su 5 sono di navi veloci (SOG mediana ≥ 6 nodi), 2 su 5 di navi lente.

**Cosa fa per ogni traccia e ogni modello.**

- Rilevamento come `rileva_anomalie.py` (§6), con le soglie del modello (`soglie.json`).
- Da un punto ogni 2 (ogni 10 minuti), con almeno 15 punti di storia: previsione delle 2 ore dopo (24 passi), con la traiettoria centrale e 6 delle traiettorie estratte (il ventaglio).
- Errori a 30 minuti, 1 ora e 2 ore della traiettoria centrale e della regola "va dritta" (SOG e COG del punto di partenza), contro la posizione vera alla stessa ora.
- Test: la stessa traccia con un'anomalia inserita a metà, con le funzioni di §7.1 (salto di 3 km, velocità +10 nodi, giri lenti, virata di 90°); la traccia continua per 3 ore dopo l'inizio dell'anomalia.

**Nella pagina.**

- In alto si scelgono traccia, modello e test; il cursore sotto la mappa (o le frecce ← →, o "Avvia") sposta il punto di partenza della previsione.
- Mappa: i punti colorati secondo il rilevamento (normale, sospetto, anomalo con l'a contrario, estremo, fuori rotta, salto impossibile, buco nel segnale, ormeggiato, non giudicato); dal punto di partenza la strada vera nelle 2 ore dopo, la previsione del modello, il ventaglio e la regola "va dritta", con le posizioni a 30 minuti, 1 ora e 2 ore. Con un test, la strada vera senza anomalia è tratteggiata.
- Pannello: dati della nave, conteggio dei punti anomali, esito del test (trovata o no, e dopo quanti minuti), errori dal punto di partenza e mediane su tutta la traccia.
- Grafici: punteggio di ogni punto con la soglia della cella, punteggio a orizzonte con la sua soglia, errore a 1 ora di modello e regola.

Con un test, i punti segnati subito prima dell'inserimento possono far parte dello stesso tratto anomalo: l'a contrario segna tutto il tratto con troppi sospetti, che può cominciare qualche punto prima. Il pannello li conta a parte dai punti anomali staccati.

---

## 8. Notebook Colab

- `dataset_dnmk/colab/MARCS_dataset_colab.ipynb`: la pipeline del dataset (§2) su Google Drive.
- `training/colab/MARCS_colab.ipynb`: training e rilevamento. Il codice delle celle è copiato uguale dai `.py` di `training/solo_training_locale/` e `inferenza/` da `training/colab/genera_notebook.py`; cambiano solo dipendenze, mount di Drive e percorsi.

Il notebook di training si cambia nei `.py` e poi si rigenera:

```bash
python training/colab/genera_notebook.py
```

Le modifiche fatte a mano nel notebook si perdono. Lo script copia i blocchi marcati `# === [notebook: titolo] ===` dei file, nell'ordine `dati`, `tabella_corrente`, `modello`, `allenamento`, `train_in_locale`, `inferenza_locale`; le celle di configurazione, esecuzione ed esempi sono scritte nello script.

Su Colab: runtime con GPU; CSV puliti su Drive in `DRIVE_BASE/dataset/dataset_pulito/<N>s/...`; per usare il modello del repository, la cartella `training/checkpoints/300s` copiata in `DRIVE_BASE/checkpoints/300s`. Il notebook usa `tf_keras` (`TF_USE_LEGACY_KERAS=1`), gli script Keras 3: il file dei pesi è lo stesso e `carica_pesi` rinomina i gruppi interni (`cell/...` ↔ `layers/vrnn_cell/...`) in tutte e due le direzioni.

---

## 9. Test

```bash
python -m unittest discover -s test                        # tutti (qualche minuto)
python -m unittest discover -s test -p test_inferenza.py   # un file solo
```

| File | Cosa controlla |
|---|---|
| `test_dati.py` | feature, filtro delle navi ormeggiate, salti impossibili, statistiche |
| `test_modello.py` | pavimento della sigma, config, base "va dritta", tabella corrente e fiducia, passo di training, il modello del repository (si carica, dà valori finiti, config coerente) |
| `test_inferenza.py` | finestre e finestra scorrevole (uguali a quelle del training), a contrario, soglie, rilevamento, punteggio a orizzonte, soglie del modello, `rileva_anomalie.py` da terminale |
| `test_pipeline_dati.py` | stesse funzioni fra pulizia e training, filtro dei salti, un giorno AIS finto pulito-unito-ricampionato, opzioni da terminale |
| `test_notebook.py` | il notebook è quello generato, funzioni e costanti uguali agli script; con `tf_keras` le celle girano, un'epoca di training funziona e i pesi del repository danno gli stessi numeri nelle due direzioni |
| `test_visore.py` | lo stampo della pagina ha il segnaposto dei dati; con il modello del repository e i CSV di validazione la pagina si crea con una traccia e i dati hanno la forma che la pagina si aspetta |

`test/comuni.py` ha gli aiuti comuni: tracce finte, statistiche, tabella e modello con pesi a caso. I test sul modello del repository si saltano se i pesi non ci sono.

---

## 10. Perché è fatto così

- **Spostamento in metri (`dN`, `dE`).** Lo spostamento dal punto prima, in metri, si confronta direttamente con SOG × tempo: è quello che la base "va dritta" prevede e che il punteggio a orizzonte somma per ricostruire le posizioni.
- **Navi ormeggiate fuori dal training.** Le finestre ormeggiate (nave sempre entro 30 m e sotto 0,5 nodi) sono più di quelle tenute: 417.413 contro 392.144 nel training. Lasciate dentro sarebbero la maggioranza dei dati, senza movimento da imparare.
- **Salti impossibili fuori.** Sono lo 0,018% dei passi, ma lasciati dentro fanno i picchi della perdita e gonfiano la deviazione standard di `dN`/`dE` (2,2–3 km invece di 1 km).
- **Pavimento della sigma in unità fisiche.** La rete non può dirsi sicura oltre il rumore vero del dato (500 m sulla posizione assoluta, 10 m sullo spostamento).
- **Base "va dritta" e tabella corrente.** La maggior parte delle navi va dritta o segue rotte note: partire da lì lascia alla rete solo la correzione. La fiducia permette di ignorare la tabella dove non serve.
- **Perdita a più passi.** Con il solo ELBO il modello impara bene il punto dopo ma, lasciato andare da solo, la previsione deriva: sulle navi dritte rallenta e resta indietro. Il logaritmo fa pesare un errore da 100 a 200 m quanto uno da 5 a 10 km: contano tutte le navi, non solo quelle che sbagliano di più.
- **Clipping globale, learning rate che si dimezza, stop anticipato.** Tengono stabile il training e scelgono l'epoca migliore in validazione.
- **Finestra scorrevole.** Con finestre consecutive il primo punto di ogni finestra è giudicato senza storia e i primi punti non possono dare allarmi: un'anomalia che comincia lì parte in ritardo. Con la finestra scorrevole ogni punto ha la sua storia. Costa una finestra per punto invece di una ogni 32, ma le finestre vanno a lotti.
- **Soglie per cella** (come GeoTrackNet). Ogni zona ha la sua soglia, presa dai punteggi delle navi normali in quella zona.
- **A contrario.** Un punto sospetto ogni 10 è normale per costruzione; conta quando i sospetti sono troppo fitti per essere caso. ε = 1e-9 come GeoTrackNet.
- **Punti fermi fuori dall'a contrario.** Una nave ferma ha posizioni che ballano di qualche decina di metri e COG casuale: i suoi sospetti si accumulano senza che ci sia niente di strano. Il controllo del punto estremo resta.
- **Buco nel segnale.** Dopo un buco la nave ha fatto strada senza messaggi e il punteggio è basso anche se è tutto normale.
- **Fuori rotta con il cancello a 2 nodi.** Giri lenti e virate sembrano normali passo per passo e si vedono solo su un orizzonte più lungo. Le navi lente girano e si fermano spesso e darebbero quasi tutti i falsi allarmi.

---

## 11. Requisiti

`requirements.txt`: `tensorflow`, `tf-keras`, `tensorflow-probability`, `numpy` (< 2), `pandas`, `h5py`, `matplotlib`.

Versioni provate (Python 3.11.9): TensorFlow 2.21.0, Keras 3.14.0, tf-keras 2.21.0, TensorFlow Probability 0.24.0, numpy 1.26.4, pandas 3.0.2, h5py 3.14.0, matplotlib 3.11.2.

- **In locale** gli script girano con Keras 3 (senza `TF_USE_LEGACY_KERAS`); `tf-keras` deve solo essere installato, perché TensorFlow Probability lo importa.
- **Su Colab** il notebook usa `tf_keras` con `TF_USE_LEGACY_KERAS=1`.

Spazio su disco: circa 80 GB per i grezzi e 50 GB per `dataset_pulito/` con tutte le cadenze; per il solo modello a 300 s bastano i blocchi a 300 s (circa 1,9 GB) e le sequenze (circa 320 MB). Il training del modello del repository usa circa 10 ore su un Mac con CPU.

Repository, venv e dati vanno tenuti fuori da cartelle sincronizzate come iCloud: la sincronizzazione sposta e duplica i file mentre git e il training li usano.

---

## 12. Problemi comuni

**Il download fallisce (server giù, 404).** `download_ais.py` salta i CSV già presenti: si rilancia e riprende dal primo file mancante. Gli zip rimasti a metà si cancellano con `find dataset_dnmk/dataset_completo -name '*.zip' -delete`. Un giorno si scarica a mano da `http://aisdata.ais.dk/<anno>/aisdk-YYYY-MM-DD.zip`.

**CSV grezzo corrotto.** `clean_ais.py` salta il file e lo scrive a schermo. Si cancella il file da `dataset_completo/` e si rilancia `download_ais.py`.

**`merge_ais.py`: comando `sort` non trovato.** Serve il `sort` di Unix: c'è su macOS e Linux; su Windows serve WSL.

**File `.inprogress` rimasti dopo un'interruzione.** `find dataset_dnmk/dataset_pulito -name '*.inprogress' -delete`, poi si rilancia lo script.

**Spazio su disco esaurito.** I file giornalieri `aisdk-*_clean_30s.csv` si possono cancellare dopo `merge_ais.py`. I grezzi possono stare su un disco esterno: `--grezzi DIR` per il download e `--cartella DIR` per la pulizia.

**"Nessun block_*.csv trovato".** Il dataset per quella cadenza non c'è: servono `merge_ais.py` e `resample.py` (o i dati già puliti da Drive).

**`ImportError: Keras 3 is incompatible with TensorFlow Probability`.** Manca `tf-keras`: `pip install tf-keras`.

**I pesi non si caricano.** I pesi valgono solo per la stessa architettura: il modello si costruisce da `config.json` della sua cartella (`carica_modello` lo fa). Se l'errore è del tipo `Layer 'lstm_cell_1' expected 3 variables, but received 0`, i pesi sono stati salvati con l'altro Keras: `carica_pesi` di `inferenza_locale.py` li carica in tutte e due le direzioni.

**Perdita `NaN`.** Controllare `normalization_stats.json` (deviazioni standard maggiori di 0) e provare un learning rate più basso (`--lr 5e-5`).

**`last_epoch.json` c'è già e il training non parte.** Le epoche programmate sono già fatte: per continuare si rilancia con `--epoche` più alto.

**La RAM non basta per costruire le sequenze.** Abbassare `chunksize` in `Config` (default 5.000.000 righe).

**Il training si ferma con un errore strano dopo una modifica al codice.** `tf.function` rilegge il file sorgente quando ritraccia le funzioni: se il file è cambiato mentre il training gira, prende il codice sbagliato. Per un training lungo conviene lanciare una copia del codice e lasciare libero il repository:

```bash
mkdir -p training/in_corso
cp training/solo_training_locale/{dati,tabella_corrente,modello,allenamento,train_in_locale}.py training/in_corso/
python training/in_corso/train_in_locale.py --cartella 300s_nuovo
```

Le cartelle `training/in_corso*` sono fuori da git. Se il training si ferma, rilanciando lo stesso comando riprende dall'ultima epoca salvata.

**Le soglie si ricalcolano ogni volta.** `soglie_del_modello` ricalcola se i pesi o i parametri delle soglie sono cambiati; servono le sequenze di validazione nella cartella del modello (le costruisce il training, oppure `npz_path=`).
