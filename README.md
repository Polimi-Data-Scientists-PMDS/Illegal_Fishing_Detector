# MARCS — anomalie nelle tracce AIS

MARCS impara come si muovono normalmente le navi dai dati AIS (posizione, velocità e rotta trasmesse dalle navi) e segnala i punti di una traccia che non tornano: salti di posizione, velocità dichiarate incoerenti, navi che escono di rotta o girano in tondo.

Il modello è una VRNN (rete ricorrente variazionale, come GeoTrackNet) allenata sui dati AIS delle acque danesi. Il repository contiene il modello già allenato (`training/checkpoints/300s`), il codice per rifarlo dai dati grezzi e il codice per usarlo su tracce nuove.

Documentazione completa: [documentazione.md](documentazione.md).

## Come funziona, in breve

1. **Dati.** CSV AIS giornalieri della Danish Maritime Authority, 6 periodi fra il 2024 e il 2025. Si puliscono, si dividono per nave in training (80%) e validazione (20%) e si ricampionano a un punto ogni 5 minuti (300 s).
2. **Modello.** Dato quello che la nave ha fatto finora (fino a 31 punti, cioè 2 ore e mezza), il modello dà la distribuzione del punto dopo. Parte da una regola semplice e la rete impara solo la correzione. La regola è "la nave va dritta alla stessa velocità", corretta da una tabella che dice di quanto girano in media le navi in ogni zona di mare per ogni direzione.
3. **Rilevamento.** Ogni punto riceve un punteggio: quanto il modello se lo aspettava, con tutta la storia della nave. Un punto è anomalo in quattro casi:
   - tanti punti sospetti vicini (punteggio sotto la soglia della sua zona: metodo "a contrario");
   - un punto con punteggio estremo;
   - la nave è lontana da dove il modello la aspettava 30 minuti prima;
   - un salto impossibile (oltre 50 nodi, andata e ritorno).

## Risultati del modello

Valutazione con `valutazione/valuta_modello.py` sulle navi di validazione, mai viste in training. Risultato salvato in `valutazione/risultati/valutazione_300s_best.json`.

**Anomalie inserite a mano** (1000 sequenze per tipo, per 4 estrazioni; anomalia dal punto 16 di 32):

| Anomalia | Prese |
|---|---|
| salto di 3 km | 90,3% |
| velocità dichiarata +10 nodi | 95,4% |
| giri in tondo lenti (raggio 500 m, 3 nodi) | 66,9% |
| virata di 90° | 65,0% |

**Falsi allarmi** (sequenze normali con almeno un punto anomalo):

| Sequenze | Falsi allarmi |
|---|---|
| navi in movimento | 2,8% (197 su 7110) |
| navi lente | 0,2% (2 su 890) |

**Previsione della posizione** (59.023 finestre di navi in navigazione, errore mediano):

| | 30 minuti | 1 ora | 1 ora, 90° percentile |
|---|---|---|---|
| modello | 503 m | 1382 m | 8039 m |
| regola "va dritta alla stessa velocità" | 594 m | 2195 m | 13475 m |

A 1 ora il modello sbaglia meno della regola nel 66% delle finestre.

## Installazione

Python 3.11 (provato con 3.11.9):

```bash
python3.11 -m venv venv_marcs
source venv_marcs/bin/activate
pip install -r requirements.txt
```

Gli script girano con Keras 3. `tf-keras` serve solo a TensorFlow Probability e al notebook Colab.

## Dati

- CSV grezzi: si scaricano con `dataset_dnmk/locale/download_ais.py` dal portale della Danish Maritime Authority.
- Cartella Drive con i dati: <https://drive.google.com/drive/folders/1pisQ2xT5Etx9o362waTZe8oaUj8UQGHo>
- Dati già puliti: <https://drive.google.com/drive/folders/13CB-a9pAqpm21MTyDUgA5IoqazkytKER>. Vanno estratti in `dataset_dnmk/dataset_pulito/`, così:

```
dataset_dnmk/dataset_pulito/<N>s/{training,validation}/block_*_clean_<N>s.csv
```

Al modello del repository serve la cadenza `300s` (circa 1,9 GB).

## Uso

Tutti i comandi si lanciano dalla radice del repository; ogni script ha `--help`.

**1. Dataset** (solo se si parte dai grezzi):

```bash
python dataset_dnmk/locale/download_ais.py
python dataset_dnmk/locale/clean_ais.py
python dataset_dnmk/locale/merge_ais.py
python dataset_dnmk/locale/resample.py --cadenze 300
```

**2. Anomalie su tracce nuove** (CSV con colonne `MMSI, Timestamp, Latitude, Longitude, SOG, COG`, un punto ogni 300 s come i file puliti della pipeline):

```bash
python inferenza/rileva_anomalie.py --csv tracce.csv --out risultato.csv
```

Esce un CSV punto per punto con il punteggio, la soglia e le colonne del rilevamento; `anomalia` è il risultato. A schermo c'è un riassunto per nave. Su un Mac con CPU servono circa 15 secondi per nave ogni 500 punti.

**3. Valutazione:**

```bash
python valutazione/valuta_modello.py                         # anomalie inserite ed errori di previsione
python valutazione/valuta_modello.py --solo rilevamento      # senza le sequenze del training
```

Gli errori di previsione usano le sequenze di validazione del modello, che sono fuori da git. Si ricostruiscono dai CSV (circa 25 minuti):

```bash
python -c "import sys; sys.path.insert(0, 'training/solo_training_locale'); import train_in_locale as t; t.sequenze('training/checkpoints/300s', 300, t.cfg)"
```

**4. Training** (da zero; il modello del repository non viene toccato):

```bash
python training/solo_training_locale/train_in_locale.py      # nuovo modello in training/checkpoints/300s_nuovo
```

Il training costruisce le sequenze dai CSV, poi va fino a 100 epoche con stop anticipato. Il modello del repository ha richiesto circa 10 ore su un Mac con CPU.

**5. Visore** (il modello su tracce vere, in una pagina HTML):

```bash
python visore/crea_visore.py                                 # 20 tracce di validazione, circa 2 minuti
```

Esce `visore/visore_inferenza.html`, che si apre con un doppio clic; serve internet, perché la libreria della mappa (Leaflet) arriva da lì e senza la pagina non parte. Per ogni traccia la pagina mostra i punti anomali, la previsione del modello a 2 ore da un punto a scelta accanto alla regola "va dritta", e le stesse tracce con un'anomalia inserita (salto, velocità falsa, giri lenti, virata di 90°). Dettagli in [documentazione.md](documentazione.md#74-visore).

**6. Test:**

```bash
python -m unittest discover -s test
```

**Colab:** `dataset_dnmk/colab/MARCS_dataset_colab.ipynb` per il dataset, `training/colab/MARCS_colab.ipynb` per training e rilevamento. Il secondo è generato dai file `.py` con `python training/colab/genera_notebook.py`.

## Struttura del repository

```
dataset_dnmk/
  locale/                 download_ais, clean_ais, merge_ais, resample: dai CSV grezzi ai blocchi puliti
  colab/                  la stessa pipeline in un notebook
training/
  solo_training_locale/   dati, tabella_corrente, modello, allenamento, train_in_locale
  colab/                  notebook Colab e script che lo genera
  checkpoints/300s/       il modello allenato: pesi, config.json, statistiche, tabella corrente, soglie
inferenza/                inferenza_locale (punteggi, soglie, rilevamento), rileva_anomalie (da terminale)
valutazione/              valuta_modello e risultati
visore/                   crea_visore (script), modello_pagina (stampo), visore_inferenza (la pagina)
test/                     test unitari e di integrazione
documentazione.md         documentazione completa
```

## Licenza

GPL v3 (vedi [LICENSE](LICENSE)).
