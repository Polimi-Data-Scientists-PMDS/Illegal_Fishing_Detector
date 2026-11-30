# Abbinamento SAR ↔ AIS

Collega i rilevamenti di navi nelle immagini Sentinel-1 (pipeline SAR nel submodule `sar/`)
alle navi che trasmettono l'AIS. Le navi abbinate hanno un MMSI e una traccia, da passare
a MARCS per le anomalie; i rilevamenti senza AIS sono candidate navi "scure".

```
sar/ → vista `vessels` (PostGIS) ──┐
                                   ├─► abbina.py ─► abbinamenti.csv ─► (tracce degli MMSI) ─► MARCS
AIS DMA ─► prepara_ais.py ─────────┘
```

I passi 1-3 usano solo la libreria standard di Python (3.10+); il passo 4 usa MARCS e
quindi l'ambiente del repository (TensorFlow, vedi il README principale).

## 1. AIS

```bash
python3 matching/prepara_ais.py --giorno 2025-06-30 2025-07-01 2025-07-02
```

Scarica gli zip giornalieri della Danish Maritime Authority, li legge senza estrarli
(estratti pesano ~4 GB l'uno), tiene le navi Class A e B nell'area della regione SAR
`denmark` con mezzo grado di margine e scrive `dataset_dnmk/ais_abbinamento/aisdk-AAAA-MM-GG.csv.gz`.
Non decima: la scena SAR dura ~25 s e serve ogni messaggio. Lo zip viene cancellato
(`--tieni-zip` per tenerlo).

## 2. Abbinamento

Ingresso SAR: CSV con `detect_id, scene_id, start_time, end_time, detect_lon, detect_lat`
(tempi UTC), cioè le colonne della vista `vessels` della pipeline SAR.

```bash
python3 matching/abbina.py --sar vessels_20250701.csv \
    --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz \
    --uscita matching/risultati/20250701
```

Per ogni scena si stima dove era ogni nave AIS a metà acquisizione (interpolazione fra due
messaggi, oppure proiezione con velocità e rotta dal messaggio più vicino) e si abbinano
rilevamenti e navi uno a uno, dalla coppia più sicura. La tolleranza cresce con la velocità
della nave, perché nel SAR una nave in movimento appare spostata lungo la traccia del satellite
(effetto Doppler: al massimo circa 70 s × velocità per Sentinel-1).

| Stato | Significato |
|---|---|
| `abbinata` | una nave AIS compatibile, o la migliore nettamente più vicina delle altre |
| `ambigua` | abbinata alla migliore, ma un'altra nave è compatibile quasi quanto lei |
| `contesa` | le navi compatibili sono già abbinate a rilevamenti migliori (spesso un doppione SAR) |
| `senza_ais` | nessuna nave AIS compatibile: candidata nave scura |

`senza_ais` non è una prova: la nave può non avere l'obbligo dell'AIS, essere fuori copertura
o il rilevamento può essere un falso positivo. `navi_ais_vicine` dice quante navi AIS c'erano
entro 20 km. Tutte le soglie sono opzioni da terminale (`--help`).

## 3. Prova senza SAR

```bash
python3 matching/prova_sintetica.py --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz
```

Simula un passaggio del satellite su traffico AIS vero: ogni nave diventa un rilevamento con
errore di posizione e spostamento Doppler, al 10% delle navi si toglie l'AIS e si aggiungono
rilevamenti falsi. Misura quante navi vengono abbinate giuste, sbagliate o perse. È ottimistica
(il SAR simulato vede tutte le navi), serve a verificare il software e a scegliere le soglie.

## 4. Anomalie MARCS per i rilevamenti abbinati

```bash
venv_marcs/bin/python matching/anomalie_rilevamenti.py \
    --abbinamenti matching/risultati/20250701/abbinamenti.csv \
    --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz \
    --uscita matching/risultati/20250701
```

Per ogni rilevamento `abbinata` (`--stati abbinata ambigua` per includere gli ambigui) prende
la traccia AIS della nave da 3 ore prima a 3 ore dopo il passaggio, la prepara come i dati del
training (SOG 0-50 nodi, COG valida, decimazione a 30 s e poi a 300 s; i salti impossibili li
segnala MARCS) e la passa al modello. Circa 5 secondi per traccia su CPU.

Uscite: `tracce_300s.csv`, `anomalie_punti.csv` (MARCS punto per punto) e
`anomalie_rilevamenti.csv`, cioè `abbinamenti.csv` con in più:

| Colonna | Significato |
|---|---|
| `esito_marcs` | `valutata`, `non_valutata` (nave ormeggiata in tutta la traccia) o `traccia_corta` |
| `anomalie_traccia`, `anomalie_vicino_passaggio` | punti anomali in tutta la traccia ed entro 1 h dal passaggio |
| `fuori_rotta`, `salti_impossibili`, `buchi_segnale` | i tipi di anomalia di MARCS |
| `punteggio_meno_soglia_min` | il punto più strano: punteggio meno soglia (negativo = sotto soglia) |
| `buco_ais_al_passaggio_min` | minuti fra i due messaggi AIS a cavallo del passaggio del satellite |

## 5. Previsioni MARCS per la demo

```bash
venv_marcs/bin/python matching/previsioni_rilevamenti.py \
    --tracce matching/risultati/20250701/tracce_300s.csv \
    --uscita matching/risultati/20250701/previsioni_marcs.json
```

Le stesse tracce del punto 4 passano nel modello come nel visore (`visore/crea_visore.py`): da un
punto ogni 2 la previsione delle 2 ore dopo (traiettoria centrale, 6 traiettorie del ventaglio,
errori a 30 min / 1 h / 2 h contro la regola "va dritta"). Sulle 10 tracce più lunghe di navi in
moto (`--test N` per cambiarle) aggiunge le anomalie di prova del visore: salto di 3 km, velocità
falsa, giri lenti, virata di 90 gradi. Circa 5 secondi per traccia su CPU.

L'uscita è nel formato del visore, con `detect_id` in ogni traccia. La demo la usa così:

```bash
python demo_ui/prepara_dati_demo.py \
    --abbinamenti matching/risultati/20250701/anomalie_rilevamenti.csv \
    --anomalie-punti matching/risultati/20250701/anomalie_punti.csv \
    --previsioni matching/risultati/20250701/previsioni_marcs.json \
    --infrastrutture stable_infrastructure.csv \
    --out demo_ui/data/demo_bundle.json
```

## Test

```bash
python3 -m unittest discover -s test -p test_abbinamento.py -v
```
