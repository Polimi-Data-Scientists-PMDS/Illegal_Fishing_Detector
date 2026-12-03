# Illegal Fishing Detector

A [Polimi Data Scientists](https://polimidatascientists.it) project that looks for ships at sea by comparing two independent sources:

- **Sentinel-1 radar (SAR) images**, which show every ship whether it transmits or not;
- **AIS data**, the position, speed and course that each ship broadcasts about itself.

A ship the satellite sees but that nobody is transmitting for is a candidate "dark vessel". A ship that does transmit gets its AIS track checked by a model that knows how ships normally move, which flags positions and manoeuvres that don't add up.

The project works on Danish waters, because Danish historical AIS data is open (Italian AIS data is not).

## How it works

```
Sentinel-1 (Google Earth Engine) ─► sar/ ─► ship detections (PostGIS)
                                                    │
AIS (Danish Maritime Authority) ─► matching/ ───────┴─► matched ships ─► AIS model ─► anomalies
                                                    └─► no AIS ───────► candidate dark vessels
```

1. **Detect** (`sar/`, git submodule). Ship detection in Sentinel-1 images, starting from the pipeline published by Global Fishing Watch ([Paolo et al., *Nature* 625, 2024](https://www.nature.com/articles/s41586-023-06825-8)). We replaced its proprietary land/sea raster with an open-source one, kept Google Earth Engine for querying and processing the images, and moved storage from BigQuery to local files and a PostGIS database, so the pipeline no longer depends on Google Cloud. Fixed structures (platforms, wind turbines) are the detections that come back in the same place across many passes.
2. **Match** (`matching/`). Each radar detection is paired with the AIS ship that was there when the satellite passed. The tolerance grows with the ship's speed, because a moving ship appears shifted along the satellite track in SAR images (Doppler effect, up to about 70 s × speed for Sentinel-1). Every detection ends up `abbinata` (matched), `ambigua`, `contesa` or `senza_ais` (no AIS: a candidate dark vessel).
3. **Check** (`training/`, `inferenza/`). A VRNN (variational recurrent network, in the style of GeoTrackNet) learns how ships normally move. Given a ship's recent history, up to its last 31 AIS positions, one every 5 minutes (about two and a half hours), the model predicts where the ship should be next. It starts from a simple rule, "keep going straight at the same speed", corrected by a table of how much ships usually turn in each area of sea and direction, and the network only learns the correction on top of it. Every position of a track then gets a score for how much the model expected it. A position is anomalous when:
   - several suspicious positions are closer together than chance would allow (the score is below the threshold for its area, an *a contrario* method);
   - a single score is extreme;
   - the ship is far from where the model expected it 30 minutes earlier;
   - the ship makes an impossible jump (faster than 50 knots, there and back).

   **Training data.** Daily AIS CSVs from the Danish Maritime Authority, covering 6 periods across 2024 and 2025. They are cleaned, split by ship into training (80%) and validation (20%), so that no ship appears in both, and resampled to one position every 5 minutes (300 s).
4. **Show** (`demo_ui/`). A static web page that puts everything on one map: SAR detections, fixed structures, Doppler shifts, dark vessel candidates, and the tracks and predictions of the model for matched ships.

A missing AIS signal or an anomaly is a reason to look closer, not proof of illegal fishing: some ships don't have to carry AIS, some are out of coverage, and some detections are false alarms.

## Results

### One day over Denmark

1 July 2025, 8 Sentinel-1 scenes: 2,143 detections, 876 ships once fixed structures are removed. Of these, 505 are matched to an AIS ship, 16 are ambiguous, 4 are contested and 351 have no AIS.

### AIS model

Evaluated with `valutazione/valuta_modello.py` on validation ships never seen in training (`valutazione/risultati/valutazione_300s_best.json`).

Anomalies inserted by hand (1,000 sequences per type, 4 draws, anomaly from point 16 of 32):

| Anomaly | Caught |
|---|---|
| 3 km position jump | 90.3% |
| declared speed +10 knots | 95.4% |
| slow circles (500 m radius, 3 knots) | 66.9% |
| 90° turn | 65.0% |

False alarms (normal sequences with at least one anomalous point): 2.8% for moving ships (197 of 7,110), 0.2% for slow ships (2 of 890).

Position prediction (59,023 windows of ships under way, median error):

| | 30 minutes | 1 hour | 1 hour, 90th percentile |
|---|---|---|---|
| model | 503 m | 1,382 m | 8,039 m |
| "keep going straight at the same speed" | 594 m | 2,195 m | 13,475 m |

At 1 hour the model is closer than the straight-line rule in 66% of the windows.

## Installation

Clone the repository together with the SAR submodule:

```bash
git clone --recurse-submodules https://github.com/Polimi-Data-Scientists-PMDS/Illegal_Fishing_Detector.git
cd Illegal_Fishing_Detector
```

Create an environment with Python 3.11 (tested with 3.11.9) and install the dependencies:

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The scripts run on Keras 3; `tf-keras` is only needed by TensorFlow Probability and the Colab notebook. The matching steps that prepare AIS data and pair it with SAR detections, and the demo, need only the Python standard library.

## Data

- **Raw AIS data:** daily CSVs from the Danish Maritime Authority, downloaded with `dataset_dnmk/locale/download_ais.py`. A copy is on [Google Drive](https://drive.google.com/drive/folders/1pisQ2xT5Etx9o362waTZe8oaUj8UQGHo).
- **Cleaned data:** ready to use on [Google Drive](https://drive.google.com/drive/folders/13CB-a9pAqpm21MTyDUgA5IoqazkytKER). Extract it into `dataset_dnmk/dataset_pulito/` with this layout:

```
dataset_dnmk/dataset_pulito/<N>s/{training,validation}/block_*_clean_<N>s.csv
```

The model in this repository uses the `300s` cadence (about 1.9 GB). Datasets are not tracked by git.

## Usage

Run every command from the repository root. Every script lists its options with `--help`.

### Demo

Open `demo_ui/index.html` with a double click, or serve it locally (an internet connection is needed for the map):

```bash
python -m http.server 8766 --directory demo_ui     # then open http://127.0.0.1:8766/
```

### Building the dataset

Only needed when starting from the raw AIS files:

```bash
python dataset_dnmk/locale/download_ais.py
python dataset_dnmk/locale/clean_ais.py
python dataset_dnmk/locale/merge_ais.py
python dataset_dnmk/locale/resample.py --cadenze 300
```

### Matching SAR and AIS

See [matching/README.md](matching/README.md). In short:

```bash
python3 matching/prepara_ais.py --giorno 2025-07-01
python3 matching/abbina.py --sar vessels_20250701.csv \
    --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz \
    --uscita matching/risultati/20250701
```

### Detecting anomalies on new tracks

The input is a CSV with columns `MMSI, Timestamp, Latitude, Longitude, SOG, COG` and one position every 300 s, like the cleaned files of the data pipeline:

```bash
python inferenza/rileva_anomalie.py --csv tracks.csv --out result.csv
```

The output CSV has one row per position, with its score, the threshold and the detection columns; `anomalia` is the final result. A summary per ship is printed on screen. On a Mac CPU it takes about 15 seconds per ship every 500 positions.

### Evaluation

```bash
python valutazione/valuta_modello.py                          # inserted anomalies and prediction errors
python valutazione/valuta_modello.py --solo rilevamento       # detection only, without the training sequences
```

Prediction errors use the model's validation sequences, which are not in git. They can be rebuilt from the CSVs (about 25 minutes):

```bash
python -c "import sys; sys.path.insert(0, 'training/solo_training_locale'); import train_in_locale as t; t.sequenze('training/checkpoints/300s', 300, t.cfg)"
```

### Training from scratch

The model in the repository is never overwritten; a new one is written next to it:

```bash
python training/solo_training_locale/train_in_locale.py       # new model in training/checkpoints/300s_nuovo
```

Training builds the sequences from the CSVs and runs up to 100 epochs with early stopping. The model in the repository took about 10 hours on a Mac CPU.

### Viewer

Shows the model on real tracks in a single HTML page:

```bash
python visore/crea_visore.py                                  # 20 validation tracks, about 2 minutes
```

This writes `visore/visore_inferenza.html`, which opens with a double click. It needs an internet connection, because the map library (Leaflet) is loaded online. For each track the page shows the anomalous positions, the model's prediction up to 2 hours ahead from any chosen position next to the "keep going straight" rule, and the same tracks with an inserted anomaly (jump, false speed, slow circles, 90° turn). Details in [documentazione.md](documentazione.md#74-visore).

### Colab notebooks

The same pipelines run on Google Colab: `dataset_dnmk/colab/MARCS_dataset_colab.ipynb` builds the dataset and `training/colab/MARCS_colab.ipynb` covers training and detection (the latter is generated from the `.py` files by `training/colab/genera_notebook.py`).

### Tests



```bash
python -m unittest discover -s test
```

## Repository structure

```
sar/                      SAR pipeline (git submodule, adapted from Global Fishing Watch)
matching/                 SAR ↔ AIS matching, anomalies and predictions for matched ships
demo_ui/                  static web demo (index.html, app.js, data/demo_bundle.*)
dataset_dnmk/
  locale/                 from raw AIS CSVs to clean blocks
  colab/                  the same pipeline as a notebook
training/
  solo_training_locale/   data, model, training
  colab/                  Colab notebook and the script that generates it
  checkpoints/300s/       the trained model: weights, config, statistics, thresholds
inferenza/                scoring and anomaly detection
valutazione/              evaluation script and results
visore/                   HTML viewer of the model on real tracks
test/                     unit and integration tests
documentazione.md         full technical documentation (in Italian)
```

## License

GPL v3, see [LICENSE](LICENSE).
