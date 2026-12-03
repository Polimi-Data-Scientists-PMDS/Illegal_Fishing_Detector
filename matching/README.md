# SAR ↔ AIS matching

Links the ship detections found in Sentinel-1 images (SAR pipeline in the `sar/` submodule) to the ships that broadcast AIS. Matched ships have an MMSI and a track, which are passed to the AIS model to look for anomalies. Detections with no AIS are candidate "dark" vessels.

```
sar/ → `vessels` view (PostGIS) ───┐
                                   ├─► abbina.py ─► abbinamenti.csv ─► (tracks of the MMSIs) ─► model
AIS DMA ─► prepara_ais.py ─────────┘
```

Steps 1–3 use only the Python standard library (3.10+). Step 4 uses the AIS model and therefore the repository environment (TensorFlow, see the main README).

## 1. AIS

```bash
python3 matching/prepara_ais.py --giorno 2025-06-30 2025-07-01 2025-07-02
```

Downloads the daily zip files from the Danish Maritime Authority and reads them without extracting them (each one is about 4 GB once extracted). It keeps Class A and B ships inside the area of the `denmark` SAR region, with half a degree of margin, and writes `dataset_dnmk/ais_abbinamento/aisdk-YYYY-MM-DD.csv.gz`. It does not downsample: a SAR scene lasts about 25 s, so every message is needed. The zip file is deleted afterwards (`--tieni-zip` keeps it).

## 2. Matching

SAR input: a CSV with `detect_id, scene_id, start_time, end_time, detect_lon, detect_lat` (UTC times), the columns of the `vessels` view of the SAR pipeline.

```bash
python3 matching/abbina.py --sar vessels_20250701.csv \
    --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz \
    --uscita matching/risultati/20250701
```

For each scene, the script estimates where every AIS ship was at the middle of the acquisition (interpolating between two messages, or projecting speed and course from the closest message). It then pairs detections and ships one to one, starting from the most certain pair. The tolerance grows with the ship's speed, because in SAR images a moving ship appears shifted along the satellite track (Doppler effect: at most about 70 s × speed for Sentinel-1).

| Status | Meaning |
|---|---|
| `abbinata` | matched: one compatible AIS ship, or the best one is clearly closer than the others |
| `ambigua` | ambiguous: matched to the best ship, but another one is almost as compatible |
| `contesa` | contested: the compatible ships are already matched to better detections (often a duplicate SAR detection) |
| `senza_ais` | no AIS: no compatible AIS ship, a candidate dark vessel |

`senza_ais` is not proof: the ship may not be required to carry AIS, it may be out of coverage, or the detection may be a false positive. `navi_ais_vicine` counts the AIS ships within 20 km. Every threshold is a command-line option (`--help`).

## 3. Test without SAR

```bash
python3 matching/prova_sintetica.py --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz
```

Simulates a satellite pass over real AIS traffic: every ship becomes a detection with a position error and a Doppler shift, AIS is removed from 10% of the ships, and false detections are added. It measures how many ships are matched correctly, matched wrongly or missed. The result is optimistic (the simulated SAR sees every ship); the script is meant to check the software and to choose the thresholds.

## 4. Model anomalies for matched detections

```bash
venv/bin/python matching/anomalie_rilevamenti.py \
    --abbinamenti matching/risultati/20250701/abbinamenti.csv \
    --ais dataset_dnmk/ais_abbinamento/aisdk-2025-07-01.csv.gz \
    --uscita matching/risultati/20250701
```

For each `abbinata` detection (`--stati abbinata ambigua` also includes the ambiguous ones), the script takes the ship's AIS track from 3 hours before to 3 hours after the satellite pass and prepares it like the training data (SOG 0–50 knots, valid COG, downsampling to 30 s and then to 300 s; impossible jumps are left for the detector to flag). It then passes the track to the model. About 5 seconds per track on CPU.

Outputs: `tracce_300s.csv`, `anomalie_punti.csv` (model results position by position) and `anomalie_rilevamenti.csv`, which is `abbinamenti.csv` with these extra columns:

| Column | Meaning |
|---|---|
| `esito_marcs` | `valutata` (evaluated), `non_valutata` (ship moored for the whole track) or `traccia_corta` (track too short) |
| `anomalie_traccia`, `anomalie_vicino_passaggio` | anomalous positions in the whole track and within 1 h of the satellite pass |
| `fuori_rotta`, `salti_impossibili`, `buchi_segnale` | the model's anomaly types: off route, impossible jumps, signal gaps |
| `punteggio_meno_soglia_min` | the strangest position: score minus threshold (negative = below the threshold) |
| `buco_ais_al_passaggio_min` | minutes between the two AIS messages around the satellite pass |

## 5. Model predictions for the demo

```bash
venv/bin/python matching/previsioni_rilevamenti.py \
    --tracce matching/risultati/20250701/tracce_300s.csv \
    --uscita matching/risultati/20250701/previsioni_marcs.json
```

The same tracks as in step 4 go through the model as in the viewer (`visore/crea_visore.py`): from every other position, the prediction for the next 2 hours (central trajectory, 6 trajectories of the fan, errors at 30 min / 1 h / 2 h against the "keep going straight" rule). On the 10 longest tracks of moving ships (`--test N` changes the number), it adds the viewer's test anomalies: 3 km jump, false speed, slow circles, 90° turn. About 5 seconds per track on CPU.

The output uses the viewer format, with `detect_id` in every track. The demo uses it like this:

```bash
python demo_ui/prepara_dati_demo.py \
    --abbinamenti matching/risultati/20250701/anomalie_rilevamenti.csv \
    --anomalie-punti matching/risultati/20250701/anomalie_punti.csv \
    --previsioni matching/risultati/20250701/previsioni_marcs.json \
    --infrastrutture stable_infrastructure.csv \
    --out demo_ui/data/demo_bundle.json
```

## Tests

```bash
python3 -m unittest discover -s test -p test_abbinamento.py -v
```
