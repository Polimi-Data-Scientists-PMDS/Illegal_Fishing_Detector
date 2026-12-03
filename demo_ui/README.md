# Demo UI: Sentinel-1 SAR × AIS matching × AIS model

A fully static web page, built for the presentation of 2 December 2026. It shows on a single map the SAR detections (with a filter for fixed structures and ships), the SAR ↔ AIS Doppler shift and the candidate dark vessels (`senza_ais`). Clicking a matched ship opens the analysis of the VRNN model: track, prediction fan, anomaly tests and charts (ELBO, score by horizon, prediction error).

## Why it is static

- **Easy to deploy** on Cloudflare Pages (set *Build output directory* to `demo_ui`, no build command needed) or GitHub Pages.
- **No load on the Oracle server** during a presentation, and nothing that can crash live.
- **Works locally**, both with `python -m http.server` and with a double click on `demo_ui/index.html`, thanks to the `data/demo_bundle.js` fallback.
- **CSV import in the browser.** With the **↑ Carica CSV** button, anyone on the team can drop the exports of `matching/` (`abbinamenti.csv` / `anomalie_rilevamenti.csv`, `anomalie_punti.csv`) and PostGIS (`stable_infrastructure.csv`) to see them right away and export a new `demo_bundle.json`.

The map (Leaflet and the map tiles) is loaded online, so the page needs an internet connection.

## Building the data bundle from the terminal

Requires only Python 3.10+ (no external dependencies). The script writes both `demo_bundle.json` (for a web server) and `demo_bundle.js` (for opening the page with a double click).

### 1. Demo mode (20 real AIS tracks + a Danish SAR scene)

```bash
python demo_ui/prepara_dati_demo.py \
    --demo-da-visore visore/visore_inferenza.html \
    --out demo_ui/data/demo_bundle.json
```

### 2. With real data from Oracle PostGIS and `matching/`

Export the fixed structures from PostGIS:

```sql
\copy (SELECT infra_id, region, n_windows, ST_X(geom) AS lon, ST_Y(geom) AS lat FROM stable_infrastructure WHERE region = 'denmark') TO 'stable_infrastructure.csv' CSV HEADER;
```

Then build the bundle for the demo:

```bash
python demo_ui/prepara_dati_demo.py \
    --abbinamenti matching/risultati/20250701/anomalie_rilevamenti.csv \
    --anomalie-punti matching/risultati/20250701/anomalie_punti.csv \
    --previsioni matching/risultati/20250701/previsioni_marcs.json \
    --infrastrutture stable_infrastructure.csv \
    --out demo_ui/data/demo_bundle.json
```

`previsioni_marcs.json` is created by `matching/previsioni_rilevamenti.py` (see [matching/README.md](../matching/README.md), step 5). It brings the real VRNN predictions onto the matched ships, so that the model replay and the test anomalies of the guided tour run on real data.

## Local preview

```bash
python -m http.server 8766 --directory demo_ui
```

Then open `http://127.0.0.1:8766/`.
