# Demo UI Unificata — SAR Sentinel-1 × AIS Matching × MARCS

Interfaccia web **100% statica** per la presentazione del 2 dicembre 2026: mostra su un'unica mappa i rilevamenti SAR (con filtro **Infrastrutture fisse vs Navi**), lo **spostamento Doppler SAR↔AIS**, le candidate **Dark Vessels (`senza_ais`)** e, cliccando su una nave abbinata, l'analisi comportamentale **MARCS VRNN** (traccia, ventaglio di previsione, test anomalie e grafici ELBO/orizzonte/errore).

## Perché è statica (zero backend live)
- **Deploy immediato su Cloudflare Pages** (imposta *Build output directory* = `demo_ui`, nessun comando di build necessario) o GitHub Pages.
- **Zero carico sul server Oracle** durante la presentazione e zero rischi di crash dal vivo.
- **Funziona anche in locale** (sia con `python -m http.server` sia con doppio clic su `demo_ui/index.html` grazie al fallback `data/demo_bundle.js`).
- **Importazione CSV nel browser:** dal pulsante **↑ Carica CSV** chiunque nel team può trascinare gli export di `matching/` (`abbinamenti.csv` / `anomalie_rilevamenti.csv`, `anomalie_punti.csv`) e PostGIS (`stable_infrastructure.csv`) per visualizzarli subito ed esportare il nuovo `demo_bundle.json`.

## Preparare il bundle dati da terminale

Richiede solo Python 3.10+ (nessuna dipendenza esterna).

### 1. Modalità demo (20 tracce reali MARCS + scena SAR Danimarca)
```bash
python demo_ui/prepara_dati_demo.py \
    --demo-da-visore visore/visore_inferenza.html \
    --out demo_ui/data/demo_bundle.json
```

### 2. Con i dati reali di Oracle PostGIS + `matching/` (Pietro & Tito)
Esporta da PostGIS:
```sql
\copy (SELECT infra_id, region, n_windows, ST_X(geom) AS lon, ST_Y(geom) AS lat FROM stable_infrastructure WHERE region = 'denmark') TO 'stable_infrastructure.csv' CSV HEADER;
```
Poi genera il bundle definitivo per la demo:
```bash
python demo_ui/prepara_dati_demo.py \
    --abbinamenti matching/risultati/20250701/anomalie_rilevamenti.csv \
    --anomalie-punti matching/risultati/20250701/anomalie_punti.csv \
    --previsioni matching/risultati/20250701/previsioni_marcs.json \
    --infrastrutture stable_infrastructure.csv \
    --out demo_ui/data/demo_bundle.json
```
`previsioni_marcs.json` si crea con `matching/previsioni_rilevamenti.py` (vedi `matching/README.md`, punto 5): porta le previsioni VRNN vere sulle navi abbinate, così la riproduzione MARCS e le anomalie di prova del tour funzionano sui dati reali.

## Anteprima in locale
```bash
python -m http.server 8766 --directory demo_ui
```
Apri `http://127.0.0.1:8766/`.
