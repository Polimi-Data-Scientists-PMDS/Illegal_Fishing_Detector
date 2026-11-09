# Esperimenti

Gli script delle prove e i loro risultati, tenuti nel branch per poter rifare ogni prova e tornare indietro. I risultati e le decisioni sono spiegati in `RESOCONTO_LAVORO_AUTONOMO.md` (alla radice del repo): ogni sezione dice quale script ha usato.

- `storico_8_9_novembre/`: gli esperimenti della notte dell'8–9 novembre 2026 (v2–v9c, orizzonte, buchi nel segnale, bivi), cioè la copia dello scratchpad di quella sessione. Contiene anche le copie dei file del repo fatte prima di ogni modifica (`*_prima_*`) e la proposta applicata il 9 novembre (`proposta_repo/`). Il suo `LEGGIMI.md` dice cosa c'è. Non c'è il codice di GeoTrackNet usato per il confronto (codice di altri).
- `campi_grezzi.py`: legge un file giornaliero grezzo della DMA e dice quali colonne ci sono e quanto sono piene (§10.14). Risultati in `risultati/campi_2025-01-22.json` e `risultati/navi_2025-01-22.csv`.
- `colonne_extra.py`: scarica i 66 giorni dei 6 blocchi e attacca ai nostri punti a 300 s stato di navigazione, ROT, prua, pescaggio e destinazione, più una tabella per nave (tipo, classe, lunghezza, larghezza). Scrive in `dataset_dnmk/dataset_pulito/300s_extra/`, fuori da git.
- `sequenze_mmsi.py`: rifà le sequenze della v3 con la funzione del training e registra MMSI e ora di ogni punto; controlla che siano identiche a quelle salvate.
- `sequenze_extra.py`: attacca alle sequenze della v3 (stesso ordine) le colonne in più: tipo, categoria, classe, lunghezza e larghezza della nave; stato, ROT, prua, pescaggio e destinazione di ogni punto.
- `bivi_campi.py`: misura dei bivi (§10.13) con tipo, destinazione, ROT, prua, stato, lunghezza e pescaggio come chiavi per scegliere il ramo.
- `tabella_per_tipo.py`: tabella corrente separata per gruppo di navi contro quella unica della v9c, come previsione senza rete.
- `falsi_per_tipo.py`: falsi allarmi e anomalie perse del rilevatore della v9c 36 per tipo e lunghezza di nave.
- `errori_per_tipo.py`: errori di previsione di un modello (v9c o v10) e della regola "va dritta" per tipo e lunghezza di nave.
- `soglie_per_tipo.py`: soglia dell'orizzonte separata per gruppo di navi, contro la soglia unica (§10.18; nessun guadagno).
- `esperimento_v10.py`: v10 = v9c 36 con tipo e lunghezza della nave in ingresso e tabella corrente per gruppo di navi (§10.20). `--fumo` fa i controlli di avvio, `--completo` il training.
- `rilevatore_v10.py`: il rilevamento della v10 fatto come quello della v9c 36 (`storico_8_9_novembre/rilevatore_fuso.py`), poi si legge con `falsi_per_tipo.py --dati ... --modello ...`.

Gli script si lanciano dalla radice del repo con `~/codici/venv_marcs/bin/python esperimenti/<script>.py`. Quelli dello storico si lanciano dalla loro cartella.

I modelli (cartelle `training/checkpoints/300s_*` e `30s_*_v*`) sono in git solo con i file piccoli: configurazione, statistiche, tabella corrente, pesi migliori (`weights/weights_best.weights.h5`) e andamento del training. Le sequenze e i pesi di ogni epoca restano fuori (vedi `.gitignore`).
