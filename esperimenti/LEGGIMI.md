# Esperimenti

Gli script delle prove e i loro risultati, tenuti nel branch per poter rifare ogni prova e tornare indietro. I risultati e le decisioni sono spiegati in `RESOCONTO_LAVORO_AUTONOMO.md` (alla radice del repo): ogni sezione dice quale script ha usato.

- `storico_8_9_novembre/`: gli esperimenti della notte dell'8–9 novembre 2026 (v2–v9c, orizzonte, buchi nel segnale, bivi), cioè la copia dello scratchpad di quella sessione. Contiene anche le copie dei file del repo fatte prima di ogni modifica (`*_prima_*`) e la proposta applicata il 9 novembre (`proposta_repo/`). Il suo `LEGGIMI.md` dice cosa c'è. Non c'è il codice di GeoTrackNet usato per il confronto (codice di altri).
- `campi_grezzi.py`: legge un file giornaliero grezzo della DMA e dice quali colonne ci sono e quanto sono piene (§10.14). Risultati in `risultati/campi_2025-01-22.json` e `risultati/navi_2025-01-22.csv`.
- `colonne_extra.py`: scarica i 66 giorni dei 6 blocchi e attacca ai nostri punti a 300 s stato di navigazione, ROT, prua, pescaggio e destinazione, più una tabella per nave (tipo, classe, lunghezza, larghezza). Scrive in `dataset_dnmk/dataset_pulito/300s_extra/`, fuori da git.
- `sequenze_mmsi.py`: rifà le sequenze della v3 con la funzione del training e registra MMSI e ora di ogni punto; controlla che siano identiche a quelle salvate.

Gli script si lanciano dalla radice del repo con `~/codici/venv_marcs/bin/python esperimenti/<script>.py`. Quelli dello storico si lanciano dalla loro cartella.

I modelli (cartelle `training/checkpoints/300s_*` e `30s_*_v*`) sono in git solo con i file piccoli: configurazione, statistiche, tabella corrente, pesi migliori (`weights/weights_best.weights.h5`) e andamento del training. Le sequenze e i pesi di ogni epoca restano fuori (vedi `.gitignore`).
