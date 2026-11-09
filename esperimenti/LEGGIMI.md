# Esperimenti (archivio)

Gli script delle prove dell'8 e del 9 novembre 2026 e i loro risultati, tenuti per poter rifare ogni numero del resoconto (`RESOCONTO_LAVORO_AUTONOMO.md` alla radice del repo: ogni sezione dice quale script ha usato). **Non fanno parte della pipeline.** Il codice da usare è un altro:

- training e inferenza: `training/solo_training_locale/`, con una variante da terminale per ogni versione del modello (`--variante v3 ... v10c`, documentazione §6.3);
- misure dei modelli: `valutazione/`;
- dati: `dataset_dnmk/locale/`.

## Scritti per il codice di prima

Questi script importano le copie degli esperimenti (`storico_8_9_novembre/`) o il `train_in_locale.py` com'era prima della divisione del training per argomento (commit `44d0752`). Per rifarli com'erano si usa il commit `95856d0`, l'ultimo prima della divisione, in una cartella a parte:

```bash
git worktree add ../marcs_95856d0 95856d0
```

Nella cartella nuova ci sono solo i file in git. Mancano i dati (`dataset_dnmk/dataset_pulito/`) e le sequenze e i pesi delle epoche dei modelli (`training/checkpoints/*/sequences*.npz`, `weights_epochNNN`), che vanno collegati dalla cartella principale, per esempio con `ln -s`. Gli script si lanciano dalla radice con `~/codici/venv_marcs/bin/python esperimenti/<script>.py`; quelli dello storico dalla loro cartella. Finito, si toglie la cartella con `git worktree remove ../marcs_95856d0`.

## Spostati o sostituiti (9 novembre sera)

| Prima, in `esperimenti/` | Ora |
|---|---|
| `colonne_extra.py`, `sequenze_mmsi.py`, `sequenze_extra.py` (colonne AIS in più delle sequenze della v3) | `dataset_dnmk/locale/`, stessi nomi. `sequenze_mmsi.py` corretto per il codice diviso: registra gli MMSI dentro `dati.py` |
| `esperimento_v10.py`, `esperimento_v10_verso_unica.py` (v10, v10b, v10c) | `training/solo_training_locale/train_in_locale.py --variante v10 / v10b / v10c` |
| `rilevatore_v10.py` + `falsi_per_tipo.py` (rilevamento per tipo di nave) e il confronto appaiato con McNemar del §10.20 | `valutazione/rilevamento_per_tipo.py`: dai punteggi vecchi rifà le stesse tabelle e lo stesso confronto |
| `errori_per_tipo.py` (errori di previsione per tipo di nave) | `valutazione/errori_per_tipo.py`: stessi numeri, controllato su v9c 36 e v10c |
| `soglie_per_tipo.py` (soglia dell'orizzonte per gruppo di navi, nessun guadagno, §10.18) | solo nel commit `95856d0`: usava `falsi_per_tipo.py` |

## Cosa resta qui

- `storico_8_9_novembre/`: gli esperimenti della notte dell'8–9 novembre (v2–v9c, orizzonte, buchi nel segnale, bivi), cioè la copia dello scratchpad di quella sessione. Contiene anche le copie dei file del repo fatte prima di ogni modifica (`*_prima_*`) e la proposta applicata il 9 novembre (`proposta_repo/`). Il suo `LEGGIMI.md` dice cosa c'è. Non c'è il codice di GeoTrackNet usato per il confronto (codice di altri).
- `campi_grezzi.py`: legge un file giornaliero grezzo della DMA e dice quali colonne ci sono e quanto sono piene (§10.14).
- `bivi_campi.py`: misura dei bivi (§10.13) con tipo, destinazione, ROT, prua, stato, lunghezza e pescaggio come chiavi per scegliere il ramo (§10.16).
- `tabella_per_tipo.py`: tabella corrente separata per gruppo di navi contro quella unica della v9c, come previsione senza rete (§10.17).
- `tabella_verso_unica.py`: la tabella per gruppo "tirata verso la tabella unica" nelle caselle con poche navi, senza rete (§10.20; da qui l'opzione `--verso-unica` della v10c).
- `risultati/`: i json e i csv delle prove, citati dal resoconto. I risultati nuovi delle misure vanno in `valutazione/risultati/300s/`.

I modelli (cartelle `training/checkpoints/300s_*` e `30s_*_v*`) sono in git solo con i file piccoli: configurazione, statistiche, tabella corrente, pesi migliori (`weights/weights_best.weights.h5`) e andamento del training. Le sequenze e i pesi di ogni epoca restano fuori (vedi `.gitignore`).
