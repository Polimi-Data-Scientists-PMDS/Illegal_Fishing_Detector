# Resoconto del lavoro fatto da solo (8–10 novembre 2026)

Ramo `guglielmo`: tutto è nei commit del branch, non mandati su GitHub. Niente scritto in iCloud. I file AIS grezzi sono stati scaricati il 9 novembre con l'ok dell'utente (§10.14–10.15). La v3 non è stata toccata: i modelli nuovi stanno in `training/checkpoints/300s_v4`, `300s_v5`, `30s_campione6_v5`, `300s_v6`, `300s_v9c`, e la stessa allenata più a lungo: `300s_v9c_lungo` (24 epoche), `300s_v9c_36` (36 epoche, la migliore), `300s_v9c_48` (48 epoche: ELBO un po' migliore, rilevamento non migliore, §10.11), `300s_v9c_60` (continuazione fermata all'epoca 50). Poi le v10 con il tipo di nave (`300s_v10`, `300s_v10b`, `300s_v10c`, §10.20) e la v9c allenata da zero con lo script ufficiale (`300s_v9c_zero` e la sua continuazione `300s_v9c_zero_lungo`, §10.22).

## In breve: 9 e 10 novembre (§10.13–10.22)

- **Bivi**, cioè i punti dove le navi si dividono in due vie: sono l'8% dei gruppi e fanno l'11% dell'errore a 1 ora. Lì la via di mezzo sbaglia più che scegliere un ramo, ma quello che separa i rami non sta nella traccia della nave (§10.13). Anche tipo di nave e destinazione aiutano poco: ramo indovinato 78–79% contro 75% del ramo più comune, errore medio −1,3% (§10.16).
- **File AIS grezzi scaricati** con l'ok dell'utente: prima un giorno (§10.14), poi tutti i 66 (§10.15). Ora ogni sequenza ha MMSI, tipo e lunghezza della nave, e ogni punto stato di navigazione, ROT, prua, pescaggio e destinazione (240 MB in `dataset_dnmk/dataset_pulito/300s_extra/`, fuori da git). Lo stato "in pesca" da solo non basta: meno della metà dei pescherecci lo usa.
- **La v9c 36 per tipo di nave** (§10.18–10.19): su merci e cisterne prende quasi tutto con pochi falsi allarmi. Sui pescherecci prende i salti (94%) ma solo il 16% delle virate, perché per loro girare è normale. Passeggeri e servizio hanno più falsi allarmi. Sulla pesca la previsione a 30 minuti è appena peggio di "va dritta".
- **Il tipo di nave dentro il modello (v10, v10b, v10c):** sul totale la v10c rileva un po' di più, ma sulla pesca prende meno salti (90,4% contro 93,6%; 24 sequenze prese solo dalla v9c 36, 4 solo dalla v10c). Resta la v9c (§10.17, §10.20).
- **Il codice del training diviso per argomento** in `training/solo_training_locale/` (§10.21): ogni versione è una variante da terminale (`--variante v3 ... v10c`) e ogni modello si rifà con un comando; il notebook Colab si genera dai file. La valutazione per tipo di nave è in `valutazione/`, le colonne AIS in `dataset_dnmk/locale/`, e `esperimenti/` resta come archivio.
- **La v9c allenata da zero con lo script ufficiale** (§10.22): a 60 epoche ha l'ELBO migliore della v9c 36 e la stessa previsione, ma prende meno salti (87% contro 91%; pesca 88% contro 94%). Continuata fino a 100 epoche, con il learning rate che scende, sul totale arriva quasi alla v9c 36 (salti 90,3% contro 90,8%, previsione un po' migliore). Sulla pesca resta sotto: giri lenti 48,7% contro 53,0%, salti 90,8% contro 93,7%. Un ELBO migliore non vuol dire un rilevamento migliore: resta la v9c 36.

## In breve: la notte dell'8–9 novembre (§10)

- **Trovato perché il modello non imparava le curve**, e corretto. Dove una nave girerà non si capisce dal suo movimento recente, ma da dove si trova e da dove arriva: le navi girano negli stessi posti. Una tabella contata dai dati di training, cioè "in questa casella di 2 km, le navi dirette di qua girano in media di tanto", senza nessuna rete prevede a 1 ora il 32% meglio di "va dritta" (§10.8).
- **Nuovo modello v9c:** la v5 che parte da questa tabella invece che da "va dritta", e che decide da sola quanto fidarsi della tabella punto per punto (§10.9). Dopo il fine-tuning (dalla v5, stessa ricetta della v6), allenata fino a 36 epoche (`300s_v9c_36`):
  - previsione a 1 ora 1.457 m contro 2.194 della v5 e 2.282 di "va dritta" (−36%); a 30 minuti 521 m contro 616 (−15%);
  - ELBO migliore di tutti (−18,073 contro −17,867 della v5);
  - rilevamento, già con il rilevamento di oggi (media di 4 campioni): salti 91%, giri lenti 57%, virate di 90° 58% (v5 87%, 52%, 39%); falsi allarmi 3,6% sulle navi in movimento (v5 3,2%) e 0,8% sulle lente (v5 1,3%).
- **Obiettivo "decente":** raggiunto per la previsione (−15% a 30 minuti e −36% a 1 ora rispetto a "va dritta"). Per il rilevamento raggiunto con la v9c a 36 epoche e due regole nuove sopra i punteggi (§10.11):
  - l'orizzonte conta solo le navi che si muovono (almeno 2 nodi alla partenza): giri lenti 68% e virate 67% (v5 60% e 56%). La regola è stata fissata su due campioni e confermata su due nuovi;
  - i punti dopo un buco di più di 15 minuti nel segnale contati a parte come "buco nel segnale": i falsi allarmi in movimento scendono dal 4,3% al 3,0% (obiettivo ≤ 4%). Questa seconda regola è una scelta da fare insieme; senza, con una soglia più severa si arriva a giri 64% e virate 63% con falsi 3,9% in media (3,6–4,3% secondo il campione).
  - Le virate perse sono quasi tutte di navi lente (sotto 7 nodi se ne trova il 10%, sopra 10 nodi il 90%): per un peschereccio girare di 90° è normale.
- **"Fermi fuori"** (già nel codice del repository con i test): i punti sotto 1 nodo non contano per l'a contrario. I falsi allarmi sulle navi lente scendono dal 6–7% al 2–3% senza perdere anomalie (§10.4).
- **Provato e scartato:** la mappa delle rotte come ingresso della rete (v7, §10.7); la regola "curva costante" (§10.2); la perdita su più passi da sola (v6: poco guadagno, §10.10); un ventaglio delle traiettorie più largo nel punteggio a orizzonte (§10.5, §10.10).
- **Allenarla ancora non aiuta il rilevamento:** la v9c a 48 epoche ha l'ELBO un po' migliore, ma trova gli stessi giri e virate e un po' meno salti (89% contro 91%). Resta la 36 (§10.11).
- **Proposta applicata al repository il 9 novembre mattina, con 16 traiettorie** (§10.12): v9c, orizzonte con il cancello, buchi a parte, valutazione, documentazione, notebook e 17 test nuovi in `test/test_v9c_orizzonte.py`. Passano tutti i 90 test, e la valutazione lanciata dal repo dà gli stessi numeri degli esperimenti. Tutto è nei commit del branch `guglielmo`: `09d7478` (v2–v5, com'era prima della proposta), `5ab65b3` (v9c, orizzonte, buchi) e quello di questo resoconto. Copia di sicurezza degli script degli esperimenti in `~/codici/MARCS_lavoro_autonomo_scratchpad/`.
- **Non fatto, serve il tuo ok:** il download dei file AIS grezzi per le colonne in più (stato di navigazione "in pesca", ROT, tipo di nave, §10.1).

## In breve: la sera dell'8 novembre

- **Giri in tondo persi con la finestra scorrevole: risolto.** Le soglie venivano da troppi pochi punti. Ora vengono da tutti i punti di validazione con almeno 16 punti di storia: i giri lenti trovati tornano da circa un terzo a circa due terzi.
- **Traiettorie: trovato perché il modello sembrava sbagliare più della regola "va dritta".** Sul punto dopo la regola usava l'ora vera del ping successivo, il modello no: senza l'ora vera la regola sbaglia 78 m, più del modello (70 m). Sui passi lunghi invece resta un difetto vero: sulle navi che vanno dritte la previsione rallenta, e dopo 4 ore ha fatto solo il 77% della strada vera.
- **Salti di 3 km: provati sei punteggi diversi, nessuno risolve** senza far salire troppo i falsi allarmi.
- **Modello v4 "base dritta":** il modello parte dalla regola "va dritta" e impara solo la correzione. Previsioni come la v3, ma rilevamento molto più sensibile alle cose brusche: salti trovati 78% (v3 49%), deviazioni di 90° 39% (v3 14%), stessi falsi allarmi (§4).
- **Modello v5:** come la v4, ma la base usa l'ora vera del ping nuovo. Salti trovati 86%; prima volta che dopo 3 ore il modello batte "va dritta" (a 4 h 22 km contro 23); fino a 2 ore resta dietro sulle navi dritte (§5). È la base dei modelli della notte.
- **Esperimento a 30 s:** v5 su circa 1 nave su 6 con punti ogni 30 s, confrontata con il 300 s sulle stesse navi e agli stessi minuti. Trova meglio salti e velocità (96% e 99% contro 88% e 89%), ma molto peggio giri lenti e virate (27% e 12% contro 53% e 39%), con il doppio dei falsi allarmi e 10 volte il calcolo. Conviene restare a 300 s (§6).

## 1. Giri in tondo persi con la finestra scorrevole

**Il problema.** Con le finestre consecutive i giri lenti si trovavano nel 62–65% dei casi, con la finestra scorrevole solo nel 32–36%.

**La causa.** Le soglie per la finestra scorrevole si calcolavano solo sull'ultimo punto di ogni finestra piena di validazione. Così si avevano 66.000 punti, che bastavano per dare una soglia propria a sole 318 celle. Il 75% dei punti dei giri cadeva quindi in celle senza soglia propria e usava la soglia globale (4,2), molto più bassa di quelle delle celle (mediana 8,1).

Esempio: in una cella vicino a un porto la soglia propria sarebbe 8. Se la cella non ha abbastanza punti si usa 4,2, e un giro in tondo con punteggio 6 non è più sospetto.

**Il modello non c'entra.** Il calo di punteggio durante i giri è lo stesso nei due modi (circa 13 punti): mescolando punteggi e soglie dei due modi, quello che conta sono le soglie.

| punteggi × soglie | giri trovati (anomalia al punto 32 / 48) |
|---|---|
| consecutive × consecutive | 62% / 65% |
| consecutive × scorrevoli | 22% / 31% |
| scorrevoli × consecutive | 69% / 66% |
| scorrevoli × scorrevoli | 36% / 32% |

**Le prove.** Soglie dai punti con almeno N punti di storia (sono punti con una storia simile a quella dei punti giudicati dalla finestra scorrevole), con i punteggi scorrevoli della v3:

| soglie | punti | celle | falsi allarmi (tratti di 8 h) | salto 32/48 | giri 32/48 | deviazione 32/48 |
|---|---|---|---|---|---|---|
| prima (ultimo punto) | 66 mila | 318 | 9,3% | 35/39 | 36/32 | 21/19 |
| storia ≥ 8 | 1,63 mln | 2.546 | 11,3% | 41/47 | 68/66 | 28/23 |
| **storia ≥ 16 (scelta)** | 1,08 mln | 2.104 | 11,0% | 42/47 | 65/64 | 28/24 |
| storia ≥ 24 | 535 mila | 1.577 | 11,7% | 41/43 | 60/58 | 26/23 |
| per confronto: finestre consecutive | – | – | 9,3% | 5/44 | 62/65 | 5/22 |

La velocità incoerente si trova sempre al 100%. Con storia ≥ 16 solo il 22,5% dei punti dei giri usa la soglia globale (prima il 75%). Ho scelto 16 perché ha meno falsi allarmi di 8 e 24 e quasi gli stessi giri di 8.

**Cosa è cambiato nel codice.**
- `inferenza_locale.py`: costante nuova `STORIA_MIN_SOGLIE = 16`. `soglie_da_validazione(..., scorrevole=True)` usa tutti i punti validi con almeno 16 punti di storia, anche delle finestre non piene. Salva il campo `storia_min` nelle soglie.
- Notebook: ricalcola `soglie.json` anche se `storia_min` non torna, così non riusa soglie vecchie fatte con l'altro metodo.
- Test: il test delle soglie controlla i punti nuovi; `STORIA_MIN_SOGLIE` è fra le costanti che devono essere uguali fra script e notebook.
- Documentazione (§14) e testo del notebook aggiornati. Corretto anche il costo della finestra scorrevole: non 32 volte ma circa 10 (le finestre vanno a lotti).

**Verifica ufficiale** con il codice nuovo (`valutazione/confronto_finestre.py`, v3, risultati in `valutazione/risultati/300s/confronto_finestre.json`). Torna con la prova: le piccole differenze vengono dalle estrazioni a caso del modello.

| prova | consecutive | scorrevole (soglie nuove) |
|---|---|---|
| falsi allarmi (tratti di 8 h) | 9,3% | 10,7% |
| salto al punto 32 / 48 | 5,0% / 44,7% | 44,7% / 48,7% |
| velocità incoerente | 100% / 100% | 100% / 100% |
| giri lenti | 62,0% / 64,7% | 65,3% / 64,0% |
| deviazione 90° | 5,0% / 22,7% | 28,3% / 24,3% |

Con la finestra scorrevole niente è peggio delle finestre consecutive, e le anomalie che cominciano sul taglio fra due finestre (punto 32) non arrivano più in ritardo. Il prezzo è 1,4 punti di falsi allarmi in più.

## 2. Traiettorie: perché il modello sbaglia più della regola "va dritta"

Misurato su 3.000 tratti di 96 punti di navi in navigazione (20 punti di storia, poi 76 passi di previsione = circa 6 h 40).

| passi | tempo | errore mediano modello / regola (km) | p90 modello / regola (km) | casi in cui il modello vince |
|---|---|---|---|---|
| 1 | 5 min | 0,07 / 0,03 | – | 24% |
| 6 | 30 min | 0,83 / 0,53 | 4,3 / 4,5 | 38% |
| 12 | 1 h | 2,95 / 1,90 | 10,9 / 11,9 | 42% |
| 24 | 2 h | 9,3 / 6,8 | 25 / 30 | 44% |
| 48 | 4 h | 26,1 / 23,4 | 59 / 73 | 50% |
| 76 | 6 h 40 | 48,4 / 46,7 | 96 / 129 | 55% |

- Il modello non crolla oltre i 32 punti del training. Nei casi peggiori (p90) sbaglia meno della regola, perché la regola va dritta anche quando la nave gira.
- Se la nave tiene la rotta vince la regola (a 1 h: 0,85 km contro 1,89). Se la nave cambia rotta di più di 45° vince il modello (a 1 h: 6,8 km contro 9,2).
- **Perché perde sulle navi dritte.** La previsione è la media di 16 traiettorie estratte a caso. Le traiettorie si allargano a ventaglio e la loro media rallenta: la velocità prevista mediana scende da 9,8 a 0,94 nodi dopo 76 passi. Dopo 4 ore, su una nave dritta, la previsione ha fatto solo il 77% della strada (18 km indietro).
- Prendere la traiettoria "più probabile" (latente uguale alla media) non rallenta più (a 4 ore resta indietro di 1,1 km), ma sbaglia di più la direzione (6,8 km di lato contro 4,1 della regola).
- Sul punto dopo il modello sembra sbagliare più della regola (mediana 70 m contro 30 m), e ogni passo aggiunge il suo errore.

**Il confronto sul punto dopo non era alla pari.** La regola usa l'ora vera del ping dopo, il modello invece deve indovinarla. I ping non arrivano ogni 300 s esatti: l'intervallo mediano è 318 s e solo il 23,8% degli intervalli è di 300 s (±1 s). Da un intervallo al successivo l'intervallo cambia di 10 s a metà dei casi e di 39 s o più nel 10% dei casi. La regola "va dritta" sul punto dopo sbaglia:

| la regola usa | errore mediano sul punto dopo |
|---|---|
| l'ora vera del ping dopo (come finora) | 30 m |
| l'intervallo del ping prima | 78 m |
| 300 s fissi | 82 m |

Esempio: una nave a 10 nodi fa 5 m al secondo. Sbagliare l'intervallo di 10 s vuol dire sbagliare la posizione di 50 m.

Senza l'ora vera, quindi, la regola sbaglia più del modello (78 m contro 70). Sul passo singolo la differenza veniva quasi tutta dal tempo e non dalla posizione. Sui passi lunghi resta vero che la media delle 16 traiettorie rallenta sulle navi dritte.

Da qui l'idea della v4 (punto 4) e della v5 (punto 5).

## 3. Salti di 3 km: altri punteggi

Oggi il punteggio è l'ELBO (quanto il modello si aspettava il punto, meno quanto ha dovuto "cambiare idea" per spiegarlo). Ho provato come "punto estremo" altri sei punteggi: solo la parte di ricostruzione, solo il cambio di idea (KL), la previsione prima di vedere il punto, solo la posizione, ricostruzione meno 2 o 4 volte il KL.

- Il migliore per i salti è il KL: aggiunto al rilevamento di oggi porta i salti trovati dal 48,6% al 56,4%. Però le deviazioni di 90° trovate salgono dal 13,6% al 29,6% e i falsi allarmi sulle sequenze normali dal 3,2% al 4,9%. Sul salto il KL della v3 è circa 6 contro circa 0,7 di solito, ma anche fra i punti normali ci sono molti valori alti.
- Gli altri punteggi fanno peggio.

Conclusione: con la v3 i salti non si sistemano cambiando solo l'inferenza.

## 4. Modello v4 "base dritta"

**L'idea.** Oggi la rete deve imparare da zero anche la cosa più semplice: "se vado a 10 nodi verso est, fra 5 minuti sarò 1,5 km più a est". Nella v4 la media prevista parte dalla regola "va dritta" (stessa velocità e rotta del punto prima) e la rete impara solo la correzione. È una scorciatoia (in gergo, connessione residua).

Esempio: punto prima a 10 nodi con rotta 90° e 300 s di intervallo. La base dice dN = 0 m, dE = 1.543 m, SOG 10, rotta 90°, intervallo 300 s, posizione spostata di 1.543 m a est. La rete aggiunge solo quanto la nave si discosta da questo.

**Come è fatto.**
- `train_in_locale.py`: opzione `base_generativa` nella configurazione. `None` (v1–v3) lascia tutto com'era; `"dritta"` attiva la base (`VRNNCell.media_base`). Le statistiche di normalizzazione che servono alla base finiscono in `config.json`, così il modello si ricarica da solo.
- `inferenza_locale.py`: punteggi e proiezioni passano la base al generativo (per v1–v3 la base è `None` e non cambia niente).
- 5 test nuovi (`TestBaseDritta`): modelli vecchi uguali, base che va dritta, la rete aggiunge la correzione, salva-ricarica-inferenza, errori chiari.
- Training: stessi dati, statistiche, iperparametri e seme della v3; unica differenza la base. Prova veloce prima del training (1.500 passi ciascuno): loss di validazione −2,26 con la base contro +1,14 senza.

**Risultati** (pesi migliori, epoca 31; il training è stato fermato lì per lasciare memoria alla v5, vedi §10). Validazione −17,01 contro −15,77 della v3.

Previsione, stessi 3.000 tratti del punto 2 (errore mediano in km, previsione passo per passo):

| passi | tempo | v3 | v4 | regola "va dritta" |
|---|---|---|---|---|
| 1 | 5 min | 0,07 | 0,07 | 0,03 |
| 6 | 30 min | 0,83 | 0,86 | 0,53 |
| 12 | 1 h | 2,95 | 2,90 | 1,90 |
| 24 | 2 h | 9,3 | 9,2 | 6,8 |
| 48 | 4 h | 26,1 | 28,1 | 23,4 |
| 76 | 6 h 40 | 48,4 | 54,8 | 46,7 |

- Fino a 2 ore la v4 prevede come la v3; oltre le 2 ore (fuori dalla finestra del training) un po' peggio. L'intervallo fra i ping previsto è più giusto: 331 s di mediana contro 383 della v3 (vero 311).
- Rilevamento (anomalie inserite, rilevamento di oggi, stesse sequenze per tutti): salti 77,9% (v3 48,6%), deviazioni di 90° 38,8% (v3 13,6%), giri lenti 57,1% (v3 52,1%), velocità incoerente 89,2% (v3 96,2%); falsi allarmi 3,0% sulle navi in movimento (v3 2,7%) e 2,1% sulle lente (v3 3,4%). Fonte: `valutazione/test_anomalie.py` sulle stesse sequenze per v1–v5.
- In breve: la base "va dritta" non migliora le previsioni lunghe ma rende il punteggio passo per passo molto più sensibile alle cose brusche: i salti trovati salgono di 29 punti e le deviazioni di 25, con gli stessi falsi allarmi.

## 5. Modello v5 "base dritta con l'ora vera"

**L'idea.** Quando arriva un ping, la sua ora si sa già: il modello non deve indovinarla per giudicare dove si trova la nave. Nella v5 la base "va dritta" sposta la nave per l'intervallo vero del ping nuovo, non per quello del ping prima. L'intervallo stesso il modello continua a prevederlo (con la base uguale all'intervallo del ping prima), quindi un ping in ritardo o in anticipo conta ancora nel punteggio.

Esempio: ping prima a 10 nodi verso est; il ping nuovo arriva dopo 600 s invece di 300. Per la v4 la base dice "1.543 m a est" e il punto sembra strano anche se la nave ha solo trasmesso in ritardo. Per la v5 la base dice "3.086 m a est": giudica la posizione per il tempo passato davvero, e il ritardo lo giudica a parte la previsione dell'intervallo.

Per le previsioni in avanti (senza il ping vero) la v5 prima prevede l'intervallo e poi usa quello. Se si conoscono le ore dei ping futuri (per esempio per controllare una traccia già registrata), può usare quelle.

**Come è fatto.** Stessa opzione della v4 con il valore `"dritta_tempo"`. In `train_in_locale.py` il metodo nuovo `VRNNCell.generativa` sceglie l'intervallo da dare alla base; `inferenza_locale.py` lo usa per punteggi e proiezioni. Test nuovo `test_v5_tempo_vero_del_punto_nuovo`. Tutti i 71 test passano.

**Prima prova (epoca 1 del training).** Con l'ora vera dei ping la v5 sbaglia sul punto dopo 31 m di mediana (la regola 26 m sugli stessi tratti) e vince nel 39% dei casi; la v3 sbagliava 70 m e vinceva nel 22%.

**Risultati** (pesi migliori, epoca 38 di 40). Validazione −17,87 (v4 −17,01, v3 −15,77).

Previsione, stessi 3.000 tratti (errore mediano in km). "A tempo" vuol dire con le ore vere dei ping futuri (per esempio quando si controlla una traccia già registrata):

| passi | tempo | v3 | v5 passo per passo | v5 a tempo | regola "va dritta" | v5 vince |
|---|---|---|---|---|---|---|
| 1 | 5 min | 0,07 | 0,07 | 0,03 | 0,03 | 23% |
| 6 | 30 min | 0,83 | 0,80 | 0,67 | 0,53 | 39% |
| 12 | 1 h | 2,95 | 2,58 | 2,38 | 1,90 | 43% |
| 24 | 2 h | 9,3 | 7,6 | 7,3 | 6,8 | 48% |
| 48 | 4 h | 26,1 | 22,2 | 22,2 | 23,4 | 56% |
| 76 | 6 h 40 | 48,4 | 42,1 | 43,0 | 46,7 | 59% |

- La v5 è la prima che dopo 3 ore batte la regola "va dritta" anche nella mediana (a 4 h 22,2 km contro 23,4). Fino a 2 ore resta dietro: sulle navi che tengono la rotta (a 1 h 1,40 km contro 0,85); quando la rotta cambia di più di 45° invece vince (7,1 contro 9,2).
- Sul punto dopo, con l'ora vera del ping, sbaglia come la regola (30 m). L'intervallo previsto è 322 s di mediana (vero 311).
- Rilevamento (stesse sequenze della v4): salti 86,1%, velocità incoerente 91,2%, giri lenti 51,4%, deviazioni di 90° 36,3%; falsi allarmi 3,3% sulle navi in movimento e 1,9% sulle lente. Rispetto alla v4: più salti (+8), un po' meno giri (−6).
- La v5 è la base di partenza dei modelli della notte (v6, v9c, §10).

**Sulle tracce lunghe, con il codice vero dell'inferenza** (`valutazione/confronto_finestre.py`: tratti di 8 ore, finestra scorrevole, anomalia inserita al punto 32 o 48; falsi allarmi = tratti normali di 8 ore con almeno un allarme). I numeri della v3 sono gli stessi del §1; il file `valutazione/risultati/300s/confronto_finestre.json` ora contiene v3, v4 e v5.

| finestra scorrevole | falsi (8 h) | salto 32 / 48 | velocità | giri lenti 32 / 48 | deviazione 32 / 48 |
|---|---|---|---|---|---|
| v3 | 10,7% | 44,7 / 48,7 | 100 / 100 | 65,3 / 64,0 | 28,3 / 24,0 |
| v4 | 12,0% | 72,3 / 73,0 | 99,3 / 99,0 | 72,0 / 71,3 | 66,0 / 63,0 |
| v5 | 8,3% | 93,0 / 91,0 | 99,7 / 99,7 | 60,3 / 65,0 | 63,0 / 57,7 |

Con la v5 i salti trovati quasi raddoppiano, le deviazioni più che raddoppiano e i falsi allarmi scendono; i giri lenti restano circa uguali.

**Verifica ufficiale dell'inferenza** (`valutazione/verifica_inferenza.py`, 6.357 sequenze in navigazione, 12 passi dopo 20 punti di storia, mediane). Con la traiettoria centrale (§7) la v5 è la prima a battere "va dritta" a 1 ora anche qui:

| modello | punto dopo | 1 h, media delle traiettorie | 1 h, traiettoria centrale | "va dritta" 1 h |
|---|---|---|---|---|
| v1 (epoca 40) | 971 m | 11,74 km | 11,71 km | 2,60 km |
| v3 | 80 m | 3,30 km | 2,98 km | 2,60 km |
| v4 | 79 m | 3,18 km | 2,67 km | 2,60 km |
| v5 | 44 m | 2,84 km | **2,52 km** | 2,60 km |

Sul punto dopo "va dritta" sbaglia 37 m (con l'ora vera del ping).

## 6. Esperimento a 30 s

**L'idea.** Con punti ogni 30 s il modello vede le manovre più nel dettaglio. Per fare il confronto in tempi accettabili si usa un campione di navi.

- **Campione:** circa 1 nave su 6, scelta con una funzione fissa dell'MMSI, così la stessa nave è tenuta o tolta in tutti i blocchi. Le righe tenute sono il 16–18% (per esempio 692 navi su 4.328 a marzo). Copiate così come sono dai blocchi puliti a 30 s in iCloud, senza scriverci niente; ogni file letto è stato rimesso solo in iCloud.
- **Dati:** finestre di 320 punti (2 h 40, come le 32 del 300 s): 52.160 finestre di training e 13.082 di validazione.
- **Modello:** v5, stessi iperparametri; unica differenza la lunghezza della finestra. Training in `training/checkpoints/30s_campione6_v5`.
- **Confronto alla pari:** le stesse navi (anche a 300 s si usa lo stesso campione) e gli stessi minuti (anomalia inserita dopo 80 minuti, a contrario su 2 ore, traiettorie valutate alle stesse ore dei punti a 300 s). Le anomalie inserite sono già definite a tempo (per esempio il giro lento dura 80 minuti a 3 nodi con raggio 500 m in tutte e due le cadenze).

**Prime osservazioni (modello all'epoca 3, 100 sequenze: da confermare col modello finito).**
- **Passo singolo:** con l'ora vera del ping il modello sbaglia 4,7 m sul punto dopo (30 s), la regola "va dritta" 4,3 m.
- **Previsioni lunghe instabili:** il modello rimette in ingresso le proprie previsioni, anche l'intervallo fra i ping. A 30 s per arrivare a 2 ore servono 300 passi (a 300 s 24), e un errore sull'intervallo cresce: dopo qualche decina di passi l'intervallo previsto diventa negativo o di molti minuti. Nel controllo delle traiettorie con le ore vere ora si rimette in ingresso l'intervallo vero (corretto anche per la v5 a 300 s).
- **Salti di 3 km trovati sempre (100%)**, contro circa la metà a 300 s: 3 km in 30 s sono 194 nodi, in 5 minuti 19 nodi.
- **A contrario: troppi falsi allarmi (13%).** L'a contrario tratta ogni punto come indipendente, ma a 30 s se un punto è un po' strano lo sono anche i successivi, e queste file sembrano anomalie. Facendolo lavorare su un punto ogni 10 (circa uno ogni 5 minuti, come a 300 s) i falsi allarmi scendono al 2%. Anche il punto estremo va reso 10 volte più severo (quantile 1e-4 invece di 1e-3), perché nelle stesse ore ci sono 10 volte più punti.
- **Giri lenti e deviazioni di 90° quasi mai trovati.** Nei giri lenti i punti sospetti sono il 10,2%, come nelle navi normali: in 30 s la nave fa 46 m e gira di 5°, e ogni passo preso da solo è quasi dritto. Un punteggio che guarda solo il passo dopo, a 30 s, vede bene le cose brusche e male quelle lente e regolari.

**Risultati** (modello finito: 40 epoche, migliore la 40, validazione −18,94; non si confronta con il −17,87 del 300 s, perché a 30 s ogni passo è 10 volte più corto e più facile). Tutto sulle stesse navi del campione, agli stessi minuti.

Previsione (1.500 tratti; errore mediano in metri, fra parentesi il p90):

| minuti | regola "va dritta" | v5 a 300 s | v5 a 30 s |
|---|---|---|---|
| 5 | 27 (232) | 47 (265) | 29 (231) |
| 31 | 477 (4.776) | 608 (4.016) | 570 (4.723) |
| 62 | 1.913 (12.636) | 2.236 (9.994) | 2.165 (12.666) |
| 125 | 8.173 (31.499) | 7.563 (24.063) | 8.288 (31.223) |

- A 30 s la mediana fino a 1 ora è un po' migliore del 300 s, ma i casi difficili (p90) sono molto peggiori: il modello a 30 s sbaglia di grosso quando la nave gira, come la regola. A 2 ore il 300 s è meglio. Dal quarto d'ora in poi il 300 s vince sulla regola nel 48–57% dei casi, il 30 s nel 40–43%.

Rilevamento (anomalie inserite; a 30 s l'a contrario lavora su un punto ogni 10 e il punto estremo usa il quantile 1e-4, vedi sopra):

| cadenza | rilevatore | salto | velocità | giri lenti | virata 90° | falsi in movimento | falsi lente |
|---|---|---|---|---|---|---|---|
| 300 s | oggi | 88,0 | 89,4 | 53,0 | 38,8 | 2,2 | 1,0 |
| 30 s | oggi | 95,8 | 98,6 | 27,2 | 12,3 | 4,5 | 3,6 |
| 300 s | + orizzonte 30 min (q 1e-3) | 88,4 | 89,8 | 62,4 | 55,2 | 4,6 | 1,0 |
| 30 s | + orizzonte 30 min (q 1e-3) | 96,0 | 98,7 | 27,5 | 24,5 | 7,3 | 3,6 |

- A 30 s si trovano meglio le cose brusche (salti 96% contro 88%, velocità 99% contro 89%), ma molto peggio quelle lente (giri 27% contro 53%, virate 12% contro 39%), con il doppio dei falsi allarmi. Anche il punteggio a orizzonte a 30 s aiuta poco, perché le previsioni lunghe a 30 s sono instabili (vedi sopra) e il ventaglio è largo.
- Costo: circa 10 volte il tempo di calcolo (traiettorie 98 s contro 7 s, orizzonte 571 s contro 81 s).
- **Conclusione: conviene restare a 300 s.** I 30 s servirebbero solo per salti e velocità, che a 300 s si trovano già nell'86–93% dei casi. Un sistema misto (30 s per le cose brusche, 300 s per le altre) non l'ho provato.

## 7. Previsione: la traiettoria centrale invece della media (proposta A)

**Il problema.** Per prevedere, il modello estrae 16 traiettorie possibili. Finora la previsione era la loro media. Le traiettorie però si aprono a ventaglio (una gira un po' a destra, una un po' a sinistra, una rallenta), e la media di un ventaglio sta indietro: è come se la nave rallentasse.

Esempio: tre traiettorie di 10 km, una dritta e due aperte di 60° a destra e a sinistra. La media fa 6,7 km in avanti invece di 10. La traiettoria centrale, cioè quella più vicina alle altre, è la dritta.

**Prova.** 1.000 tratti di navi in navigazione a 300 s (20 punti di storia, poi la previsione), cinque modi di scegliere dalle stesse 16 traiettorie. Errore mediano in km (la v5 è quella migliore a quel momento del training, circa epoca 21):

| passi | tempo | regola "va dritta" | v3 media | v3 centrale | v5 media | v5 centrale | v5 latente medio |
|---|---|---|---|---|---|---|---|
| 6 | 30 min | 0,56 | 0,87 | 0,71 | 0,88 | 0,66 | 0,63 |
| 12 | 1 h | 2,02 | 3,21 | 2,70 | 2,77 | 2,40 | 2,12 |
| 24 | 2 h | 7,40 | 9,38 | 8,72 | 8,50 | 7,48 | 7,47 |
| 48 | 4 h | 23,7 | 26,6 | 26,3 | 26,0 | 24,7 | 22,0 |

- **Centrale** = a ogni passo la posizione più vicina alle altre 15 (medoide). Sulle navi dritte, dopo 4 ore, fa l'87% della strada vera, contro il 78% della media, e l'errore di lato resta uguale.
- **Latente medio** = una traiettoria sola, quella "più probabile". Ha la mediana migliore, ma nei casi difficili sbaglia di più: il p90 a 4 ore è 69–70 km contro 58–64, e l'errore di lato sulle navi dritte è 4,5–6,8 km contro 3,2–4,0. Va sempre dritta, anche quando la nave sta girando.
- Anche la mediana per coordinata e il medoide dell'intera traiettoria danno risultati simili alla centrale.

**Scelta: la traiettoria centrale.** Migliora la mediana a tutti gli orizzonti senza peggiorare i casi difficili. Con la v5 a 2 ore è alla pari con la regola (7,48 contro 7,40 km) e vince nel 51% dei casi.

**Come è fatto.**
- `inferenza_locale.py`:
  - `proietta(..., tutte=True)` restituisce le 16 traiettorie;
  - la funzione nuova `previsione_centrale` sceglie quella centrale;
  - `predict_nth_future_point` e `evaluate_prediction_accuracy` hanno l'opzione `centrale=True` (il default). Con `centrale=False` si torna alla media.
- `verifica_inferenza.py`: colonna nuova "1 h centr.".
- Test nuovo `test_previsione_centrale`. Notebook rigenerato. 72 test passano.

## 8. Punteggio "a orizzonte" (proposta B, prima prova)

**Il problema.** Il punteggio di oggi guarda solo il punto dopo: "questo punto è dove me lo aspettavo?". Una nave che gira lentamente in tondo, o che devia piano, a ogni passo fa una cosa plausibile. L'anomalia si vede solo guardando più lontano.

**L'idea.** Da ogni punto il modello, che ha letto tutta la storia fino a lì, prevede le 16 traiettorie dei 30 minuti dopo. Passati i 30 minuti si confronta la posizione vera con la traiettoria centrale. La distanza si divide per quanto il modello era incerto (quanto erano sparse le 16 traiettorie, più 50 m).

Esempio: il modello prevede la nave 2,5 km avanti, con le traiettorie sparse di circa 300 m. La nave invece sta girando in tondo ed è a 1,5 km da lì. Il punteggio è 1.500 / 350 ≈ 4,3 volte l'incertezza: troppo per una nave normale.

La soglia è un quantile dei punteggi delle navi normali (provati 1%, 0,3%, 0,1% e 0,03%). Un punto è anomalo se lo dice il rilevamento di oggi oppure il punteggio a orizzonte.

**Prima prova.** Campione di navi a 300 s. Le anomalie sono inserite dal punto 16 di 32 su 200 sequenze per tipo; i falsi allarmi sono contati su 200 sequenze di calibrazione e 300 normali. I numeri sono piccoli: va confermata in grande.

| | salto | velocità falsa | giri lenti | virata 90° | falsi allarmi: calibrazione | falsi allarmi: navi in movimento | falsi allarmi: navi lente |
|---|---|---|---|---|---|---|---|
| v5, oggi | 81% | 97% | 22,5% | 36% | 0,5% | 4,4% | 3,4% |
| v5, oggi + orizzonte (0,1%) | 81% | 97% | 45,5% | 53,5% | 1,0% | 8,1% | 3,4% |
| v5, oggi + orizzonte (0,3%) | 82,5% | 97% | 56,5% | 62% | 4,0% | 12,9% | 3,4% |
| v3, oggi | 17,5% | 99,5% | 23% | 3% | 1,0% | 3,0% | 6,9% |
| v3, oggi + orizzonte (0,1%) | 17,5% | 99,5% | 23% | 5% | 1,0% | 4,4% | 6,9% |

- Con la v5 il punteggio a orizzonte raddoppia i giri lenti trovati (dal 22,5% al 45,5%) e fa salire le virate dal 36% al 53,5%. In cambio i falsi allarmi sulle navi in movimento passano dal 4,4% all'8,1%.
- Con la v3 aiuta poco: i giri lenti restano al 23% e le virate passano dal 3% al 5%. Il perché non l'ho ancora guardato.
- In questa prova la v5 trova molto meglio della v3 anche i salti (81% contro 17,5%) e le virate (36% contro 3%) con il rilevamento di oggi.

**Prova in grande.** Tutte le navi a 300 s: soglie da 6.000 sequenze dei primi 4 blocchi. Anomalie su 1.000 sequenze per tipo, falsi allarmi su 1.000 sequenze di calibrazione e 2.000 normali degli ultimi 2 blocchi.

| | salto | velocità falsa | giri lenti | virata 90° | falsi: calibrazione | falsi: navi in movimento | falsi: navi lente |
|---|---|---|---|---|---|---|---|
| v5, oggi | 72,1% | 94,2% | 42,1% | 23,3% | 1,7% | 2,8% | 7,2% |
| v5, + orizzonte 30 min (0,1%) | 72,9% | 94,2% | 54,3% | 50,2% | 2,6% | 4,3% | 7,2% |
| v5, + orizzonte 30 min (0,3%) | 74,0% | 94,4% | 63,8% | 60,6% | 5,1% | 7,9% | 7,2% |
| v5, + orizzonte 60 min (0,1%) | 72,6% | 94,3% | 48,9% | 41,9% | 3,1% | 3,7% | 7,2% |
| v5, + orizzonte 60 min (0,3%) | 73,2% | 94,4% | 56,4% | 50,2% | 5,0% | 5,9% | 7,2% |
| v3, oggi | 51,8% | 97,7% | 45,8% | 14,6% | 1,5% | 2,9% | 7,2% |
| v3, + orizzonte 30 min (0,1%) | 52,8% | 97,7% | 45,8% | 16,0% | 2,1% | 4,1% | 7,2% |

- **Con la v5 il guadagno si conferma.** A 30 minuti, con soglia 0,1%, le virate trovate raddoppiano (dal 23% al 50%) e i giri lenti salgono dal 42% al 54%. I falsi allarmi sulle navi in movimento passano dal 2,8% al 4,3%.
- **I 60 minuti rendono meno dei 30** a parità di falsi allarmi.
- **Con la v3 non aiuta:** i giri lenti restano al 45,8% e le virate passano dal 14,6% al 16,0%.
- **Le navi lente danno già oggi il 7,2% di falsi allarmi.** Il punteggio a orizzonte non ne aggiunge.
- **Rispetto alla prima prova piccola** cambiano i numeri del rilevamento di oggi: per esempio la v3 trova il 52% dei salti invece del 17,5%. Sono campioni diversi (tutte le navi invece di 1 su 6) e molto più grandi. Cambia anche l'epsilon del controllo a contrario, che lo script sceglie da solo per stare sotto l'1% di falsi allarmi in calibrazione: 1e-4 nella prova piccola, 1e-9 in quella grande.

Risultati in `punteggio_orizzonte_300s_30min_tutti.json` e `punteggio_orizzonte_300s_60min_tutti.json` nello scratchpad della sessione (non nel repository).

Il confronto a 30 s, anche con il punteggio a orizzonte, è nel §6: conviene restare a 300 s.

## 9. Visore dell'inferenza

Pagina HTML per vedere il modello all'opera su tracce vere della Danimarca: `valutazione/visore/visore_inferenza.html`. Si apre con un doppio clic; internet serve solo per la mappa.

- **Si sceglie:**
  - una traccia: 20 navi di novembre 2024 e gennaio 2025, mai viste in training;
  - il modello (v5 o v3);
  - un test: traccia vera, oppure con un'anomalia inserita a metà (salto di 3 km, velocità falsa, giri lenti, virata di 90°).
- **Sulla mappa:**
  - la traccia, con i punti colorati come li giudica il rilevamento: normale, sospetto, anomalia, salto impossibile;
  - da un punto di partenza scelto con il cursore (o con ▶ Avvia, che lo fa scorrere): la strada vera delle 2 ore dopo, la previsione del modello (traiettoria centrale), altre 6 traiettorie del modello e la regola "va dritta";
  - i cerchietti segnano dove sono la nave vera, il modello e la regola a 30 minuti, 1 ora e 2 ore.
- **A lato:**
  - gli errori a 30 minuti, 1 ora e 2 ore, modello contro regola;
  - per i test, se l'anomalia è stata trovata e dopo quanti minuti.
- **Sotto:**
  - il punteggio del modello punto per punto con la soglia;
  - l'errore a 1 ora lungo tutta la traccia.
- **Come si rigenera:** `valutazione/visore_inferenza.py` (opzioni `--modelli`, `--tracce`). Il modello della pagina è `valutazione/visore/modello_pagina.html`.

## 10. Notte del 9 novembre: verso un modello "decente"

L'utente ha chiesto di provare anche altri dati e altre idee, in autonomia, finché non si arriva a un risultato decente. Tutto il codice di questa parte è nello scratchpad della sessione (esperimenti; copia che non si cancella in `~/codici/MARCS_lavoro_autonomo_scratchpad/`), non nel codice del repository; `train_in_locale.py` non è stato toccato perché i training stavano girando.

**Cosa vuol dire "decente" (obiettivi fissati prima di provare).**
- Previsione: la traiettoria centrale sbaglia almeno il 15% in meno della regola "va dritta" a 30 minuti e a 1 ora, e vince in almeno il 60% dei casi.
- Rilevamento (prova in grande del §8): giri lenti e virate di 90° trovati almeno nel 60% dei casi, con falsi allarmi al massimo del 4% sulle navi in movimento e del 5% sulle navi lente; salti e velocità false non peggio della v5.

**Risorse.** Mac da 16 GB con tre training in corso: swap quasi pieno, 12–16 GB di disco liberi. Per questo:
- le prove veloci usano sottoinsiemi fissi (60.000 sequenze di training e 12.000 di validazione, seme 0);
- il training della v4 è stato fermato dopo l'epoca 31 (la migliore, −17,01): la v5 la supera in validazione (−17,67). Si riprende con `last_epoch.json`.

### 10.1 Colonne AIS in più: i file grezzi non ci sono

La pulizia (`clean_ais.py`) tiene solo 6 colonne (ora, MMSI, posizione, SOG, COG) e i file giornalieri grezzi non sono più sul Mac: `download_ais.py` li scarica da aisdata.ais.dk, li pulisce e li cancella. Le colonne utili per la pesca (stato di navigazione con "impegnata nella pesca", ROT cioè velocità di virata, prua, tipo e lunghezza della nave) si possono avere solo riscaricando i 66 file giornalieri dei 6 periodi. Il download non è stato fatto: serve l'ok dell'utente (e lo spazio su disco è poco).

Pronto per quando c'è l'ok:
- `colonne_extra.py`: scarica un giorno alla volta, legge lo zip senza estrarlo, attacca le colonne ai punti che abbiamo già abbinando (MMSI, ora) (la pulizia tiene i ping con l'ora esatta) e cancella lo zip. Scrive blocchi estesi in una cartella nuova `dataset_pulito/300s_extra`; i dati di prima non si toccano. Si può provare prima su un giorno solo (`--giorni 2024-03-20`).
- `esperimento_v8.py`: modello con le colonne in ingresso (covariate). La rete le legge ma non le deve prevedere: la loss resta sulle 8 feature di sempre, quindi resta confrontabile. I pesi nuovi partono da zero, così all'inizio il modello è identico a quello di partenza.

### 10.2 La regola "curva costante" non aiuta

Prima di dare al modello la velocità di virata, una prova senza rete: invece di "va dritta", "continua a girare come sta girando" (virata misurata fra gli ultimi punti, che si spegne in 5, 10, 20 minuti o mai). Stesse 7.341 finestre in navigazione, partenza dopo 20 punti, tempi veri.

| regola | errore a 6 passi | a 12 passi | solo navi che giravano: 6 passi | 12 passi |
|---|---|---|---|---|
| va dritta | 601 m | 2.180 m | 2.050 m | 6.091 m |
| velocità media degli ultimi 3 punti | 635 m | 2.223 m | 2.124 m | 5.721 m |
| curva che si spegne in 5 min | 714–745 m | 2.415–2.533 m | 2.539–2.782 m | 6.366–6.846 m |
| curva costante | 1.052–1.177 m | 3.758–4.165 m | 3.432–4.201 m | 8.107–10.527 m |

(I due valori sono le due stime della virata: ultimi 2 o ultimi 3 punti.)

"Va dritta" vince sempre, anche sulle navi che stavano girando (il 25%). A 5 minuti fra un punto e l'altro le virate finiscono presto o sono rumore della COG. Quindi l'informazione su dove la nave girerà non sta nel suo movimento recente: o sta nel posto (dove le rotte curvano: la mappa della v7) o non c'è.

### 10.3 v6: perdita su più passi (prova veloce)

Alla perdita di sempre si aggiunge λ × l'errore dei 12 passi previsti da soli (da due punti di partenza per finestra: dopo 12 e dopo 20 punti; log(1 + errore / 1 km)). Fine-tuning dalla v5, 4.000 passi per peso, stesse 7.389 finestre di validazione in navigazione (partenza dopo 20 punti, latente medio):

| λ | loss di sempre (validazione) | errore 6 passi | 12 passi | p90 12 passi | batte la regola a 12 passi |
|---|---|---|---|---|---|
| v5 di partenza | −17,670 | 575 m | 2.057 m | 12,4 km | 55% |
| 0 (solo più training) | −17,685 | 571 m | 2.051 m | 12,5 km | 58% |
| 0,25 | −17,692 | 571 m | 2.030 m | 12,3 km | 59% |
| 1 | −17,694 | 576 m | 2.003 m | 11,9 km | 60% |
| 4 | −17,668 | 586 m | 1.975 m | 11,4 km | 60% |
| regola "va dritta" | – | 582 m | 2.165 m | 13,7 km | – |

Scelto λ = 1 per il fine-tuning completo (`training/checkpoints/300s_v6`): migliora la previsione lunga senza peggiorare la loss di sempre, che è quella del rilevamento. Il guadagno della prova è piccolo (−3% a 1 ora, −4% sui casi difficili).

### 10.4 Falsi allarmi sulle navi lente: i punti quasi fermi fuori dall'a contrario

Nella prova in grande le navi lente (non ormeggiate, SOG massima nella finestra sotto 2 nodi; 223 delle 2.000 normali) davano il 6–7% di falsi allarmi con tutti i modelli. Stessa prova del §8, solo rilevamento di oggi (`falsi_lente.py`), tre varianti:
- **attuale**;
- **soglie per fascia:** soglie per cella separate per i punti sotto e sopra 2 nodi;
- **fermi fuori:** i punti sotto 1 nodo (loro e il punto prima) non contano per l'a contrario; il controllo del punto estremo resta.

| | salto | velocità | giri lenti | virata 90° | falsi: calibrazione | in movimento | lente |
|---|---|---|---|---|---|---|---|
| v5 attuale | 75,2% | 94,7% | 43,1% | 27,3% | 1,4% | 2,9% | 6,3% |
| v5 soglie per fascia | 75,1% | 90,9% | 41,1% | 27,3% | 1,0% | 3,0% | 7,6% |
| v5 fermi fuori | 75,1% | 94,7% | 43,1% | 27,3% | 1,2% | 2,8% | **2,7%** |
| v3 attuale | 51,8% | 97,7% | 45,8% | 14,6% | 1,5% | 2,9% | 7,2% |
| v3 fermi fuori | 51,8% | 97,7% | 45,8% | 14,6% | 1,3% | 2,9% | **3,1%** |

- **Da dove vengono.** Sulle navi lente gli allarmi venivano soprattutto dall'a contrario (v5: 3,6 punti su 6,3; il resto dal punto estremo). Una nave quasi ferma ha COG casuale e piccoli scatti GPS: i suoi punti "un po' strani" si accumulano e l'a contrario li prende per un'anomalia.
- **"Fermi fuori"** dimezza i falsi allarmi sulle lente senza perdere niente sulle anomalie inserite. Un salto di una nave ferma si trova ancora, con il punto estremo.
- **Le soglie per fascia peggiorano.** I punti lenti in genere hanno punteggi più alti (sono facili da prevedere: soglia globale 7,5 contro 5,8 dei punti veloci con la v5). La loro soglia del 10% è quindi più alta, e i punti lenti sospetti salgono dal 7,1% al 10,6%.
- **Controllo:** la riga "v3 attuale" coincide con la prova in grande del §8. I numeri della v5 sono un po' diversi da quelli del §8 perché nel frattempo il training ha trovato un'epoca migliore (26 invece di 24).
- **Limite:** le anomalie inserite sono tutte su navi in movimento. Una nave quasi ferma che fa cose strane a meno di 1 nodo oggi la vedrebbe solo il punto estremo.

**Ora nel codice** (`inferenza_locale.py`, 9 novembre):
- impostazione `SOG_FERMO_CONTRARIO = 1.0` nodi (`None` la spegne);
- nuova colonna `fermo` nel risultato di `rileva_anomalie_traccia`: la colonna `sospetto` resta com'era, l'a contrario gira sui sospetti non fermi, il punto estremo resta su tutti;
- `valutazione/test_anomalie.py` usa la stessa regola (funzione `fermi`);
- test nuovo `test_nave_ferma_fuori_dal_contrario`;
- notebook rigenerato.

### 10.5 Il ventaglio delle traiettorie è troppo stretto

Domanda: quando il modello estrae tante traiettorie possibili (16, latente estratto), la nave vera cade "dentro" il ventaglio? Se il ventaglio è giusto, la posizione vera sta entro il raggio che contiene metà delle traiettorie circa 1 volta su 2, ed entro quello del 90% circa 9 volte su 10 (`ventaglio.py`, v5, 3.000 finestre di validazione in navigazione, partenza al punto 19).

| orizzonte | vera dentro il raggio del 50% | dentro il raggio del 90% | raggio 50% (mediano) | raggio 90% (mediano) | errore del centro (mediano) |
|---|---|---|---|---|---|
| 15 min (3 passi) | 4% | 47% | 16 m | 190 m | 201 m |
| 30 min (6 passi) | 6% | 55% | 86 m | 989 m | 667 m |
| 1 ora (12 passi) | 8% | 61% | 457 m | 3.704 m | 2.367 m |

- **Il modello è troppo sicuro.** Metà delle traiettorie sta entro 86 m dal centro a 30 minuti, ma la nave vera è in genere a 667 m. Dovrebbe stare dentro il raggio del 50% una volta su due; ci sta una volta su 16.
- **Esempio:** a 1 ora il modello dice "metà delle volte la nave sarà entro mezzo chilometro da qui"; in realtà è in genere a 2,4 km.
- **Cosa vuol dire per il rilevamento:** il punteggio "a orizzonte" del §8 divide la distanza dal centro per quanto sono sparse le traiettorie (mediana delle distanze dal centro + 50 m). Con un ventaglio così stretto il divisore è quasi sempre piccolo, anche per le navi normali che poi girano: la soglia (quantile dei punteggi normali) lo compensa in media, ma il punteggio misura soprattutto "quanto è lontana dal centro" e poco "quanto il modello era incerto". È un motivo plausibile (non misurato a parte) per cui alza i falsi allarmi.
- **Da dove viene, probabilmente:** il training guarda un passo alla volta e la scelta (girare o no) non si vede in 5 minuti. Il latente impara poco della variabilità a lungo termine: le traiettorie estratte sono quasi tutte "dritte con un po' di rumore".

**Aggiornamento (notte, v5 epoca 38 e v6): con il rumore del generativo il ventaglio è quasi giusto.** Le traiettorie sopra usano solo il latente estratto e poi la media del generativo. Se a ogni passo si estrae anche il punto dal generativo (`ventaglio.py --rumore`), il ventaglio si allarga quasi quanto serve:

| orizzonte | v5 senza rumore: dentro 50% / 90% | v5 con rumore: dentro 50% / 90% | raggi 50% / 90% con rumore | errore del centro con rumore (senza) |
|---|---|---|---|---|
| 15 min | 3% / 36% | 44% / 81% | 159 / 606 m | 210 m (197) |
| 30 min | 4% / 42% | 47% / 82% | 597 / 2.327 m | 752 m (641) |
| 1 ora | 6% / 50% | 47% / 83% | 2.334 / 7.841 m | 2.963 m (2.225) |

La v6 è uguale (48% / 85% a 1 ora). Quindi l'incertezza del modello è quasi giusta, ma sta tutta nel rumore del generativo e non nel latente. Il centro del ventaglio con il rumore è un po' peggiore come previsione (il medoide di traiettorie rumorose). Da qui la prova del punteggio a orizzonte con il ventaglio largo (§10.10).

### 10.6 v7 e v8: controlli di avvio superati

- **v7 (mappa delle rotte):** la mappa da 0,05° esce sensata (esempio: a Skagen traffico alto, asse delle rotte 103°, SOG tipica 8,8 nodi; nell'interno dello Jutland traffico zero). Il modello con la mappa a zero è identico alla v5 (differenza massima 0) e i gradienti arrivano ai pesi nuovi.
- **v8 (colonne AIS in più):** con i pesi nuovi a zero la v8 dà la stessa ELBO della v5 (−17,9008 contro −17,9008); i gradienti arrivano; 30 passi di training senza errori. Si potrà allenare solo quando ci saranno le colonne (§10.1).

### 10.7 v7: la mappa come ingresso non aiuta la previsione

Prova veloce (`esperimento_v7.py --prova 4000 --lambda 1`): 4.000 passi di fine-tuning dalla v5 con la perdita su 12 passi, stessi lotti e stesso seme per tutte le varianti; errori sulle 7.389 finestre in navigazione della prova v6.

| variante | ELBO validazione | errore 30 min | errore 1 h (p90) | batte la regola a 1 h |
|---|---|---|---|---|
| nessuna (come v6) | −17,726 | 577 m | 1.999 m (11,9 km) | 61% |
| mappa delle rotte | −17,745 | 580 m | 1.986 m (11,6 km) | 61% |
| posizione a più scale | −17,747 | 578 m | 2.009 m (11,9 km) | 61% |
| entrambe | −17,753 | 578 m | 1.995 m (11,8 km) | 61% |
| regola "va dritta" | – | 582 m | 2.165 m (13,7 km) | – |

- L'ELBO migliora un poco con la mappa (il modello capisce meglio dove si trova), ma la previsione no: le differenze sono di pochi metri.
- Il modello riceve l'informazione ma, in 4.000 passi e con i pesi nuovi che partono da zero, non impara a usarla per girare. Il fine-tuning completo della v7 non l'ho lanciato: la strada del §10.8 è molto più promettente.

### 10.8 La regola "segui la corrente": l'informazione sulle curve c'è, ed è nel posto

Idea: invece di chiedere alla rete di scoprire da sola dove si gira, lo si conta nei dati di training (`regola_corrente.py`, senza rete).
- Per ogni casella piccola e per ogni settore di direzione si misura di quanto gira in media una nave nel passo successivo (direzione dello spostamento meno COG); 8,2 milioni di passi di navi in movimento.
- In previsione la nave parte con la sua SOG e COG e a ogni passo gira del giro medio della casella dove si trova, per la sua direzione (attenuato con n / (n + k): dove ci sono pochi punti gira poco); dove non c'è niente va dritta.
- Esempio: una nave diretta a nord-est entra nella casella davanti a Skagen dove le navi dirette a nord-est girano in media verso sinistra: la regola la fa girare anche lei. Su una corsia dritta il giro medio è circa 0 e la regola coincide con "va dritta".

Stesse 7.389 finestre della prova v6/v7; "girano" = 2.279 finestre dove la direzione finale dista più di 30° dalla COG iniziale.

| regola | 30 min | 30 min, navi che girano | 1 h | 1 h, navi che girano | 1 h p90 | batte "va dritta" a 1 h |
|---|---|---|---|---|---|---|
| va dritta | 582 m | 2.496 m | 2.165 m | 8.842 m | 13,7 km | – |
| corrente, 16 settori, caselle 0,02/0,1°, k 5 | 564 m | 1.675 m | 1.762 m | 6.171 m | 11,2 km | 63% |
| **corrente, 32 settori, caselle 0,02/0,05/0,1°, k 10** | **535 m** | 1.711 m | **1.626 m** | 6.166 m | 11,3 km | 64% |
| corrente, 8 settori (stesse caselle, k 10) | 584 m | 1.853 m | 1.880 m | 6.558 m | 11,5 km | 61% |
| corrente, 32 settori, k 5, + cambio di velocità della casella | 582 m | 1.361 m | 1.688 m | 4.739 m | 8,9 km | 61% |
| modello v6/v7 dopo 4.000 passi (per confronto) | 577 m | – | 1.999 m | – | 11,9 km | 61% |

- **Senza nessuna rete** la regola fa −25% a 1 ora e −8% a 30 minuti rispetto a "va dritta", e batte di molto il modello (1.626 m contro circa 2.000 m).
- **Più settori di direzione aiutano** (8 → 16 → 32): conta sapere da dove arriva la nave, non solo dove si trova. Caselle troppo fini (0,005–0,01°) hanno troppo pochi punti; le migliori sono 0,02° (circa 2 km) con 0,05° e 0,1° dove mancano i dati.
- **Il cambio di velocità** (le navi rallentano davanti ai porti) migliora molto le navi che girano e il p90, ma peggiora un po' la mediana: per ora resta fuori.
- **Conseguenza:** la risposta al "perché il modello non impara le curve" è che non sa dove si trova in modo abbastanza fine, e che le curve dipendono dalla direzione di arrivo. Il passo successivo è usare questa regola come base del modello (v9) al posto di "va dritta": la rete partirebbe già dalle curve giuste e dovrebbe imparare solo le correzioni.

### 10.9 v9: la regola "corrente" come base del modello

`esperimento_v9.py` (cartella dello scratchpad): una sottoclasse della cella v5 in cui la base del generativo, invece di spostare il punto lungo la COG ("va dritta"), prima gira la COG del giro medio della tabella (32 settori, caselle 0,02/0,05/0,1°, almeno 5 punti, attenuazione n / (n + 10)); anche la COG del punto nuovo è quella girata. La rete aggiunge la correzione come nella v5. La tabella è fissa (non si allena) e va salvata col modello (`tabella_corrente.npz`).

Controlli (`--fumo`), tutti superati:
- con la tabella vuota la v9 è identica alla v5 (ELBO −17,9496 e perdita a più passi 0,6776 in entrambe);
- il giro calcolato da TensorFlow e da numpy coincide nel 99,7% dei punti (il resto sono punti sul bordo di una casella, per l'arrotondamento); il 98% dei punti ha un giro diverso da 0, in media 4,5°;
- **con i pesi della v5, senza nessun training**, la v9 prevede già meglio della v5:

| | 30 min | 30 min p90 | 1 h | 1 h p90 | batte "va dritta" a 1 h |
|---|---|---|---|---|---|
| va dritta | 582 m | 5,3 km | 2.165 m | 13,7 km | – |
| v5 | 573 m | 4,9 km | 2.084 m | 12,6 km | 52% |
| regola corrente (senza rete) | 535 m | 4,3 km | 1.626 m | 11,3 km | 64% |
| **v9 con i pesi v5, senza training** | **533 m** | **3,9 km** | **1.604 m** | **10,4 km** | 64% |

- Un dettaglio contato: la v5 sposta il punto di SOG × tempo per la lunghezza del vettore COG, e in previsione un vettore corto (direzione incerta) accorcia il passo. Nella prima versione della v9 l'avevo tolto: con la tabella vuota la perdita a più passi non tornava (0,6951 invece di 0,6776). Rimesso; con lui la v9 senza training passa da 1.626 a 1.604 m a 1 ora.
- Il fine-tuning completo della v9 parte dagli stessi pesi della v6 completa: la v5 all'epoca 28, la migliore quando è partita la v6 (la v5 intanto continua ad allenarsi).

**Problema trovato nella prima versione: l'ELBO.** La prova da 4.000 passi (stessa ricetta della v7 "nessuna") prevedeva bene (537 m a 30 min, 1.570 m a 1 h, p90 9,3 km) ma aveva l'ELBO di validazione molto peggiore: −16,42 contro −17,73. Sulla validazione completa, con i pesi della v5 e senza training, l'ELBO era addirittura +29,2 (v5 circa −17,7). Fine-tuning completo fermato appena partito (cartella rinominata `300s_v9_scartata_cog`).

Diagnosi (`diagnosi_v9.py`, `diagnosi_v9_lente.py`, numpy):
- la base girava anche la COG del punto nuovo, e dello stesso giro dello spostamento. Ma il giro dello spostamento (direzione t → t+1 meno COG) e il cambio di COG (COG t+1 meno COG t) sono cose diverse: su una nave dritta con corrente laterale la COG resta uguale ma lo spostamento va sempre un po' di lato;
- soprattutto, la girava anche alle navi ferme. Il 25% dei punti è sotto 0,5 nodi, e lì nel 43% dei casi la COG è identica a quella del ping prima (l'AIS ripete il valore vecchio). La v5 la lascia uguale e non sbaglia; la v9 la girava in media di 10°:

| SOG | quota dei punti | errore mediano della COG nuova: v5 | prima v9 | COG uguale alla precedente |
|---|---|---|---|---|
| 0–0,5 nodi | 25,2% | 5,8° | 18,1° | 43% |
| 0,5–1 | 2,8% | 23,3° | 24,0° | 4% |
| 1–2 | 3,0% | 16,2° | 16,4° | 2% |
| 2–5 | 12,4% | 5,5° | 5,7° | 1% |
| sopra 5 | 56,7% | 1,2° | 1,4° | 6% |

**Correzione (v9b, ora in `esperimento_v9.py`):**
- due tabelle: lo spostamento va lungo COG + giro medio dello spostamento, la COG nuova è COG + giro medio della COG;
- i giri valgono solo per le navi in movimento: peso 0 sotto 1 nodo, 1 sopra 2 nodi, lineare in mezzo (le tabelle vengono da navi sopra 1 nodo).
- Con due tabelle anche la regola da sola migliora: **509 m a 30 min e 1.469 m a 1 h** (una tabella: 535 e 1.626; va dritta: 582 e 2.165), cioè −13% e −32%.

**Controlli della v9b** (`--fumo`, tutti superati):
- tabella vuota: v9b identica alla v5 (ELBO −17,9790, perdita a più passi 0,6771 in entrambe);
- giri TF contro numpy uguali nel 99,7% dei punti; giro medio dello spostamento 4,5°, della COG 9,7° (prima del peso per la SOG);
- 20 passi di training senza errori.

Previsione con i pesi v5, senza training (v5 qui con i pesi più recenti, epoca 32):

| | 30 min | 30 min p90 | 1 h | 1 h p90 | batte "va dritta" a 1 h |
|---|---|---|---|---|---|
| va dritta | 582 m | 5,3 km | 2.165 m | 13,7 km | – |
| v5 | 578 m | 4,9 km | 2.078 m | 12,5 km | 50% |
| regola corrente, due tabelle (senza rete) | 509 m | – | 1.469 m | – | – |
| **v9b con i pesi v5, senza training** | **515 m** | **3,5 km** | **1.477 m** | **9,3 km** | **62%** |

Rispetto a "va dritta" fa già −12% a 30 minuti e −32% a 1 ora: l'obiettivo "decente" di previsione (−15% a 30 min e a 1 h, vince nel 60%) è raggiunto a 1 ora e quasi a 30 minuti, senza training.

**L'ELBO senza training è ancora peggiore (−15,14 contro −17,98), ma è atteso.** Diagnosi per feature (`diagnosi_v9_elbo.py`, 2.000 sequenze di validazione, stessi pesi v5):

| feature | log p v5 | log p v9b | differenza |
|---|---|---|---|
| Lat, Lon | 4,62 / 4,74 | 4,62 / 4,75 | +0,00 |
| dN, dE | 2,05 / 2,12 | 1,76 / 1,85 | −0,29 / −0,27 |
| SOG, delta_t | uguali | uguali | 0 |
| COG_sin | 1,35 | 0,58 | −0,77 |
| COG_cos | 1,37 | −0,02 | −1,39 |

- Sotto 1 nodo nessuna differenza (il peso spegne i giri); la perdita sta tutta sulle navi in movimento, e soprattutto dove la tabella gira la COG di 10° o più (7% dei punti).
- Il motivo: nell'ELBO il punto nuovo si ricostruisce con il latente del "posteriore", che vede già il punto vero. I pesi della v5 hanno imparato a correggere la base "va dritta" fino al punto vero. Se la base cambia ma la correzione resta quella, il punto ricostruito si sposta proprio del giro della tabella, e con la sigma stretta della COG costa caro. Succede anche dove la COG vera cambia davvero (−16 per punto dove la tabella gira di 5° o più).
- Quindi questo numero, senza training, non dice se la base è buona; lo dice la previsione (che usa il latente "a priori", senza vedere il futuro). Con il training la rete impara la correzione rispetto alla base nuova. Da controllare con la prova: l'ELBO deve tornare vicino a quello della v5.

**Prova v9b da 4.000 passi** (stessa ricetta della v7 "nessuna", ma tutte e due le righe partono dalla v5 all'epoca 28 come i fine-tuning completi; "controllo" = stessa prova con la tabella vuota, cioè la v6 in piccolo):

| | ELBO validazione | 30 min (p90) | 1 h (p90) | batte "va dritta" a 1 h |
|---|---|---|---|---|
| controllo (base "va dritta") | −17,731 | 578 m (4,7 km) | 2.006 m (11,9 km) | 60% |
| v9b | −16,805 | **514 m (3,4 km)** | **1.424 m (8,6 km)** | **64%** |
| regola "va dritta" | – | 582 m (5,3 km) | 2.165 m (13,7 km) | – |

- La previsione migliora ancora un poco col training (1.477 → 1.424 m a 1 h): −29% rispetto al controllo, −34% rispetto a "va dritta".
- L'ELBO invece si ferma: nel training resta intorno a −17,0 dal passo 1.000 al 4.000, contro −17,7 del controllo. Non è solo questione di passi.
- Perché, probabilmente: la rete aggiunge la sua correzione alla base ma non vede di quanto la tabella ha girato la nave. Dove la tabella sbaglia (nave che va dritta in una casella dove in media si gira) la rete non sa di dover tornare indietro, e la COG ha la sigma stretta.

**v9c: la rete decide quanto fidarsi della tabella.** Base = base v5 + a × (base corrente − base v5), con a calcolato dalla rete a ogni punto (due numeri: uno per posizione e spostamento, uno per la COG). a = 0 vuol dire "va dritta", a = 1 la tabella, più di 1 gira di più. I pesi nuovi partono da zero (a = 1), quindi all'inizio la v9c è identica alla v9b. Controlli (`--fumo-c`) superati: pesi copiati uguali alla v5, ELBO e perdita a più passi uguali alla v9b (−15,3719 / 0,5903), la fiducia si muove col training, salva e rileggi uguale.

**Prove v9c da 4.000 passi** (stessa ricetta; "fiducia fissa" = stessi pesi, ma in previsione la fiducia è fissata a mano invece di quella appresa):

| | ELBO validazione | 30 min (p90) | 1 h (p90) | batte "va dritta" a 1 h |
|---|---|---|---|---|
| controllo (base "va dritta") | −17,731 | 578 m (4,7 km) | 2.006 m (11,9 km) | 60% |
| v9b | −16,805 | 514 m (3,4 km) | 1.424 m (8,6 km) | 64% |
| v9c λ 1, fiducia appresa | **−17,774** | 551 m (4,2 km) | 1.864 m (10,5 km) | 70% |
| v9c λ 1, fiducia fissa 0 | (uguale) | 574 m | 2.003 m | 61% |
| v9c λ 1, fiducia fissa 0,5 | (uguale) | 538 m | 1.623 m (9,0 km) | 68% |
| **v9c λ 1, fiducia fissa 1** | (uguale) | **512 m (3,4 km)** | **1.433 m (8,6 km)** | 65% |
| v9c λ 4, fiducia appresa | −17,717 | 548 m | 1.755 m (9,4 km) | 68% |
| v9c λ 4, fiducia fissa 1 | (uguale) | 515 m | 1.446 m (8,5 km) | 65% |

- **Con la fiducia l'ELBO torna, anzi è il migliore** (−17,774 contro −17,731 del controllo). Il problema della v9b era proprio che la rete non poteva "spegnere" la tabella dove sbaglia.
- **Ma la rete impara a fidarsi poco** (fiducia mediana 0,25 per la posizione e 0,16 per la COG, con il latente a priori): l'ELBO guarda un passo alla volta con il latente che vede il punto vero, e lì la tabella serve poco. La previsione appresa migliora meno (1.864 m a 1 h).
- **Con gli stessi pesi, fissando la fiducia a 1 solo in previsione, la previsione è buona come la v9b** (512 m e 1.433 m). Quindi si può avere tutte e due le cose: il rilevamento (ELBO) usa la fiducia appresa, la previsione segue la tabella per intero.
- λ 4 non aiuta: ELBO peggiore e previsione a fiducia 1 uguale.

**Ultima variante: fiducia piena anche nel training della previsione.** La perdita a più passi usa la fiducia 1 (come si farà in previsione), l'ELBO quella appresa (`TrainerRolloutPieno`):

| | ELBO validazione | 30 min (p90) | 1 h (p90) | batte "va dritta" a 1 h |
|---|---|---|---|---|
| controllo (base "va dritta") | −17,731 | 578 m (4,7 km) | 2.006 m (11,9 km) | 60% |
| **v9c, previsione a fiducia piena** | **−17,765** | **508 m (3,4 km)** | **1.417 m (8,7 km)** | 65% |

È la migliore su tutte e due le cose: ELBO meglio del controllo, previsione −29% rispetto al controllo e −35% rispetto a "va dritta" a 1 ora, −13% a 30 minuti. **Scelta per il fine-tuning completo** (`training/checkpoints/300s_v9c`, stessa ricetta della v6 completa: dalla v5 all'epoca 28, λ 1, learning rate 5·10⁻⁵, al massimo 12 epoche). Nella config c'è il blocco `base_corrente` con `fiducia: true` e `fiducia_previsione: 1.0`: chi fa previsioni con questo modello deve fissare la fiducia a 1 mentre prevede.

### 10.10 Training completi e confronto finale

Training finiti nella notte (validazione completa; errori di previsione sulle 7.285 finestre in navigazione della validazione completa, partenza al punto 19, latente medio; su queste finestre "va dritta" fa 616 m a 30 min e 2.282 m a 1 h):

| modello | epoche | migliore | ELBO validazione | 30 min | 1 h | batte "va dritta" a 1 h |
|---|---|---|---|---|---|---|
| v5 (continuata fino a 40 epoche) | 40 | 38 | −17,867 | 609 m | 2.194 m | 49% |
| v6 (dalla v5 epoca 28, perdita a più passi λ 1) | 12 | 12 | −17,850 | 607 m | 2.086 m | 59% |
| **v9c** (dalla v5 epoca 28, base corrente con fiducia, λ 1) | 12 | 11 | **−17,907** | **528 m** | **1.468 m** | **66%** |
| v9c lunga (la stessa continuata, `300s_v9c_lungo`) | 24 | 23 | −18,008 | 521 m | 1.453 m | 66% |
| v9c 36 (continuata ancora, `300s_v9c_36`) | 36 | 36 | −18,073 | 521 m | 1.457 m | 66% |
| **v9c 48** (continuata ancora, `300s_v9c_48`) | 48 | 48 | **−18,101** | **520 m** | **1.450 m** | 66% |

- **La v9c è la migliore su tutto:** ELBO più alto (−17,907 contro −17,867 della v5) e previsione molto migliore: −14% a 30 minuti e −36% a 1 ora rispetto a "va dritta", −33% a 1 ora rispetto alla v5. Vince su "va dritta" nel 60% dei casi a 30 minuti e nel 66% a 1 ora. L'obiettivo "decente" di previsione è raggiunto a 1 ora e quasi a 30 minuti (−14% invece di −15%).
- Nelle ultime epoche migliorava ancora (ELBO da −17,861 all'epoca 5 a −17,907 all'11), quindi l'ho continuata fino a 24 epoche (`300s_v9c_lungo`): l'ELBO sale ancora (−18,008 all'epoca 23, e all'epoca 24 era appena sotto), la previsione resta quasi uguale (1.440–1.476 m a 1 ora in tutte le epoche dalla 13 alla 24). Continuata ancora fino a 36 epoche (`300s_v9c_36`): ELBO −18,073 all'epoca 36, ancora in salita; previsione sempre 1.435–1.457 m a 1 ora. Il rilevamento invece migliora ancora (§10.11). Continuata fino a 48 epoche (`300s_v9c_48`, finita alle 8 di mattina): ELBO −18,101 all'epoca 48, che è ancora la migliore, ma sale sempre più piano (+0,065 dalla 24 alla 36, +0,028 dalla 36 alla 48). La previsione è sempre la stessa: 1.426–1.455 m a 1 ora nelle epoche dalla 37 alla 48. La continuazione fino a 60 epoche (`300s_v9c_60`) è partita alle 8 e l'ho fermata all'epoca 50, perché la 48 non trova più anomalie della 36 (§10.11).
- La v6 migliora poco la previsione (−9% a 1 ora rispetto a "va dritta", come nella prova) e ha l'ELBO della v5 continuata: il guadagno di ELBO della v6 rispetto alla partenza viene soprattutto dalle epoche in più.
- L'ELBO della v5 viene dal log del suo training: stessa formula e stessa validazione, codice diverso, quindi confrontabile a meno del rumore del campionamento. Controllo: sulla v5 all'epoca 28 il log della v5 dice −17,684, il codice della v6 −17,686. Gli errori della v5 sono calcolati a parte sulle stesse finestre (`errori_v5_finale.py`).

**Rilevamento, prova in grande** (`punteggio_orizzonte.py --tutti`, stessa prova del §8 e del §10.4, con "fermi fuori"; ogni anomalia inserita nelle stesse 1.000 sequenze di navi in movimento, falsi allarmi su 2.000 sequenze normali; "oggi" = rilevamento di adesso, "+ orizzonte" = oggi oppure il punteggio a orizzonte sotto il quantile 0,001):

| modello | | salto | velocità | giri lenti | virata 90° | falsi: in movimento | lente |
|---|---|---|---|---|---|---|---|
| v5 (epoca 38) | oggi | 85,3% | 91,0% | 50,4% | 35,2% | 2,6% | 1,8% |
| | + orizzonte 30 min | 85,7% | 91,3% | 59,3% | 55,5% | 4,0% | 1,8% |
| | + orizzonte 60 min | 85,6% | 91,2% | 54,5% | 49,7% | 3,4% | 1,8% |
| v6 (epoca 12) | oggi | 83,6% | 91,8% | 50,6% | 29,0% | 2,8% | 2,3% |
| | + orizzonte 30 min | 83,7% | 92,0% | 58,6% | 49,7% | 4,0% | 2,3% |
| | + orizzonte 60 min | 83,8% | 92,0% | 52,8% | 40,2% | 3,3% | 2,3% |
| **v9c (epoca 11)** | oggi | 84,4% | 92,2% | **55,6%** | **44,3%** | 3,3% | 1,4% |
| | + orizzonte 30 min | 84,5% | 92,5% | **63,3%** | **56,7%** | 4,6% | 1,4% |
| | + orizzonte 30 min, q 0,0003 | 84,4% | 92,3% | 57,3% | 47,6% | 3,5% | 1,4% |
| | + orizzonte 60 min | 84,4% | 92,2% | 58,8% | 49,7% | 3,8% | 1,4% |

- **La v5 continuata è molto migliorata rispetto al §8** (epoca 24): salti trovati 85% invece di 72%, giri lenti 50% invece di 42%, virate 35% invece di 23%, e i falsi allarmi sulle navi lente scesi all'1,8% (con "fermi fuori").
- **La v6 non migliora il rilevamento**, anzi perde un po' sulle virate: la perdita a più passi aiuta poco la previsione e niente il resto.
- **La v9c trova di più le anomalie lente già con il rilevamento di oggi:** giri lenti +5 punti e virate +9 rispetto alla v5, salti e velocità uguali, falsi allarmi sulle lente un po' meno (1,4% contro 1,8%) e sulle navi in movimento un po' di più (3,3% contro 2,6%). Con falsi allarmi in movimento simili (3,3% la v9c "oggi", 2,9% la v5 "oggi + orizzonte q 0,0003") la v9c trova giri lenti 55,6% e virate 44,3%, la v5 51,9% e 44,3%: meglio sui giri, uguale sulle virate. (Con 1.000 sequenze per tipo l'incertezza è circa ±1,6 punti.)
- **Obiettivo "decente"** (giri lenti e virate ≥ 60% con falsi ≤ 4% in movimento e ≤ 5% sulle lente): **con queste regole non ancora raggiunto da nessun modello** (con le regole nuove del §10.11 sì). Il più vicino: v5 + orizzonte 30 min (59% e 56%, falsi 4,0% e 1,8%); la v9c + orizzonte 30 min passa il 60% sui giri (63%) ma non sulle virate (57%), e i falsi in movimento salgono al 4,6%.

**Confronto a pari epoche** (2 epoche dopo la 28 della v5; orizzonte 30 minuti, mentre la v9c si allenava):

| modello | | salto | velocità | giri lenti | virata 90° | falsi: in movimento | lente |
|---|---|---|---|---|---|---|---|
| v5 epoca 30 | oggi | 80,1% | 93,1% | 51,3% | 32,4% | 2,9% | 3,2% |
| | + orizzonte | 80,2% | 93,3% | 60,7% | 53,2% | 4,3% | 3,2% |
| v6 epoca 2 | oggi | 76,3% | 93,0% | 50,6% | 23,0% | 3,0% | 5,5% |
| | + orizzonte | 76,3% | 93,2% | 58,8% | 47,7% | 4,3% | 5,5% |
| v9c epoca 2 | oggi | 75,0% | 90,1% | 53,6% | 35,8% | 3,0% | 3,6% |
| | + orizzonte | 75,1% | 90,4% | 62,3% | 54,9% | 4,2% | 3,6% |

- Fra un'epoca e l'altra questi numeri si muovono di parecchi punti (la v5 da 30 a 38: salti da 80% a 85%, falsi sulle lente da 3,2% a 1,8%): differenze di 1–2 punti non vogliono dire niente.
- Con la stessa ricetta di fine-tuning, la base corrente (v9c) va meglio della base dritta (v6) su giri lenti, virate e falsi allarmi sulle lente; i salti sono uguali.

**Punteggio a orizzonte con il ventaglio largo: peggio, molto** (v5 epoca 38, 30 minuti, `--ventaglio misto` = centro senza rumore e larghezza con il rumore, `--ventaglio rumore` = tutto con il rumore):

| ventaglio | orizzonte da solo q 0,001: giri lenti | virata 90° | falsi in movimento | oggi + orizzonte q 0,001: giri lenti | virata 90° | falsi in movimento |
|---|---|---|---|---|---|---|
| stretto (come prima) | 23,9% | 48,2% | 1,5% | 59,3% | 55,5% | 4,0% |
| misto | 0,1% | 1,4% | 1,1% | 50,5% | 36,1% | 3,7% |
| rumore | 0,1% | 1,8% | 1,2% | 50,5% | 36,3% | 3,8% |
| solo distanza (divisore fisso 50 m) | 0,8% | 6,4% | 1,7% | 50,5% | 36,5% | 3,8% |
| distanza / (10% della strada in 30 min + 50 m) | 0,0% | 1,2% | 1,6% | 50,4% | 36,0% | 4,0% |

- Con un'incertezza realistica il modello considera "possibili" anche i giri lenti e le virate inserite (sono manovre che le navi fanno davvero), quindi il punteggio non li distingue più dalle navi normali che girano.
- Ma anche togliere il divisore (sola distanza) o usare la strada percorsa peggiora molto: la larghezza del ventaglio stretto porta informazione. Dove il modello è sicuro (ventaglio strettissimo, per esempio una nave su una corsia dritta) anche una deviazione piccola è strana; dove è incerto no.
- 16 traiettorie per partenza invece di 8 non cambiano niente (oggi + orizzonte q 0,001: giri lenti 58,5%, virate 56,1%, falsi in movimento 4,0%): le differenze stanno nel rumore della prova, che estrae a caso.
- Il punteggio resta com'era (opzione `latente`, quella di default, 8 traiettorie).

La v9c a training finito e le sue continuazioni sono nella prima tabella di questa sezione; il rilevamento con le regole nuove è nel §10.11.

### 10.11 Rilevatore: orizzonte solo per le navi che si muovono, e i buchi nel segnale

Dopo il §10.10 mancava poco all'obiettivo sul rilevamento. Ho cercato dove si perdono le anomalie e da dove vengono i falsi allarmi, senza riallenare niente: solo regole sopra i punteggi che il modello dà già. Script nello scratchpad: `rilevatore_fuso.py` (calcola e salva i punteggi una volta sola), `conferma_cancello.py`, `buchi.py`.

**Dove si perdono le virate: sulle navi lente.** Virate di 90° trovate per velocità della nave prima della manovra (v9c, rilevamento di oggi + orizzonte con il cancello descritto sotto, quattro campioni):

| SOG prima dell'anomalia | navi | virate trovate | giri lenti trovati |
|---|---|---|---|
| 2–7 nodi | 25% | 8–11% | 42–47% |
| 7–10 nodi | 25% | 59–64% | 61–66% |
| ≥ 10 nodi | 50% | 89–94% | 82–86% |

Per una nave lenta, spesso un peschereccio al lavoro, una virata di 90° è una manovra normale, e il modello lo sa: le sue traiettorie previste si aprono a ventaglio in tutte le direzioni. Il test la conta come anomalia (nel test è scritto "manovra plausibile: serve per vedere quanto è sensibile"). Le virate delle navi veloci invece si trovano quasi tutte.

**Da dove vengono i falsi allarmi dell'orizzonte: dalle navi quasi ferme.** L'80% circa dei punti di allarme dell'orizzonte sulle tracce normali parte con la nave sotto 2 nodi. Lì "dove doveva essere fra 30 minuti" non ha senso: una nave quasi ferma che si rimette in moto è lontana da dove si pensava, ma non è strana. È lo stesso motivo di "fermi fuori" (§10.4).

**La regola nuova ("cancello"):** l'orizzonte conta solo i punti in cui la nave alla partenza va ad almeno 2 nodi; la soglia è il quantile 5·10⁻⁴ dei punti di calibrazione che passano il cancello.

Esempio: un peschereccio fermo a 0,5 nodi riparte a 8 nodi; dopo 30 minuti è circa 7 km più in là di dove il modello lo aspettava. Prima era un allarme, ora no. Una nave a 12 nodi che vira di 90° dopo 30 minuti è a quasi 16 km dal punto previsto (11 km di strada verso una direzione invece che verso l'altra): allarme come prima.

**Come ho evitato di illudermi.** Ho scelto la regola guardando due campioni di sequenze (semi 0 e 1). Poi l'ho fissata e l'ho provata su due campioni nuovi (semi 2 e 3), con le stesse soglie e calibrazione rifatte da capo. Nella tabella sotto c'è la media dei quattro semi. Sui due campioni nuovi giri e virate restano sopra il 60% (69,4/64,1 e 67,8/62,5).

**Falsi allarmi del rilevamento di oggi: per metà sono buchi nel segnale.** Il punto estremo (quello che trova i salti) dà da solo il 2,5–3,1% di falsi allarmi sulle tracce normali in movimento. Il 52% di quei punti arriva dopo un buco di più di 15 minuti nel segnale (ping dopo 30–55 minuti, spesso con la nave altrove o a un'altra velocità). Un buco nell'AIS è un segnale a sé, anche interessante: le navi che pescano di frodo a volte spengono il transponder. Propongo di segnalarlo come "buco nel segnale" e non come anomalia di movimento. **Non l'ho messo nel codice: è una scelta da fare insieme.**

Rilevamento finale, media di 4 campioni di 1.000 sequenze per anomalia (falsi allarmi su 2.000 sequenze normali di navi mai viste):

| modello | rilevatore | salto | velocità | giri lenti | virata 90° | falsi in movimento | falsi lente |
|---|---|---|---|---|---|---|---|
| v5 | oggi | 86,8 | 92,2 | 52,1 | 38,6 | 3,2 | 1,3 |
| v5 | oggi + orizzonte con cancello | 87,0 | 92,3 | 59,9 | 56,2 | 4,1 | 1,3 |
| v5 | buchi a parte + orizzonte con cancello | 86,5 | 91,8 | 59,6 | 55,5 | 2,6 | 1,0 |
| v9c | oggi | 85,9 | 93,0 | 57,0 | 46,8 | 3,7 | 1,0 |
| **v9c** | **oggi + orizzonte con cancello** | 86,0 | 93,0 | **68,9** | **63,3** | 4,4 | 1,0 |
| **v9c** | **buchi a parte + orizzonte con cancello** | 85,5 | 92,7 | **68,7** | **62,8** | **3,1** | 0,9 |
| v9c lunga (epoca 23) | oggi | 87,2 | 94,2 | 56,0 | 49,4 | 3,6 | 1,2 |
| v9c lunga | oggi + orizzonte con cancello | 87,3 | 94,2 | 68,2 | 65,8 | 4,3 | 1,2 |
| **v9c lunga** | **buchi a parte + orizzonte con cancello** | 86,9 | 93,8 | **68,0** | **65,3** | **3,0** | 0,9 |
| v9c lunga | buchi a parte + orizzonte con cancello, q 1·10⁻³ | 87,0 | 93,8 | 71,2 | 68,3 | 3,7 | 0,9 |
| v9c 36 (epoca 36) | oggi | 91,3 | 94,4 | 56,5 | 58,1 | 3,6 | 0,8 |
| v9c 36 | oggi + orizzonte con cancello | 91,4 | 94,4 | 68,2 | 66,8 | 4,3 | 0,8 |
| v9c 36 | oggi + orizzonte con cancello, q 2·10⁻⁴ | 91,3 | 94,4 | 64,2 | 63,3 | 3,9 | 0,8 |
| **v9c 36** | **buchi a parte + orizzonte con cancello** | **91,0** | 94,0 | **68,1** | **66,4** | **3,0** | 0,5 |
| v9c 36 | buchi a parte + orizzonte con cancello, q 1·10⁻³ | 91,0 | 94,0 | 71,0 | 69,3 | 3,6 | 0,5 |
| v9c 48 (epoca 48) | oggi | 89,6 | 94,5 | 57,0 | 56,1 | 3,6 | 0,7 |
| v9c 48 | oggi + orizzonte con cancello | 89,7 | 94,5 | 68,6 | 66,3 | 4,3 | 0,7 |
| v9c 48 | buchi a parte + orizzonte con cancello | 89,3 | 94,1 | 68,5 | 65,8 | 3,0 | 0,4 |
| v9c 48 | buchi a parte + orizzonte con cancello, q 1·10⁻³ | 89,4 | 94,2 | 71,2 | 69,1 | 3,7 | 0,4 |

Con "buchi a parte", in più l'1,4–1,8% delle tracce normali in movimento ha un "buco nel segnale" segnalato a parte.

La v9c lunga (§10.10, allenata fino a 24 epoche) rispetto alla v9c dell'epoca 11: +1,4 sui salti, +1,1 sulla velocità, +2,5 sulle virate, giri uguali, falsi allarmi uguali ma più stabili da un campione all'altro (2,9–3,3% contro 2,8–3,7%). Con q 1·10⁻³ arriva al 71% dei giri e al 68% delle virate con falsi in movimento 3,7% (3,4–4,0%).

**La v9c a 36 epoche è la migliore.** Rispetto alla v9c lunga trova più salti (91% contro 87%) e, già con il rilevamento di oggi, molte più virate (58% contro 49%), con gli stessi falsi allarmi. Con l'orizzonte e i buchi a parte i giri restano uguali (68%) e le virate salgono un poco (66,4% contro 65,3%). Falsi allarmi in movimento 3,0% (2,7–3,3% secondo il campione), sulle lente 0,5%. Con q 1·10⁻³: giri 71%, virate 69%, falsi 3,6% (3,3–3,8%). Anche senza contare a parte i buchi l'obiettivo si raggiunge in media con q 2·10⁻⁴ (giri 64%, virate 63%, falsi 3,9%), ma non in tutti i campioni (falsi fino al 4,3%).

**La v9c a 48 epoche non è migliore della 36** (finita alle 8 di mattina, valutata nello stesso modo). Giri, virate e falsi allarmi sono uguali a meno del rumore: con buchi a parte e orizzonte 68,5% e 65,8% contro 68,1% e 66,4%, falsi 3,0% per tutte e due. I salti invece scendono di 1,7 punti (89,3% contro 91,0%), e scendono in tutti e quattro i campioni (da −0,8 a −2,5). Lo conferma la valutazione del repo con il codice proposto, su 3.000 sequenze: 88,6% contro 90,5%. L'ELBO è un po' migliore (−18,101 contro −18,073) e la previsione è la stessa (1.450 m contro 1.457 a 1 ora). **Resto sulla v9c 36.** La continuazione fino a 60 epoche (`300s_v9c_60`) l'ho fermata all'epoca 50: ELBO −18,108, ancora in salita, ma senza guadagni sul rilevamento non vale l'ora di calcolo in più. La cartella resta e si può riprendere.

- **Obiettivo "decente" raggiunto con la v9c**, se i buchi nel segnale si contano a parte: giri lenti e virate sopra il 60% e falsi allarmi sotto il 4% in tutti e quattro i campioni (falsi in movimento 2,8 / 2,8 / 3,1 / 3,7%). Senza contare a parte i buchi, giri e virate restano sopra il 60%, ma i falsi in movimento sono 3,9–5,1% (media 4,4%). Il di più viene soprattutto dal rilevamento di oggi, che da solo fa già 3,2–4,4%.
- La v9c batte la v5 di 9 punti sui giri e di 7 sulle virate, a pari regola.
- **Come scegliere la soglia** (v9c, media di 4 campioni; fra parentesi il campione migliore e il peggiore). Più la soglia è larga, più anomalie e più falsi allarmi:

| soglia orizzonte | giri lenti | virate | falsi in movimento, buchi contati come anomalia | falsi in movimento, buchi a parte |
|---|---|---|---|---|
| senza orizzonte | 57,0 | 46,8 | 3,7 (3,2–4,4) | 2,3 (1,9–3,0) |
| q 2·10⁻⁴ | 64,6 | 58,5 | 4,0 (3,5–4,8) | 2,7 (2,4–3,3) |
| q 5·10⁻⁴ | 68,9 | 63,3 | 4,4 (3,9–5,1) | 3,1 (2,8–3,7) |
| q 7·10⁻⁴ | 70,1 | 65,5 | 4,7 (4,2–5,2) | 3,4 (3,0–3,8) |
| q 1·10⁻³ | 71,4 | 67,4 | 5,0 (4,4–5,8) | 3,8 (3,3–4,4) |
| q 2·10⁻³ | 74,1 | 70,8 | 6,4 (5,7–7,2) | 5,2 (4,6–5,8) |

  Giri e virate sono quelli con i buchi contati come anomalia; con i buchi a parte sono 0,1–0,8 punti in meno. Con i buchi a parte, q 7·10⁻⁴ resta sotto il 4% di falsi in tutti i campioni e trova il 70% dei giri e il 65% delle virate. Salti, velocità e falsi sulle navi lente quasi non cambiano con la soglia (salti 85–86%, velocità 93%, falsi lente 0,9–1,0%).
- Variazione da un campione all'altro: circa ±1 punto sulle anomalie, ±0,6 sui falsi allarmi. Sotto queste differenze non conviene trarre conclusioni.

**I salti persi (14%) sono quasi tutti all'indietro.** Il salto del test sposta la traccia di 3 km verso nord. Se la nave va verso nord (salto in avanti) se ne trova il 96%, di lato il 90%, se va verso sud (salto all'indietro) solo il 60–69%.

Esempio: nave verso sud a 10 nodi, in 5 minuti fa 1,5 km. Con il salto in avanti sembra fare 4,5 km in 5 minuti, cioè 29 nodi: impossibile, e il modello lo vede. Con il salto all'indietro sembra tornare indietro di 1,5 km alla sua velocità, come una nave che ha fatto inversione: per le posizioni è plausibile. Stona solo con la rotta dichiarata, che dice ancora sud, e questo il modello lo pesa poco. È solo un'osservazione: non ho provato correzioni.

Provato e scartato in questa parte:
- **Soglie dell'orizzonte per zona** (punteggio normalizzato con mediana e larghezza della sua casella di 0,05–1°): con caselle grandi (0,2–0,5°) qualche punto in più sulle virate a pari falsi allarmi, ma il cancello sulla velocità fa di più ed è più semplice. Insieme non migliorano in modo stabile da un campione all'altro.
- **Orizzonte di 20 o 45 minuti invece di 30** (con il cancello, v9c lunga, semi 0 e 1): a 20 minuti stessi giri e virate con 0,2–0,4 punti di falsi allarmi in meno, cioè dentro il rumore; a 45 minuti 1–3 punti in meno su giri e virate con 0,3–0,5 punti di falsi in meno, cioè solo un altro punto della stessa curva. Resto sui 30 minuti scelti prima.
- **A contrario misto** (punti sospetti dell'ELBO + punti sospetti dell'orizzonte nello stesso a contrario): peggio di oggi, perché i punti dell'orizzonte vicini sono legati fra loro e l'epsilon calibrato deve diventare severissimo.

Limiti:
- Un'anomalia vera che parte con la nave sotto i 2 nodi la vede solo il rilevamento di oggi, non l'orizzonte.
- Le anomalie del test sono inserite solo in navi ad almeno 2 nodi: il test non dice niente sulle navi più lente, né su quanto l'orizzonte servisse lì.
- **Il punteggio a orizzonte estrae a caso 8 traiettorie, e questo si sente** (misurato dopo, §10.12). Rifacendo lo stesso calcolo con estrazioni diverse (v9c 36, campione 0), l'orizzonte da solo con il cancello trova il 37–42% dei giri e il 53–55% delle virate, con falsi in movimento 0,5–1,1%. Con 16 traiettorie: 40–41% dei giri, 54–55% delle virate, falsi 0,6% sempre. Il livello medio è lo stesso. Quindi i numeri della tabella sopra hanno, oltre alla variazione fra campioni, qualche punto di rumore del calcolo sui giri. Le conclusioni non cambiano, ma differenze di 1–2 punti fra due righe non contano.

### 10.12 Proposta per il codice del repository (applicata il 9 novembre, 16 traiettorie)

**Applicata il 9 novembre mattina, dopo il tuo ok, con 16 traiettorie** (`ORIZZONTE_TRAIETTORIE = 16`). Cosa ho fatto:
- copiato prima i cinque file del repo com'erano in `~/codici/MARCS_lavoro_autonomo_scratchpad/repo_prima_della_proposta/`: per tornare indietro basta ricopiarli e togliere `test/test_v9c_orizzonte.py`;
- portato la proposta a 16 traiettorie nel codice, nella documentazione e nel notebook (rigenerato), e rifatto il diff (473 righe aggiunte, 20 cambiate);
- applicato il diff con `patch -p1` e copiato il notebook: i file del repo sono identici a quelli della proposta;
- messo i test della proposta nel repo, in `test/test_v9c_orizzonte.py`. Ci sono i 15 di prima più 2 che prima stavano solo in `prova_notebook.py`: le costanti nuove uguali fra notebook e script, e v5 e v9c come su Colab (tf_keras), compresa la base con tabella e fiducia. `test_marcs.py` non l'ho toccato;
- aggiunto in `documentazione.md` il file di test nuovo, nell'albero dei file e nella tabella delle verifiche.

Esito: `python -m unittest discover -s test` passa tutto (73 test di prima + 17 nuovi). `python valutazione/test_anomalie.py --modelli 300s_v9c_36:best`, lanciato dal repo con l'uscita in una cartella dello scratchpad (i json di `valutazione/risultati/` restano quelli di prima), dà esattamente i numeri della riga "completo, 16 traiettorie" più sotto, in 2,9 minuti. **Commit** sul branch `guglielmo`: `09d7478` è lo stato di prima della proposta, `5ab65b3` la proposta. La scelta delle origini con almeno 16 punti di storia (fine sezione) resta aperta.

Quello che segue è la descrizione della proposta com'era prima di applicarla. Le modifiche le avevo preparate in una copia nello scratchpad, senza toccare il repository. Cartella: `/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad/proposta_repo/`. Lo scratchpad sta in `/private/tmp`, che si cancella al riavvio del Mac. Per questo ho copiato codice e risultati piccoli, comprese la proposta e gli script degli esperimenti, in `~/codici/MARCS_lavoro_autonomo_scratchpad/`: fuori dal clone, fuori da iCloud e non è git (c'è un `LEGGIMI.md`).

- `train_in_locale.py` e `inferenza_locale.py`: le due copie modificate. Gli originali, uguali a quelli del repo di stanotte, sono in `originali/`.
- `test_anomalie.py`: la valutazione con le anomalie inserite, che ora prova anche il rilevamento completo (orizzonte con il cancello, buchi a parte). Si lancia con `esegui_test_anomalie.py`, che usa le copie della proposta e scrive in `risultati_test/`, non nel repo.
- `documentazione.md`: la documentazione con le aggiunte (§6.5 base del generativo v4/v5/v9c, §13 nomi nuovi, §14 buco nel segnale, fuori rotta e colonne nuove). La rifà `genera_documentazione_proposta.py` dalla documentazione del repo.
- `proposta_v9c_orizzonte.diff`: tutte le differenze dei quattro file rispetto al repo (469 righe aggiunte, 20 cambiate; 473 con le 16 traiettorie). Provato: applicato a una copia dei file del repo di stamattina, dà esattamente i quattro file della proposta.
- `test_proposta.py`: 15 test nuovi (ora nel repo in `test/test_v9c_orizzonte.py`, con altri 2).
- `MARCS_colab.ipynb`: il notebook rigenerato con le copie modificate (`genera_notebook_proposta.py`). Ha 4 celle nuove (tabella corrente, punteggio a orizzonte e i loro titoli) e 9 cambiate. Controllo fatto prima: lo stesso generatore, sugli originali, rifà esattamente il notebook attuale del repo.
- `prova_equivalenza.py`, `prova_orizzonte.py`, `prova_orizzonte_rumore.py`, `prova_notebook.py`, `costo_orizzonte.py`: le prove qui sotto.

**Cosa cambia in `train_in_locale.py`:**
- La tabella "corrente" si legge e si salva (`leggi_tabella_corrente`, `salva_tabella_corrente`). La tabella è il file `tabella_corrente.npz` salvato accanto ai pesi.
- `VRNNCell` ha tre opzioni nuove, `tabella_corrente`, `fiducia_corrente` e `fiducia_previsione`:
  - con la tabella la base segue la corrente delle rotte (`media_base_corrente`);
  - con la fiducia la rete decide quanto fidarsi della tabella (`generativa(..., fiducia=None)`: `None` usa la fiducia appresa, un numero la fissa);
  - le previsioni usano la fiducia di previsione, cioè 1.
- `build_model_from_config` riceve la tabella per i modelli v9 e v9c.
- I modelli di prima (v1–v5) non cambiano: i 73 test del repo passano anche sul codice nuovo.

**Cosa cambia in `inferenza_locale.py`:**
- Parametri nuovi:
  - `ORIZZONTE_MINUTI = 30` (`None` lo spegne);
  - `ORIZZONTE_TRAIETTORIE = 16` (8 nella prima versione della proposta);
  - `SOG_CANCELLO_ORIZZONTE = 2.0`;
  - `QUANTILE_ORIZZONTE = 5e-4`;
  - `BUCO_SEGNALE_S = 900` (`None` lo spegne).
- `carica_modello` carica da sola la tabella della v9c.
- `proietta` (e quindi `predict_nth_future_point`, la verifica e il visore) prevede con la fiducia di previsione.
- Funzioni nuove: `punteggi_orizzonte` e `soglia_orizzonte`. Come negli script di prova: centro = medoide (traiettorie: 8 negli script di prova, 16 nel repo), punteggio = −distanza / (larghezza del ventaglio + 50 m), tempi veri dei ping, soglia dai punti di validazione che passano il cancello.
- `soglie_da_validazione` aggiunge `soglie["orizzonte"]`, ma solo se il modello ha Lat/Lon/dN/dE (`FEATURE_ORIZZONTE`) e con la finestra scorrevole. La v1 non ha dN e dE: nella prima versione della proposta le sue soglie andavano in errore. Con le finestre consecutive (`valutazione/confronto_finestre.py`) la soglia si calcolava per niente, perché lì `rileva_anomalie_traccia` non usa l'orizzonte. Ho trovato e corretto tutte e due le cose stamattina, con un test.
- `rileva_anomalie_traccia` dà tre colonne nuove:
  - `punteggio_orizzonte`: il punto giudicato contro la previsione partita 6 punti prima, nella stessa finestra scorrevole, se allora la nave andava ad almeno 2 nodi;
  - `fuori_rotta`: il punteggio sta sotto la soglia;
  - `buco_segnale`: punto estremo dopo più di 15 minuti senza ping; non conta come anomalia.

  `anomalia` diventa: a contrario, oppure punto estremo che non è un buco, oppure fuori rotta, oppure salto impossibile.

**Controlli fatti:**
- **v9c dal codice nuovo = v9c degli script di prova.** Su 500 sequenze di validazione, senza estrazioni a caso, la differenza massima è 0 su tutto:
  - medie e log p del generativo con la fiducia appresa;
  - medie con la fiducia 1;
  - valori della fiducia;
  - 6 passi previsti.
- **Punteggio a orizzonte uguale a meno del caso.** Sullo stesso campione di prima (seme 0, v9c 36) i punti che passano il cancello sono gli stessi (297.693). Soglia, punteggi e quote trovate stanno dentro la variazione che si ha rifacendo il calcolo con estrazioni diverse:

  | calcolo | soglia | orizzonte da solo: giri | virate | falsi in movimento |
  |---|---|---|---|---|
  | script di prova (quello delle tabelle del §10.11) | −122,9 | 41,2% | 55,0% | 0,9% |
  | codice nuovo, 3 estrazioni diverse, 8 traiettorie | da −120,8 a −126,9 | 37,4–42,2% | 53,2–54,7% | 0,5–1,1% |
  | codice nuovo, 3 estrazioni diverse, 16 traiettorie | da −117,5 a −119,3 | 40,3–41,4% | 53,8–54,6% | 0,6% |

  Fra due estrazioni con 8 traiettorie i punteggi dei giri si somigliano poco (correlazione dei ranghi 0,78). Con 16 si somigliano di più (0,85, e 0,94 su virate e normali). **Propongo 16 traiettorie** se il tempo di calcolo va bene: stesso livello, meno caso (un allarme che c'è o non c'è a seconda dell'estrazione è brutto da spiegare).
- **La valutazione del repo con il codice proposto** (`test_anomalie.py` della proposta, lanciato con `esegui_test_anomalie.py`; dimensioni standard: 3.000 sequenze in movimento con le anomalie, 5.000 normali, soglie da 20.000; v9c 36, seme 0, quantile estremo 10⁻³) dà gli stessi numeri degli script di prova:

  | rilevamento | salti | velocità | giri lenti | virate | falsi in movimento | falsi lente |
  |---|---|---|---|---|---|---|
  | di oggi (a contrario + punto estremo) | 91,1% | 94,1% | 55,8% | 56,6% | 3,3% | 1,2% |
  | completo, 8 traiettorie | 90,5% | 93,8% | 66,6% | 65,4% | 2,7% | 0,9% |
  | completo, 16 traiettorie | 90,5% | 93,8% | 67,3% | 66,0% | 2,7% | 0,9% |
  | script di prova (§10.11, 4 semi) | 91,0% | 94,0% | 68,1% | 66,4% | 3,0% | |

  "Completo" vuol dire a contrario, oppure punto estremo che non è un buco nel segnale, oppure fuori rotta. I buchi a parte tolgono più falsi allarmi di quanti ne aggiunga l'orizzonte: in movimento si scende da 3,3% a 2,7%. Tempo: 2,5 minuti con 8 traiettorie, 3,2 con 16.
- **Tempo di calcolo** (`costo_orizzonte.py`, traccia di 288 punti = 24 ore, v9c 36, Mac occupato dal training): 0,2 s senza orizzonte, 0,4 s con 8 traiettorie, 0,5 s con 16. Tolta la prima chiamata, in cui TensorFlow prepara i calcoli per qualche secondo, l'orizzonte raddoppia il tempo, che resta piccolo.
- **Notebook come su Colab:** i test del notebook passano sul notebook proposto. Le funzioni sono uguali agli script e le celle sono Python valido. Le celle girano con tf_keras, come su Colab, e con gli stessi pesi danno gli stessi numeri del codice locale per v3, v5 e v9c. Per la v9c il controllo include la base con la tabella e la fiducia, appresa e fissa a 1. Anche i pesi salvati con tf_keras si ricaricano in locale.
- Test: i 15 nuovi e i 73 del repo passano sul codice proposto (rifatti stamattina dopo l'ultima correzione, insieme ai 5 del notebook). I test nuovi controllano:
  - tabella vuota = v5;
  - giro di −8° a 10 nodi, mezzo giro a 1,5 nodi, niente giro sotto 1 nodo;
  - fiducia appresa a zero = fiducia 1, fiducia 0 = v5;
  - salvataggio e caricamento;
  - caricamento della v9c vera;
  - forme e punti mancanti dell'orizzonte;
  - una nave che inverte la rotta ha un punteggio molto basso;
  - cancello e colonne nuove;
  - buco nel segnale;
  - orizzonte solo se il modello ha le feature (la v1 resta senza, la v5 lo ha);
  - nella valutazione, fuori rotta e buchi segnano gli stessi punti di `rileva_anomalie_traccia`.

**Cosa mancava** (i passi 1–3 sono fatti, il 9 novembre mattina; i test sono andati in un file nuovo, `test/test_v9c_orizzonte.py`, invece che in `test_marcs.py`):
1. Copiare nel repo i due file e il notebook (già rigenerato), e i test in `test_marcs.py` (più le 6 costanti nuove nella lista `COSTANTI` e v5 e v9c nella prova con tf_keras, come in `prova_notebook.py`).
2. Copiare `documentazione.md` (già pronta nella cartella).
3. Copiare `valutazione/test_anomalie.py` (già pronto nella cartella), che valuta anche l'orizzonte, il cancello e i buchi.
4. Più avanti, se serve: allenare la v9c anche con lo script ufficiale e su Colab. Vuol dire portare la perdita a più passi (`esperimento_v6.py`), la fiducia con la previsione a fiducia 1 (`esperimento_v9.py`) e il calcolo della tabella dai dati di training (`regola_corrente.py`). Per usare la v9c già allenata non serve.
5. ~~Il visore~~ (`valutazione/visore_inferenza.py`): **fatto il 9 novembre**. Calcola anche la soglia dell'orizzonte (come `soglia_orizzonte`, dalle stesse sequenze delle soglie per cella), colora i punti fuori rotta (azzurro) e i buchi nel segnale (grigio scuro, non contati come anomalie), e ha un grafico del punteggio a orizzonte con la sua soglia. Default ora v9c 36 e v5. Test in `test/test_v9c_orizzonte.py` (`TestVisoreStati`). Gli altri script di `valutazione/` funzionano anche così.

**Una scelta aperta, controllata stamattina:** la soglia dell'orizzonte viene da tutte le origini con almeno 3 punti di storia, come nella valutazione. Sulle tracce lunghe però quasi ogni origine ha 25 punti di storia. Le soglie dell'ELBO, per lo stesso motivo, usano solo i punti con almeno 16 punti di storia. Ho rifatto la soglia sui punteggi già salvati (v9c 36, 4 semi, `storia_soglia_orizzonte.py` nello scratchpad):

| origini usate per la soglia | punti | soglia | giri lenti | virate | falsi in movimento |
|---|---|---|---|---|---|
| 3–25 (oggi) | circa 300.000 | da −121 a −125 | 39–41% | 53–55% | 0,6–1,2% |
| 16–25 | circa 128.000 | da −116 a −122 | 40–43% | 54–56% | 0,7–1,4% |
| solo 25 | circa 12.700 | da −102 a −129 | 38–50% | 54–60% | 0,7–2,0% |

Con più storia i punteggi sono un po' più stretti: la soglia da 16–25 sta 3–5 punti più in alto in tutti e 4 i semi (sulla v9c 48 1–3 punti, stessa direzione), e quella di oggi è quindi un po' larga per le tracce lunghe. La differenza è piccola: 2–4 punti in più sui giri e 0,1–0,2 di falsi allarmi. La sola origine 25 lascia troppo pochi punti per un quantile così basso, e la soglia cambia molto da un seme all'altro. **Propongo le origini con almeno 16 punti di storia**, come per l'ELBO (`origine_min = STORIA_MIN_SOGLIE` in `soglie_da_validazione` con la finestra scorrevole). Non l'ho cambiato: decidi tu.

### 10.13 Bivi: quanto pesano e cosa li separa (9 novembre)

Nel visore, dove le navi si dividono in due vie, la v9c prevede una via di mezzo. Domande: quanto conta, e si può capire prima quale via prenderà la nave?

Misura (`biforcazioni.py` nello scratchpad, dati a 300 s di training e validazione, solo navi ad almeno 2 nodi):
- gruppo = casella di 0,05° × 16 direzioni, con almeno 40 punti di training. Per ogni punto si guarda l'angolo dello spostamento dopo 30 minuti o 1 ora rispetto alla rotta di partenza.
- bivio = gli angoli del gruppo si dividono in due mucchi distanti almeno 20° e ben separati (il più piccolo almeno il 15%).
- previsioni confrontate sulla validazione: va dritta, media del gruppo (quello che fa la tabella corrente), ramo più comune, ramo scelto dalla direzione di arrivo, dalla casella di 30 minuti prima o dalla velocità, e il ramo giusto (un limite: lo sa solo chi conosce il futuro).

Risultati a 1 ora, caselle di 0,05° (errori in metri):

| previsione | bivi: mediana | bivi: media | tutti i gruppi: media | ramo indovinato |
|---|---|---|---|---|
| va dritta | 7.969 | 10.794 | 4.702 | |
| media del gruppo | 4.117 | 5.568 | 2.860 | |
| ramo più comune | 2.873 | 5.426 | 2.852 | 75% |
| ramo dalla direzione di arrivo | 2.798 | 5.274 | 2.843 | 76% |
| ramo dalla casella di 30 min prima | 2.784 | 5.227 | 2.840 | 77% |
| ramo dalla velocità | 2.785 | 5.194 | 2.838 | 76% |
| ramo giusto (limite) | 2.141 | 3.402 | 2.733 | 100% |

- I bivi sono l'8% dei gruppi. Ci cade il 4,1% dei punti di validazione, che fanno l'11% dell'errore. A 30 minuti: 5% dei gruppi, 2,8% dei punti, 9% dell'errore. Con caselle di 0,1° i risultati sono gli stessi.
- Nei bivi la via di mezzo sbaglia più che scegliere un ramo: il ramo più comune toglie il 30% dell'errore mediano (da 4,1 a 2,9 km), il ramo giusto il 48%.
- Direzione di arrivo, casella di 30 minuti prima e velocità quasi non aiutano: indovinano il ramo il 76–77% delle volte, contro il 75% del ramo più comune. Quello che separa i rami non sta nella traccia della nave.
- Sul totale il guadagno è piccolo: anche sapendo il ramo giusto l'errore medio a 1 ora scende solo del 4% (da 2.860 a 2.733 m). Il bivio conta di più per il rilevatore: una nave che prende il ramo meno comune non deve sembrare fuori rotta.

Due casi del visore:
- traccia 12 (MMSI 538004060), punto 110, a 53,91 N 7,68 E, rotta 80°: la nave gira a destra di 64° e il modello va dritto come "va dritta". Nei dati di training, le navi in quel punto verso ENE (519 punti) vanno dritte nell'89% dei casi e girano a destra di più di 30° solo nell'1%. Non è un bivio della tabella ma una manovra rara: il modello fa quello che fanno quasi tutte. Potrebbe saperlo solo dal tipo di nave o dalla destinazione.
- traccia 19 (MMSI 246184000, 3,2 nodi, 17 ore): va avanti e indietro su tratti paralleli. Ha 20 punti sospetti (gialli), quasi tutti sulle virate di fine tratto, e nessuna anomalia. Dal punto 142 il modello sbaglia di 131 m a 30 minuti e di 39 m a 1 ora ("va dritta" 460 e 1.057 m), ma di 4,2 km a 2 ore ("va dritta" 2,0 km).

Cosa servirebbe: tipo di nave, lunghezza, pescaggio, destinazione e stato di navigazione. Sono nei file grezzi della DMA, non nei dati puliti (§10.1). `colonne_extra.py` è pronto per stato di navigazione, ROT, prua, tipo, lunghezza e larghezza; pescaggio e destinazione non li prende ancora.

### 10.14 Un giorno di file grezzi: i campi che ci sono davvero (22 gennaio 2025)

Con l'ok dell'utente ho scaricato un solo giorno, `aisdk-2025-01-22.zip`: 580 MB, 23 secondi di download, 3 GB una volta estratto. È il giorno della traccia 19 del visore. L'ho letto senza estrarlo con `campi_grezzi.py` (nello scratchpad, 5 minuti) e poi l'ho cancellato. Restano `campi_2025-01-22.json` e `navi_2025-01-22.csv` (una riga per nave: tipo, classe, lunghezza, larghezza, pescaggio, destinazione, stati).

Le colonne del file sono 26: `# Timestamp`, `Type of mobile`, `MMSI`, `Latitude`, `Longitude`, `Navigational status`, `ROT`, `SOG`, `COG`, `Heading`, `IMO`, `Callsign`, `Name`, `Ship type`, `Cargo type`, `Width`, `Length`, `Type of position fixing device`, `Draught`, `Destination`, `ETA`, `Data source type`, `A`, `B`, `C`, `D`. Noi ne teniamo 6.

Quanto sono piene, sui punti del nostro dataset di quel giorno (435.684 punti di 2.745 navi; tra parentesi quelli in movimento, SOG ≥ 2: 140.235 punti di 1.646 navi):

| campo | punti con il valore |
|---|---|
| tipo di nave | 97,8% (98,6%) |
| lunghezza | 96,5% (98,4%) |
| pescaggio | 73,7% (86,9%) |
| destinazione | 72,5% (87,0%) |

- Tipi dei punti in movimento: merci 37,6%, pesca 21,6%, cisterne 15,3%, passeggeri 10,6%, poi altri sotto il 3% (dragaggio, mezzi veloci, rimorchiatori, pilotine, militari).
- Tutto il file: 3.562 navi Class A/B, 486 di tipo pesca. Le Class B sono 671 e quasi tutte da diporto, a vela o da pesca (105).
- Lo stato "Engaged in fishing" lo dichiarano almeno una volta 251 navi, 215 delle quali di tipo pesca. Non è affidabile da solo: meno della metà dei pescherecci lo usa.
- La destinazione è testo libero: codici di porto (`DEBRE`), nomi (`AALBORG`) o frasi (`FISHINGGROUNDS`).

Le tracce del visore che trasmettono quel giorno:

| traccia | tipo | dimensioni | destinazione | stato dichiarato |
|---|---|---|---|---|
| 10 | passeggeri | 200 × 28 m | `SETRG<>DERSK` (Trelleborg–Rostock) | in navigazione a motore |
| 12 | merci | 190 × 24 m | `DEBRE` (Brema) | ormeggiata |
| 14 | merci | 90 × 13 m | `AALBORG` | ormeggiata |
| 16 | merci | 88 × 12 m | `DEPUT` | in navigazione, ormeggiata, all'ancora |
| 17 | pesca | 17 × 6 m | `BONNERUP STRAD` | "Engaged in fishing" tutto il giorno |
| 18 | mezzo veloce | 26 × 11 m | `DANTYSC/ESBJERG` (parco eolico DanTysk) | in navigazione a motore |
| 19 | pesca | 24 × 6 m | `FISHINGGROUNDS` | "in navigazione a motore" tutto il giorno |

- La traccia 19, quella a zig-zag, è un peschereccio. Va avanti e indietro come chi pesca, ma dichiara "in navigazione a motore": un altro esempio che lo stato non basta.
- La traccia 12 è la nave del §10.13 che gira a destra a 53,91 N 7,68 E. È un mercantile di 190 m e il 22 gennaio è ormeggiato con destinazione Brema. Se il 16 andava a Brema, la svolta verso sud-est è la strada per il Weser. La destinazione di quel giorno sta nel file del 16, che non ho scaricato.
- Le tracce 10 (traghetto) e 18 (mezzo veloce del parco eolico) spiegano i loro andirivieni.

Per usare questi campi nel modello o nella misura dei bivi servono tutti i 66 giorni: il tipo è per nave, e le sequenze di oggi (`sequences.npz`) non hanno l'MMSI. A questa velocità sono circa 25 minuti di download e qualche ora di lettura, un giorno alla volta.

### 10.15 I 66 giorni di file grezzi: le colonne in più su tutte le sequenze (9 novembre)

Con l'ok dell'utente ho scaricato tutti i 66 giorni dei 6 blocchi, uno alla volta, cancellando ogni zip dopo l'uso (`esperimenti/colonne_extra.py`, ora `dataset_dnmk/locale/colonne_extra.py`). Sono 34,9 milioni di punti a 300 s, abbinati al 100% in ogni giorno. Le colonne in più occupano 240 MB in `dataset_dnmk/dataset_pulito/300s_extra/`, fuori da git.

- **Navi:** la tabella `navi.csv` ha 31.130 navi; il tipo è noto per l'87% e i pescherecci sono 1.538.
- **MMSI:** le sequenze della v3 non avevano l'MMSI. Le ho rifatte con la funzione del training, registrando MMSI e ora di ogni punto (`sequenze_mmsi.py`). Sono identiche a quelle salvate: training 392.144, validazione 96.885, test 199.126 (6 blocchi).
- **Colonne in più:** `sequenze_extra.py` attacca a ogni sequenza tipo, categoria, classe, lunghezza e larghezza della nave, e a ogni punto stato di navigazione, ROT, prua, pescaggio e destinazione. Gli stati diversi sono 15, le destinazioni 9.752.

Quanto sono piene le colonne nel training:

| campo | dove c'è |
|---|---|
| tipo di nave | 99% delle sequenze |
| stato di navigazione | 80% dei punti |
| prua | 80% dei punti |
| pescaggio | 74% dei punti |
| destinazione | 73% dei punti |
| ROT | 71% dei punti |

Categorie delle sequenze di training: merci 27,2%, diporto 15,4%, pesca 13,5%, passeggeri 13,1%, cisterne 12,8%, servizio 12,3%, altro 4,6%, sconosciuto 1,0%.

### 10.16 Bivi: tipo di nave e destinazione aiutano poco

Ho rifatto la misura del §10.13 (`bivi_campi.py`) usando i campi nuovi per scegliere il ramo. Risultati a 1 ora, caselle di 0,05°:

| ramo scelto da | ramo indovinato | indovinato dove il campo c'è | errore mediano nei bivi | errore medio su tutti |
|---|---|---|---|---|
| ramo più comune | 74,5% | | 2.873 m | 2.852 m |
| tipo di nave | 77,8% | 79,7% (88% dei bivi) | 2.712 m | 2.824 m |
| destinazione | 76,4% | 87,7% (19% dei bivi) | 2.762 m | 2.833 m |
| destinazione, se manca il tipo | 79,1% | 81,1% (88% dei bivi) | 2.648 m | 2.815 m |
| ROT | 74,6% | 76,5% | 2.820 m | 2.848 m |
| stato di navigazione | 74,3% | 75,5% | 2.847 m | 2.848 m |
| ramo giusto (limite) | 100% | | 2.141 m | 2.733 m |

- **Destinazione:** quando c'è indovina il ramo l'88% delle volte, ma c'è solo in un bivio su cinque.
- **Tipo di nave:** aiuta un po', 78% contro 75%.
- **ROT, prua e stato:** non aiutano. Dicono cosa fa la nave adesso, non dove andrà.
- **Sul totale il guadagno resta piccolo:** l'errore medio a 1 ora scende dell'1,3% (da 2.852 a 2.815 m). A 30 minuti il quadro è lo stesso (ramo indovinato 78,6% contro 74,8%), e anche con caselle di 0,1°.

### 10.17 Tabella corrente separata per tipo di nave, senza rete

`tabella_per_tipo.py`: la tabella corrente della v9c (§10.8) contata a parte per ogni gruppo di navi. Dove il gruppo ha pochi punti si passa alla tabella unica ("poi unica"), oppure si alternano i livelli delle due tabelle ("alternata"). La prova usa la sola regola, senza rete, su 119.081 partenze in movimento della validazione.

| previsione (mediana) | 30 min | 1 h | 1 h, p90 | 1 h, quando la nave gira |
|---|---|---|---|---|
| va dritta | 598 m | 2.199 m | 13.440 m | 8.713 m |
| tabella unica (v9c) | 522 m | 1.445 m | 10.504 m | 5.143 m |
| **4 gruppi, poi unica** | **510 m** | **1.402 m** | **10.137 m** | **4.974 m** |
| 8 categorie, poi unica | 513 m | 1.417 m | 10.156 m | 5.030 m |
| pesca o no, poi unica | 512 m | 1.415 m | 10.455 m | 5.113 m |
| 3 lunghezze, poi unica | 513 m | 1.414 m | 10.314 m | 5.007 m |
| 4 gruppi × 3 lunghezze, poi unica | 512 m | 1.408 m | 10.143 m | 5.002 m |

- **I 4 gruppi:** altre (sconosciuto, diporto, servizio, altro), pesca, merci e cisterne, passeggeri.
- **Il migliore** è "4 gruppi, poi unica": −3% a 1 ora (1.402 contro 1.445 m) e −3% sulle navi che girano. Le versioni "alternata" vanno sempre un po' peggio.
- **Per categoria**, errore mediano a 1 ora, 4 gruppi contro tabella unica:
  - meglio: merci 916 contro 962 m, cisterne 1.010 contro 1.056, passeggeri 6.440 contro 7.385, diporto 2.189 contro 2.247;
  - peggio: pesca 1.984 contro 1.919, servizio 3.288 contro 3.072, altro 4.355 contro 3.939.
- **Pesca:** la previsione migliore resta "va dritta" (1.894 m). Le rotte delle altre navi non servono a un peschereccio, e nemmeno la tabella dei soli pescherecci.

### 10.18 Rilevatore della v9c 36 per tipo di nave

`falsi_per_tipo.py` divide per tipo e lunghezza della nave i risultati dei 4 campioni del §10.11: rilevamento di oggi, con orizzonte e buchi contati a parte. I totali sono quelli del §10.11.

| categoria | sequenze normali in movimento | falsi allarmi | sequenze con anomalia | salti | velocità | giri lenti | virate di 90° |
|---|---|---|---|---|---|---|---|
| tutte | 7.110 | 3,0% | 4.000 | 91,0% | 94,0% | 68,0% | 66,4% |
| merci | 2.717 | 1,7% | 1.715 | 94,8% | 96,4% | 80,3% | 85,1% |
| cisterne | 1.099 | 0,6% | 744 | 94,9% | 98,8% | 84,8% | 87,5% |
| pesca | 1.116 | 3,5% | 638 | 93,6% | 95,6% | 53,4% | 15,8% |
| passeggeri | 848 | 4,4% | 386 | 76,2% | 75,9% | 43,0% | 66,1% |
| servizio | 827 | 5,2% | 330 | 80,9% | 91,2% | 40,3% | 36,4% |
| altro | 376 | 8,8% | 152 | 77,6% | 88,8% | 40,1% | 42,1% |
| diporto | 92 | 4,3% | 25 | 88% | 92% | 32% | 4% |
| sotto 30 m | 1.697 | 5,3% | 748 | 84,9% | 91,3% | 44,7% | 17,4% |
| 30–120 m | 2.912 | 3,1% | 1.597 | 92,3% | 92,9% | 66,4% | 65,7% |
| 120 m e più | 2.438 | 1,1% | 1.632 | 92,5% | 96,4% | 81,0% | 90,3% |

I numeri sono la somma dei 4 campioni. Le sequenze di diporto in movimento sono poche e quelle con anomalia solo 25: per il diporto i numeri sono indicativi. Falsi allarmi sulle navi lente: 0,4% in tutto.

- **Merci e cisterne:** pochi falsi allarmi (0,6–1,7%) e quasi tutte le anomalie prese, virate comprese (85–88%).
- **Pescherecci:** salti e velocità presi (94–96%), ma giri solo al 53% e virate al 16%. Per un peschereccio girare è normale, e il modello lo ha imparato.
- **Passeggeri, servizio e altro:** più falsi allarmi (4–9%) e meno anomalie prese, anche tra i salti (76–81%). Traghetti e mezzi di servizio vanno avanti e indietro e cambiano spesso rotta.
- **Lunghezza:** sotto i 30 m falsi 5,3% e virate 17%; da 120 m in su falsi 1,1% e virate 90%.

**Soglie dell'orizzonte per gruppo** (`soglie_per_tipo.py`): ogni gruppo ha la sua soglia con la stessa quota di falsi, invece di una soglia sola per tutti. Non cambia niente. Con q 5·10⁻⁴ i falsi restano al 3,0%; i giri passano dal 68,0% al 68,5% e le virate dal 66,4% al 66,7%. Con q 7·10⁻⁴ e 10⁻³ è lo stesso. Scartate.

### 10.19 Errori di previsione della v9c 36 per tipo di nave

`errori_per_tipo.py` usa la stessa misura del training (partenza al punto 19, 12 passi, finestre in navigazione), ma su tutta la validazione: 59.023 finestre. Errori mediani:

| categoria | finestre | 30 min: modello | 30 min: va dritta | 1 h: modello | 1 h: va dritta | modello meglio a 1 h |
|---|---|---|---|---|---|---|
| tutte | 59.023 | 516 m | 594 m | 1.392 m | 2.195 m | 65% |
| merci | 22.545 | 369 m | 392 m | 977 m | 1.392 m | 63% |
| cisterne | 9.050 | 399 m | 444 m | 1.071 m | 1.591 m | 64% |
| diporto | 8.508 | 792 m | 889 m | 2.166 m | 2.692 m | 63% |
| pesca | 7.741 | 528 m | 495 m | 1.807 m | 1.903 m | 63% |
| passeggeri | 6.054 | 1.401 m | 3.280 m | 3.239 m | 10.889 m | 81% |
| servizio | 3.253 | 854 m | 1.159 m | 2.520 m | 4.454 m | 69% |
| altro | 1.539 | 790 m | 1.115 m | 2.190 m | 4.881 m | 70% |

- **Pesca:** è l'unico caso in cui il modello a 30 minuti fa peggio di "va dritta" (528 contro 495 m), e anche a 1 ora vince di poco (1.807 contro 1.903 m).
- **Passeggeri:** errori più grandi di tutti (3,2 km a 1 ora), ma è dove il modello batte di più la regola: i traghetti girano sempre negli stessi porti.
- **Partenza al punto 10:** stessi numeri.

### 10.20 v10, v10b, v10c: il tipo di nave dentro il modello (9 novembre)

La **v10** è la v9c 36 con in più la nave:
- 11 colonne attaccate a ogni punto: gruppo, categoria (una colonna per ognuna delle 8 categorie), lunghezza in scala logaritmica fino a 400 m e "lunghezza nota". Entrano nella rete passando da un MLP di 32 neuroni.
- La tabella corrente è separata per gruppo di navi (altre, pesca, merci e cisterne, passeggeri). Dove il gruppo non ha la casella si passa alla tabella di tutte le navi.

Fine-tuning dalla v9c 36: lr 5·10⁻⁵, 12 epoche, pazienza 3, learning rate dimezzato dopo 2 epoche senza miglioramento. Oggi la stessa ricetta è `--variante v10 --da 300s_v9c_36` (documentazione §6.3).

- **v10:** dove un gruppo ha poche navi, la sua tabella dà svolte grandi e sbagliate. Sulla pesca i salti presi scendono dal 93,6% all'83,1%.
- **v10b:** tabella propria solo per merci e cisterne e per i passeggeri; pesca e altre usano la tabella unica.
- **v10c:** la v10b, con in più le caselle dei due gruppi con pochi punti tirate verso la tabella unica: svolta = svolta della tabella unica + n / (n + 10) × (differenza fra gruppo e tabella unica). Esempio: una casella con 10 punti fa metà e metà; con 90 punti conta al 90% il gruppo.

**Rilevamento** (stesso rilevatore e stessi campioni del §10.18, semi 0–3: 4.000 sequenze con anomalia e 7.110 normali in movimento; di queste, 638 e 1.116 di pescherecci):

| modello | salto | velocità | giri lenti | virata 90° | falsi in movimento | pesca: salto | pesca: giri | pesca: virata | pesca: falsi |
|---|---|---|---|---|---|---|---|---|---|
| v9c 36 | 90,9% | 94,3% | 68,3% | 66,4% | 3,0% | **93,6%** | 53,1% | 16,5% | 3,5% |
| v9c 48 | 89,2% | 94,5% | 68,5% | 65,8% | 3,0% | 92,8% | 54,1% | 17,4% | 3,9% |
| v10 | 88,3% | 93,4% | 69,5% | 65,2% | 2,8% | 83,1% | 53,4% | 13,6% | 3,9% |
| v10b | 90,0% | 93,6% | 69,8% | 65,6% | 2,9% | 86,8% | 54,2% | 14,3% | 3,6% |
| v10c | **91,8%** | 94,5% | **70,4%** | 66,9% | 2,9% | 90,4% | 54,9% | 15,2% | 3,8% |

**Previsione** (errore mediano a 1 ora, stessa misura del §10.19):

| modello | tutte | pesca | merci | passeggeri |
|---|---|---|---|---|
| v9c 36 | 1.392 m | 1.807 m | 977 m | 3.239 m |
| v10 | 1.341 m | 1.841 m | 925 m | 2.986 m |
| v10b | 1.332 m | 1.817 m | 926 m | 2.995 m |
| v10c | 1.351 m | 1.809 m | 949 m | 2.978 m |

**Confronto appaiato v9c 36 contro v10c** (stesse sequenze: quante anomalie prende solo l'uno o solo l'altro; test di McNemar):

| | salto | giri lenti | virata 90° | falsi allarmi |
|---|---|---|---|---|
| tutte | solo v9c 36: 77, solo v10c: 116 (p = 0,006) | 50 contro 135 (p < 0,001) | 105 contro 127 (p = 0,17) | 48 contro 42 (p = 0,60) |
| pesca | **24 contro 4 (p < 0,001)** | 4 contro 15 (p = 0,019) | 17 contro 9 (p = 0,17) | 5 contro 8 (p = 0,58) |
| passeggeri | 13 contro 34 (p = 0,003) | 9 contro 10 (p = 1) | 9 contro 32 (p < 0,001) | 11 contro 17 (p = 0,35) |

**Scelta: resta la v9c.**
- Sul totale la v10c è meglio, ma il merito è di passeggeri e merci.
- Sulla pesca, che è il nostro caso d'uso, prende meno salti, e non per caso: 24 sequenze prese solo dalla v9c 36, 4 solo dalla v10c.
- Guadagna sui giri lenti (15 contro 4) e prevede uguale (1.809 contro 1.807 m a 1 ora).
- In più la v9c non ha bisogno del tipo di nave dichiarato.

Le v10 restano come varianti (`--variante v10`, `v10b`, `v10c`) e i loro pesi sono in `training/checkpoints`.

### 10.21 Il codice del training diviso per argomento (9 novembre sera)

Prima ogni modello nuovo era uno script a parte in `esperimenti/` (`esperimento_v6.py`, `v9`, `v10`, ...), con la sua copia della cella e del training. Ora c'è un codice solo, in `training/solo_training_locale/`:
- `dati.py`, `tabella_corrente.py`, `modello.py`, `allenamento.py` e `train_in_locale.py`, più `inferenza_locale.py`;
- le versioni sono varianti (`VARIANTI`) scelte da terminale, con un'opzione per ogni pezzo;
- ogni modello in `training/checkpoints` si rifà con un comando (la tabella è nella documentazione, §6.3);
- `dati_usati.json` salva il comando e il commit del codice;
- il notebook Colab si genera dai file con `training/colab/genera_notebook.py`.

Verifiche:
- **Inferenza:** con il codice nuovo, la v3 e la v9c 36 su 4 navi dell'ultimo blocco di validazione danno gli stessi numeri del codice di prima. Soglie, punteggi, sospetti, anomalie e previsione: zero differenze.
- **Notebook:** le celle girano con tf_keras come su Colab. Training di v9c e v10c per 2 epoche, poi la ripresa dall'epoca 3.
- **Test:** passano tutti i 91. Commit `44d0752`.
- Gli script degli esperimenti in `esperimenti/` restano come archivio, scritti per il codice di prima (commit `95856d0`; `esperimenti/LEGGIMI.md` dice come rifarli). Quelli diventati codice da usare sono stati spostati o sostituiti:
  - le colonne AIS in più (`colonne_extra.py`, `sequenze_mmsi.py`, `sequenze_extra.py`) in `dataset_dnmk/locale/`. `sequenze_mmsi.py` andava corretto: dopo la divisione la funzione da intercettare sta in `dati.py`. Rifatto sulle sequenze del test, dà MMSI e ore identici;
  - `esperimento_v10*.py` con `--variante v10 / v10b / v10c`;
  - `rilevatore_v10.py` e `falsi_per_tipo.py` con `valutazione/rilevamento_per_tipo.py`. Con i moduli ufficiali, dai punteggi vecchi rifà le stesse tabelle (130 valori su 130 per v9c 36 e v10c) e il confronto appaiato del §10.20, che ora fa da solo con più modelli. Ricalcolando i punteggi, ELBO e soglie della v9c 36 sono identici, mentre l'orizzonte cambia di rumore Monte Carlo (8 traiettorie: altri campioni casuali). Sulla v9c 36 con 4 semi i conteggi cambiano in tutto di 110 fra vecchio e nuovo, contro i 285 fra due calcoli nuovi con semi diversi;
  - `errori_per_tipo.py` con `valutazione/errori_per_tipo.py`: stessi numeri su v9c 36 e v10c.

### 10.22 La v9c allenata da zero con lo script ufficiale (9–10 novembre)

La v9c 36 è nata a pezzi: la v5 allenata, poi il fine-tuning con la tabella corrente (§10.9) e la continuazione fino a 36 epoche (§10.10). Con il codice diviso (§10.21) la stessa ricetta si lancia con un comando solo, partendo da zero. La domanda: viene un modello uguale o migliore?

Comando (dalla radice del repo):

```bash
python training/solo_training_locale/train_in_locale.py --variante v9c --sequenze 300s_v3 --cartella 300s_v9c_zero --epoche 60
```

Learning rate 10⁻⁴, dimezzato dopo 3 epoche senza miglioramento, stop dopo 6. Il training è partito da una copia congelata del codice (`training/in_corso_v9c_zero`, fuori da git), perché TensorFlow rilegge i file `.py` quando ricostruisce il grafo e il codice nel frattempo cambiava. In tutto 382 minuti. `dati_usati.json` nella cartella del modello salva il comando e il commit del codice (`44d0752`).

**Andamento** (validazione):

| epoca | ELBO | errore a 1 ora |
|---|---|---|
| 12 | −17,196 | 1.513 m |
| 24 | −17,685 | 1.487 m |
| 36 | −17,916 | 1.467 m |
| 48 | −18,090 | 1.446 m |
| 60 | **−18,185** | **1.438 m** |
| v9c 36 | −18,073 | 1.457 m |

Il learning rate non è mai sceso: all'epoca 60 il modello migliorava ancora. All'epoca 60 ha già l'ELBO e l'errore a 1 ora migliori della v9c 36.

**Rilevamento** (`valutazione/rilevamento_per_tipo.py`, stesso rilevatore e stessi campioni del §10.18, semi 0–3). La riga della v9c 36 è ricalcolata con lo script nuovo e differisce di qualche decimo dal §10.20 (rumore Monte Carlo dell'orizzonte, §10.21):

| modello | salto | velocità | giri lenti | virata 90° | falsi in movimento | pesca: salto | pesca: giri | pesca: virata | pesca: falsi |
|---|---|---|---|---|---|---|---|---|---|
| v9c 36 | **90,8%** | 94,3% | **68,0%** | **66,3%** | 2,9% | **93,7%** | 53,0% | 16,3% | 3,5% |
| da zero, epoca 24 | 77,6% | 96,0% | 65,1% | 57,9% | 2,3% | 64,7% | 52,8% | 12,5% | 3,1% |
| da zero, epoca 36 | 78,3% | 96,4% | 67,9% | 59,7% | 2,6% | 75,2% | 56,0% | 12,9% | 3,0% |
| da zero, epoca 60 | 87,0% | 94,8% | 66,3% | 64,5% | 2,8% | 87,6% | 50,0% | 16,6% | 4,1% |

**Previsione** (errore mediano a 1 ora, `valutazione/errori_per_tipo.py`):

| modello | tutte | pesca | merci | passeggeri |
|---|---|---|---|---|
| v9c 36 | 1.392 m | 1.807 m | 977 m | 3.239 m |
| da zero, epoca 24 | 1.420 m | 1.891 m | 1.003 m | 3.413 m |
| da zero, epoca 36 | 1.403 m | 1.835 m | 991 m | 3.476 m |
| da zero, epoca 60 | 1.399 m | 1.838 m | 1.003 m | 3.229 m |

Su tutta la validazione la previsione è uguale a quella della v9c 36. Il log del training la dava migliore (1.438 contro 1.457 m), ma lì l'errore si misura su 12.000 sequenze di validazione prese a caso, non su tutte.

**Confronto appaiato v9c 36 contro la v9c da zero all'epoca 60** (quante anomalie prende solo l'una o solo l'altra; test di McNemar):

| | salto | giri lenti | virata 90° | falsi allarmi |
|---|---|---|---|---|
| tutte | solo v9c 36: 288, solo da zero: 135 (p < 0,001) | 179 contro 114 (p < 0,001) | 244 contro 168 (p < 0,001) | 72 contro 67 (p = 0,73) |
| pesca | **52 contro 13 (p < 0,001)** | 30 contro 11 (p = 0,004) | 19 contro 21 (p = 0,87) | 6 contro 13 (p = 0,17) |
| passeggeri | 72 contro 33 (p < 0,001) | 15 contro 20 (p = 0,50) | 26 contro 32 (p = 0,51) | 17 contro 15 (p = 0,86) |

Sulle velocità incoerenti la v9c da zero ne prende un po' di più (61 contro 39, p = 0,035).

**Cosa dice, a 60 epoche:**
- **ELBO migliore non vuol dire rilevamento migliore.** All'epoca 60 la v9c da zero ha l'ELBO migliore della v9c 36 (−18,185 contro −18,073), ma prende meno salti (87,0% contro 90,8%; sulla pesca 87,6% contro 93,7%, con 52 sequenze prese solo dalla v9c 36 e 13 solo dalla da zero), meno giri lenti e meno virate. Era già successo con la v9c 48 (§10.11).
- **I salti salgono con le epoche:** 77,6% all'epoca 24, 78,3% alla 36, 87,0% alla 60 (sulla pesca 64,7%, 75,2%, 87,6%). Giri, virate e falsi allarmi cambiano poco. Contando anche le 28 epoche della v5 da cui parte, la v9c 36 ha 64 epoche di training: con un numero di epoche simile (60) la da zero resta sotto di 4 punti sui salti.
- Una differenza che si legge dai log: la v9c 36 viene da 28 epoche della v5 con learning rate 10⁻⁴ e poi da 36 epoche di v9c con 5·10⁻⁵, dimezzato a 2,5·10⁻⁵ dall'epoca 26 (64 epoche in tutto). La v9c da zero ha fatto 60 epoche tutte con 10⁻⁴. La continuazione serve a vedere che cosa succede quando il learning rate scende.

**Continuazione fino a 100 epoche** (`300s_v9c_zero_lungo`): la stessa ricetta, ripresa dall'epoca 61 su una copia della cartella `300s_v9c_zero` (il log delle prime 60 epoche è `training_output_epoche_1_60.log`), con `--cartella 300s_v9c_zero_lungo --epoche 100`. Il codice congelato era quello del commit, a parte una riga di commento in `dati.py`. In tutto 226 minuti. Il learning rate si è dimezzato tre volte; il training non si è mai fermato da solo e l'epoca migliore è l'ultima, la 100.

| epoca | learning rate | ELBO | errore a 1 ora (log) |
|---|---|---|---|
| 60 | 10⁻⁴ | −18,185 | 1.438 m |
| 66 | 10⁻⁴ | −18,230 | 1.428 m |
| 71 | 5·10⁻⁵ (dall'epoca 70) | −18,273 | 1.429 m |
| 76 | 2,5·10⁻⁵ (dalla 75) | −18,295 | 1.421 m |
| 88 | 1,25·10⁻⁵ (dalla 87) | −18,327 | 1.423 m |
| 100 | 1,25·10⁻⁵ | **−18,335** | 1.403 m |

Rilevamento e previsione, con le stesse misure di sopra (l'errore a 1 ora è su tutta la validazione):

| modello | ELBO | salto | velocità | giri lenti | virata 90° | falsi | pesca: salto | pesca: giri | pesca: virata | pesca: falsi | 1 ora | pesca: 1 ora |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v9c 36 | −18,073 | **90,8%** | 94,3% | **68,0%** | **66,3%** | 2,9% | **93,7%** | **53,0%** | 16,3% | 3,5% | 1.392 m | 1.807 m |
| da zero, 60 | −18,185 | 87,0% | 94,8% | 66,3% | 64,5% | 2,8% | 87,6% | 50,0% | 16,6% | 4,1% | 1.399 m | 1.838 m |
| da zero, 76 | −18,295 | 88,1% | 94,9% | 66,0% | 62,7% | 2,8% | 88,6% | 48,1% | 16,5% | 3,8% | 1.383 m | 1.794 m |
| da zero, 100 | **−18,335** | 90,3% | **95,4%** | 66,9% | 65,0% | 2,8% | 90,8% | 48,7% | **18,2%** | 3,9% | **1.382 m** | **1.788 m** |

**Confronto appaiato v9c 36 contro la v9c da zero all'epoca 100:**

| | salto | velocità | giri lenti | virata 90° | falsi allarmi |
|---|---|---|---|---|---|
| tutte | solo v9c 36: 203, solo da zero: 181 (p = 0,28) | 32 contro 77 (p < 0,001) | 184 contro 141 (p = 0,020) | 255 contro 201 (p = 0,013) | 75 contro 69 (p = 0,68) |
| pesca | 39 contro 20 (p = 0,018) | 5 contro 5 | **41 contro 14 (p < 0,001)** | 19 contro 31 (p = 0,12) | 6 contro 11 (p = 0,33) |
| passeggeri | 47 contro 46 (p = 1) | 9 contro 17 (p = 0,17) | 15 contro 23 (p = 0,26) | 41 contro 38 (p = 0,82) | 16 contro 11 (p = 0,44) |

**Cosa dice, a 100 epoche:**
- **Sul totale ci arriva quasi:** salti uguali (90,3% contro 90,8%, differenza non significativa), più velocità incoerenti (95,4% contro 94,3%), previsione un po' migliore (1.382 contro 1.392 m a 1 ora; pesca 1.788 contro 1.807, passeggeri 3.187 contro 3.239). Prende però un punto in meno di giri lenti e di virate.
- **Sulla pesca resta sotto:** giri lenti 48,7% contro 53,0% (41 sequenze prese solo dalla v9c 36, 14 solo dalla da zero) e salti 90,8% contro 93,7% (p = 0,018; con tanti confronti un p così da solo è debole). Le virate dei pescherecci sono un po' di più (18,2% contro 16,3%), ma non in modo significativo.
- **L'ELBO continua a non dire chi rileva meglio:** la 100 ha l'ELBO migliore di tutti i modelli (−18,335) e sulla pesca rileva meno della v9c 36 (−18,073). Dalla 60 alla 76 l'ELBO migliora di 0,11, i salti salgono di un punto e le virate scendono di due.
- I salti presi sono saliti dall'87,0% (epoca 60) all'88,1% (76) e al 90,3% (100) mentre il learning rate scendeva. Da questi dati non si separa l'effetto del learning rate da quello delle epoche in più.

**Scelta: resta la v9c 36** (`300s_v9c_36`), perché sulla pesca, il nostro caso d'uso, prende più giri lenti e più salti. La v9c da zero a 100 epoche (`300s_v9c_zero_lungo`) è un'alternativa quasi alla pari sul totale. Si rifà con lo script ufficiale e un comando solo, ripreso dalla 61 con `--epoche 100`, ma richiede circa 10 ore su questo Mac (382 + 226 minuti). La ricetta della v9c 36 (v5 per 28 epoche, poi `--variante v9c --da <cartella della v5> --pesi-da 28 --lr 5e-5` fino a 36 epoche, documentazione §6.3) con il codice di oggi è stata provata solo per 2 epoche (§10.21), non per intero.

## 11. Cosa resta da decidere

- ~~Download dei 66 file AIS giornalieri~~: **fatto il 9 novembre** con l'ok dell'utente (§10.14–10.15). Tipo e destinazione separano poco i bivi (§10.16); tipo e lunghezza della nave sono entrati nelle v10 (§10.20), che sulla pesca non battono la v9c.
- **"Fermi fuori"** (§10.4): già nel codice del repository con i test; si spegne con `SOG_FERMO_CONTRARIO = None`. Da confermare.
- **Quale modello adottare.** La mia proposta è la v9c a 36 epoche (`300s_v9c_36`, §10.10 e §10.11): previsione molto migliore, ELBO migliore, più salti, giri lenti e virate trovati, con falsi allarmi simili alla v5. La v6 si può lasciare da parte. La continuazione a 48 epoche (`300s_v9c_48`) ha l'ELBO un po' migliore ma non trova di più (un po' meno salti): resta la 36. Le v10, con il tipo di nave nel modello, sulla pesca prendono meno salti (§10.20): resta la v9c. La v9c allenata da zero con lo script ufficiale ha l'ELBO migliore, ma rileva meno sulla pesca anche dopo 100 epoche (`300s_v9c_zero_lungo`: giri lenti 48,7% contro 53,0%, salti 90,8% contro 93,7%): resta la 36 (§10.22). Da decidere: rifare per intero con lo script ufficiale la ricetta della v9c 36 (v5 28 epoche + v9c 36 epoche, circa 7 ore) per confermare che si riproduce.
- ~~Portare la v9c nel codice del repository~~: **fatto il 9 novembre mattina** (§10.12), con 16 traiettorie e i test nuovi in `test/test_v9c_orizzonte.py` (commit `5ab65b3`). Dal 9 novembre sera la v9c si allena anche con lo script ufficiale (`--variante v9c`, §10.21) e con il notebook Colab, che ha le stesse funzioni (provato con tf_keras per 2 epoche e la ripresa); il training da zero è nel §10.22.
- **Il punteggio a orizzonte** (§8, §10.11) aiuta su giri lenti e virate; con il cancello sulla velocità (almeno 2 nodi alla partenza, quantile 5·10⁻⁴) aggiunge solo 0,5–0,8 punti di falsi allarmi. **Entrato nel repo con 16 traiettorie** (§10.12; si spegne con `ORIZZONTE_MINUTI = None`). Resta aperta la soglia dalle origini con almeno 16 punti di storia (fine del §10.12).
- **Buchi nel segnale contati a parte** (§10.11): i punti estremi dopo un buco di più di 15 minuti diventano "buco nel segnale" e non anomalia di movimento. Toglie circa 1,3 punti di falsi allarmi. È entrato nel repo con la proposta (§10.12) ed è acceso; si spegne con `BUCO_SEGNALE_S = None`. Da confermare.
- **Commit del 9 novembre** sul branch `guglielmo` (non mandati su GitHub): `09d7478` v2–v5, `5ab65b3` v9c con orizzonte e buchi, `b8a557b` modelli v2–v9c, poi gli esperimenti per tipo di nave e le v10 (fino a `95856d0`) e il codice diviso (`44d0752`); il 9–10 novembre la valutazione per tipo con i moduli ufficiali (`f6239c9`), la v9c da zero (`b9dcc94`), la sua valutazione (`ad1d617`, `a240c7b`) e la continuazione fino a 100 epoche (`373ffcf`). Dei modelli in `training/checkpoints` sono in git i file piccoli (configurazione, statistiche, tabella corrente, pesi migliori, andamento del training); le sequenze e i pesi di ogni epoca restano fuori per il `.gitignore`.
- **Regole sulla pesca illegale (fase 3):** da discutere con Pietro.
