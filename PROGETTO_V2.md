# MARCS v2 — progetto dei fix

Ramo `guglielmo`. Punto di partenza: la verifica del modello attuale (v1, epoca 40) fatta con
`valutazione/verifica_inferenza.py` sul blocco di validazione di marzo (20.000 sequenze di navi
mai viste in training). Il modello v1 resta com'è in `training/checkpoints/300s`: il v2 si allena
in `training/checkpoints/300s_v2`, così i due si possono confrontare.

## Cosa non va nel v1 (misurato)

| Problema | Misura |
|---|---|
| Training instabile | loss migliore all'epoca 22 (−14,57), crollo all'epoca 29 (−6,7), epoca 40 peggio della 20 |
| Navi ferme "più normali" | 55% delle sequenze sono ferme; punteggio mediano 17,2 (ferme) contro 12,5 (in movimento) |
| Posizione imprecisa | errore sul punto dopo (5 min) 0,97 km per navi a 2 nodi o più; la regola "va dritta" sbaglia di 33 m |
| Previsione a 1 ora | 11,7 km con la storia; "va dritta" 2,7 km |
| Codice di inferenza del notebook | indice fuori dall'array (`predicted_means[0, n]`), storia buttata (parte dal solo ultimo punto), soglia di 3 std che non vede mai la posizione, funzione `detect_anomalies_for_sequence` inesistente, `reduce`/`op` non importati nell'a contrario |
| Nessun test | non c'è nessun test nel repo |

## Fix

### F1 — Navi ormeggiate fuori, navi all'ancora dentro
- Regola su ogni finestra di 32 punti: **ormeggiata** se tutti i punti stanno entro **30 m** dalla
  posizione mediana e la velocità resta sempre **sotto 0,5 nodi**. Le finestre ormeggiate escono da
  training, statistiche e validazione; quelle all'ancora (che girano attorno all'ancora per decine
  o centinaia di metri) restano.
- Perché così e non con lo stato di navigazione: nei CSV puliti lo stato non c'è, le navi di classe
  B non lo trasmettono e quelle di classe A lo impostano a mano.
- Evidenza (blocco di marzo, sequenze con velocità massima sotto 2 nodi): l'89% sta entro 20 m con
  velocità 0. Le celle più frequenti di quelle entro 30 m sono porti (Esbjerg, Hirtshals,
  Copenaghen, Aarhus, Grenaa, Thyborøn, Hanstholm, Frederikshavn, Hvide Sande); quelle che si
  muovono fra 30 m e 1 km stanno nelle rade (Skagen, Göteborg, Rostock) e sui campi petroliferi
  del Mare del Nord.
- In inferenza le finestre ormeggiate non vengono valutate: escono marcate come "ormeggiata".
- Costanti: `MOORED_RADIUS_M = 30`, `MOORED_SOG_MAX = 0.5`.

### F2 — Spostamento oltre alla posizione
- Due feature nuove: **dN** e **dE**, i metri percorsi verso nord e verso est dal punto prima.
  Ordine delle feature v2: `Latitude, Longitude, dN, dE, SOG, COG_sin, COG_cos, delta_t` (8).
- Perché: la posizione assoluta è normalizzata su tutta la Danimarca (1 deviazione standard ≈ 130
  km), quindi 1 km di errore pesa quasi zero nella loss. Lo spostamento in 5 minuti ha una scala di
  circa 1 km, quindi 10 m diventano visibili.
- Primo punto della finestra e righe di riempimento: spostamento 0 (come già `delta_t`).
- Posizione prevista = ultima posizione + spostamenti previsti.

### F3 — Pavimento della deviazione standard in unità fisiche
- Oggi `sigma_min = 1e-4` in unità normalizzate per tutte le feature: per la latitudine sono 13 m,
  e una nave ferma prende punteggi altissimi (fino a +8,3 per feature).
- v2: pavimento per feature, dato in unità fisiche e convertito con le statistiche:
  Lat/Lon 500 m, dN/dE 10 m, SOG 0,1 nodi, COG_sin/COG_cos 0,01, delta_t 5 s.
  La posizione assoluta dice "in che zona" (scala di 1 km, come le celle di GeoTrackNet), il
  movimento fine lo dicono dN/dE.

### F4 — Training stabile e scelta dell'epoca
- Clipping del gradiente **globale** (`tf.clip_by_global_norm`, 5) invece che tensore per tensore.
- **Validazione a ogni epoca** sulle navi di validazione (stesso filtro F1), con loss nel log.
- Salvataggio di `weights_best.weights.h5` quando la validazione migliora; **learning rate dimezzato**
  dopo 3 epoche senza miglioramento (minimo 1e-5); **stop** dopo 6 epoche senza miglioramento;
  massimo 40 epoche. Il resume continua a funzionare.

### F5 — Configurazione salvata col modello
- `config.json` nella cartella del checkpoint: feature, pavimenti, filtro, iperparametri.
  Verifica e inferenza ricostruiscono il modello da lì, quindi caricano sia il v1 (senza
  `config.json`, valori di allora) sia il v2.
- Le statistiche si calcolano dalle sequenze tenute (dopo il filtro F1), non da tutte le righe dei CSV.

### F6 — Inferenza
- Funzioni nuove in `training/solo_training_locale/inferenza_locale.py`, copiate uguali nel
  notebook:
  - dalla traccia di una nave alle finestre (stesso taglio del training);
  - punteggio per passo con la storia (ELBO per passo, come GeoTrackNet);
  - previsione di n passi che prima legge tutta la storia e poi genera.
- Le funzioni di Pietro restano con lo stesso nome ma corrette: `predict_nth_future_point` (storia
  + indice giusto), `detect_anomaly_future_prediction` (punteggio contro soglia),
  `evaluate_prediction_accuracy` (dati veri, regole di confronto).

### F7 — Rilevamento anomalie (schema GeoTrackNet)
- Soglie per cella di 0,1° calcolate sulle navi di validazione: un punto è sospetto se il suo
  punteggio sta sotto il 10° percentile della sua cella (celle con pochi dati: soglia globale).
- A contrario sulle sequenze di punti sospetti (funzioni di Pietro, con gli import sistemati).
- L'a contrario gira sui sospetti di **tutta la traccia** (pezzo per pezzo fra due buchi di tempo),
  non finestra per finestra: il punteggio si calcola a finestre di 32 punti come nel training, ma un
  tratto anomalo a cavallo di due finestre resta un tratto solo. Trovato dopo il training con
  l'esempio del notebook (velocità falsata su 25 punti): finestra per finestra, con epsilon 1e-9,
  ne segnava 1 su 25; sulla traccia intera 23 su 25 (e 2 punti sui 2.702 fuori dal tratto).
- `CONTRARIO_EPSILON = 1e-9` come GeoTrackNet, scelto dopo il training con la prova delle anomalie
  inserite: è l'epsilon più grande con falsi allarmi ≤ 1% sulle sequenze di calibrazione. Lo 0,0091
  del codice di Pietro, col modello v2, dava allarmi sul 7,5% delle sequenze normali (1e-9: 0,7%).

### F7b — Punto estremo (aggiunto durante la verifica)
- Trovato con la prova delle anomalie inserite (modello v2 all'epoca 2): il **salto di posizione**
  di 3 km rende strano **un punto solo** (quello del salto; dopo, spostamenti e velocità tornano
  normali). Il suo punteggio è bassissimo (mediana −267, mentre lo 0,1% più basso dei punti normali
  parte da −38), ma l'a contrario per costruzione ignora un sospetto isolato: rilevato nell'1% dei
  casi, quanto i falsi allarmi.
- Regola in più: un punto è **anomalia anche da solo** se il suo punteggio sta sotto la soglia
  **estrema**, il quantile `QUANTILE_ESTREMO = 1e-3` (lo 0,1% più basso) di tutti i punteggi
  normali di validazione. Il valore è scelto dopo il training su una griglia (1e-3, 3e-4, 1e-4,
  1e-5): con 1e-3 i salti di 3 km si trovano nel 74% dei casi (3e-4: 21%, 1e-4: 3%), mentre i
  falsi allarmi salgono di poco (sequenze normali in movimento 2,4% invece di 1,7%). Il primo
  valore provato, 1e-4, era troppo basso: in quella coda finiscono soprattutto gli errori veri dei
  dati AIS (punti che saltano di centinaia di km, vedi Risultati). Si calcola insieme alle soglie per cella (`calcola_soglie`, chiave
  `"estrema"`); `rileva_anomalie_traccia` aggiunge la colonna `estremo` e `anomalia` = a contrario
  oppure estremo. `detect_anomaly_future_prediction` (un punto solo) risponde "anomalo" sotto la
  soglia estrema; sotto quella della cella il punto è solo sospetto (ci finisce 1 punto normale su 10).
- Niente da riallenare: cambia solo l'inferenza.

### F8 — Test
- Test unitari (`test/test_marcs.py`, solo libreria standard `unittest`): feature e spostamenti,
  filtro ormeggio, statistiche con maschera, pavimento di sigma, salvataggio e caricamento,
  forme e indici dell'inferenza, a contrario, e uguaglianza fra le funzioni dello script e quelle
  del notebook.
- Prova funzionale con **anomalie inserite** in tracce vere di validazione (salto di posizione,
  velocità incoerente, nave che gira lenta in tondo in mezzo a una rotta): quante ne trova e
  quanti falsi allarmi dà sulle tracce non toccate.

## Criteri per dire "funziona"

Fissati prima del training:

1. Training senza crolli; epoca migliore scelta dalla validazione.
2. Punto dopo (5 min), navi a 2 nodi o più: errore molto sotto il v1 (0,97 km); obiettivo: stesso
   ordine di grandezza della regola "va dritta" (decine di metri).
3. Previsione a 1 ora con la storia: meglio del v1 (11,7 km); obiettivo: vicino a "va dritta" (2,7 km).
4. Punteggi: le navi lente rimaste (all'ancora) non devono essere sistematicamente "più normali"
   di quelle in movimento come nel v1.
5. Le funzioni di inferenza del notebook girano su dati veri senza errori.
6. Anomalie inserite: rilevate in buona parte con pochi falsi allarmi sulle tracce normali.
7. Tutti i test unitari passano.

## Risultati

Training del 2026-11-07/08 in `training/checkpoints/300s_v2` (CPU, 212,9 minuti). Misure con
`valutazione/verifica_inferenza.py` (20.000 sequenze di validazione, K=16) e
`valutazione/test_anomalie.py` (soglie su 4 blocchi di validazione, prova sugli altri 2); risultati
in `valutazione/risultati/300s/`. Il v1 è l'epoca 40 di `training/checkpoints/300s` (tra parentesi
l'epoca 22, la sua migliore).

### Criteri

| # | Criterio | v1 | v2 | Esito |
|---|---|---|---|---|
| 1 | Training senza crolli, epoca scelta dalla validazione | crollo all'epoca 29 | 40 epoche, migliore la 40 (val −18,01; epoca 1: −8,76); picchi isolati rientrati all'epoca dopo (sotto) | sì |
| 2 | Punto dopo (5 min), navi a 2 nodi o più, mediana | 0,974 km (0,652) | **0,079 km**; "va dritta" 0,037 km | sì: 12 volte meglio, stesso ordine di "va dritta" ma ancora il doppio |
| 3 | Previsione a 1 ora con la storia, mediana | 11,84 km (7,01) | **3,46 km**; "va dritta" 2,53 km | in parte: 3,4 volte meglio del v1, ma ancora peggio di "va dritta" |
| 4 | Navi lente non più "normali" di quelle in movimento (ELBO mediano) | lente 10,14, movimento 11,56, ormeggiate 16,23 | lente 19,61, movimento 19,59 | sì (le ormeggiate restano più alte, 26,21, ma in inferenza non vengono valutate) |
| 5 | Funzioni di inferenza del notebook su dati veri | indice fuori dall'array, funzione inesistente | notebook eseguito tutto (tranne pip/Drive/training) in locale con tf_keras come su Colab | sì (non provato su Colab vero) |
| 6 | Anomalie inserite trovate, pochi falsi allarmi | vedi tabella sotto | vedi tabella sotto | sì per velocità e salto; a metà per i giri lenti |
| 7 | Test unitari | nessuno | 35 test, tutti OK | sì |

### Anomalie inserite (rilevamento completo: a contrario con epsilon 1e-9 oppure punto estremo 1e-3)

| Sequenze | v1 (stesse regole; epsilon calibrato per lui: 1e-6) | v2 |
|---|---|---|
| velocità incoerente (SOG falsato) | 18,1% | **97,9%** |
| salto di posizione di 3 km | 1,8% | **73,8%** |
| nave che gira lenta in tondo | 47,9% | **51,7%** |
| svolta di 90° (manovra plausibile: controllo) | 4,3% | 1,1% |
| falsi allarmi: sequenze di prova non toccate | 1,8% | 1,2% |
| falsi allarmi: normali in movimento / lente | 3,6% / 5,3% | 2,4% / 3,8% |

- Esempio del notebook (velocità +10 nodi su 25 punti di una traccia vera): 23 punti anomali su 25,
  2 sui 2.702 fuori dal tratto. Punto spostato di 5 km: anomalo (punteggio −39, soglia estrema −27).
- 5 navi vere intere (circa 12.000 punti): nessun tratto anomalo a contrario e 1 punto estremo.
  Il punto estremo è una partenza dal porto: SOG dichiarata 1,4 nodi, ma in 5 minuti la nave si è
  spostata di circa 660 m (4 nodi). È un falso allarme plausibile, non un errore del codice.

### Cambiato dopo il training (solo inferenza, niente da riallenare)

- `QUANTILE_ESTREMO` da 1e-4 a 1e-3 e `CONTRARIO_EPSILON` da 0,0091 a 1e-9 (vedi F7 e F7b).
- A contrario su tutta la traccia invece che finestra per finestra (vedi F7), con un test nuovo.
- Notebook rigenerato; le soglie salvate (`soglie.json`) si ricalcolano anche se cambiano i
  parametri, non solo se cambiano i pesi.

### Picchi della loss (epoche 6, 12, 15, 16): causa verificata

- All'epoca 15 la validazione è salita a +2829 e all'epoca 16 la media del training a +310; alle
  epoche 6 e 12 la validazione è peggiorata per un'epoca. Il modello si è sempre ripreso.
- Causa, controllata ricalcolando la validazione con i pesi delle epoche 14, 15 e 40
  (`analisi_picchi.py` nello scratchpad della sessione): **errori dei dati AIS**. Sono punti che
  saltano di centinaia di km (i tre peggiori 650–950 km) e tornano indietro 5 minuti dopo. Per esempio una nave ferma a Skagen
  (57,69 N 10,63 E) ha un punto nello Stretto di Dover (51,02 N 1,62 E) e poi torna a Skagen.
  Con il pavimento di 10 m su dN/dE, la loss di quel passo arriva a 4,5·10⁹ con i pesi
  dell'epoca 15. I 10 passi peggiori (su 2,9 milioni) fanno quasi tutta la somma: 1,67·10¹⁰ su
  1,73·10¹⁰.
- Quanti sono: passi con velocità implicita sopra 100 nodi nel training 1.724 (0,015%, in 757
  sequenze), in validazione 562 (in 227 sequenze). Il pulito del dataset non li toglie.
- Il clipping globale ha evitato danni: con i pesi dell'epoca 40 il passo peggiore vale 4.967.
  Però la scelta dell'epoca migliore usa la media della validazione, che dipende da pochi punti
  sbagliati.

### Limiti e prossimi passi possibili

1. **Filtro dei salti impossibili** nei dati (per esempio tagliare la finestra dove la velocità
   implicita supera circa 50 nodi, come già si fa per i buchi oltre 1 ora) e nuovo training. In
   alternativa, o in più, una validazione robusta (loss per passo limitata, o mediana).
2. Previsione a 1 ora ancora peggio di "va dritta" (3,46 contro 2,53 km). La SOG prevista sbaglia
   di 1,8 nodi contro 0,4.
3. Il training migliorava ancora all'epoca 40 (−17,95 → −18,01 nelle ultime due): qualche epoca
   in più darebbe un po' di più.
4. Giri lenti trovati nella metà dei casi.
5. Le finestre non si sovrappongono, quindi i primi 4 punti di ogni finestra (poca storia) non
   danno allarmi: 4 punti su 32. Con finestre sovrapposte ogni punto avrebbe abbastanza storia.
   Fatto nell'inferenza: finestra scorrevole (sezione in fondo).

## v3 — filtro dei salti impossibili (2026-11-08)

Prossimo passo 1 della lista sopra. Il v3 è il v2 con una cosa sola in più, così il confronto
dice quanto vale il filtro: stessi iperparametri, stesso seme, stesse 40 epoche al massimo.
Allenato in `training/checkpoints/300s_v3`; il v2 resta in `300s_v2`.

### Cosa dicono i dati (sequenze del training v2)

- Velocità implicita = spostamento fra due punti diviso il tempo (non la SOG dichiarata).
- Fino a 40 nodi i passi veloci sono veri: sono traghetti veloci. Fra 35 e 40 nodi la SOG
  dichiarata coincide (± 5 nodi) nel 96% dei passi. Fra 40 e 50 nodi i passi sono pochi
  (582) e la SOG coincide in circa 6 casi su 10. Sopra 50 nodi non coincide quasi mai (0% fra 50 e 60),
  e oltre 60 nodi la SOG dichiarata mediana è 5 nodi: la nave va piano, è la posizione a essere
  sbagliata.
- Passi sopra 50 nodi: 2.155 nel training (0,018%), 681 in validazione (0,023%). Il tempo fra due
  punti è sempre almeno 300 s, quindi non sono rumore GPS su intervalli brevi.
- Tipo di errore (training): 637 punti che vanno e tornano (un punto solo sbagliato), 665 salti
  senza ritorno nella finestra, 98 all'ultimo punto della finestra.
- Effetto sulla normalizzazione: con i salti la std di dN/dE è 2.203 / 2.997 m; senza i passi
  sopra 50 nodi è 983 / 1.046 m. I salti gonfiavano la scala dello spostamento di 2–3 volte, quindi
  il modello vedeva gli spostamenti normali schiacciati.

### Il filtro

- Soglia `V_MAX_IMPLICITA_NODI = 50` nodi, la stessa che la pulizia del dataset usa per la SOG
  dichiarata (`SOG_MAX` in `dataset_dnmk/locale/clean_ais.py`).
- `punti_impossibili` toglie un punto quando per arrivarci e per ripartire la nave avrebbe dovuto
  superare 50 nodi, mentre i due vicini sono coerenti fra loro. Al primo e all'ultimo punto basta
  il loro unico passo, se il passo dopo (o prima) è normale.
- Non tocca: un salto senza ritorno (la nave resta di là: non si sa quale parte è giusta), due punti
  sbagliati di fila, due navi con lo stesso MMSI che si alternano.
- Training e validazione (`window_to_raw_sequence` con `v_max_kn`): i punti impossibili escono e,
  se nella finestra resta un salto, la finestra si scarta (esito `"salto"`), come per i buchi oltre
  1 ora.
- Inferenza (`finestre_da_traccia`, `rileva_anomalie_traccia`): i punti impossibili escono prima
  del modello, perché il v3 non li ha mai visti. Nel risultato restano al loro posto con
  `salto_impossibile = True` e `anomalia = True` per regola: possono essere errori AIS ma anche
  posizioni falsificate, che interessano. I salti senza ritorno restano e li giudica il modello.
- `evaluate_prediction_accuracy` toglie i punti impossibili prima di fare le finestre.
- Verifica (`verifica_inferenza.py`, `test_anomalie.py`): le sequenze di validazione si costruiscono
  con il filtro (cache nuove), e tutti i modelli (v1, v2, v3) si misurano sulle stesse.
- Test nuovi: casi del filtro (andata e ritorno in mezzo, al primo e all'ultimo punto; salti senza
  ritorno, punti di fila, MMSI alternati e traghetti veloci non toccati), finestra di training,
  conteggi della costruzione delle sequenze, configurazione, inferenza e
  `evaluate_prediction_accuracy` con un punto impossibile.

## Finestra scorrevole (2026-11-08, solo inferenza)

Prossimo passo 5 della lista sopra. Non cambia il modello e non serve riallenare: vale per v2 e v3.

- Prima: la traccia si tagliava in finestre consecutive di 32 punti (0-31, 32-63...). A ogni taglio la
  memoria ripartiva da zero e i primi 4 punti di ogni finestra non davano allarmi: 1 punto su 8, a
  300 s 20 minuti ogni 2 ore e 40.
- Ora (`FINESTRE_SCORREVOLI = True`, `finestre_scorrevoli`): ogni punto è giudicato dalla finestra
  dei 32 punti che finisce su di lui, quindi con 31 punti di storia, tranne a inizio traccia e dopo
  un buco oltre 1 ora. Il prezzo è circa 32 volte più finestre, ma vanno a lotti: il rilevamento
  costa circa 10 volte tanto (v3, file di prova: 287 s contro 30 s).
- Soglie (`soglie_da_validazione` con `scorrevole=True`): tutti i punti validi delle finestre di
  validazione con almeno `STORIA_MIN_SOGLIE = 16` punti di storia, anche delle finestre non piene;
  tutte le finestre (`max_seq=None`). `soglie["scorrevole"]` dice il modo e `soglie["storia_min"]`
  la storia minima; il notebook ricalcola `soglie.json` se uno dei due è cambiato e
  `rileva_anomalie_traccia` avvisa se le soglie sono di un altro modo (quelle senza il campo,
  fatte prima, contano come consecutive).
- Prima le soglie venivano solo dall'ultimo punto delle finestre piene: 66 mila punti, soglia
  propria per sole 318 celle. Il 75% dei punti dei giri lenti cadeva in celle senza soglia propria
  e usava la soglia globale (4,2), molto più bassa di quelle delle celle (mediana 8,1): i giri
  trovati scendevano a circa un terzo. Il modello non c'entrava: mescolando punteggi e soglie dei
  due modi, conta solo da dove vengono le soglie. Con storia ≥ 16 i punti sono 1,08 milioni e le
  celle con soglia propria 2.104; prove anche con storia ≥ 8 e ≥ 24 (16 ha meno falsi allarmi e
  quasi gli stessi giri di 8).
- Controllo fatto (v2, 5.000 finestre piene, K = 8): con la soglia presa dall'ultimo punto, i punti
  sotto soglia sono il 14,3% con 1 punto di storia, 11,5% con 2, 10,9% con 3, poi fra 8,9% e 10,1%
  da 4 a 31. Solo i primi 3 sono diversi, e il riscaldamento li esclude già.
- Il vecchio modo resta (`scorrevole=False`) per il confronto in `valutazione/confronto_finestre.py`:
  stesse anomalie di `test_anomalie.py` inserite sul taglio fra due finestre (punto 32) e a metà
  finestra (punto 48). Risultati v3 (`valutazione/risultati/300s/confronto_finestre.json`, soglie
  con storia ≥ 16):

  | prova | consecutive | scorrevole |
  |---|---|---|
  | falsi allarmi (tratti di 8 h) | 9,3% | 10,7% |
  | salto al punto 32 / 48 | 5,0% / 44,7% | 44,7% / 48,7% |
  | velocità incoerente | 100% / 100% | 100% / 100% |
  | giri lenti | 62,0% / 64,7% | 65,3% / 64,0% |
  | deviazione 90° | 5,0% / 22,7% | 28,3% / 24,3% |

  Con la finestra scorrevole niente è peggio, e le anomalie che cominciano sul taglio (punto 32)
  non arrivano più in ritardo; il prezzo è 1,4 punti di falsi allarmi in più.
- Test nuovi (`TestFinestraScorrevole` e due in `TestFunzioniPietro`): finestre uguali a quelle del
  training, ormeggiate e buchi, salto impossibile tolto prima, punteggio dell'ultimo punto, soglie
  dai punti con almeno 16 punti di storia, a contrario e ormeggiate con le finestre scorrevoli,
  avviso se soglie e rilevamento usano modi diversi.
