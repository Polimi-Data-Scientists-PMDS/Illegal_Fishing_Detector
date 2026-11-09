"""documentazione.md della proposta: copia di quella del repo con le aggiunte per la v9c, il punteggio a
orizzonte, i buchi nel segnale e la valutazione. Ogni sostituzione deve trovare il suo testo una volta sola.

    python genera_documentazione_proposta.py
"""
from pathlib import Path

QUI = Path(__file__).resolve().parent
REPO = Path.home() / "codici" / "Illegal_Fishing_Detector"
testo = (REPO / "documentazione.md").read_text(encoding="utf-8")

SOSTITUZIONI = [
# §6.5: base del generativo
("""  (`generative_sigma_min` in `config.json`); prior e posterior con
  `latent_sigma_min = 1e-4`.
""",
"""  (`generative_sigma_min` in `config.json`); prior e posterior con
  `latent_sigma_min = 1e-4`.
- **Base del generativo** (`base_generativa` in `config.json`; v1–v3 senza):
  il generativo parte da una previsione semplice del punto nuovo e la rete
  impara solo la correzione.
  - v4 `"dritta"` e v5 `"dritta_tempo"` (`VRNNCell.media_base`): la regola
    "va dritta", con SOG e COG uguali e spostamento = SOG × tempo lungo la
    COG. La v5 usa il tempo vero del ping nuovo. Esempio: 10 nodi verso est
    in 300 s danno 1543 m a est.
  - v9c (`media_base_corrente`): la nave segue la "corrente" delle rotte. La
    tabella `tabella_corrente.npz`, salvata accanto ai pesi e letta da
    `carica_modello`, dà per ogni casella (0,02 / 0,05 / 0,1 gradi) e
    direzione (32 settori di COG) di quanto girano in media le navi a ogni
    passo. Esempio: nave a 10 nodi diretta a 40 gradi, in una casella dove
    il giro medio è −8 gradi: il punto nuovo va 1543 m lungo 32 gradi. Sotto
    1 nodo il giro non conta, sopra 2 nodi conta tutto.
  - v9c, **fiducia** (`fiducia_corrente`): la rete decide punto per punto
    quanto fidarsi della tabella (0 = va dritta, 1 = segue la tabella), con
    un numero per posizione e spostamento e uno per la COG. Nelle previsioni
    la fiducia è fissa a 1 (`fiducia_previsione`).
  - La v9c già allenata si carica e si usa con questi script e con il
    notebook. Allenarla con `train_in_locale.py` o su Colab non si può
    ancora (resoconto, §10.12, punto 4).
"""),
# §13: training
("""| Modello | `VRNNCell`, `VRNN` |
""",
"""| Modello | `VRNNCell`, `VRNN` |
| Base del generativo (v4, v5, v9c) | `base_generativa`, `VRNNCell.media_base`, `media_base_corrente`, `fiducia_corrente`, `fiducia_previsione` |
| Tabella corrente (v9c) | `leggi_tabella_corrente`, `salva_tabella_corrente` |
"""),
# §13: inferenza
("""`CONTRARIO_EPSILON`, `QUANTILE_ESTREMO`, `SOG_FERMO_CONTRARIO` |
""",
"""`CONTRARIO_EPSILON`, `QUANTILE_ESTREMO`, `SOG_FERMO_CONTRARIO`, `BUCO_SEGNALE_S`, `ORIZZONTE_MINUTI`, `ORIZZONTE_TRAIETTORIE`, `SOG_CANCELLO_ORIZZONTE`, `QUANTILE_ORIZZONTE` |
"""),
("""| Soglie | `calcola_soglie`, `soglie_da_validazione`, `soglia_per_punti` |
""",
"""| Soglie | `calcola_soglie`, `soglie_da_validazione`, `soglia_per_punti` |
| Punteggio a orizzonte | `FEATURE_ORIZZONTE`, `passi_orizzonte`, `crea_rollout_orizzonte`, `punteggi_orizzonte`, `soglia_orizzonte` |
"""),
# §14: colonne
("""# una riga per ping: esito_finestra, storia, punteggio, soglia, sospetto, estremo,
# salto_impossibile, anomalia
""",
"""# una riga per ping: esito_finestra, storia, punteggio, soglia, sospetto, estremo,
# buco_segnale, punteggio_orizzonte, fuori_rotta, salto_impossibile, anomalia
"""),
# §14: buchi e orizzonte
("""   il punto è anomalia anche da solo (colonna `estremo`).
""",
"""   il punto è anomalia anche da solo (colonna `estremo`).
   **Buco nel segnale**: un punto estremo che arriva dopo più di
   `BUCO_SEGNALE_S = 900` secondi senza ping (colonna `buco_segnale`) non è
   un'anomalia di movimento. Esempio: il ping arriva dopo 40 minuti e intanto
   la nave ha girato; il modello lo trova lontanissimo da dove la aspettava.
   Toglie circa 1,3 punti di falsi allarmi (resoconto, §10.11). Per l'a
   contrario il punto conta lo stesso. `None` spegne la regola.
6. **Fuori rotta** (punteggio a orizzonte, `punteggi_orizzonte`): alcune
   anomalie sono lente, come una nave che comincia a girare in tondo, e
   passo per passo ogni punto sembra normale. Per ogni punto il modello
   riparte da `ORIZZONTE_MINUTI = 30` minuti prima (6 punti a 300 s) ed
   estrae `ORIZZONTE_TRAIETTORIE = 16` traiettorie fino al punto (con 8
   lo stesso punto poteva dare allarme o no a seconda dell'estrazione;
   con 16 il caso pesa meno e il calcolo dura il doppio). Il
   punteggio è −distanza dalla traiettoria centrale / (larghezza del
   ventaglio + 50 m). Sotto la soglia (`QUANTILE_ORIZZONTE = 5e-4` dei
   punteggi di validazione, `soglie["orizzonte"]`) il punto è **fuori
   rotta** (colonna `fuori_rotta`). Conta solo se 30 minuti prima la nave
   andava ad almeno `SOG_CANCELLO_ORIZZONTE = 2` nodi: le navi lente girano
   e si fermano spesso e davano quasi tutti i falsi allarmi. Esempio: una
   nave a 10 nodi comincia a girare in tondo; dopo 30 minuti il modello la
   aspetta 9,3 km avanti con un ventaglio largo 300 m, ma lei è entro 1 km
   dal punto di partenza: punteggio sotto −23. Con la v9c, da solo, trova
   circa il 40% dei giri lenti e il 55% delle virate di 90°, con mezzo punto
   di falsi allarmi in più (resoconto, §10.11). Serve un modello con
   Lat/Lon/dN/dE (`FEATURE_ORIZZONTE`, dalla v2 in poi) e la finestra
   scorrevole: con la v1 o con le finestre consecutive
   `soglie_da_validazione` lo salta da sola. `None` lo spegne.

`anomalia` = a contrario, oppure punto estremo che non è un buco nel segnale,
oppure fuori rotta, oppure salto impossibile.
"""),
# §14: tabella della verifica
("""(salto di 3 km, velocità incoerente, giri lenti, deviazione di 90°): falsi allarmi e anomalie trovate |""",
 """(salto di 3 km, velocità incoerente, giri lenti, deviazione di 90°): falsi allarmi e anomalie trovate; con il punteggio a orizzonte anche il rilevamento completo (fuori rotta con il cancello sulla SOG, punti estremi dopo un buco nel segnale non contati). `--orizzonte-traiettorie` cambia il numero di traiettorie |"""),
]

for vecchio, nuovo in SOSTITUZIONI:
    n = testo.count(vecchio)
    assert n == 1, (n, vecchio[:80])
    testo = testo.replace(vecchio, nuovo)
(QUI / "documentazione.md").write_text(testo, encoding="utf-8")
print("scritto", QUI / "documentazione.md")
