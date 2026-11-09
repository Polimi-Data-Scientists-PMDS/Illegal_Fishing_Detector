"""Riscrive MARCS_colab.ipynb con il codice v2: le celle di codice delle funzioni sono
copiate dai blocchi "# === [notebook: ...] ===" di train_in_locale.py e inferenza_locale.py."""
import copy
import json
import re
import uuid

REPO = "/Users/wax/codici/Illegal_Fishing_Detector"
QUI = "/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad/proposta_repo"
# proposta: legge le copie modificate e scrive il notebook nella cartella della proposta (il repo non si tocca)
NB = f"{QUI}/MARCS_colab.ipynb"
TIL = f"{QUI}/train_in_locale.py"
INF = f"{QUI}/inferenza_locale.py"

MARK = re.compile(r"^# === \[notebook: (.+)\] ===$")


def blocchi(path):
    """{titolo: testo} dei blocchi marcati: dal marcatore al prossimo marcatore,
    a una riga '# =====' di separazione o a 'if __name__'."""
    out, cur, buf = {}, None, []
    for line in open(path, encoding="utf-8").read().splitlines():
        m = MARK.match(line)
        stop = line.startswith("# =====") or line.startswith("if __name__")
        if m or stop:
            if cur is not None:
                out[cur] = "\n".join(buf).strip("\n")
            cur, buf = (m.group(1), []) if m else (None, [])
            continue
        if cur is not None:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf).strip("\n")
    return out


T, I = blocchi(TIL), blocchi(INF)
print("blocchi training:", list(T))
print("blocchi inferenza:", list(I))

# si parte sempre dal notebook di prima del v2 (le celle "keep" usano le sue posizioni)
NB_PRIMA = "/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad/MARCS_colab_prima_v2.ipynb"
nb = json.load(open(NB_PRIMA, encoding="utf-8"))
old = nb["cells"]


def src_lines(text):
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def md(text):
    return {"cell_type": "markdown", "metadata": {"id": uuid.uuid4().hex[:12]}, "source": src_lines(text.strip("\n"))}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {"id": uuid.uuid4().hex[:12]},
            "outputs": [], "source": src_lines(text.strip("\n"))}


def keep(i, new_source=None):
    c = copy.deepcopy(old[i])
    if c["cell_type"] == "code":
        c["outputs"], c["execution_count"] = [], None
    if new_source is not None:
        c["source"] = src_lines(new_source.strip("\n"))
    return c


def old_src(i):
    return "".join(old[i]["source"])


# ------------------------------------------------------------------ testi
CELL0 = """# MARCS - VRNN Training (Colab)

Versione Colab di `train_in_locale.py` (pipeline CSV: legge direttamente i `block_*_clean_<N>s.csv` prodotti da `MARCS_dataset_colab.ipynb`, niente SQLite).
Il codice e' **duplicato** (stesso modello, stessa logica): cambiano solo dipendenze, mount Drive e i percorsi, **tutti su Google Drive** cosi' sopravvivono ai disconnect del runtime.

**Prerequisiti**
1. Runtime con GPU: *Runtime -> Cambia tipo di runtime -> GPU*.
2. Aver gia' eseguito `MARCS_dataset_colab.ipynb` (output in `DRIVE_BASE/marcs/dataset/dataset_pulito/{N}s/{training,validation}/block_*.csv`).
3. La cadenza che vuoi allenare (30, 60, 90, ..., 300) deve esistere sotto `dataset_pulito/{N}s/training/` (e `validation/`).

**Versione v3 del modello** (dettagli e motivi in `PROGETTO_V2.md` nella radice del repo). Il v3 e' il v2 con in piu' il filtro dei salti impossibili:
- i **salti impossibili** escono dai dati: un punto in cui la nave salta lontano a piu' di 50 nodi e poi torna dov'era (errore AIS) si toglie; se il salto resta, la finestra si scarta come per i buchi di tempo;
- le finestre di navi **ormeggiate** (ferme entro 30 m, sotto 0,5 nodi) escono da training e validazione; quelle all'ancora restano;
- due feature nuove, **dN** e **dE**: i metri percorsi verso nord e verso est dal punto prima;
- pavimento della deviazione standard in unita' fisiche (Lat/Lon 500 m, dN/dE 10 m, SOG 0,1 nodi...);
- clipping globale del gradiente, **validazione a ogni epoca**, `weights_best`, learning rate dimezzato e stop anticipato;
- `config.json` salvato col modello: l'inferenza ricostruisce il modello da li' (carica anche il v1, che non ce l'ha).

La parte di **anomaly detection** (in fondo) usa le stesse funzioni di `training/solo_training_locale/inferenza_locale.py`: le funzioni di Pietro hanno gli stessi nomi ma sono corrette, e gli esempi girano su dati veri di validazione."""

CELL1_OLD = old_src(1)
CELL1 = (CELL1_OLD
         .replace("source venv_arm/bin/activate\n# se la venv non esiste:  python3 -m venv venv_arm && source venv_arm/bin/activate",
                  "source ~/codici/venv_marcs/bin/activate   # venv fuori da iCloud")
         .replace("pip install -r requirements.txt tf-keras\npip install tensorflow-metal      # opzionale: accelerazione GPU su Apple Silicon (Metal)\nexport TF_USE_LEGACY_KERAS=1       # TF>=2.16 usa Keras 3; TFP richiede Keras 2",
                  "pip install -r requirements.txt tf-keras\n# in locale lo script gira con Keras 3 (niente TF_USE_LEGACY_KERAS); qui su Colab invece si usa tf_keras")
         .replace("python train_in_locale.py", "python training/solo_training_locale/train_in_locale.py")
         .replace("legge i `block_*.csv` di `dataset_dnmk/dataset_pulito/<N>s/training/` -> statistiche -> `sequences.npz` -> training (salva i pesi dopo ogni epoch in `checkpoints/<N>s/weights/`, scrive `training_log.csv`, e sa riprendere).",
                  "legge i `block_*.csv` di `dataset_dnmk/dataset_pulito/<N>s/training/` e `validation/` -> sequenze (senza le ormeggiate) -> statistiche -> `sequences.npz` e `sequences_validation.npz` -> `config.json` -> training con validazione a ogni epoca (salva i pesi dopo ogni epoch e `weights_best` in `checkpoints/<N>s_v2/weights/`, scrive `training_log.csv`, e sa riprendere).")
         .replace("per ripartire da zero cancella `checkpoints/<N>s/` (e anche `sequences.npz` per rigenerare le sequenze).",
                  "per ripartire da zero cancella `checkpoints/<N>s_v2/` (dentro ci sono anche le sequenze `.npz`). Lo stop anticipato puo' fermarlo prima di `epochs`.")
         .replace("**6. Output** (tutto su disco locale): `checkpoints/<N>s/weights/weights_epochNNN.weights.h5`, `last_epoch.json`, `normalization_stats.json`, `training_log.csv`, `sequences.npz`.",
                  "**6. Output** (tutto su disco locale): `checkpoints/<N>s_v2/weights/weights_epochNNN.weights.h5`, `weights_best.weights.h5`, `last_epoch.json`, `normalization_stats.json`, `config.json`, `training_log.csv`, `sequences.npz`, `sequences_validation.npz`. Il v1 resta in `checkpoints/<N>s/`.")
         .replace("Velocita' attesa: ~4-5 min/epoch (legge da `sequences.npz` su SSD locale).",
                  "Velocita' attesa: ~4-5 min/epoch (legge da `sequences.npz` su SSD locale).\n\n**7. Verifiche** (dalla cartella del repo): `python valutazione/verifica_inferenza.py` (v1 contro v2 sulle stesse sequenze), `python valutazione/test_anomalie.py` (anomalie inserite), `python -m unittest discover -s test` (test unitari)."))
CELL1 = (CELL1
         .replace("checkpoints/<N>s_v2/", "checkpoints/<N>s_v3/")
         .replace("Il v1 resta in `checkpoints/<N>s/`.", "Il v1 resta in `checkpoints/<N>s/`, il v2 in `checkpoints/<N>s_v2/`.")
         .replace("sequenze (senza le ormeggiate)", "sequenze (senza salti impossibili e ormeggiate)")
         .replace("(v1 contro v2 sulle stesse sequenze)", "(v1, v2 e v3 sulle stesse sequenze)"))
assert CELL1 != CELL1_OLD and "<N>s_v2/weights" not in CELL1

CELL8 = """# ============================================================
# CONFIGURAZIONE — modifica solo CADENCE_SEC per cambiare la cadenza
# (l'input dei block_ e la cartella di checkpoint derivano da qui).
# ============================================================
# Pipeline a CSV (no SQLite): legge direttamente i block_*_clean_<N>s.csv
# prodotti da MARCS_dataset_colab.ipynb. Ogni block_ e' gia' ordinato per
# (MMSI, Timestamp) e filtrato con MIN_POINTS=32.

CADENCE_SEC = 300   # 30 / 60 / 90 / 120 / 150 / 180 / 210 / 240 / 270 / 300

# Versione del modello: i checkpoint vanno in <cadenza>s_<MODEL_TAG>.
# Il modello v1 (6 feature, senza filtro ormeggio) resta in <cadenza>s, il v2
# (senza filtro dei salti impossibili) in <cadenza>s_v2.
MODEL_TAG = "v3"

# Filtro temporale: scarta delta_t > 1h sia nelle statistiche di normalizzazione
# sia nella costruzione sequenze. Tenerli coerenti: se metti dt grande nello
# std-calc e poi filtri a 3600 in build_sequences, le stats vengono dominate
# dai gap notturni / AIS spento e la feature delta_t collassa a ~0 dopo z-score.
MAX_DELTA_T_SECONDS = 3600

# Navi ormeggiate (fix v2): una finestra e' "ormeggiata" se tutti i punti stanno
# entro MOORED_RADIUS_M metri dalla posizione mediana e la SOG resta sempre sotto
# MOORED_SOG_MAX nodi. Queste finestre escono da training/statistiche/validazione.
# Le navi all'ancora girano attorno all'ancora per decine-centinaia di metri e restano.
# (Blocco di marzo: l'89% delle finestre lente sta entro 20 m con SOG 0, e sono porti.)
MOORED_RADIUS_M = 30.0
MOORED_SOG_MAX  = 0.5

# Salti impossibili (fix v3): errori AIS in cui un punto salta a centinaia di km e
# 5 minuti dopo la nave e' di nuovo dov'era. Se per arrivare a un punto e ripartire
# la nave avrebbe dovuto superare V_MAX_IMPLICITA_NODI (velocita' calcolata dalle
# posizioni, non quella dichiarata), il punto si toglie (punti_impossibili); se il
# salto resta (la nave non torna), nel training la finestra si scarta come per i buchi.
# 50 nodi come SOG_MAX della pulizia (dataset_dnmk/locale/clean_ais.py): fra 35 e 40
# nodi ci sono traghetti veloci veri (la SOG dichiarata coincide nel 96% dei passi),
# sopra 50 la SOG dichiarata non coincide quasi mai. Nel training v2 erano lo 0,018%
# dei passi, ma facevano i picchi di loss e gonfiavano la std di dN/dE (2,2-3 km
# invece di 1 km).
V_MAX_IMPLICITA_NODI = 50.0
NODO_MS = 1852.0 / 3600.0

EARTH_RADIUS_M = 6_371_000.0

DRIVE_BASE      = "/content/drive/MyDrive/marcs"
DATASET_BASE    = f"{DRIVE_BASE}/dataset/dataset_pulito"
CHECKPOINT_BASE = f"{DRIVE_BASE}/checkpoints"

CSV_INPUT_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/training"
CSV_VALID_DIR  = f"{DATASET_BASE}/{CADENCE_SEC}s/validation"
CHECKPOINT_DIR = f"{CHECKPOINT_BASE}/{CADENCE_SEC}s_{MODEL_TAG}"
WEIGHTS_DIR    = f"{CHECKPOINT_DIR}/weights"
STATS_PATH     = f"{CHECKPOINT_DIR}/normalization_stats.json"
CONFIG_PATH    = f"{CHECKPOINT_DIR}/config.json"
NPY_PATH       = f"{CHECKPOINT_DIR}/sequences.npz"
NPY_VALID_PATH = f"{CHECKPOINT_DIR}/sequences_validation.npz"
LOG_PATH       = f"{CHECKPOINT_DIR}/training_log.csv"

# v2: oltre alla posizione assoluta, lo spostamento dal punto prima (metri verso
# nord dN e verso est dE). La posizione assoluta normalizzata su tutta la Danimarca
# non vede errori di 1 km; lo spostamento in 5 minuti ha scala ~1 km.
FEATURE_ORDER  = ["Latitude", "Longitude", "dN", "dE", "SOG", "COG_sin", "COG_cos", "delta_t"]
FEATURE_ORDER_V1 = ["Latitude", "Longitude", "SOG", "COG_sin", "COG_cos", "delta_t"]

# Pavimento della deviazione standard del generativo, in unita' fisiche
# (metri per Lat/Lon/dN/dE, nodi per SOG, secondi per delta_t). Si converte in
# unita' normalizzate con le statistiche (sigma_floor_normalized).
SIGMA_FLOOR_PHYS = {
    "Latitude": 500.0, "Longitude": 500.0,   # "in che zona": scala ~1 km
    "dN": 10.0, "dE": 10.0,                  # movimento fine: rumore GPS
    "SOG": 0.1,                              # risoluzione del dato (1 decimale)
    "COG_sin": 0.01, "COG_cos": 0.01,
    "delta_t": 5.0,
}

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(WEIGHTS_DIR,    exist_ok=True)
print(f"Cadenza:    {CADENCE_SEC}s")
print(f"Input CSV:  {CSV_INPUT_DIR}")
print(f"Validation: {CSV_VALID_DIR}")
print(f"Checkpoint: {CHECKPOINT_DIR}")"""

CELL9 = "from dataclasses import dataclass\n\n" + T["Config"]

CELL28 = """# Riprende dall'ultimo checkpoint se presente su Drive
last_epoch_file = os.path.join(CHECKPOINT_DIR, "last_epoch.json")
start_epoch = 1
info = None
if os.path.exists(last_epoch_file):
    with open(last_epoch_file) as f:
        info = json.load(f)
    start_epoch = info["last_epoch"] + 1
    print(f"[RESUME] trovato checkpoint - riprendo dall'epoch {start_epoch}")
else:
    print("[START] nessun checkpoint - parto dall'epoch 1")"""

CELL30 = """# Sanity-check: lista i block disponibili per la cadenza scelta (training e validazione).
for nome, cartella in (("training", CSV_INPUT_DIR), ("validazione", CSV_VALID_DIR)):
    blocks = list_block_files(cartella)
    print(f"Trovati {len(blocks)} block di {nome} in {cartella}:")
    for b in blocks:
        size_gb = os.path.getsize(b) / (1024**3)
        print(f"  - {os.path.basename(b)}  ({size_gb:.2f} GB)")"""

CELL31 = """# STEP 1: sequenze di training (grezze -> salti impossibili e ormeggio fuori -> statistiche -> normalizzate)
# e di validazione (normalizzate con le statistiche del training).
# Si costruiscono una volta sola, poi si riusano i .npz da Drive.
if os.path.exists(NPY_PATH) and os.path.exists(STATS_PATH):
    print("[1/3] Sequenze e statistiche gia' presenti, le riuso")
    with open(STATS_PATH) as f:
        normalization_stats = json.load(f)
else:
    print("[1/3] Costruzione sequenze di training...")
    t0 = time.time()
    normalization_stats, counts_tr = prepare_npz(
        CSV_INPUT_DIR, NPY_PATH, None, cfg.seq_len, FEATURE_ORDER,
        MAX_DELTA_T_SECONDS, cfg.chunksize, drop_moored=True,
        v_max_kn=V_MAX_IMPLICITA_NODI)
    with open(STATS_PATH, "w") as f:
        json.dump(normalization_stats, f, indent=2)
    with open(os.path.join(CHECKPOINT_DIR, "dataset_info_training.json"), "w") as f:
        json.dump(counts_tr, f, indent=2)
    print(f"[1/3] Completato in {(time.time()-t0)/60:.1f} minuti")
if not os.path.exists(NPY_VALID_PATH) and os.path.isdir(CSV_VALID_DIR):
    print("[1/3] Costruzione sequenze di validazione...")
    t0 = time.time()
    _, counts_va = prepare_npz(
        CSV_VALID_DIR, NPY_VALID_PATH, normalization_stats, cfg.seq_len, FEATURE_ORDER,
        MAX_DELTA_T_SECONDS, cfg.chunksize, drop_moored=True,
        v_max_kn=V_MAX_IMPLICITA_NODI)
    with open(os.path.join(CHECKPOINT_DIR, "dataset_info_validation.json"), "w") as f:
        json.dump(counts_va, f, indent=2)
    print(f"[1/3] Completato in {(time.time()-t0)/60:.1f} minuti")"""

CELL32 = """# Configurazione salvata col modello (feature, pavimenti di sigma, filtro, iperparametri)
model_conf = model_config_dict(cfg, normalization_stats, FEATURE_ORDER)
with open(CONFIG_PATH, "w") as f:
    json.dump(model_conf, f, indent=2)
print("[CONFIG] pavimento sigma del generativo (unita' normalizzate):")
for f_, v_ in zip(FEATURE_ORDER, model_conf["generative_sigma_min"]):
    print(f"  {f_}: {v_:.5f}  (= {SIGMA_FLOOR_PHYS[f_]} in unita' fisiche)")"""

CELL33 = """# STEP 2: costruzione modello (+ caricamento pesi se si riprende)
model       = build_model_from_config(model_conf, random_seed=cfg.seed)
optimizer   = tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate)
loss_module = VRNNLossModule(beta=cfg.beta, normalize_by_valid_steps=True)
trainer     = VRNNTrainer(model=model, optimizer=optimizer,
                          loss_module=loss_module, grad_clip_norm=cfg.grad_clip_norm)

if start_epoch > 1:
    weights_path = os.path.join(WEIGHTS_DIR, f"weights_epoch{start_epoch-1:03d}.weights.h5")
    if os.path.exists(weights_path):
        model.load_weights(weights_path)
        print(f"[2/3] Pesi caricati da {weights_path}")
    else:
        print(f"[ATTENZIONE] Checkpoint non trovato: {weights_path}, riparto da zero")
        start_epoch = 1
        info = None
else:
    print("[2/3] Modello costruito")"""

CELL34 = """# STEP 3: training dal file .npz, con validazione a ogni epoca
# (pesi salvati su Drive dopo ogni epoch; weights_best = epoca migliore in validazione)
print(f"[3/3] Inizio training dall'epoch {start_epoch}...")
t_train = time.time()
state = train_from_npy(
    npy_path=NPY_PATH,
    trainer=trainer,
    epochs=cfg.epochs,
    batch_size=cfg.batch_size,
    print_every=cfg.print_every,
    checkpoint_dir=CHECKPOINT_DIR,
    weights_dir=WEIGHTS_DIR,
    start_epoch=start_epoch,
    log_path=LOG_PATH,
    valid_npy_path=NPY_VALID_PATH,
    val_batch_size=cfg.val_batch_size,
    early_stop_patience=cfg.early_stop_patience,
    lr_patience=cfg.lr_patience,
    lr_min=cfg.lr_min,
    resume_state=info,
)
print(f"Training completato in {(time.time()-t_train)/60:.1f} minuti")
print(f"Epoca migliore in validazione: {state['best_epoch']} (loss {state['best_val_loss']}) "
      f"-> {os.path.join(WEIGHTS_DIR, 'weights_best.weights.h5')}")"""

AD_INTRO = """---
# Anomaly detection

Come funziona, in parole semplici (schema di GeoTrackNet):
1. **Punteggio di ogni punto.** Il modello legge la traccia punto per punto, con la sua memoria, e dice quanto il punto nuovo e' "normale" dato quello che e' venuto prima (ELBO del passo: piu' alto = piu' normale). Esempio: una nave che va dritta a 12 nodi e al punto dopo e' 1 km piu' avanti prende un punteggio alto; se dichiara 12 nodi ma si e' spostata di 5 km, il punteggio crolla.
2. **Soglia della zona.** Un punto e' *sospetto* se il suo punteggio sta sotto il 10% piu' basso dei punteggi normali della sua cella di 0,1 gradi (circa 11 x 6 km). Le soglie si calcolano sulle navi di validazione e si salvano in `soglie.json`.
3. **A contrario.** Un punto sospetto da solo non basta (1 su 10 lo e' per caso). Diventa *anomalia* un tratto con troppi sospetti vicini perche' sia un caso: il numero di falsi allarmi atteso (NFA) deve stare sotto `epsilon` (1e-9 come GeoTrackNet: con un punto sospetto su 10 per caso servono circa 12 sospetti di fila, o quasi). Il codice di Pietro usava 0,0091: con il modello v2 dava allarmi sul 7,5% delle sequenze normali, con 1e-9 sullo 0,7%. L'a contrario guarda i sospetti di tutta la traccia.
4. **Punto estremo.** Alcune anomalie toccano un punto solo: una nave che salta di colpo 3 km e poi prosegue normale da li'. L'a contrario non le vede (un sospetto isolato non basta), ma il punteggio di quel punto e' bassissimo. Per questo un punto e' *anomalia* anche da solo se sta sotto la soglia *estrema*: lo 0,1% piu' basso di tutti i punteggi normali (`QUANTILE_ESTREMO`).

5. **Salti impossibili.** Prima del punteggio escono i punti in cui la nave salta lontano a piu' di 50 nodi e poi torna dov'era (`V_MAX_IMPLICITA_NODI`): sono errori AIS, o posizioni falsificate. Il modello non li vede (dal v3 non ci sono neanche nel training) e nel risultato restano al loro posto come *anomalia* per regola (`salto_impossibile`, senza punteggio).

**Finestra scorrevole.** Il modello e' stato allenato su finestre di 32 punti che partono a memoria vuota. Ogni punto della traccia viene giudicato con la finestra che finisce proprio su di lui: il punto 33 con i punti 2-33, il punto 34 con i punti 3-34, e cosi' via. Cosi' ogni punto ha 31 punti di storia (2 ore e mezza a 300 s), come l'ultimo passo delle finestre del training, e non ci sono punti "ciechi": con finestre consecutive (0-31, 32-63...) la memoria ripartiva da zero a ogni taglio e i primi punti di ogni finestra non potevano dare allarmi (`FINESTRE_SCORREVOLI = False` per tornare a quel modo, solo per confronto). Le soglie vengono dai punti di validazione con almeno 16 punti di storia (`STORIA_MIN_SOGLIE`), che hanno una storia simile: prendere solo l'ultimo punto delle finestre piene dava troppi pochi punti per zona e, per esempio, faceva perdere meta' dei giri in tondo. Restano senza allarmi solo i primi punti della traccia e quelli subito dopo un buco di piu' di un'ora, dove la storia non c'e' (colonna `storia`).

Le finestre di navi **ormeggiate** non vengono valutate (escono marcate "ormeggiata").

Rispetto al codice di Pietro incollato qui prima (stessi nomi, ma corretti):
- `predict_nth_future_point`: prima partiva dal **solo ultimo punto** a memoria vuota e l'indice `predicted_means[0, n]` usciva dall'array; ora il modello legge tutta la storia, prende il passo giusto e (con dN/dE) ricostruisce la posizione sommando gli spostamenti previsti;
- `detect_anomaly_future_prediction`: prima confrontava la previsione con una soglia di 3 deviazioni standard, che per la posizione non scattava mai; ora usa il punteggio del punto: anomalo se sotto la soglia estrema (sotto quella della cella e' solo sospetto);
- `evaluate_prediction_accuracy`: ora gira su dati veri, per nave, e confronta col metodo semplice "va dritta alla stessa velocita'";
- la funzione `detect_anomalies_for_sequence` non esisteva: al suo posto c'e' `rileva_anomalie_traccia`;
- l'a contrario usava `reduce` e `op` senza importarli e la cella era duplicata.

Le stesse funzioni sono in `training/solo_training_locale/inferenza_locale.py` (un test controlla che siano uguali)."""

AD_IMPORTS = """from functools import lru_cache, reduce
import operator as op
import warnings

""" + I["anomaly detection — parametri"]

AD_LOAD_RUN = """# Modello da usare: il v3 allenato qui sopra (weights_best = epoca migliore in validazione).
# Per il v2: carica_modello(f"{CHECKPOINT_BASE}/{CADENCE_SEC}s_v2", "best"); per il v1:
# carica_modello(f"{CHECKPOINT_BASE}/{CADENCE_SEC}s", 40)
model, conf, stats = carica_modello(CHECKPOINT_DIR, "best")
FO = conf["feature_order"]
print("Feature:", FO)"""

EX_DATA = """# Un blocco di validazione: navi mai viste in training
valid_blocks = list_block_files(CSV_VALID_DIR)
df_valid = pd.read_csv(valid_blocks[-1], usecols=["MMSI", "Timestamp", "Latitude", "Longitude", "SOG", "COG"],
                       dtype=DTYPE_MAP, parse_dates=["Timestamp"])
print(f"{os.path.basename(valid_blocks[-1])}: {len(df_valid)} righe, {df_valid.MMSI.nunique()} navi")

# Navi con piu' punti in movimento (sopra 3 nodi)
navi = df_valid[df_valid.SOG > 3].groupby("MMSI").size().sort_values(ascending=False).index[:5].tolist()
print("Navi per gli esempi:", navi)"""

EX_SOGLIE_MD = """### Soglie per cella

Si calcolano una volta sola dai punteggi delle sequenze di validazione salvate dal training (`sequences_validation.npz`, senza le ormeggiate; con le finestre scorrevoli i punti che hanno almeno `STORIA_MIN_SOGLIE` = 16 punti di storia, con tutte le sequenze: un paio di minuti su un portatile) e si salvano in `soglie.json` accanto ai pesi (si ricalcolano se i pesi sono piu' recenti del file o se sono cambiati i parametri `QUANTILE_SOSPETTO`, `CELLA_GRADI`, `MIN_PUNTI_CELLA`, `QUANTILE_ESTREMO`, `FINESTRE_SCORREVOLI`, `STORIA_MIN_SOGLIE`). Ci sono le soglie per cella (10%, punto sospetto) e la soglia estrema (0,1%, punto anomalo anche da solo).

Nota: qui le soglie usano tutte le navi di validazione, comprese quelle degli esempi sotto. La misura pulita dei falsi allarmi e delle anomalie trovate e' in `valutazione/test_anomalie.py`, che calcola le soglie su 4 blocchi e prova sugli altri 2."""

EX_SOGLIE = """SOGLIE_PATH = os.path.join(CHECKPOINT_DIR, "soglie.json")
PESI_BEST = os.path.join(WEIGHTS_DIR, "weights_best.weights.h5")
soglie = None
if os.path.exists(SOGLIE_PATH):
    with open(SOGLIE_PATH) as f:
        soglie = json.load(f)
    # si ricalcolano se sono vecchie (senza soglia estrema), calcolate con altri parametri
    # o prima degli ultimi pesi
    parametri = {"quantile": QUANTILE_SOSPETTO, "cella_deg": CELLA_GRADI, "min_punti": MIN_PUNTI_CELLA,
                 "quantile_estremo": QUANTILE_ESTREMO, "scorrevole": FINESTRE_SCORREVOLI,
                 "storia_min": STORIA_MIN_SOGLIE if FINESTRE_SCORREVOLI else PASSI_RISCALDAMENTO + 1}
    orizzonte = None if ORIZZONTE_MINUTI is None else {
        "minuti": ORIZZONTE_MINUTI, "traiettorie": ORIZZONTE_TRAIETTORIE, "sog_cancello": SOG_CANCELLO_ORIZZONTE,
        "quantile": QUANTILE_ORIZZONTE}
    vecchio = soglie.get("orizzonte")
    if vecchio is not None and orizzonte is not None:
        vecchio = {k: vecchio.get(k) for k in orizzonte}
    if ("estrema" not in soglie or any(soglie.get(k) != v for k, v in parametri.items()) or vecchio != orizzonte
            or (os.path.exists(PESI_BEST) and os.path.getmtime(SOGLIE_PATH) < os.path.getmtime(PESI_BEST))):
        soglie = None
    else:
        print("Soglie caricate da", SOGLIE_PATH)
if soglie is None:
    t0 = time.time()
    soglie = soglie_da_validazione(model, conf, stats, NPY_VALID_PATH)
    with open(SOGLIE_PATH, "w") as f:
        json.dump(soglie, f, indent=1)
    print(f"Soglie calcolate in {time.time() - t0:.0f} s e salvate in {SOGLIE_PATH}")
print(f"soglia globale {soglie['globale']:.2f}, {len(soglie['celle'])} celle con soglia propria "
      f"(su {soglie['n_punti']} punti), soglia estrema {soglie['estrema']:.2f}")
if "orizzonte" in soglie:
    print(f"soglia a orizzonte {soglie['orizzonte']['soglia']:.1f} (su {soglie['orizzonte']['n_punti']} punti)")"""

EX_RILEVA = """# Rilevamento sulla traccia intera di alcune navi
for mmsi in navi:
    r = rileva_anomalie_traccia(df_valid[df_valid.MMSI == mmsi], model, conf, stats, soglie)
    print(f"MMSI {mmsi}: {len(r)} punti | ormeggiati {(r.esito_finestra == 'ormeggiata').sum()} | "
          f"salti impossibili {int(r.salto_impossibile.sum())} | sospetti {int(r.sospetto.sum())} | "
          f"estremi {int(r.estremo.sum())} | fuori rotta {int(r.fuori_rotta.sum())} | "
          f"buchi nel segnale {int(r.buco_segnale.sum())} | anomali {int(r.anomalia.sum())}")"""

EX_MAPPA = """import matplotlib.pyplot as plt

def mappa_anomalie(r, titolo, evidenzia=None):
    \"\"\"Traccia di una nave: punti normali, sospetti, anomali, ormeggiati e salti impossibili.
    evidenzia: maschera dei punti da cerchiare (es. il tratto modificato a mano).
    La mappa inquadra la traccia senza i salti impossibili (che possono stare a centinaia di km).\"\"\"
    plt.figure(figsize=(9, 8))
    salto = r.salto_impossibile.to_numpy(dtype=bool)
    plt.plot(r.Longitude[~salto], r.Latitude[~salto], "-", color="lightgray", zorder=1)
    ok = r.esito_finestra == "ok"
    gruppi = [("normale", ok & ~r.sospetto & ~r.anomalia, "tab:blue", 8),
              ("sospetto", ok & r.sospetto & ~r.anomalia, "tab:orange", 20),
              ("anomalia", ok & r.anomalia, "tab:red", 30),
              ("ormeggiata (non valutata)", r.esito_finestra == "ormeggiata", "gray", 8),
              ("salto impossibile (anomalia)", salto, "black", 40)]
    for nome, sel, col, s in gruppi:
        plt.scatter(r.Longitude[sel], r.Latitude[sel], s=s, color=col, label=f"{nome} ({int(sel.sum())})", zorder=2)
    if evidenzia is not None:
        ev = np.asarray(evidenzia, dtype=bool)
        plt.scatter(r.Longitude.to_numpy()[ev], r.Latitude.to_numpy()[ev], s=80, facecolors="none",
                    edgecolors="black", label=f"tratto modificato ({int(ev.sum())})", zorder=3)
    if salto.any() and (~salto).any():
        lo, la = r.Longitude[~salto], r.Latitude[~salto]
        mx, my = 0.05 * (lo.max() - lo.min()) + 1e-3, 0.05 * (la.max() - la.min()) + 1e-3
        plt.xlim(lo.min() - mx, lo.max() + mx); plt.ylim(la.min() - my, la.max() + my)
    plt.title(titolo); plt.xlabel("Longitudine"); plt.ylabel("Latitudine")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))     # fuori dalla mappa: non copre la traccia
    plt.gca().set_aspect(1 / np.cos(np.radians(r.Latitude[~salto].mean())))
    plt.show()

r = rileva_anomalie_traccia(df_valid[df_valid.MMSI == navi[0]], model, conf, stats, soglie)
mappa_anomalie(r, f"MMSI {navi[0]}: traccia vera")"""

EX_INSERITA_MD = """### Un'anomalia inserita a mano

Prendiamo la stessa nave e, per due ore a meta' traccia, facciamole dichiarare 10 nodi in piu' della velocita' vera (le posizioni restano quelle vere): e' una traccia incoerente, la nave dice di andare piu' veloce di quanto si sposta."""

EX_INSERITA = """traccia = df_valid[df_valid.MMSI == navi[0]].sort_values("Timestamp").reset_index(drop=True)
i0 = len(traccia) // 2
i1 = i0 + 2 * 3600 // CADENCE_SEC
traccia_mod = traccia.copy()
traccia_mod.loc[i0:i1, "SOG"] += 10.0

r_mod = rileva_anomalie_traccia(traccia_mod, model, conf, stats, soglie)
dentro = (r_mod.index >= i0) & (r_mod.index <= i1)
print(f"Nel tratto modificato: {int(r_mod.anomalia[dentro].sum())} punti anomali su {int(dentro.sum())}; "
      f"fuori: {int(r_mod.anomalia[~dentro].sum())} su {int((~dentro).sum())}")
# zoom sul tratto modificato (4 ore prima e dopo): i punti cerchiati sono quelli con la SOG cambiata
vicino = slice(max(i0 - 48, 0), i1 + 48)
mappa_anomalie(r_mod.iloc[vicino], f"MMSI {navi[0]}: SOG +10 nodi fra i punti {i0} e {i1}", evidenzia=dentro[vicino])"""

EX_PREVISIONE_MD = """### Previsione del punto futuro (`predict_nth_future_point`)

20 punti veri di storia, poi il modello prevede il 1° e il 12° punto dopo (a 300 s: 5 minuti e un'ora). Si confronta con il punto vero."""

EX_PREVISIONE = """traccia = df_valid[df_valid.MMSI == navi[1]].sort_values("Timestamp").reset_index(drop=True)
mossa = traccia.SOG.rolling(32).min() > 2                       # tratto in movimento
i = int(np.flatnonzero(mossa.to_numpy())[0]) - 31 if mossa.any() else 0
contesto = traccia.iloc[i:i + 20]

for n in (1, 12):
    p = predict_nth_future_point(contesto, model, stats, FO, n, conf)
    pd_ = denormalize_features(p, FO, stats)
    vero = traccia.iloc[i + 20 + n - 1]
    km = np.hypot((pd_["Latitude"] - vero.Latitude) * 111.195,
                  (pd_["Longitude"] - vero.Longitude) * 111.195 * np.cos(np.radians(vero.Latitude)))
    print(f"{n}° punto: previsto ({pd_['Latitude']:.5f}, {pd_['Longitude']:.5f}), "
          f"vero ({vero.Latitude:.5f}, {vero.Longitude:.5f}) -> errore {km:.2f} km")

# Grafico con la funzione di Pietro (l'etichetta mostra il delta_t dell'ultimo passo previsto)
plot_time_series(contesto, pd_, 12, title=f"MMSI {navi[1]}: storia e 12° punto previsto")"""

EX_DETECT = """# detect_anomaly_future_prediction: il punto vero dopo la storia, e lo stesso punto spostato di 5 km
contesto = traccia.iloc[i:i + 20]
futuro = traccia.iloc[i + 20:i + 21].copy()
print("Punto vero anomalo?", detect_anomaly_future_prediction(contesto, futuro, model, stats, FO, conf=conf, soglie=soglie))
futuro_spostato = futuro.copy()
futuro_spostato["Latitude"] += 0.045                            # circa 5 km a nord
print("Punto spostato di 5 km anomalo?",
      detect_anomaly_future_prediction(contesto, futuro_spostato, model, stats, FO, conf=conf, soglie=soglie))"""

EX_EVAL = """# Accuratezza della previsione a 1 ora su navi vere (fino a 300 finestre), contro "va dritta"
prediction_results = evaluate_prediction_accuracy(
    df_full_data=df_valid[df_valid.MMSI.isin(df_valid.MMSI.unique()[:300])],
    model=model,
    normalization_stats=stats,
    feature_order=FO,
    cadence_sec=CADENCE_SEC,
    prediction_lookahead_hours=1,
    conf=conf,
)"""

TEST_MD = """# Test

- Test unitari: `python -m unittest discover -s test` dalla cartella del repo (con la venv del progetto). Controllano anche che le funzioni di questo notebook siano uguali a quelle degli script e che tutte le celle siano Python valido.
- Confronto v1, v2 e v3 sulle stesse sequenze di validazione: `python valutazione/verifica_inferenza.py`.
- Anomalie inserite (salto, velocita' incoerente, giri lenti, deviazione): `python valutazione/test_anomalie.py`."""

# ------------------------------------------------------------------ nuove celle
cells = [
    keep(0, CELL0), keep(1, CELL1), keep(2), keep(3), keep(4), keep(5), keep(6), keep(7),
    keep(8, CELL8), keep(9, CELL9),
    keep(12),
    keep(13, T["feature, ormeggio, statistiche"]),
    keep(14, T["lettura dei block"]),
    keep(15, T["finestre e sequenze"]),
    keep(17, T["training da npz"]),
    keep(18),
    keep(19),
    keep(20, T["MLP e distribuzioni"]),
    md("## Tabella \"corrente\" (v9)\n\nGiro medio delle navi passate nella stessa casella con la stessa direzione: la base del modello v9c segue queste rotte. La tabella e' salvata accanto ai pesi (`tabella_corrente.npz`)."),
    code(T["tabella corrente (v9)"]),
    keep(21, T["VRNNCell"]),
    keep(22, T["VRNN"]),
    keep(23), keep(24, T["loss"]),
    keep(25), keep(26, T["trainer"]),
    md("## Configurazione salvata col modello"),
    code(T["configurazione salvata col modello"]),
    keep(27), keep(28, CELL28), keep(29), keep(30, CELL30),
    keep(31, CELL31), code(CELL32), keep(32, CELL33), keep(34, CELL34),
    md(AD_INTRO),
    md("## Parametri e caricamento del modello"),
    code(AD_IMPORTS),
    code(I["caricamento del modello"]),
    code(AD_LOAD_RUN),
    md("## Finestre e punteggi con la storia"),
    code(I["finestre dalla traccia di una nave"]),
    code(I["punteggi e previsioni con la storia"]),
    md("## Punteggio a orizzonte\n\nDove doveva essere la nave secondo il modello 30 minuti prima? Trova giri lenti e virate che passo per passo sembrano normali. Conta solo se allora la nave andava ad almeno 2 nodi."),
    code(I["punteggio a orizzonte"]),
    md("## Soglie per cella e a contrario"),
    code(I["soglie per cella e a contrario"]),
    md("## Rilevamento sulla traccia di una nave"),
    code(I["rilevamento sulla traccia di una nave"]),
    md("## Funzioni di Pietro, corrette\n\nStessi nomi e stessi primi argomenti di prima; in piu' `conf` (la configurazione del modello) e, per `detect_anomaly_future_prediction`, `soglie`."),
    code(I["funzioni di Pietro, corrette"]),
    keep(63), keep(64), keep(65), keep(66),
    md("## Esempi su dati veri (validazione)"),
    code(EX_DATA),
    md(EX_SOGLIE_MD), code(EX_SOGLIE),
    md("### Rilevamento su alcune navi"), code(EX_RILEVA), code(EX_MAPPA),
    md(EX_INSERITA_MD), code(EX_INSERITA),
    md(EX_PREVISIONE_MD), code(EX_PREVISIONE),
    md("### Il punto futuro e' anomalo? (`detect_anomaly_future_prediction`)"), code(EX_DETECT),
    md("### Accuratezza della previsione (`evaluate_prediction_accuracy`)"), code(EX_EVAL),
    md(TEST_MD),
]
nb["cells"] = cells
with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2, ensure_ascii=False)
print(f"scritto {NB}: {len(cells)} celle")
