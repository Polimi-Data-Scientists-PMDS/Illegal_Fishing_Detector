"""Riporta nel notebook del ramo guglielmo le correzioni utili della copia locale
(~/Desktop/ais_model, versione 25/05), senza le due celle rotte.
Modifica solo le stringhe indicate; ogni sostituzione deve trovare il testo una volta sola."""
import json
import sys

p = sys.argv[1]
raw = open(p, encoding="utf-8").read()
nb = json.loads(raw)
cells = nb["cells"]


def sub(i, old, new):
    s = "".join(cells[i]["source"])
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"cella {i}: testo trovato {n} volte: {old[:60]!r}")
    s = s.replace(old, new)
    lines = s.splitlines(keepends=True)
    cells[i]["source"] = lines


# (d) cella 6: lettura sicura della versione di Keras con tf_keras
sub(6,
    'print("TF_USE_LEGACY_KERAS:", os.environ.get("TF_USE_LEGACY_KERAS"))\n',
    '# Con TF_USE_LEGACY_KERAS=1, tf.keras punta al pacchetto legacy tf_keras (Keras 2)\n'
    '# che non espone __version__ allo stesso path: leggiamo la versione in modo sicuro.\n'
    'try:\n'
    '    import tf_keras\n'
    '    keras_ver = tf_keras.__version__\n'
    'except Exception:\n'
    '    keras_ver = getattr(tf.keras, "__version__", "?")\n'
    '\n'
    'print("TF_USE_LEGACY_KERAS:", os.environ.get("TF_USE_LEGACY_KERAS"))\n')
sub(6,
    'print("tf.keras           :", tf.keras.__version__, "(atteso 2.x per TFP)")\n',
    'print("Keras (tf.keras)   :", keras_ver, "(atteso 2.x per TFP)")\n'
    'print("modulo tf.keras    :", tf.keras.__name__, "(deve contenere \'tf_keras\' = Keras 2)")\n')

# (a) cella 8: stesso filtro 1 h di train_in_locale.py
sub(8,
    'CADENCE_SEC = 30   # 30 / 60 / 90 / 120 / 150 / 180 / 210 / 240 / 270 / 300\n\n',
    'CADENCE_SEC = 30   # 30 / 60 / 90 / 120 / 150 / 180 / 210 / 240 / 270 / 300\n\n'
    '# Filtro temporale: scarta delta_t > 1h sia nelle statistiche di normalizzazione\n'
    '# sia nella costruzione sequenze. Tenerli coerenti: se metti dt grande nello\n'
    '# std-calc e poi filtri a 3600 in build_sequences, le stats vengono dominate\n'
    '# dai gap notturni / AIS spento e la feature delta_t collassa a ~0 dopo z-score.\n'
    'MAX_DELTA_T_SECONDS = 3600\n\n')

# cella 9: import necessario per @dataclass
sub(9, '@dataclass\nclass Config:', 'from dataclasses import dataclass\n\n@dataclass\nclass Config:')

# (b) cella 11: forward pass finto invece di model.build
sub(11,
    '# Costruisci il modello con una shape di input dummy per inizializzare i pesi\n'
    'dummy_model.build(input_shape=(None, cfg.seq_len, cfg.data_dim))\n',
    '# Forward pass reale per inizializzare TUTTE le variabili (incl. pesi LSTM).\n'
    '# model.build() NON basta per questo modello (call con tf.while_loop).\n'
    'import numpy as np\n'
    '_dummy = np.zeros((1, cfg.seq_len, cfg.data_dim), dtype=np.float32)\n'
    '_ = dummy_model(_dummy, training=False)\n')

# (a) cella 15: filtro max_delta_t nelle statistiche (indentazione corretta)
sub(15,
    'def compute_stats_from_csvs(csv_dir, feature_order, chunksize=500_000):\n'
    '    """Calcola media/std di tutte le feature in streaming sui block_ CSV.\n'
    '    Per delta_t mantiene continuita\' SOLO dentro la stessa nave e dentro\n'
    '    lo stesso block; il cambio block resetta prev_mmsi/prev_ts."""\n',
    'def compute_stats_from_csvs(csv_dir, feature_order, chunksize=500_000,\n'
    '                            max_delta_t_seconds=MAX_DELTA_T_SECONDS):\n'
    '    """Calcola media/std di tutte le feature in streaming sui block_ CSV.\n'
    '    Per delta_t mantiene continuita\' SOLO dentro la stessa nave e dentro\n'
    '    lo stesso block; il cambio block resetta prev_mmsi/prev_ts.\n'
    '\n'
    '    Applica lo STESSO filtro max_delta_t_seconds di build_sequences_from_csvs:\n'
    '    altrimenti std esplode per i gap notturni/AIS-spento e la normalizzazione\n'
    '    z-score collassa delta_t a una costante."""\n')
sub(15,
    '                    if np.isfinite(dt) and dt >= 0:\n',
    '                    if np.isfinite(dt) and 0 <= dt <= max_delta_t_seconds:\n')

# (c) cella 20: il posterior accetta kwargs extra (es. training) passati da Keras
sub(20,
    '    def condition(self, *tensor_list, prior_mu):\n'
    '        mu, sigma = super().condition(*tensor_list)\n',
    '    def condition(self, *tensor_list, prior_mu, **kwargs):\n'
    '        mu, sigma = super().condition(*tensor_list, **kwargs)\n')

# (a) cella 31: passa il filtro anche alla chiamata
sub(31,
    '    normalization_stats = compute_stats_from_csvs(CSV_INPUT_DIR, FEATURE_ORDER)\n',
    '    normalization_stats = compute_stats_from_csvs(\n'
    '        CSV_INPUT_DIR, FEATURE_ORDER,\n'
    '        max_delta_t_seconds=MAX_DELTA_T_SECONDS,\n'
    '    )\n')

# (a) cella 33: stessa costante invece del 3600 scritto a mano
sub(33, '        max_delta_t_seconds=3600,\n', '        max_delta_t_seconds=MAX_DELTA_T_SECONDS,\n')

# (b) cella 40: forward pass finto prima di load_weights
sub(40,
    'model.build(input_shape=(cfg.batch_size, cfg.seq_len, cfg.data_dim))\n'
    'print(f"Model built with input shape: (None, {cfg.seq_len}, {cfg.data_dim})") # Batch size is None after build',
    'import numpy as np\n'
    '# Forward pass reale su dati fittizi: crea TUTTE le variabili del modello,\n'
    '# inclusi i 3 pesi dell\'LSTM (kernel, recurrent_kernel, bias).\n'
    '# model.build() NON basta: questo modello (VRNN con tf.while_loop) crea i pesi\n'
    '# solo alla prima chiamata reale, non con build().\n'
    'dummy = np.zeros((1, cfg.seq_len, cfg.data_dim), dtype=np.float32)\n'
    '_ = model(dummy, training=False)\n'
    'print("Modello inizializzato con forward pass dummy — pronto per load_weights")')

out = json.dumps(nb, indent=2, ensure_ascii=False)
open(p, "w", encoding="utf-8").write(out)
print("ok")
