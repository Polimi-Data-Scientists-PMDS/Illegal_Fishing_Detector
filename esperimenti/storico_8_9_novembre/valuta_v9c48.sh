#!/bin/zsh
# Aspetta la fine del training v9c 48, poi lo valuta come la v9c 36 (§10.11) e con il codice proposto.
S=/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad
PY=~/codici/venv_marcs/bin/python
export TF_CPP_MIN_LOG_LEVEL=3
while pgrep -f "cartella 300s_v9c_48" > /dev/null; do sleep 20; done
echo "training finito $(date +%H:%M)"
grep -E "^fine:" ~/codici/Illegal_Fishing_Detector/training/checkpoints/300s_v9c_48/training_output.log
cd $S
for s in 0 1 2 3; do $PY rilevatore_fuso.py --calcola --seme $s --modelli 300s_v9c_48:best 2>&1 | grep -E "salvato|Error|Traceback"; done
echo "=== conferma_cancello"; $PY conferma_cancello.py 300s_v9c_36_best 300s_v9c_48_best 2>&1 | grep -v "^WARNING\|^I0000\|absl\|retracing"
echo "=== buchi"; $PY buchi.py 300s_v9c_36_best 300s_v9c_48_best 2>&1 | grep -v "^WARNING\|^I0000\|absl\|retracing\|^\[DATI\]"
echo "=== curva_soglia"; $PY curva_soglia.py 300s_v9c_48_best 2>&1 | grep -v "^WARNING\|^I0000\|absl\|retracing\|^\[DATI\]"
echo "=== storia_soglia"; $PY storia_soglia_orizzonte.py 300s_v9c_48_best
P=$S/proposta_repo
for k in 8 16; do
  mkdir -p $P/risultati_v9c48_k$k/300s; for f in ~/codici/Illegal_Fishing_Detector/valutazione/risultati/300s/sequenze_*.npz; do ln -sf "$f" $P/risultati_v9c48_k$k/300s/; done
  (cd $P && $PY esegui_test_anomalie.py --modelli 300s_v9c_48:best --orizzonte-traiettorie $k --out $P/risultati_v9c48_k$k 2>&1 | grep -v "^WARNING\|^I0000\|absl\|retracing\|UserWarning\|warnings.warn" > $P/test_anomalie_v9c48_k$k.out)
  echo "=== proposta K=$k"; sed -n '/^rilevamento completo di oggi/,/estremi dopo/p' $P/test_anomalie_v9c48_k$k.out
done
echo "tutto finito $(date +%H:%M)"
