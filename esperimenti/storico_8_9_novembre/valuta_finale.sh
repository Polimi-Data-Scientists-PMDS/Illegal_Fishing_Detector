#!/bin/zsh
# Valutazioni finali v4 e v5 contro v3 (e v1, v2 dove c'erano), una dopo l'altra.
# Uso: valuta_finale.sh [pesi_v4] [pesi_v5]   (default best best)
S=/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad
R=/Users/wax/codici/Illegal_Fishing_Detector
PY=~/codici/venv_marcs/bin/python
M4=${1:-best}
M5=${2:-best}
F=$S/finale
mkdir -p $F
cd $S
echo "== rapido_traiettorie $(date +%T)"; $PY rapido_traiettorie.py 300s_v3:best 300s_v4:$M4 300s_v5:$M5 > $F/rapido.out 2> $F/rapido.err; echo "exit $?"
echo "== orizzonti $(date +%T)";          $PY orizzonti.py 300s_v3:best 300s_v4:$M4 300s_v5:$M5 > $F/orizzonti.out 2> $F/orizzonti.err; echo "exit $?"
cp -p orizzonti.json $F/orizzonti.json 2>/dev/null
echo "== indaga_punteggi $(date +%T)";    $PY indaga_punteggi.py 300s_v3:best 300s_v4:$M4 300s_v5:$M5 > $F/indaga_punteggi.out 2> $F/indaga_punteggi.err; echo "exit $?"
cp -p indaga_punteggi.json $F/indaga_punteggi.json 2>/dev/null
cd $R/valutazione
echo "== test_anomalie $(date +%T)";      $PY test_anomalie.py --modelli 300s:40 300s_v2:best 300s_v3:best 300s_v4:$M4 300s_v5:$M5 > $F/test_anomalie.out 2> $F/test_anomalie.err; echo "exit $?"
echo "== confronto_finestre $(date +%T)"; $PY confronto_finestre.py --modelli 300s_v3:best 300s_v4:$M4 300s_v5:$M5 > $F/confronto.out 2> $F/confronto.err; echo "exit $?"
echo "== verifica_inferenza $(date +%T)"; $PY verifica_inferenza.py --modelli 300s:40 300s_v2:best 300s_v3:best 300s_v4:$M4 300s_v5:$M5 > $F/verifica.out 2> $F/verifica.err; echo "exit $?"
echo "== fine $(date +%T)"
