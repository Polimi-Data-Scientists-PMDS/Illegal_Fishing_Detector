#!/bin/zsh
# Valutazioni v4 contro v3, una dopo l'altra (per non rubarsi la CPU).
S=/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad
R=/Users/wax/codici/Illegal_Fishing_Detector
PY=~/codici/venv_marcs/bin/python
M=${1:-best}
cd $S
echo "== orizzonti $(date +%T)";          $PY orizzonti.py 300s_v4:$M 300s_v3:best > orizzonti_v4.out 2> orizzonti_v4.err; echo "exit $?"
echo "== orizzonti_varianti $(date +%T)"; $PY orizzonti_varianti.py 300s_v4:$M > orizzonti_varianti_v4.out 2> orizzonti_varianti_v4.err; echo "exit $?"
echo "== indaga_punteggi $(date +%T)";    $PY indaga_punteggi.py 300s_v4:$M 300s_v3:best > indaga_punteggi_v4.out 2> indaga_punteggi_v4.err; echo "exit $?"
cd $R/valutazione
echo "== test_anomalie $(date +%T)";      $PY test_anomalie.py --modelli 300s:40 300s_v2:best 300s_v3:best 300s_v4:$M > $S/test_anomalie_v4.out 2> $S/test_anomalie_v4.err; echo "exit $?"
echo "== confronto_finestre $(date +%T)"; $PY confronto_finestre.py --modelli 300s_v3:best 300s_v4:$M > $S/confronto_v4.out 2> $S/confronto_v4.err; echo "exit $?"
echo "== verifica_inferenza $(date +%T)"; $PY verifica_inferenza.py --modelli 300s:40 300s_v2:best 300s_v3:best 300s_v4:$M > $S/verifica_v4.out 2> $S/verifica_v4.err; echo "exit $?"
echo "== fine $(date +%T)"
