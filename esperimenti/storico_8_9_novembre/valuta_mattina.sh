#!/bin/zsh
# Valutazioni rimaste da ieri sera, una dopo l'altra, a training finiti (9 novembre mattina).
S=/private/tmp/claude-503/-Users-wax/4a258ffd-3c67-4e55-9686-05faaa86c1af/scratchpad
PY=~/codici/venv_marcs/bin/python
cd $S
echo "== valuta_finale (v3, v4 best, v5 best) $(date +%T)"; zsh $S/valuta_finale.sh best best
cd $S
mkdir -p $S/finale_30s
echo "== anomalie_campione 30 s decimato $(date +%T)"; $PY anomalie_campione.py --cadenza 30 --contrario-decimato --modelli 30s_campione6_v5:best > $S/finale_30s/anomalie_30.out 2> $S/finale_30s/anomalie_30.err; echo "exit $?"
echo "== anomalie_campione 300 s $(date +%T)"; $PY anomalie_campione.py --cadenza 300 --modelli 300s_v5:best 300s_v3:best > $S/finale_30s/anomalie_300.out 2> $S/finale_30s/anomalie_300.err; echo "exit $?"
echo "== traiettorie_cadenze $(date +%T)"; $PY traiettorie_cadenze.py 300s_v3:best 300s_v5:best 30s_campione6_v5:best > $S/finale_30s/traiettorie.out 2> $S/finale_30s/traiettorie.err; echo "exit $?"
echo "== orizzonte 30 s $(date +%T)"; $PY punteggio_orizzonte.py --cadenza 30 --minuti 30 --modelli 30s_campione6_v5:best --tag _finale > $S/finale_30s/orizzonte_30.out 2> $S/finale_30s/orizzonte_30.err; echo "exit $?"
echo "== orizzonte 300 s campione $(date +%T)"; $PY punteggio_orizzonte.py --cadenza 300 --minuti 30 --modelli 300s_v5:best --tag _campione_finale > $S/finale_30s/orizzonte_300.out 2> $S/finale_30s/orizzonte_300.err; echo "exit $?"
echo "== fine $(date +%T)"
