"""MARCS — rilevamento per tipo di nave: falsi allarmi e anomalie prese per tipo e lunghezza della nave.

A cosa serve: confrontare modelli (per esempio un modello nuovo contro la v9c 36) con lo stesso
rilevatore, sulle stesse sequenze e le stesse anomalie inserite, e vedere per quali navi cambia qualcosa.
Per uno o piu' modelli fa due cose:
  1. calcola i punteggi del rilevatore sulle sequenze con le anomalie inserite e su quelle normali, e li
     salva (un .npz per modello e seme);
  2. dai punteggi fa le tabelle "falsi allarmi e anomalie prese" per categoria e per lunghezza della nave.
Va con i modelli senza le colonne della nave (v3 ... v9c) e con quelle (v10, v10b, v10c: le riconosce
modello.colonne_nave_config, anche col vecchio nome "colonne_extra"). E' il porting di
esperimenti/rilevatore_v10.py (con storico_8_9_novembre/rilevatore_fuso.py) e di
esperimenti/falsi_per_tipo.py (percorsi del commit 95856d0, vedi esperimenti/LEGGIMI.md), con i soli
moduli ufficiali (training/solo_training_locale, valutazione/test_anomalie.py,
valutazione/verifica_inferenza.py). Risultati: RESOCONTO §10.18 e §10.20.

Rilevatore ("buchi a parte + orizzonte", RESOCONTO §10.11). Un punto e' anomalo se:
  a. a contrario: ci sono tanti punti sospetti vicini. Sospetto = punteggio ELBO del passo sotto il 10%
     dei punteggi normali della sua cella; i punti con la nave quasi ferma (lei e il punto prima sotto
     1 nodo) non contano. epsilon: il piu' sensibile della griglia di test_anomalie con al massimo 1% di
     falsi allarmi sulle sequenze di calibrazione in movimento;
  b. punto estremo: il punteggio e' sotto il quantile 1e-3 di tutti i punteggi di calibrazione e il punto
     non arriva dopo un buco nel segnale di piu' di 900 s;
  c. fuori rotta: il punteggio a orizzonte (inferenza_locale.punteggi_orizzonte: quanto la nave e' lontana
     da dove il modello la aspettava 30 minuti prima) e' sotto il quantile 5e-4 dei punteggi di
     calibrazione, e 30 minuti prima la nave andava ad almeno 2 nodi. Conta solo dove a. e il punto
     estremo (anche dopo un buco) non segnalano gia' il punto. Esempio: una nave a 10 nodi comincia a
     girare in tondo; passo per passo ogni punto sembra normale, ma dopo 30 minuti e' a chilometri da
     dove il modello la aspettava.
K = 8 campioni del latente per l'ELBO e 8 traiettorie per l'orizzonte (--campioni, --traiettorie), come
negli script di riferimento (il rilevamento sulle tracce, in inferenza_locale, usa 16 traiettorie).
Falso allarme: sequenza normale con almeno un punto anomalo. Anomalia presa: sequenza con l'anomalia
inserita e almeno un punto anomalo dal punto 16 (dove comincia l'anomalia) in poi.

Dati (come test_anomalie.py, con meno sequenze): blocchi di validazione a 300 s, cioe' navi mai viste in
training. Per ogni seme (--semi, default 0 1 2 3) si estraggono, sempre uguali per lo stesso seme:
  - 20000 sequenze dei primi 4 blocchi per le soglie (calibrazione);
  - 1000 sequenze piene in movimento degli altri 2 blocchi, in cui si inseriscono le anomalie (salto,
    velocita_incoerente, giri_lenti, deviazione_90, dal punto 16);
  - 2000 sequenze non ormeggiate degli altri 2 blocchi per i falsi allarmi;
  - 1000 sequenze piene in movimento dei primi 4 blocchi per scegliere epsilon.
Le tabelle sommano i semi. Tipo e lunghezza della nave di ogni sequenza vengono da
dataset_dnmk/dataset_pulito/300s_extra: sequenze_mmsi_test.npz (MMSI di ogni sequenza, nello stesso
ordine di verifica_inferenza.sequenze_grezze) e navi.csv (tipo AIS e lunghezza di ogni MMSI).

Categoria della nave: dati.categoria_da_tipo_ais, la stessa regola delle colonne della nave di training
(dataset_dnmk/locale/sequenze_extra.py) e dell'inferenza: tipo mancante o vuoto -> "sconosciuto", tipo che
non e' in dati.CATEGORIA_DI -> "altro". Sulle 199126 sequenze del test da' le stesse categorie della regola
di falsi_per_tipo.py (controllato: nessuna differenza). Le colonne della nave in ingresso ai modelli v10
sono dati.colonne_nave di categoria e lunghezza (identiche a esperimento_v10.colonne_extra, che usava
rilevatore_v10.py).

Parametri del test. rilevatore_fuso.prepara li impostava cambiando i moduli (til.cfg.seq_len = 32,
ta.INIZIO = 16, ta.inserisci.__defaults__ = (16,), inf.PASSI_RISCALDAMENTO = 3). Qui nei moduli non si
cambia niente: T, INIZIO e RISCALDAMENTO sono costanti di questo file e si passano come argomenti
(l'anomalia si inserisce con test_anomalie.inserisci(..., i0=INIZIO)). I valori sono gli stessi, quindi
anche i risultati.

Uso (dalla radice del repository; il calcolo dura qualche minuto per modello e seme):
    python valutazione/rilevamento_per_tipo.py --modelli 300s_v9c_36
    python valutazione/rilevamento_per_tipo.py --modelli 300s_v9c_zero 300s_v9c_36:best --semi 0 1
    # solo le tabelle, dai punteggi gia' calcolati (con piu' modelli anche il confronto):
    python valutazione/rilevamento_per_tipo.py --solo-tabelle --modelli 300s_v9c_zero 300s_v9c_36
    # tabelle dai punteggi degli script di riferimento:
    python valutazione/rilevamento_per_tipo.py --solo-tabelle --modelli 300s_v9c_36 \\
        --dati ~/codici/MARCS_lavoro_autonomo_scratchpad/rilevatore_dati_v10
I modelli sono cartelle di training/checkpoints, con ":pesi" facoltativo ("best", default, o il numero
dell'epoca).

Uscite (--out, default valutazione/risultati, come test_anomalie.py):
  - punteggi: <dati>/<cartella>_<pesi>[_semeN].npz (seme 0 senza suffisso), con le chiavi degli script di
    riferimento (vedi calcola_punteggi). --dati default <out>/300s/rilevamento_per_tipo; i .npz di
    valutazione/risultati restano fuori da git (.gitignore);
  - tabelle: <out>/300s/rilevamento_per_tipo_<cartella>_<pesi>.json, con la struttura del json di
    falsi_per_tipo.py; se si passa --dati, in fondo al nome c'e' anche "_<nome della cartella dei punteggi>";
  - a schermo le tabelle e, con piu' modelli, il confronto categoria per categoria;
  - con piu' modelli anche il confronto appaiato del primo con ciascuno degli altri (stesse sequenze: quante
    anomalie prende solo l'uno o solo l'altro, quante normali danno un falso allarme solo con l'uno o solo
    con l'altro, e il p del test di McNemar): <out>/300s/rilevamento_per_tipo_<A>_contro_<B>.json.

Differenze dagli script di riferimento (misurate su v9c 36, semi 0-3, e v10c, seme 0):
  - i modelli si caricano tutti con inferenza_locale.carica_modello (cella di modello.py); negli script di
    riferimento la v9c 36 usava la cella di esperimento_v9.py e la v10c quella di esperimento_v10.py. Le
    celle danno gli stessi numeri (controllato a latente fisso: differenza 0);
  - l'ELBO e' inferenza_locale.punteggi_a_lotti, la stessa funzione che rilevatore_fuso.py usava per la
    v9c 36: con --seme-tf 0 sospetti, punteggi ELBO, soglie ed epsilon della v9c 36 sono identici a quelli
    di riferimento in tutti e 4 i semi. Per la v10 rilevatore_v10.py usava una sua copia della funzione
    (crea_punteggi): stesso calcolo, altri campioni casuali del latente, quindi punteggi diversi quanto lo
    sono rifacendo il calcolo con un altro seme (rumore Monte Carlo);
  - il punteggio a orizzonte e' inferenza_locale.punteggi_orizzonte: stesso calcolo, ma i campioni casuali
    escono in un altro ordine. Anche qui la differenza e' rumore Monte Carlo, e le tabelle cambiano con lui
    (8 traiettorie per punto: il punteggio di un singolo punto e' molto rumoroso);
  - il seme di TensorFlow (--seme-tf, default 0) si fissa dopo aver caricato il modello, per ogni modello
    e seme. Rifacendo lo stesso comando l'ELBO esce identico; il punteggio a orizzonte quasi: gli
    arrotondamenti dei calcoli in parallelo di TensorFlow sulla CPU cambiano un po' alcuni punti (v9c 36,
    seme 0: 0-15% dei punti, al massimo 0,46), le tabelle restano uguali. Negli script di riferimento il
    seme si fissava all'import di train_in_locale (42) e prima dell'orizzonte (0), non per ogni modello:
    l'ELBO di un modello dipendeva da cosa era stato calcolato prima nello stesso processo.
"""

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))
import dati  # noqa: E402
import inferenza_locale as inf  # noqa: E402
import test_anomalie as ta  # noqa: E402
import train_in_locale as til  # noqa: E402
from verifica_inferenza import CHECKPOINT_BASE, DATASET_BASE, gruppi_sequenze, sequenze_grezze  # noqa: E402

tf = til.tf

# === parametri del test (come rilevatore_fuso.py e test_anomalie.py) ===
CADENZA = 300                  # secondi fra due punti
T = 32                         # punti per sequenza
INIZIO = 16                    # primo punto modificato dall'anomalia
RISCALDAMENTO = 3              # i primi passi non danno allarmi e non entrano nelle soglie
BLOCCHI_SOGLIE = 4             # i primi 4 blocchi di validazione fanno soglie e calibrazione
MAX_SOGLIE, MAX_PROVA, MAX_NORMALI = 20000, 1000, 2000
SOG_PROVA = 2.0                # nodi: le anomalie si inseriscono in sequenze che al punto INIZIO - 1 vanno almeno cosi'
LOTTO = 256
ANOMALIE = [a for a in ta.ANOMALIE if a != "nessuna"]   # salto, velocita_incoerente, giri_lenti, deviazione_90

# === parametri del rilevatore (come falsi_per_tipo.py; oggi sono anche quelli di inferenza_locale) ===
QUANTILE_ESTREMO = 1e-3        # punto estremo (inf.QUANTILE_ESTREMO)
ORIZZONTE_MINUTI = 30          # inf.ORIZZONTE_MINUTI
SOG_CANCELLO = 2.0             # nodi all'origine perche' l'orizzonte conti (inf.SOG_CANCELLO_ORIZZONTE)
QUANTILE_ORIZZONTE = 5e-4      # inf.QUANTILE_ORIZZONTE
BUCO_S = 900.0                 # secondi: un punto estremo dopo un buco cosi' non conta (inf.BUCO_SEGNALE_S)
SOG_FERMO = 1.0                # nodi: punti quasi fermi fuori dall'a contrario (inf.SOG_FERMO_CONTRARIO)

EXTRA = DATASET_BASE / "300s_extra"
CACHE_SEQUENZE = REPO / "valutazione" / "risultati" / "300s"   # cache di sequenze_grezze, la stessa di test_anomalie
LUNGHEZZE = (("< 30 m", 0, 30), ("30-120 m", 30, 120), (">= 120 m", 120, 1e9))

# Modelli caricati: restano vivi fino alla fine. inferenza_locale tiene le funzioni TF di ogni modello in una
# cache con chiave id(modello): se un modello venisse cancellato, uno caricato dopo potrebbe avere lo stesso id
# e ritrovarsi le funzioni (e i pesi) del modello vecchio.
_MODELLI_CARICATI = []


# ----------------------------------------------------------------------------
# Navi e sequenze del test
# ----------------------------------------------------------------------------
def navi_del_test():
    """Categoria (indice in dati.CATEGORIE) e lunghezza in metri (NaN se non nota) di ogni sequenza del test,
    nell'ordine di sequenze_grezze."""
    zt = np.load(EXTRA / "sequenze_mmsi_test.npz")
    navi = pd.read_csv(EXTRA / "navi.csv").set_index("MMSI")
    tipo = navi["tipo"].reindex(zt["mmsi"])
    categoria = np.array([dati.categoria_da_tipo_ais(t) for t in tipo], np.int8)
    return categoria, navi["lunghezza"].reindex(zt["mmsi"]).to_numpy(np.float64)


def sequenze_con_anomalia(raw_pieni, tipo):
    """test_anomalie.sequenze_con_anomalia con il primo punto modificato passato esplicitamente (i0=INIZIO)
    invece del default di test_anomalie.inserisci. Ogni sequenza fa lo stesso percorso dei dati veri:
    DataFrame -> window_to_raw_sequence."""
    fo8 = til.FEATURE_ORDER
    out = []
    for raw in raw_pieni:
        df = ta.inserisci(ta.sequenza_a_df(raw, fo8), tipo, i0=INIZIO)
        x, m, esito = til.window_to_raw_sequence(df, T, fo8, til.MAX_DELTA_T_SECONDS, drop_moored=False)
        assert esito == "ok" and m.min() == 1
        out.append(x)
    return np.stack(out)


def prepara_sequenze(seme):
    """Sequenze di un seme (stesse estrazioni di rilevatore_fuso.prepara e di test_anomalie.py). Ritorna:
    raw8, mask, gruppi (ormeggiate / lente / movimento) di tutte le sequenze del test; gli indici estratti
    i_cal (soglie), i_prova (dove si inseriscono le anomalie), i_norm (normali), i_cal_mov (calibrazione in
    movimento, per epsilon); serie[anomalia] (anche "nessuna") e serie_cal, le sequenze grezze (N, T, 8)."""
    t0 = time.time()
    rng = np.random.default_rng(seme)
    fo8 = til.FEATURE_ORDER
    files = sorted(str(p.resolve()) for p in (DATASET_BASE / f"{CADENZA}s" / "validation").glob("block_*.csv"))
    raw8, mask, blocco = sequenze_grezze(til, files, CACHE_SEQUENZE, T, til.MAX_DELTA_T_SECONDS)
    mask = mask.astype(np.float32)
    gruppi = gruppi_sequenze(til, raw8, mask)
    non_orm = ~gruppi["ormeggiate"]
    cal, prova = (blocco < BLOCCHI_SOGLIE) & non_orm, (blocco >= BLOCCHI_SOGLIE) & non_orm

    def campione(sel, n):
        i = np.flatnonzero(sel)
        return np.sort(rng.choice(i, min(n, len(i)), replace=False))

    # stesso ordine delle estrazioni degli script di riferimento: con lo stesso seme, le stesse sequenze
    i_cal = campione(cal, MAX_SOGLIE)
    pieni_mov = (mask.min(1) > 0) & gruppi["movimento"] & (raw8[:, INIZIO - 1, fo8.index("SOG")] >= SOG_PROVA)
    i_prova = campione(prova & pieni_mov, MAX_PROVA)
    i_norm = campione(prova, MAX_NORMALI)
    i_cal_mov = campione(cal & pieni_mov, MAX_PROVA)
    serie = {an: sequenze_con_anomalia(raw8[i_prova], an) for an in ta.ANOMALIE}
    serie_cal = sequenze_con_anomalia(raw8[i_cal_mov], "nessuna")
    print(f"[DATI] seme {seme}: soglie {len(i_cal)}, con anomalia {len(i_prova)}, normali {len(i_norm)}, "
          f"calibrazione in movimento {len(serie_cal)}; {time.time() - t0:.0f} s", flush=True)
    return SimpleNamespace(raw8=raw8, mask=mask, gruppi=gruppi, i_cal=i_cal, i_prova=i_prova, i_norm=i_norm,
                           i_cal_mov=i_cal_mov, serie=serie, serie_cal=serie_cal)


# ----------------------------------------------------------------------------
# Modello e punteggi
# ----------------------------------------------------------------------------
def separa_modello(spec):
    """"300s_v9c_36" -> ("300s_v9c_36", "best"); "300s_v9c_36:12" -> ("300s_v9c_36", "12")."""
    cartella, _, pesi = spec.partition(":")
    return cartella, pesi or "best"


def file_punteggi(dati_dir, cartella, pesi, seme):
    """File dei punteggi di un modello e un seme. Esempio: 300s_v9c_36_best.npz (seme 0), 300s_v9c_36_best_seme2.npz."""
    return dati_dir / f"{cartella}_{pesi}{'' if seme == 0 else f'_seme{seme}'}.npz"


def controlla_modello(cartella, pesi):
    """Ferma lo script prima dei calcoli lunghi se il modello non c'e', non ha i pesi o non ha le feature del
    punteggio a orizzonte (Lat, Lon, dN, dE: dalla v2 in poi)."""
    ck = CHECKPOINT_BASE / cartella
    pesi_ok = ((ck / "weights" / "weights_best.weights.h5").exists() or (ck / "last_epoch.json").exists()
               if pesi == "best" else (ck / "weights" / f"weights_epoch{int(pesi):03d}.weights.h5").exists())
    if not (ck / "normalization_stats.json").exists() or not pesi_ok:
        sys.exit(f"[ERRORE] {cartella}:{pesi}: modello o pesi non trovati in {ck}")
    fo = til.load_model_config(str(ck))["feature_order"]
    if any(f not in fo for f in inf.FEATURE_ORIZZONTE):
        sys.exit(f"[ERRORE] {cartella}: il punteggio a orizzonte richiede le feature {inf.FEATURE_ORIZZONTE}")


def ingresso(raw8, nave, conf, stats):
    """Sequenze grezze (N, T, 8) -> ingresso del modello: le sue feature normalizzate e, per i modelli con le
    colonne della nave (v10), le colonne della nave di ogni sequenza (nave: (N, 11), dati.colonne_nave)."""
    fo8, fo = til.FEATURE_ORDER, list(conf["feature_order"])
    x = inf.normalize_sequences(raw8[..., [fo8.index(f) for f in fo]], stats, fo)
    return inf.attacca_nave(x, conf, nave)


def quasi_fermi(sog):
    """(N, T) punti con la nave quasi ferma: lei e il punto prima sotto SOG_FERMO nodi (come test_anomalie.fermi)."""
    prima = np.concatenate([sog[:, :1], sog[:, :-1]], 1)
    return (sog < SOG_FERMO) & (prima < SOG_FERMO)


def sospetti(model, conf, stats, raw8, nave, mask, soglie, campioni):
    """test_anomalie.sospetti con le colonne della nave: (S, s, C) con S (N, T) i punti sospetti (punteggio
    sotto la soglia della cella; primi passi esclusi), s i punteggi ELBO (NaN dove non ci sono) e C i
    sospetti che contano per l'a contrario (S senza i punti quasi fermi)."""
    fo8 = til.FEATURE_ORDER
    out = inf.punteggi_a_lotti(model, ingresso(raw8, nave, conf, stats), mask, campioni, LOTTO)
    s = np.full(mask.shape, np.nan)
    s[:, 1:] = np.where(mask[:, 1:] > 0, out["elbo"], np.nan)
    sg = inf.soglia_per_punti(soglie, raw8[..., fo8.index("Latitude")], raw8[..., fo8.index("Longitude")])
    S = np.isfinite(s) & (s < sg)
    S[:, :RISCALDAMENTO + 1] = False
    return S, s, S & ~quasi_fermi(raw8[..., fo8.index("SOG")])


def scegli_epsilon(C_cal):
    """epsilon dell'a contrario: il piu' sensibile della griglia di test_anomalie con al massimo 1% di falsi
    allarmi (dal punto INIZIO) sulle sequenze di calibrazione in movimento."""
    for e in sorted(ta.EPSILON_GRIGLIA, reverse=True):
        if ta.contrario_matrice(inf, C_cal, e)[:, INIZIO:].any(1).mean() <= 0.01:
            return e
    return min(ta.EPSILON_GRIGLIA)


def punteggi_orizzonte(model, conf, stats, raw8, nave, mask, traiettorie):
    """(N, T) punteggio a orizzonte (inferenza_locale.punteggi_orizzonte) messo nel punto t0 + H che giudica,
    per le origini t0 da RISCALDAMENTO a T - H - 1; NaN altrove. Piu' basso = piu' strano."""
    H = inf.passi_orizzonte(conf, ORIZZONTE_MINUTI)
    origini = np.arange(RISCALDAMENTO, T - H)
    x = ingresso(raw8, nave, conf, stats)
    P = inf.punteggi_orizzonte(model, conf, stats, x, mask, np.broadcast_to(origini, (len(x), len(origini))),
                               traiettorie, ORIZZONTE_MINUTI, LOTTO)
    out = np.full(mask.shape, np.nan)
    out[:, origini + H] = P
    return out


def calcola_punteggi(cartella, pesi, d, navi, campioni, traiettorie, seme_tf):
    """Punteggi del rilevatore di un modello sulle sequenze d di un seme (rilevatore_fuso.calcola e
    rilevatore_v10.calcola). navi: colonne della nave di tutte le sequenze del test. Ritorna (dict, secondi);
    il dict ha le chiavi degli script di riferimento:
      epsilon, t_estr, H        epsilon dell'a contrario, soglia del punto estremo, passi dell'orizzonte;
      P_<n>                     punteggio a orizzonte (N, T), NaN dove non c'e';
      A_<n>                     rilevamento senza orizzonte: a contrario o punto estremo (anche dopo un buco);
      S_<n>, s_<n>              punti sospetti e punteggi ELBO;
      lat_<n>, lon_<n>, sog_<n> posizione e SOG dei punti;
      sog_prova, mov, lente     SOG delle sequenze di prova; normali in movimento e lente;
    n: le anomalie di test_anomalie ("nessuna" = le stesse sequenze senza anomalia), norm (normali), calm
    (calibrazione in movimento); per cal (le sequenze delle soglie) solo P, lat, lon, sog."""
    ts = time.time()
    model, conf, stats = inf.carica_modello(str(CHECKPOINT_BASE / cartella), pesi)
    _MODELLI_CARICATI.append(model)
    tf.random.set_seed(seme_tf)
    fo8 = til.FEATURE_ORDER
    la8, lo8, so8 = fo8.index("Latitude"), fo8.index("Longitude"), fo8.index("SOG")
    # (sequenze grezze, colonne della nave, maschera) di ogni gruppo; quelle con l'anomalia sono piene
    cal = (d.raw8[d.i_cal], navi[d.i_cal], d.mask[d.i_cal])
    pieni = np.ones((len(d.i_prova), T), np.float32)
    gruppi = {an: (d.serie[an], navi[d.i_prova], pieni) for an in ta.ANOMALIE}
    gruppi["norm"] = (d.raw8[d.i_norm], navi[d.i_norm], d.mask[d.i_norm])
    gruppi["calm"] = (d.serie_cal, navi[d.i_cal_mov], np.ones((len(d.serie_cal), T), np.float32))

    # 1. soglie per cella e soglia del punto estremo dai punteggi delle sequenze di calibrazione
    elbo = inf.punteggi_a_lotti(model, ingresso(*cal[:2], conf, stats), cal[2], campioni, LOTTO)["elbo"]
    v = cal[2][:, 1:] > 0
    v[:, :RISCALDAMENTO] = False
    soglie = inf.calcola_soglie(elbo[v], cal[0][:, 1:, la8][v], cal[0][:, 1:, lo8][v])
    t_estr = float(np.quantile(elbo[v], QUANTILE_ESTREMO))
    # 2. sospetti, epsilon e rilevamento senza orizzonte
    Ss = {n: sospetti(model, conf, stats, *g, soglie, campioni) for n, g in gruppi.items()}
    eps = scegli_epsilon(Ss["calm"][2])
    print(f"  {cartella}:{pesi}: sospetti pronti (epsilon {eps:g}) in {time.time() - ts:.0f} s", flush=True)
    # 3. punteggio a orizzonte
    z = {"epsilon": eps, "t_estr": t_estr, "H": inf.passi_orizzonte(conf, ORIZZONTE_MINUTI)}
    z["P_cal"] = punteggi_orizzonte(model, conf, stats, *cal, traiettorie)
    for n, g in gruppi.items():
        S, s, C = Ss[n]
        z[f"P_{n}"] = punteggi_orizzonte(model, conf, stats, *g, traiettorie)
        with np.errstate(invalid="ignore"):
            z[f"A_{n}"] = (ta.contrario_matrice(inf, C, eps) > 0) | (S & (s < t_estr))
        z[f"S_{n}"], z[f"s_{n}"] = S, s
    for n, raw in [("cal", cal[0])] + [(n, g[0]) for n, g in gruppi.items()]:
        z[f"lat_{n}"], z[f"lon_{n}"], z[f"sog_{n}"] = raw[..., la8], raw[..., lo8], raw[..., so8]
    z["sog_prova"] = d.serie["nessuna"][..., so8]
    z["mov"], z["lente"] = d.gruppi["movimento"][d.i_norm], d.gruppi["lente"][d.i_norm]
    secondi = time.time() - ts
    print(f"  {cartella}:{pesi}: punteggi pronti in {secondi:.0f} s", flush=True)
    return z, secondi


# ----------------------------------------------------------------------------
# Allarmi e tabelle
# ----------------------------------------------------------------------------
def allarmi(z, d):
    """Punti anomali (N, T) del rilevatore "buchi a parte + orizzonte" (falsi_per_tipo.allarmi) per le 4
    anomalie e per le sequenze normali ("norm"), dai punteggi z di un seme; da d servono i delta_t."""
    i_dt = til.FEATURE_ORDER.index("delta_t")
    dt = {an: d.serie[an][..., i_dt] for an in ANOMALIE}
    dt["norm"] = d.raw8[d.i_norm][..., i_dt]
    H = int(z["H"])
    eps, t_estr = float(z["epsilon"]), float(z["t_estr"])

    def cancello(n):
        """punti che l'orizzonte puo' giudicare: all'origine (H passi prima) la nave andava almeno a SOG_CANCELLO"""
        return np.pad(z[f"sog_{n}"][:, :-H] >= SOG_CANCELLO, ((0, 0), (H, 0)))

    ok = np.isfinite(z["P_cal"]) & cancello("cal")
    soglia_orizzonte = np.quantile(z["P_cal"][ok], QUANTILE_ORIZZONTE)
    out = {}
    for n in ANOMALIE + ["norm"]:
        S, s, P = z[f"S_{n}"], z[f"s_{n}"], z[f"P_{n}"]
        with np.errstate(invalid="ignore"):
            estremo = S & (s < t_estr)
            fuori_rotta = np.isfinite(P) & (P < soglia_orizzonte) & cancello(n)
        contrario = ta.contrario_matrice(inf, S & ~quasi_fermi(z[f"sog_{n}"]), eps) > 0
        # A = a contrario o punto estremo (anche dopo un buco): il fuori rotta conta solo dove A non c'e'
        out[n] = contrario | (estremo & (dt[n] <= BUCO_S)) | (fuori_rotta & ~z[f"A_{n}"])
    return out


def esiti_del_seme(z, d, categoria, lunghezza):
    """Per un seme: falso allarme di ogni sequenza normale, anomalia presa di ogni sequenza con anomalia,
    gruppi delle normali (mov, lente), categoria e lunghezza della nave delle une e delle altre."""
    sog = til.FEATURE_ORDER.index("SOG")
    if not (np.array_equal(z["mov"], d.gruppi["movimento"][d.i_norm])
            and np.array_equal(z["sog_norm"], d.raw8[d.i_norm][..., sog])):
        raise ValueError("i punteggi non sono di queste sequenze (seme o dati diversi)")
    A = allarmi(z, d)
    return {"falso": A["norm"].any(1), "presa": {an: A[an][:, INIZIO:].any(1) for an in ANOMALIE},
            "mov": z["mov"], "lente": z["lente"], "cat_norm": categoria[d.i_norm], "cat_prova": categoria[d.i_prova],
            "lun_norm": lunghezza[d.i_norm], "lun_prova": lunghezza[d.i_prova]}


def unisci_semi(esiti):
    """Esiti di piu' semi uno dopo l'altro (le tabelle sommano i semi)."""
    out = {k: np.concatenate([e[k] for e in esiti]) for k in esiti[0] if k != "presa"}
    out["presa"] = {an: np.concatenate([e["presa"][an] for e in esiti]) for an in ANOMALIE}
    return out


def riga(e, sel_n, sel_p):
    """Una riga della tabella: sel_n sceglie le sequenze normali, sel_p quelle con anomalia."""
    mov, lente, falso = e["mov"], e["lente"], e["falso"]
    nm, nl, n_p = int((sel_n & mov).sum()), int((sel_n & lente).sum()), int(sel_p.sum())
    return {"normali_movimento": nm, "falsi_movimento": float(falso[sel_n & mov].mean()) if nm else None,
            "falsi_movimento_n": int(falso[sel_n & mov].sum()),
            "normali_lente": nl, "falsi_lente": float(falso[sel_n & lente].mean()) if nl else None,
            "con_anomalia": n_p, "prese": {an: float(e["presa"][an][sel_p].mean()) if n_p else None for an in ANOMALIE}}


def tabelle(e):
    """Tabelle per categoria e per lunghezza della nave, con la struttura del json di falsi_per_tipo.py."""
    cn, cp, ln, lp = e["cat_norm"], e["cat_prova"], e["lun_norm"], e["lun_prova"]
    ris = {"tutte": riga(e, np.ones(len(cn), bool), np.ones(len(cp), bool)),
           "per_categoria": {nome: riga(e, cn == c, cp == c) for c, nome in enumerate(dati.CATEGORIE)},
           "per_lunghezza": {}}
    with np.errstate(invalid="ignore"):
        for nome, da, a in LUNGHEZZE:
            ris["per_lunghezza"][nome] = riga(e, (ln >= da) & (ln < a), (lp >= da) & (lp < a))
    ris["per_lunghezza"]["non nota"] = riga(e, ~np.isfinite(ln), ~np.isfinite(lp))
    return ris


def intestazione(larghezza):
    return (f"{'':{larghezza}s} {'normali mov':>11s} {'falsi mov':>9s} {'normali lente':>13s} {'falsi lente':>11s} | "
            f"{'con anomalia':>12s} " + " ".join(f"{an[:9]:>9s}" for an in ANOMALIE))


def stampa_riga(nome, r, larghezza=12):
    f = lambda x: "    -" if x is None else f"{x:5.1%}"
    print(f"{nome:{larghezza}s} {r['normali_movimento']:11d} {f(r['falsi_movimento']):>9s} {r['normali_lente']:13d} "
          f"{f(r['falsi_lente']):>11s} | {r['con_anomalia']:12d} "
          + " ".join(f"{f(r['prese'][an]):>9s}" for an in ANOMALIE), flush=True)


def stampa_tabelle(nome, ris):
    print(f"\n=== {nome}: falsi allarmi e anomalie prese (semi {ris['semi']})", flush=True)
    print(intestazione(12))
    stampa_riga("tutte", ris["tutte"])
    for c, r in ris["per_categoria"].items():
        stampa_riga(c, r)
    print("per lunghezza:")
    for c, r in ris["per_lunghezza"].items():
        stampa_riga(c, r)


def stampa_confronto(risultati):
    """Con piu' modelli: per ogni categoria e lunghezza, una riga per modello."""
    larghezza = max(len(m) for m in risultati) + 2
    print("\n=== confronto fra i modelli", flush=True)
    print(intestazione(larghezza))
    righe = ([("tutte", lambda r: r["tutte"])]
             + [(c, lambda r, c=c: r["per_categoria"][c]) for c in dati.CATEGORIE]
             + [(c, lambda r, c=c: r["per_lunghezza"][c]) for c in [x[0] for x in LUNGHEZZE] + ["non nota"]])
    for nome, prendi in righe:
        print(nome)
        for modello, ris in risultati.items():
            stampa_riga("  " + modello, prendi(ris), larghezza)


def mcnemar(a, b):
    """a, b: (N,) bool, la stessa cosa sulle stesse sequenze con due modelli (per esempio "anomalia presa").
    Ritorna (solo a, solo b, p): p del test di McNemar esatto a due code, cioe' quanto e' probabile una
    divisione cosi' sbilanciata delle sequenze discordanti se i due modelli fossero uguali. Esempio: solo a 24,
    solo b 4 -> p < 0,001, la differenza non e' un caso; solo a 9, solo b 10 -> p = 1, nessuna differenza."""
    n_a, n_b = int((a & ~b).sum()), int((~a & b).sum())
    n = n_a + n_b
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n_a, n_b) + 1)) / 2 ** n) if n else 1.0
    return n_a, n_b, p


def confronto_appaiato(e_a, e_b):
    """Due modelli sulle stesse sequenze (esiti con gli stessi semi): per tutte le navi e per categoria, per
    ogni anomalia e per i falsi allarmi sulle normali in movimento, quante sequenze solo con a, quante solo
    con b e il p di McNemar."""
    for k in ("cat_prova", "cat_norm", "mov"):
        if not np.array_equal(e_a[k], e_b[k]):
            raise ValueError("i due modelli non hanno le stesse sequenze (semi diversi?)")
    out = {}
    for nome, c in [("tutte", None)] + [(n, c) for c, n in enumerate(dati.CATEGORIE)]:
        sp = np.ones(len(e_a["cat_prova"]), bool) if c is None else e_a["cat_prova"] == c
        sn = e_a["mov"] & (True if c is None else e_a["cat_norm"] == c)
        r = {an: mcnemar(e_a["presa"][an][sp], e_b["presa"][an][sp]) for an in ANOMALIE}
        r["falsi_movimento"] = mcnemar(e_a["falso"][sn], e_b["falso"][sn])
        out[nome] = {"con_anomalia": int(sp.sum()), "normali_movimento": int(sn.sum()),
                     **{k: {"solo_a": v[0], "solo_b": v[1], "p": v[2]} for k, v in r.items()}}
    return out


def stampa_appaiato(a, b, conf):
    print(f"\n=== confronto appaiato: solo {a} / solo {b} (p di McNemar)", flush=True)
    colonne = ANOMALIE + ["falsi_movimento"]
    print(f"{'':12s} {'seq.':>5s} " + " ".join(f"{c[:15]:>19s}" for c in colonne))
    for nome, r in conf.items():
        if r["con_anomalia"] == 0:
            continue
        celle = [f"{r[c]['solo_a']:4d} / {r[c]['solo_b']:<4d} ({r[c]['p']:.3f})" for c in colonne]
        print(f"{nome:12s} {r['con_anomalia']:5d} " + " ".join(f"{x:>19s}" for x in celle), flush=True)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Falsi allarmi e anomalie prese per tipo e lunghezza della nave")
    ap.add_argument("--modelli", nargs="+", required=True,
                    help="cartelle di training/checkpoints, con :pesi facoltativo (best o numero dell'epoca)")
    ap.add_argument("--semi", type=int, nargs="+", default=[0, 1, 2, 3], help="estrazioni delle sequenze")
    ap.add_argument("--solo-tabelle", action="store_true", help="niente calcolo: tabelle dai .npz gia' in --dati")
    ap.add_argument("--dati", default=None, help="cartella dei punteggi (default <out>/300s/rilevamento_per_tipo)")
    ap.add_argument("--out", default=str(REPO / "valutazione" / "risultati"), help="cartella dei risultati")
    ap.add_argument("--campioni", type=int, default=8, help="campioni del latente per l'ELBO")
    ap.add_argument("--traiettorie", type=int, default=8, help="traiettorie del punteggio a orizzonte")
    ap.add_argument("--seme-tf", type=int, default=0, help="seme di TensorFlow (campioni del latente)")
    a = ap.parse_args()
    tf.get_logger().setLevel("ERROR")            # niente avvisi sul retracing delle funzioni TF
    warnings.filterwarnings("ignore", category=UserWarning, module="keras")   # avvisi di Keras sul build degli strati
    t_inizio = time.time()
    out_dir = Path(a.out).expanduser() / f"{CADENZA}s"
    dati_dir = Path(a.dati).expanduser() if a.dati else out_dir / "rilevamento_per_tipo"
    modelli = [separa_modello(m) for m in a.modelli]
    # i controlli prima dei calcoli lunghi
    for cartella, pesi in modelli:
        if a.solo_tabelle:
            mancano = [file_punteggi(dati_dir, cartella, pesi, s).name for s in a.semi
                       if not file_punteggi(dati_dir, cartella, pesi, s).exists()]
            if mancano:
                sys.exit(f"[ERRORE] in {dati_dir} mancano {mancano}")
        else:
            controlla_modello(cartella, pesi)
    categoria, lunghezza = navi_del_test()
    navi = dati.colonne_nave(categoria, lunghezza)          # colonne della nave (solo per i modelli v10)

    esiti = {m: [] for m in modelli}
    tempi = {m: {} for m in modelli}
    for seme in a.semi:
        d = prepara_sequenze(seme)
        if len(d.raw8) != len(categoria):
            raise ValueError(f"{len(d.raw8)} sequenze del test, {len(categoria)} in sequenze_mmsi_test.npz")
        for cartella, pesi in modelli:
            f = file_punteggi(dati_dir, cartella, pesi, seme)
            if a.solo_tabelle:
                z = dict(np.load(f))
            else:
                z, tempi[(cartella, pesi)][seme] = calcola_punteggi(cartella, pesi, d, navi, a.campioni,
                                                                    a.traiettorie, a.seme_tf)
                dati_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f, **z)
            e = esiti_del_seme(z, d, categoria, lunghezza)
            esiti[(cartella, pesi)].append(e)
            print(f"  {cartella}:{pesi} seme {seme}: {len(e['falso'])} normali ({e['mov'].sum()} in movimento), "
                  f"{len(e['cat_prova'])} con anomalia; falsi in movimento {e['falso'][e['mov']].mean():.1%}; "
                  "prese " + ", ".join(f"{an} {e['presa'][an].mean():.1%}" for an in ANOMALIE), flush=True)

    risultati = {}
    cartella_punteggi = dati_dir.resolve()
    if cartella_punteggi.is_relative_to(REPO):                # nel json il percorso dalla radice del repo
        cartella_punteggi = cartella_punteggi.relative_to(REPO)
    for (cartella, pesi), lista in esiti.items():
        ris = {"modello": f"{cartella}_{pesi}", "semi": list(a.semi), "punteggi": str(cartella_punteggi),
               "rilevatore": {"quantile_estremo": QUANTILE_ESTREMO, "orizzonte_minuti": ORIZZONTE_MINUTI,
                              "sog_cancello": SOG_CANCELLO, "quantile_orizzonte": QUANTILE_ORIZZONTE,
                              "buco_s": BUCO_S, "sog_fermo": SOG_FERMO}}
        altri = f"_{dati_dir.name}" if a.dati else ""        # punteggi da un'altra cartella
        f = out_dir / f"rilevamento_per_tipo_{cartella}_{pesi}{altri}.json"
        if not a.solo_tabelle:
            ris["calcolo"] = {"campioni": a.campioni, "traiettorie": a.traiettorie, "seme_tf": a.seme_tf,
                              "secondi_per_seme": {str(s): round(t, 1) for s, t in tempi[(cartella, pesi)].items()}}
        elif f.exists() and "calcolo" in json.loads(f.read_text()):    # rifacendo le tabelle si tiene com'e' stato calcolato
            ris["calcolo"] = json.loads(f.read_text())["calcolo"]
        ris.update(tabelle(unisci_semi(lista)))
        stampa_tabelle(f"{cartella}:{pesi}", ris)
        out_dir.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(ris, indent=1, ensure_ascii=False))
        print(f"-> {f}", flush=True)
        risultati[f"{cartella}:{pesi}"] = ris
    if len(risultati) > 1:
        stampa_confronto(risultati)
        (ca, pa), *altri_modelli = modelli
        for cb, pb in altri_modelli:
            conf = confronto_appaiato(unisci_semi(esiti[(ca, pa)]), unisci_semi(esiti[(cb, pb)]))
            stampa_appaiato(f"{ca}:{pa}", f"{cb}:{pb}", conf)
            f = out_dir / f"rilevamento_per_tipo_{ca}_{pa}_contro_{cb}_{pb}{altri}.json"
            f.write_text(json.dumps({"a": f"{ca}_{pa}", "b": f"{cb}_{pb}", "semi": list(a.semi), **conf},
                                    indent=1, ensure_ascii=False))
            print(f"-> {f}", flush=True)
    print(f"\n[FATTO] {time.time() - t_inizio:.0f} s", flush=True)


if __name__ == "__main__":
    main()
