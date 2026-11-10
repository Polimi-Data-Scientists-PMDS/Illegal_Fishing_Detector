"""MARCS — tabella "corrente": dove e di quanto girano le navi (parte della base del modello).

Che cos'e'. Dai dati di training si conta, per ogni casella del mare e per ogni direzione di marcia,
di quanto gira in media una nave fra un punto AIS e il successivo. Esempio: nella casella davanti a
Skagen le navi dirette fra 33,75 e 45 gradi girano in media di -8 gradi ogni 5 minuti (seguono la
rotta verso il Kattegat). Il modello parte da questa regola ("segui la corrente") e la rete impara
solo la correzione (modello.py, VRNNCell.media_base_corrente).

Come e' fatta.
- Caselle di 0,02 / 0,05 / 0,1 gradi (circa 2, 5 e 10 km) e 32 settori di direzione da 11,25 gradi.
- Per ogni casella-settore due giri medi, in radianti:
    "d"  giro dello spostamento: direzione dello spostamento verso il punto dopo meno la COG di ora;
    "dc" giro della COG: COG del punto dopo meno COG di ora.
  Sono diversi: con la corrente di lato la COG resta uguale ma lo spostamento va un po' di lato.
- Si contano solo navi in movimento (SOG >= 1 nodo e spostamento >= 30 m): sotto 0,5 nodi la COG AIS
  e' spesso il valore vecchio ripetuto.
- Una casella-settore entra solo con almeno n_min = 5 punti, e il giro si attenua con n / (n + 10):
  con 5 punti vale un terzo, con 90 punti il 90%. Una casella con pochi punti spinge poco.
- In ricerca si usa la casella piu' fine che c'e' (0,02, poi 0,05, poi 0,1); se nessuna c'e' il
  giro e' 0, cioe' "va dritta".

La tabella non si allena: si costruisce una volta dai dati di training e si salva accanto ai pesi
(tabella_corrente.npz). Chiave di una casella-settore:
    ((floor(lat / passo) + 100000) * 1000000 + floor(lon / passo) + 100000) * settori + settore
"""

import json
import math

import numpy as np

# === [notebook: tabella corrente — costruzione] ===
# Parametri della tabella (salvati nel file e nella config del modello)
PARAMETRI_TABELLA = {
    "settori": 32,                  # direzioni di marcia: 360 / 32 = 11,25 gradi l'una
    "griglie": [0.02, 0.05, 0.1],   # lato delle caselle in gradi, dalla piu' fine
    "k_attenua": 10.0,              # giro attenuato con n / (n + k_attenua)
    "n_min": 5,                     # punti minimi per tenere una casella-settore
    "sog_min": 1.0,                 # nodi: punti piu' lenti fuori dal conteggio
    "spostamento_min_m": 30.0,      # metri: spostamenti piu' corti fuori (rumore GPS)
    "sog_giro": [1.0, 2.0],         # in uso: giro a peso 0 sotto 1 nodo, pieno sopra 2, lineare in mezzo
}


# ----------------------------------------------------------------------------- chiavi (numpy)
def settore_cog(cog_rad, S):
    """Settore di direzione (0..S-1) di una COG in radianti."""
    return (np.floor(np.mod(cog_rad, 2 * np.pi) / (2 * np.pi / S)).astype(np.int64)) % S


def chiavi_caselle(lat, lon, passo, sett, S):
    """Chiave casella-settore (vedi il docstring del modulo)."""
    iy = np.floor(lat / passo).astype(np.int64) + 100000
    ix = np.floor(lon / passo).astype(np.int64) + 100000
    return (iy * 1000000 + ix) * S + sett


# ----------------------------------------------------------------------------- costruzione
def passi_di_training(raw, mask):
    """Punti di partenza e punti dopo, dalle sequenze di training denormalizzate.
    raw: dict feature -> (N, T) in unita' fisiche; mask: (N, T) bool. Ritorna un dict di vettori,
    uno per passo valido t -> t+1."""
    ok = mask[:, :-1] & mask[:, 1:]
    g = lambda f, a, b: raw[f][:, a:b][ok]
    return {"lat": g("Latitude", 0, -1), "lon": g("Longitude", 0, -1), "sog": g("SOG", 0, -1),
            "cog": np.arctan2(g("COG_sin", 0, -1), g("COG_cos", 0, -1)),
            "cog_dopo": np.arctan2(g("COG_sin", 1, None), g("COG_cos", 1, None)),
            "dn": g("dN", 1, None), "de": g("dE", 1, None)}


def costruisci_tabella(raw, mask, par=PARAMETRI_TABELLA):
    """Tabella dalle sequenze di training. Ritorna {"S", "parametri", "livelli": [{"passo", "chiavi",
    "d", "dc", "n"}]}, un livello per griglia dalla piu' fine, chiavi ordinate, giri gia' attenuati."""
    p = passi_di_training(raw, mask)
    t = (p["sog"] >= par["sog_min"]) & (np.hypot(p["dn"], p["de"]) >= par["spostamento_min_m"])
    lat, lon, cog, cog1 = (p[k][t].astype(np.float64) for k in ("lat", "lon", "cog", "cog_dopo"))
    disp = np.arctan2(p["de"][t], p["dn"][t]).astype(np.float64)       # direzione dello spostamento
    S = par["settori"]
    sett = settore_cog(cog, S)
    livelli = []
    for passo in par["griglie"]:
        k = chiavi_caselle(lat, lon, passo, sett, S)
        u, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        giro = {nome: np.arctan2(np.bincount(inv, np.sin(ang)), np.bincount(inv, np.cos(ang)))   # media circolare
                for nome, ang in (("d", disp - cog), ("dc", cog1 - cog))}
        tieni = n >= par["n_min"]
        a = n[tieni] / (n[tieni] + par["k_attenua"])
        livelli.append({"passo": passo, "chiavi": u[tieni], "d": giro["d"][tieni] * a,
                        "dc": giro["dc"][tieni] * a, "n": n[tieni]})
    return {"S": S, "parametri": dict(par), "livelli": livelli}


# === [notebook: tabella corrente — file e ricerca] ===
# ----------------------------------------------------------------------------- file
def salva_tabella_corrente(tab, percorso):
    """tabella_corrente.npz accanto ai pesi del modello."""
    arr = {"S": np.array(tab["S"]), "parametri": np.array(json.dumps(tab["parametri"])),
           "passi": np.array([lv["passo"] for lv in tab["livelli"]], np.float64)}
    for i, lv in enumerate(tab["livelli"]):
        arr[f"chiavi_{i}"] = np.asarray(lv["chiavi"], np.int64)
        arr[f"delta_{i}"] = np.asarray(lv["d"], np.float32)
        arr[f"delta_cog_{i}"] = np.asarray(lv["dc"], np.float32)
    np.savez(percorso, **arr)


def leggi_tabella_corrente(percorso):
    """Legge tabella_corrente.npz: {"S", "parametri", "livelli": [{"passo", "chiavi", "d", "dc"}]}."""
    z = np.load(percorso)
    return {"S": int(z["S"]), "parametri": json.loads(str(z["parametri"])),
            "livelli": [{"passo": float(p), "chiavi": z[f"chiavi_{i}"], "d": z[f"delta_{i}"],
                         "dc": z[f"delta_cog_{i}"]} for i, p in enumerate(z["passi"].tolist())]}


# ----------------------------------------------------------------------------- ricerca
def cerca_in_tabella(tab, lat, lon, cog):
    """Giri (d, dc) in numpy per punto: la casella piu' fine che c'e', 0 se nessuna. Serve ai controlli."""
    S = tab["S"]
    d, dc = np.zeros(len(lat)), np.zeros(len(lat))
    fatto = np.zeros(len(lat), bool)
    for lv in tab["livelli"]:
        if len(lv["chiavi"]) == 0:
            continue
        k = chiavi_caselle(lat, lon, lv["passo"], settore_cog(cog, S), S)
        j = np.clip(np.searchsorted(lv["chiavi"], k), 0, len(lv["chiavi"]) - 1)
        trov = (lv["chiavi"][j] == k) & ~fatto
        d[trov], dc[trov] = lv["d"][j[trov]], lv["dc"][j[trov]]
        fatto |= trov
    return d, dc


class TabellaTF:
    """La tabella come costanti TensorFlow, per la cella del modello (Keras non la deve tracciare:
    la cella la tiene con object.__setattr__). giri() e' la stessa ricerca di cerca_in_tabella()."""

    def __init__(self, tab):
        import tensorflow as tf
        self.tf = tf
        self.S = int(tab["S"])
        self.sog_giro = tuple(float(v) for v in tab["parametri"].get("sog_giro", (1.0, 2.0)))
        self.livelli = [(float(lv["passo"]), tf.constant(np.asarray(lv["chiavi"], np.int64), tf.int64),
                         tf.constant(np.asarray(lv["d"], np.float32)), tf.constant(np.asarray(lv["dc"], np.float32)))
                        for lv in tab["livelli"] if len(lv["chiavi"]) > 0]

    def giri(self, lat, lon, cog):
        """(giro dello spostamento, giro della COG) in radianti, per punto."""
        tf = self.tf
        S = self.S
        due_pi = 2.0 * math.pi
        sett = tf.math.floormod(tf.cast(tf.floor(tf.math.floormod(cog, due_pi) / (due_pi / S)), tf.int64), S)
        d, dc = tf.zeros_like(lat), tf.zeros_like(lat)
        fatto = tf.zeros_like(lat, dtype=tf.bool)
        for passo, k_tab, d_tab, dc_tab in self.livelli:
            iy = tf.cast(tf.floor(lat / passo), tf.int64) + 100000
            ix = tf.cast(tf.floor(lon / passo), tf.int64) + 100000
            k = (iy * 1000000 + ix) * S + sett
            j = tf.minimum(tf.searchsorted(k_tab, k, out_type=tf.int64), k_tab.shape[0] - 1)
            trov = tf.logical_and(tf.equal(tf.gather(k_tab, j), k), tf.logical_not(fatto))
            d = tf.where(trov, tf.gather(d_tab, j), d)
            dc = tf.where(trov, tf.gather(dc_tab, j), dc)
            fatto = tf.logical_or(fatto, trov)
        return d, dc
