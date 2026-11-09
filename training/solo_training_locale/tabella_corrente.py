"""MARCS — tabella "corrente": dove e di quanto girano le navi (base del modello dalla v9).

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

Tabella per gruppo di navi (v10). Le navi di gruppi diversi girano in posti diversi: un traghetto segue
la sua linea, un peschereccio no. Con i gruppi la chiave contiene anche il gruppo della nave e in
ricerca si prova prima la tabella del gruppo (dalla casella fine alla grossa), poi quella di tutte le
navi ("unica"). Scelte, misurate in esperimenti/tabella_per_tipo.py e tabella_verso_unica.py
(resoconto §10.17 e §10.20):
- gruppi con tabella propria: solo "merci e cisterne" e "passeggeri". Per pesca e altre la tabella del
  gruppo peggiora (poche navi per casella: giri grandi e sbagliati), quindi usano quella unica (v10b);
- verso_unica K = 10 (v10c): una casella del gruppo con pochi punti non va verso "va dritta" ma verso
  la casella della tabella unica: d = d_unica + n / (n + K) * (d_gruppo - d_unica).

La tabella non si allena: si costruisce una volta dai dati di training e si salva accanto ai pesi
(tabella_corrente.npz). Chiave di una casella-settore-gruppo:
    ((floor(lat / passo) + 100000) * 1000000 + floor(lon / passo) + 100000) * settori + settore
    poi * 16 + gruppo        (gruppo 0 per la tabella unica)
"""

import json
import math

import numpy as np

# === [notebook: tabella corrente — costruzione] ===
# Parametri della tabella (gli stessi dalla v9 in poi; salvati nel file e nella config del modello)
PARAMETRI_TABELLA = {
    "settori": 32,                  # direzioni di marcia: 360 / 32 = 11,25 gradi l'una
    "griglie": [0.02, 0.05, 0.1],   # lato delle caselle in gradi, dalla piu' fine
    "k_attenua": 10.0,              # giro attenuato con n / (n + k_attenua)
    "n_min": 5,                     # punti minimi per tenere una casella-settore
    "sog_min": 1.0,                 # nodi: punti piu' lenti fuori dal conteggio
    "spostamento_min_m": 30.0,      # metri: spostamenti piu' corti fuori (rumore GPS)
    "sog_giro": [1.0, 2.0],         # in uso: giro a peso 0 sotto 1 nodo, pieno sopra 2, lineare in mezzo
}
GRUPPI_CHIAVE = 16                  # posti per il gruppo nella chiave (bastano fino a 16 gruppi)


# ----------------------------------------------------------------------------- chiavi (numpy)
def settore_cog(cog_rad, S):
    """Settore di direzione (0..S-1) di una COG in radianti."""
    return (np.floor(np.mod(cog_rad, 2 * np.pi) / (2 * np.pi / S)).astype(np.int64)) % S


def chiavi_caselle(lat, lon, passo, sett, S, gruppo=0):
    """Chiave casella-settore-gruppo (vedi il docstring del modulo)."""
    iy = np.floor(lat / passo).astype(np.int64) + 100000
    ix = np.floor(lon / passo).astype(np.int64) + 100000
    return ((iy * 1000000 + ix) * S + sett) * GRUPPI_CHIAVE + gruppo


# ----------------------------------------------------------------------------- costruzione
def passi_di_training(raw, mask):
    """Punti di partenza e punti dopo, dalle sequenze di training denormalizzate.
    raw: dict feature -> (N, T) in unita' fisiche; mask: (N, T) bool. Ritorna un dict di vettori
    (uno per passo valido t -> t+1) e l'indice della sequenza di ogni passo."""
    ok = mask[:, :-1] & mask[:, 1:]
    g = lambda f, a, b: raw[f][:, a:b][ok]
    return {"lat": g("Latitude", 0, -1), "lon": g("Longitude", 0, -1), "sog": g("SOG", 0, -1),
            "cog": np.arctan2(g("COG_sin", 0, -1), g("COG_cos", 0, -1)),
            "cog_dopo": np.arctan2(g("COG_sin", 1, None), g("COG_cos", 1, None)),
            "dn": g("dN", 1, None), "de": g("dE", 1, None),
            "sequenza": np.repeat(np.arange(ok.shape[0])[:, None], ok.shape[1], 1)[ok]}


def costruisci_livelli(raw, mask, gruppo_sequenza=None, par=PARAMETRI_TABELLA):
    """Tabella da sequenze di training. gruppo_sequenza: (N,) gruppo di ogni sequenza, None = tutte le
    navi insieme (gruppo 0). Ritorna {"S", "livelli": [{"passo", "chiavi", "d", "dc", "n"}]}, chiavi
    ordinate, giri gia' attenuati."""
    p = passi_di_training(raw, mask)
    grp = (np.zeros(len(p["lat"]), np.int64) if gruppo_sequenza is None
           else np.asarray(gruppo_sequenza, np.int64)[p["sequenza"]])
    t = (p["sog"] >= par["sog_min"]) & (np.hypot(p["dn"], p["de"]) >= par["spostamento_min_m"])
    lat, lon, cog, cog1 = (p[k][t].astype(np.float64) for k in ("lat", "lon", "cog", "cog_dopo"))
    disp = np.arctan2(p["de"][t], p["dn"][t]).astype(np.float64)       # direzione dello spostamento
    grp = grp[t]
    S = par["settori"]
    sett = settore_cog(cog, S)
    livelli = []
    for passo in par["griglie"]:
        k = chiavi_caselle(lat, lon, passo, sett, S, grp)
        u, inv = np.unique(k, return_inverse=True)
        n = np.bincount(inv).astype(np.float64)
        giro = {nome: np.arctan2(np.bincount(inv, np.sin(ang)), np.bincount(inv, np.cos(ang)))   # media circolare
                for nome, ang in (("d", disp - cog), ("dc", cog1 - cog))}
        tieni = n >= par["n_min"]
        a = n[tieni] / (n[tieni] + par["k_attenua"])
        livelli.append({"passo": passo, "chiavi": u[tieni], "d": giro["d"][tieni] * a,
                        "dc": giro["dc"][tieni] * a, "n": n[tieni]})
    return {"S": S, "livelli": livelli}


def togli_gruppi(tab, escluse):
    """Toglie le caselle dei gruppi in `escluse` (indici): per loro si passa alla tabella unica."""
    livelli = []
    for lv in tab["livelli"]:
        tieni = ~np.isin(lv["chiavi"] % GRUPPI_CHIAVE, list(escluse))
        livelli.append({k: (v[tieni] if k != "passo" else v) for k, v in lv.items()})
    return {"S": tab["S"], "livelli": livelli}


def verso_tabella_unica(gruppi, unica, K):
    """Caselle del gruppo tirate verso la tabella unica invece che verso "va dritta" (v10c):
    d = d_unica + n / (n + K) * (d_gruppo - d_unica), allo stesso livello. Ogni casella del gruppo
    ha la sua casella nella tabella unica (che ha almeno gli stessi punti)."""
    ang = lambda x: np.angle(np.exp(1j * x))            # differenza d'angolo in (-pi, pi]
    livelli = []
    for lg, lu in zip(gruppi["livelli"], unica["livelli"]):
        ku = lg["chiavi"] // GRUPPI_CHIAVE * GRUPPI_CHIAVE      # stessa casella, gruppo 0
        j = np.searchsorted(lu["chiavi"], ku)
        assert np.array_equal(lu["chiavi"][j], ku), "casella del gruppo senza casella nella tabella unica"
        w = lg["n"] / (lg["n"] + K)
        livelli.append(dict(lg, d=lu["d"][j] + w * ang(lg["d"] - lu["d"][j]),
                            dc=lu["dc"][j] + w * ang(lg["dc"] - lu["dc"][j])))
    return {"S": gruppi["S"], "livelli": livelli}


def costruisci_tabella(raw, mask, gruppo_sequenza=None, nomi_gruppi=None, gruppi_con_tabella=None,
                       verso_unica_K=None, par=PARAMETRI_TABELLA):
    """Tabella del modello: quella di tutte le navi e, se gruppo_sequenza c'e', quella per gruppo.
    gruppi_con_tabella: nomi dei gruppi con tabella propria (None = tutti); verso_unica_K: vedi
    verso_tabella_unica (None = no). Senza gruppo_sequenza e' la tabella della v9c."""
    unica = costruisci_livelli(raw, mask, None, par)
    gruppi = None
    if gruppo_sequenza is not None:
        gruppi = costruisci_livelli(raw, mask, gruppo_sequenza, par)
        if gruppi_con_tabella is not None:
            escluse = [i for i, nome in enumerate(nomi_gruppi) if nome not in gruppi_con_tabella]
            gruppi = togli_gruppi(gruppi, escluse)
        if verso_unica_K:
            gruppi = verso_tabella_unica(gruppi, unica, verso_unica_K)
    return {"S": par["settori"], "parametri": dict(par), "nomi_gruppi": list(nomi_gruppi or []),
            "gruppi": gruppi, "unica": unica}


# === [notebook: tabella corrente — file e ricerca] ===
# ----------------------------------------------------------------------------- file
def salva_tabella_corrente(tab, percorso):
    """tabella_corrente.npz accanto ai pesi del modello (vale anche per la tabella della v9c in memoria)."""
    tab = normalizza_tabella(tab)
    arr = {"S": np.array(tab["S"]), "parametri": np.array(json.dumps(tab["parametri"])),
           "nomi_gruppi": np.array(json.dumps(tab.get("nomi_gruppi") or []))}
    for nome in ("gruppi", "unica"):
        livelli = (tab.get(nome) or {"livelli": []})["livelli"]
        arr[f"passi_{nome}"] = np.array([lv["passo"] for lv in livelli], np.float64)
        for i, lv in enumerate(livelli):
            arr[f"chiavi_{nome}_{i}"] = np.asarray(lv["chiavi"], np.int64)
            arr[f"delta_{nome}_{i}"] = np.asarray(lv["d"], np.float32)
            arr[f"delta_cog_{nome}_{i}"] = np.asarray(lv["dc"], np.float32)
    np.savez(percorso, **arr)


def leggi_tabella_corrente(percorso):
    """Legge tabella_corrente.npz. Vale anche per i file della v9c (solo tabella unica, chiavi senza
    il gruppo), che si portano al formato di adesso."""
    z = np.load(percorso)
    if "passi" in z.files:                                       # formato v9c
        return normalizza_tabella({"S": int(z["S"]), "parametri": json.loads(str(z["parametri"])),
                           "livelli": [(float(p), z[f"chiavi_{i}"], z[f"delta_{i}"], z[f"delta_cog_{i}"])
                                       for i, p in enumerate(z["passi"].tolist())]})
    tab = {"S": int(z["S"]), "parametri": json.loads(str(z["parametri"])),
           "nomi_gruppi": json.loads(str(z["nomi_gruppi"]))}
    for nome in ("gruppi", "unica"):
        passi = z[f"passi_{nome}"].tolist()
        tab[nome] = None if not passi else {"S": tab["S"], "livelli": [
            {"passo": float(p), "chiavi": z[f"chiavi_{nome}_{i}"], "d": z[f"delta_{nome}_{i}"],
             "dc": z[f"delta_cog_{nome}_{i}"]} for i, p in enumerate(passi)]}
    return tab


def normalizza_tabella(tab):
    """Porta al formato di adesso anche la tabella della v9c in memoria ({"S", "parametri",
    "livelli": [(passo, chiavi, d, dc)]}, chiavi senza gruppo)."""
    if "unica" in tab:
        return tab
    livelli = [{"passo": float(p), "chiavi": np.asarray(k, np.int64) * GRUPPI_CHIAVE, "d": np.asarray(d),
                "dc": np.asarray(dc)} for p, k, d, dc in tab["livelli"]]
    return {"S": int(tab["S"]), "parametri": dict(tab["parametri"]), "nomi_gruppi": [], "gruppi": None,
            "unica": {"S": int(tab["S"]), "livelli": livelli}}


# ----------------------------------------------------------------------------- ricerca
def ordine_di_ricerca(tab):
    """(tabella, indice del livello, usa il gruppo) nell'ordine in cui si provano."""
    ordine = []
    for nome, per_gruppo in (("gruppi", True), ("unica", False)):
        if tab.get(nome):
            ordine += [(tab[nome]["livelli"][i], per_gruppo) for i in range(len(tab[nome]["livelli"]))]
    return ordine


def cerca_in_tabella(tab, lat, lon, cog, gruppo=None):
    """Giri (d, dc) in numpy per punto: la prima casella trovata nell'ordine di ricerca, 0 se nessuna.
    gruppo: (n,) gruppo della nave di ogni punto (None = 0). Serve ai controlli e alle misure."""
    S = tab["S"]
    gruppo = np.zeros(len(lat), np.int64) if gruppo is None else np.asarray(gruppo, np.int64)
    d, dc = np.zeros(len(lat)), np.zeros(len(lat))
    fatto = np.zeros(len(lat), bool)
    for lv, per_gruppo in ordine_di_ricerca(tab):
        if len(lv["chiavi"]) == 0:
            continue
        k = chiavi_caselle(lat, lon, lv["passo"], settore_cog(cog, S), S, gruppo if per_gruppo else 0)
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
        tab = normalizza_tabella(tab)
        self.S = int(tab["S"])
        self.sog_giro = tuple(float(v) for v in tab["parametri"].get("sog_giro", (1.0, 2.0)))
        self.ordine = [(float(lv["passo"]), tf.constant(np.asarray(lv["chiavi"], np.int64), tf.int64),
                        tf.constant(np.asarray(lv["d"], np.float32)), tf.constant(np.asarray(lv["dc"], np.float32)),
                        per_gruppo)
                       for lv, per_gruppo in ordine_di_ricerca(tab) if len(lv["chiavi"]) > 0]
        self.ha_gruppi = any(per_gruppo for *_, per_gruppo in self.ordine)

    def giri(self, lat, lon, cog, gruppo=None):
        """(giro dello spostamento, giro della COG) in radianti, per punto. gruppo: int64 (B,) o None."""
        tf = self.tf
        S = self.S
        due_pi = 2.0 * math.pi
        sett = tf.math.floormod(tf.cast(tf.floor(tf.math.floormod(cog, due_pi) / (due_pi / S)), tf.int64), S)
        d, dc = tf.zeros_like(lat), tf.zeros_like(lat)
        fatto = tf.zeros_like(lat, dtype=tf.bool)
        for passo, k_tab, d_tab, dc_tab, per_gruppo in self.ordine:
            if per_gruppo and gruppo is None:
                continue
            iy = tf.cast(tf.floor(lat / passo), tf.int64) + 100000
            ix = tf.cast(tf.floor(lon / passo), tf.int64) + 100000
            k = ((iy * 1000000 + ix) * S + sett) * GRUPPI_CHIAVE
            if per_gruppo:
                k = k + gruppo
            j = tf.minimum(tf.searchsorted(k_tab, k, out_type=tf.int64), k_tab.shape[0] - 1)
            trov = tf.logical_and(tf.equal(tf.gather(k_tab, j), k), tf.logical_not(fatto))
            d = tf.where(trov, tf.gather(d_tab, j), d)
            dc = tf.where(trov, tf.gather(dc_tab, j), dc)
            fatto = tf.logical_or(fatto, trov)
        return d, dc
