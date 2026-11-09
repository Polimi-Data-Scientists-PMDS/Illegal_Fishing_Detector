"""v7 "mappa delle rotte": la v6 (o la v5) con, in ingresso, quello che succede di solito
nella zona dove si trova la nave. Idea presa da GeoTrackNet (che impara la mappa con la
codifica four-hot), ma qui la mappa la calcoliamo noi dai dati di training e la rete
tiene la base fisica "va dritta".

Mappa: celle di 0,05 gradi (circa 5,5 km nord-sud, 3 km est-ovest in Danimarca), solo
punti in movimento (SOG >= 1 nodo) delle sequenze di training. Per cella 6 numeri:
  0  traffico: log(1 + punti) / log(1 + massimo)
  1,2  direzione "senza verso" (cos 2*COG, sin 2*COG) media: una corsia percorsa nei due
       sensi da' un asse netto (es. nord-sud), anche se la media con il verso farebbe 0
  3,4  direzione con il verso (sin COG, cos COG) media
  5  SOG media / 15 nodi
Prima di dividere, somme sfumate su 3x3 celle; poi 1-5 si attenuano con n / (n + 20),
cosi' una cella con 3 punti dice poco. Fuori dalla griglia tutto 0 ("non so").
Lettura: interpolazione bilineare fra i centri delle 4 celle vicine (niente scalini quando
in previsione la nave passa da una cella all'altra).

In rete: la mappa letta alla posizione del punto entra nell'estrattore delle feature del
punto (data_feat_extractor = MLP di prima + MLP piccolo sulla mappa, ultimo strato a zero):
all'inizio il modello e' identico a quello di partenza e impara da li'. In previsione la
mappa si legge alla posizione prevista, da sola.

  python esperimento_v7.py --mappa                       # calcola la mappa (scratchpad/v7_dati)
  python esperimento_v7.py --fumo                        # controlli
  python esperimento_v7.py --prova 2000 --lambda 2       # A/B veloce: senza e con mappa, stessa perdita
  python esperimento_v7.py --completo --lambda 2 --da 300s_v6   # fine-tuning in 300s_v7
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

QUI = Path(__file__).parent
sys.path.insert(0, str(QUI))
import esperimento_v6 as e6  # noqa: E402

til, tf = e6.til, e6.tf
CK, V3, V5 = e6.CK, e6.V3, e6.V5
DATI7 = QUI / "v7_dati"
PASSO = 0.05
SOG_MIN = 1.0
K_ATTENUA = 20.0
N_MAPPA = 6


def calcola_mappa():
    DATI7.mkdir(exist_ok=True)
    stats = json.loads((V3 / "normalization_stats.json").read_text())
    fo = til.FEATURE_ORDER
    d = np.load(V3 / "sequences.npz")
    X, M = d["x"], d["mask"] > 0                    # X caricato una volta sola, poi a pezzi
    del d
    nomi = ("Latitude", "Longitude", "SOG", "COG_sin", "COG_cos")
    parti = {f: [] for f in nomi}
    for a in range(0, len(X), 50000):
        xb = X[a:a + 50000][M[a:a + 50000]]
        for f in nomi:
            parti[f].append(xb[:, fo.index(f)] * stats[f]["std"] + stats[f]["mean"])
    del X, M
    raw = {f: np.concatenate(v) for f, v in parti.items()}
    del parti
    mov = raw["SOG"] >= SOG_MIN
    lat, lon = raw["Latitude"][mov].astype(np.float64), raw["Longitude"][mov].astype(np.float64)
    s, c, v = raw["COG_sin"][mov], raw["COG_cos"][mov], raw["SOG"][mov]
    nr = np.hypot(s, c) + 1e-9
    s, c = s / nr, c / nr
    lat0, lon0 = np.floor(lat.min() / PASSO) * PASSO, np.floor(lon.min() / PASSO) * PASSO
    ny = int(np.ceil((lat.max() - lat0) / PASSO)) + 1
    nx = int(np.ceil((lon.max() - lon0) / PASSO)) + 1
    iy = np.clip(((lat - lat0) / PASSO).astype(int), 0, ny - 1)
    ix = np.clip(((lon - lon0) / PASSO).astype(int), 0, nx - 1)
    k = iy * nx + ix
    somme = np.stack([np.bincount(k, w, ny * nx) for w in
                      (np.ones_like(s), c * c - s * s, 2 * s * c, s, c, v)], -1).reshape(ny, nx, 6)
    sf = np.zeros_like(somme)                       # sfumatura 3x3
    p = np.pad(somme, ((1, 1), (1, 1), (0, 0)))
    for dy in range(3):
        for dx in range(3):
            sf += p[dy:dy + ny, dx:dx + nx]
    sf /= 9.0
    n = sf[..., 0]
    g = np.zeros((ny, nx, N_MAPPA), np.float32)
    g[..., 0] = np.log1p(n) / np.log1p(n.max())
    att = n / (n + K_ATTENUA)
    media = sf[..., 1:] / np.maximum(n, 1e-9)[..., None]
    g[..., 1:5] = media[..., 0:4] * att[..., None]
    g[..., 5] = media[..., 4] / 15.0 * att
    info = {"lat0": float(lat0), "lon0": float(lon0), "passo": PASSO, "ny": ny, "nx": nx,
            "sog_min": SOG_MIN, "k_attenua": K_ATTENUA, "punti_in_movimento": int(mov.sum()),
            "celle_con_punti": int((somme[..., 0] > 0).sum()),
            "feature": ["traffico", "cos2COG", "sin2COG", "sinCOG", "cosCOG", "SOG/15"],
            "fonte": str(V3 / "sequences.npz")}
    np.savez(DATI7 / "mappa_rotte.npz", griglia=g, info=json.dumps(info))
    print(json.dumps(info, indent=1), flush=True)
    return g, info


def leggi_mappa(percorso=None):
    d = np.load(percorso or DATI7 / "mappa_rotte.npz")
    return d["griglia"], json.loads(str(d["info"]))


class MappaRotte(tf.keras.layers.Layer):
    """Legge la mappa alla posizione del punto (x normalizzato): bilineare fra i centri delle celle."""

    def __init__(self, griglia, info, stats_cella, feature_order, **kw):
        super().__init__(**kw)
        self.g = tf.constant(griglia, tf.float32)
        self.ny, self.nx = int(info["ny"]), int(info["nx"])
        self.lat0, self.lon0, self.passo = float(info["lat0"]), float(info["lon0"]), float(info["passo"])
        fo = list(feature_order)
        self.iLat, self.iLon = fo.index("Latitude"), fo.index("Longitude")
        self.mLat, self.sLat = stats_cella["Latitude"]["mean"], stats_cella["Latitude"]["std"]
        self.mLon, self.sLon = stats_cella["Longitude"]["mean"], stats_cella["Longitude"]["std"]

    def call(self, x):
        lat = x[:, self.iLat] * self.sLat + self.mLat
        lon = x[:, self.iLon] * self.sLon + self.mLon
        fy = (lat - self.lat0) / self.passo - 0.5          # coordinate fra i centri delle celle
        fx = (lon - self.lon0) / self.passo - 0.5
        y0, x0 = tf.floor(fy), tf.floor(fx)
        wy, wx = fy - y0, fx - x0
        out = 0.0
        for dy, wyy in ((0, 1.0 - wy), (1, wy)):
            for dx, wxx in ((0, 1.0 - wx), (1, wx)):
                yy, xx = tf.cast(y0, tf.int32) + dy, tf.cast(x0, tf.int32) + dx
                dentro = (yy >= 0) & (yy < self.ny) & (xx >= 0) & (xx < self.nx)
                v = tf.gather_nd(self.g, tf.stack([tf.clip_by_value(yy, 0, self.ny - 1),
                                                   tf.clip_by_value(xx, 0, self.nx - 1)], -1))
                out += v * (wyy * wxx * tf.cast(dentro, tf.float32))[:, None]
        return out


class PosizioneMultiScala(tf.keras.layers.Layer):
    """Seni e coseni della posizione a piu' scale (lunghezze d'onda da 256 a 2 km), cosi' la
    rete distingue posti a 1-2 km di distanza (lat/lon normalizzate su tutta la Danimarca non
    lo permettono). Esempio: a 2 km di lunghezza d'onda due punti a 1 km hanno seno opposto."""

    LUNGHEZZE_KM = (256.0, 128.0, 64.0, 32.0, 16.0, 8.0, 4.0, 2.0)

    def __init__(self, stats_cella, feature_order, **kw):
        super().__init__(**kw)
        fo = list(feature_order)
        self.iLat, self.iLon = fo.index("Latitude"), fo.index("Longitude")
        self.mLat, self.sLat = stats_cella["Latitude"]["mean"], stats_cella["Latitude"]["std"]
        self.mLon, self.sLon = stats_cella["Longitude"]["mean"], stats_cella["Longitude"]["std"]
        self.k = tf.constant([2 * np.pi / L for L in self.LUNGHEZZE_KM], tf.float32)

    def call(self, x):
        y_km = (x[:, self.iLat] * self.sLat + self.mLat) * 111.2
        x_km = (x[:, self.iLon] * self.sLon + self.mLon) * 111.2 * float(np.cos(np.radians(56.0)))
        a = y_km[:, None] * self.k[None]
        b = x_km[:, None] * self.k[None]
        return tf.concat([tf.sin(a), tf.cos(a), tf.sin(b), tf.cos(b)], -1)


class Lettori(tf.keras.layers.Layer):
    """Concatena le uscite di piu' lettori (mappa, posizione a piu' scale)."""

    def __init__(self, lettori, **kw):
        super().__init__(**kw)
        self.lettori = list(lettori)

    def call(self, x):
        return tf.concat([l(x) for l in self.lettori], -1)


class EstrattoreConMappa(tf.keras.layers.Layer):
    """MLP di prima sul punto + MLP piccolo sulla mappa letta li' (ultimo strato a zero)."""

    def __init__(self, base, mappa, out_size, nascosti=32, **kw):
        super().__init__(**kw)
        self.base = base
        self.mappa = mappa
        self.strato_mappa = tf.keras.layers.Dense(nascosti, activation="relu", name="mappa_nascosto")
        self.uscita_mappa = tf.keras.layers.Dense(out_size, kernel_initializer="zeros",
                                                  bias_initializer="zeros", name="mappa_uscita")

    def call(self, x):
        return self.base(x) + self.uscita_mappa(self.strato_mappa(self.mappa(x)))


def cella_da_config(conf, random_seed=None, classe=None):
    """Come til.build_model_from_config, ma la cella non ancora costruita (dopo la
    costruzione Keras 3 non lascia aggiungere strati). classe: sottoclasse di VRNNCell."""
    return (classe or til.VRNNCell)(
        data_size=conf["data_dim"], latent_size=conf["latent_size"],
        generative_distribution=conf["generative_class"], rnn_hidden_size=conf["rnn_hidden_size"],
        fcnet_hidden_sizes=list(conf["fcnet_hidden_sizes"]), encoded_data_size=conf["encoded_data_size"],
        encoded_latent_size=conf["encoded_latent_size"], sigma_min=conf["latent_sigma_min"],
        generative_sigma_min=conf["generative_sigma_min"], random_seed=random_seed,
        base_generativa=conf.get("base_generativa"), base_stats=conf.get("base_stats"),
        feature_order=conf.get("feature_order"))


def lettore(tipo, conf, griglia, info):
    m = lambda: MappaRotte(griglia, info, conf["base_stats"], conf["feature_order"], name="mappa_rotte")
    f = lambda: PosizioneMultiScala(conf["base_stats"], conf["feature_order"], name="posizione_scale")
    if tipo == "mappa":
        return m()
    if tipo == "scale":
        return f()
    if tipo == "entrambi":
        return Lettori([m(), f()], name="lettori")
    raise ValueError(tipo)


def modello_con_mappa(conf, pesi, griglia, info, nascosti=32, tipo="mappa"):
    """Modello della configurazione conf (v5/v6) con i pesi dati, piu' la mappa (o la posizione a
    piu' scale, o tutte e due): stesso risultato del modello di partenza finche' i pesi nuovi
    restano a zero."""
    vecchio = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
    c = cella_da_config(conf)
    base = c.data_feat_extractor
    try:
        del c.data_feat_extractor                   # toglie anche il vecchio dal tracciamento di Keras
    except Exception:
        pass
    c.data_feat_extractor = EstrattoreConMappa(
        base, lettore(tipo, conf, griglia, info), c.encoded_data_size, nascosti, name="estrattore_con_mappa")
    nuovo = til.VRNN(c)
    nuovo(np.zeros((1, conf["seq_len"], conf["data_dim"]), np.float32), training=False)
    ids = [id(v) for v in nuovo.trainable_variables]
    if len(ids) != len(set(ids)):
        raise RuntimeError("variabili ripetute nel modello con la mappa")
    vc = vecchio.cell
    for nome in ("latent_feat_extractor", "prior", "approx_posterior", "generative", "rnn_cell"):
        getattr(c, nome).set_weights(getattr(vc, nome).get_weights())
    c.data_feat_extractor.base.set_weights(vc.data_feat_extractor.get_weights())
    return nuovo, vecchio


def fumo():
    g, info = leggi_mappa()
    conf = e6.leggi(V5)
    model, vecchio = modello_con_mappa(conf, str(V5 / "weights" / "weights_best.weights.h5"), g, info)
    xt, mt, xv, mv = e6.carica_piccoli()
    # 1) la mappa letta in punti noti
    fo = conf["feature_order"]
    st = conf["base_stats"]
    prova_pt = {"Storebaelt (55.33, 11.03)": (55.33, 11.03), "Oresund (55.95, 12.65)": (55.95, 12.65),
                "Skagen (57.78, 10.75)": (57.78, 10.75), "Jutland interno (56.2, 9.3)": (56.2, 9.3)}
    xx = np.zeros((len(prova_pt), len(fo)), np.float32)
    for r, (la, lo) in enumerate(prova_pt.values()):
        xx[r, fo.index("Latitude")] = (la - st["Latitude"]["mean"]) / st["Latitude"]["std"]
        xx[r, fo.index("Longitude")] = (lo - st["Longitude"]["mean"]) / st["Longitude"]["std"]
    f = model.cell.data_feat_extractor.mappa(tf.constant(xx)).numpy()
    for nome, r in zip(prova_pt, f):
        asse = (np.degrees(np.arctan2(r[2], r[1])) / 2) % 180
        verso = np.degrees(np.arctan2(r[3], r[4])) % 360
        print(f"  {nome}: traffico {r[0]:.2f}, asse {asse:.0f} gradi (forza {np.hypot(r[1], r[2]):.2f}), "
              f"verso {verso:.0f} (forza {np.hypot(r[3], r[4]):.2f}), SOG {15 * r[5]:.1f} nodi", flush=True)
    # 2) con i pesi nuovi a zero il modello deve dare gli stessi numeri di quello di partenza
    a = vecchio.cell.data_feat_extractor(tf.constant(xv[:256, 5])).numpy()
    b = model.cell.data_feat_extractor(tf.constant(xv[:256, 5])).numpy()
    print(f"estrattore: differenza massima con la v5 {np.abs(a - b).max():.2e} (deve essere 0)", flush=True)
    tr = e6.TrainerPassi(model, tf.keras.optimizers.Adam(1e-5), lam=1.0)
    with tf.GradientTape() as tape:
        rs, ks, n, ps, pn = tr.perdite(xt[:32], mt[:32], True)
        loss = (-rs + ks) / n + ps / pn
    gr = tape.gradient(loss, model.trainable_variables)
    nuove = [(v.path, float(tf.norm(gg))) for v, gg in zip(model.trainable_variables, gr) if "mappa" in v.path]
    print(f"gradienti dei pesi nuovi: {nuove}", flush=True)
    stampa = e6.riassunto_errori(*e6.errori_orizzonte(tr, xv, mv))
    e6.stampa_errori(stampa, "v5 con mappa a zero ")


def prova(n_passi, lam, latente="media", lr=5e-5, da=None, tipi=("nessuna", "mappa")):
    """Stessa prova di esperimento_v6.prova, senza e con la mappa (stessi passi, stesso seme)."""
    g, info = leggi_mappa()
    xt, mt, xv, mv = e6.carica_piccoli()
    cart = CK / da if da else V5
    conf = e6.leggi(cart)
    pesi = str(cart / "weights" / "weights_best.weights.h5")
    ris = {}
    for con_mappa in tipi:
        tf.random.set_seed(42)
        if con_mappa != "nessuna":
            model, _ = modello_con_mappa(conf, pesi, g, info, tipo=con_mappa)
        else:
            model = til.build_model_from_config(conf, weights_path=pesi, random_seed=None)
        tr = e6.TrainerPassi(model, tf.keras.optimizers.Adam(lr), lam=lam, latente=latente)
        rng = np.random.default_rng(42)
        t0 = time.time()
        for s in range(1, n_passi + 1):
            i = rng.choice(len(xt), 32, replace=False)
            tr.train_step(xt[i], mt[i])
            if s % 500 == 0:
                print(f"  mappa {con_mappa} passo {s}: elbo {float(tr.trackers['elbo'].result()):.4f} "
                      f"passi {float(tr.trackers['passi'].result()):.4f}", flush=True)
                for k in tr.trackers.values():
                    k.reset_state()
        v = tr.valuta(xv, mv)
        e = e6.riassunto_errori(*e6.errori_orizzonte(tr, xv, mv))
        print(f"mappa {con_mappa} (da {cart.name}, lambda {lam}): {n_passi} passi in {time.time() - t0:.0f} s, "
              f"ELBO {v['elbo']:.4f} passi {v['passi']:.4f}", flush=True)
        e6.stampa_errori(e, "  ")
        ris[f"mappa_{con_mappa}"] = {"valutazione": v, "errori": e}
        (QUI / f"v7_prova_{cart.name}_l{lam}.json").write_text(json.dumps(ris, indent=1))
        tf.keras.backend.clear_session()


def completo(cartella, lam, tipo="mappa", da=None, lr=5e-5, epoche=12, pazienza=3, lr_pazienza=2):
    """Fine-tuning completo con la mappa (o le scale), stessa perdita e stesso ciclo di
    esperimento_v6.completo (copiato: quel file non si tocca mentre il training v6 gira)."""
    import datetime
    import shutil
    g, info = leggi_mappa()
    out = CK / cartella
    wdir = out / "weights"
    wdir.mkdir(parents=True, exist_ok=True)
    cart = CK / da if da else V5
    conf = e6.leggi(cart)
    pesi0 = str(cart / "weights" / "weights_best.weights.h5")
    conf_out = dict(conf)
    conf_out["model_tag"] = "v7"
    conf_out["perdita_passi"] = {"lambda": lam, "origini": [11, 19], "passi": 12, "scala_m": 1000.0,
                                 "latente": "media", "tempo_vero": True, "fine_tuning_da": pesi0,
                                 "learning_rate_fine_tuning": lr}
    conf_out["mappa_rotte"] = {"tipo": tipo, "file": "mappa_rotte.npz", "nascosti": 32, **info}
    (out / "config.json").write_text(json.dumps(conf_out, indent=2))
    np.savez(out / "mappa_rotte.npz", griglia=g, info=json.dumps(info))
    shutil.copy2(cart / "normalization_stats.json", out / "normalization_stats.json")
    (out / "dati_usati.json").write_text(json.dumps({
        "nota": "stesse sequenze della v3 (non copiate per non occupare disco)",
        "training": str(V3 / "sequences.npz"), "validazione": str(V3 / "sequences_validation.npz")}, indent=2))
    stato = {"best": None, "best_epoch": None, "senza": 0}
    start = 1
    model, _ = modello_con_mappa(conf, pesi0, g, info, tipo=tipo)
    if (out / "last_epoch.json").exists():
        inf_ = json.loads((out / "last_epoch.json").read_text())
        stato.update({k: inf_[k] for k in stato})
        start = inf_["last_epoch"] + 1
        lr = inf_["learning_rate"]
        model.load_weights(str(wdir / f"weights_epoch{start - 1:03d}.weights.h5"))
        print(f"[RESUME] riprendo dall'epoca {start}", flush=True)
    print(f"partenza: {pesi0} + {tipo}", flush=True)
    tr = e6.TrainerPassi(model, tf.keras.optimizers.Adam(lr), lam=lam)
    d = np.load(V3 / "sequences.npz")
    x, m = d["x"], d["mask"]
    dv = np.load(V3 / "sequences_validation.npz")
    xv, mv = dv["x"], dv["mask"]
    iv = np.sort(np.random.default_rng(0).choice(len(xv), 12000, replace=False))
    log = out / "training_log.csv"
    for ep in range(start, epoche + 1):
        t0 = time.time()
        for k in tr.trackers.values():
            k.reset_state()
        idx = np.random.default_rng(1000 + ep).permutation(len(x))
        for s_ in range(len(x) // 32):
            i = np.sort(idx[s_ * 32:(s_ + 1) * 32])
            tr.train_step(x[i], m[i])
            if (s_ + 1) % 1000 == 0:
                print(f"[Epoca {ep:03d} | passo {s_ + 1:05d}] " + "  ".join(
                    f"{k} {float(v.result()):.4f}" for k, v in tr.trackers.items())
                    + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        tm = {k: float(v.result()) for k, v in tr.trackers.items()}
        v = tr.valuta(xv, mv)
        e = e6.riassunto_errori(*e6.errori_orizzonte(tr, xv[iv], mv[iv]))
        lr_ora = float(tr.optimizer.learning_rate.numpy())
        meglio = stato["best"] is None or v["totale"] < stato["best"]
        if meglio:
            stato.update(best=v["totale"], best_epoch=ep, senza=0)
        else:
            stato["senza"] += 1
        print(f"\nEpoca {ep:03d}: training loss {tm['loss']:.4f} (elbo {tm['elbo']:.4f}, passi {tm['passi']:.4f}) | "
              f"validazione elbo {v['elbo']:.4f} passi {v['passi']:.4f} totale {v['totale']:.4f}"
              + ("  <- nuovo migliore" if meglio else f"  ({stato['senza']} senza miglioramento)")
              + f" | {(time.time() - t0) / 60:.1f} min", flush=True)
        e6.stampa_errori(e, "  ")
        nuovo = not log.exists()
        with open(log, "a") as f:
            if nuovo:
                f.write("epoch,loss,elbo,passi,val_elbo,val_passi,val_totale,err6_modello,err6_regola,"
                        "err12_modello,err12_regola,learning_rate,epoch_time_min,timestamp\n")
            f.write(f"{ep},{tm['loss']:.6f},{tm['elbo']:.6f},{tm['passi']:.6f},{v['elbo']:.6f},{v['passi']:.6f},"
                    f"{v['totale']:.6f},{e['modello_6']:.1f},{e['regola_6']:.1f},{e['modello_12']:.1f},"
                    f"{e['regola_12']:.1f},{lr_ora:.3e},{(time.time() - t0) / 60:.2f},"
                    f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        if stato["senza"] > 0 and stato["senza"] % lr_pazienza == 0 and lr_ora > til.cfg.lr_min:
            tr.optimizer.learning_rate.assign(max(lr_ora / 2, til.cfg.lr_min))
            print(f"[LR] {lr_ora:.2e} -> {max(lr_ora / 2, til.cfg.lr_min):.2e}", flush=True)
        model.save_weights(str(wdir / f"weights_epoch{ep:03d}.weights.h5"))
        if meglio:
            model.save_weights(str(wdir / "weights_best.weights.h5"))
        (out / "last_epoch.json").write_text(json.dumps({
            "last_epoch": ep, "learning_rate": float(tr.optimizer.learning_rate.numpy()), **stato}))
        print(flush=True)
        if stato["senza"] >= pazienza:
            print(f"[STOP] {pazienza} epoche senza miglioramento; migliore {stato['best_epoch']}", flush=True)
            break
    print(f"fine: migliore epoca {stato['best_epoch']} (totale {stato['best']:.4f})", flush=True)


def carica_v7(cartella, pesi="best"):
    """Modello v7 salvato da completo(): config.json + mappa_rotte.npz + pesi."""
    cart = CK / cartella
    conf = e6.leggi(cart)
    g, info = leggi_mappa(cart / "mappa_rotte.npz")
    base_conf = {k: v for k, v in conf.items() if k not in ("mappa_rotte",)}
    model, _ = modello_con_mappa(base_conf, None, g, info, tipo=conf["mappa_rotte"]["tipo"])
    nome = "weights_best.weights.h5" if pesi == "best" else f"weights_epoch{int(pesi):03d}.weights.h5"
    model.load_weights(str(cart / "weights" / nome))
    return model, conf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--completo", action="store_true")
    ap.add_argument("--tipo", default="mappa")
    ap.add_argument("--cartella", default="300s_v7")
    ap.add_argument("--mappa", action="store_true")
    ap.add_argument("--fumo", action="store_true")
    ap.add_argument("--prova", type=int, default=0)
    ap.add_argument("--lambda", dest="lam", type=float, default=2.0)
    ap.add_argument("--latente", choices=["media", "campione"], default="media")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--da", default=None, help="cartella del modello di partenza (default 300s_v5)")
    ap.add_argument("--tipi", nargs="+", default=["nessuna", "mappa"],
                    help="varianti da provare: nessuna, mappa, scale, entrambi")
    a = ap.parse_args()
    if a.mappa:
        calcola_mappa()
    elif a.fumo:
        fumo()
    elif a.prova:
        prova(a.prova, a.lam, a.latente, a.lr, a.da, a.tipi)
    elif a.completo:
        completo(a.cartella, a.lam, a.tipo, a.da, a.lr)
