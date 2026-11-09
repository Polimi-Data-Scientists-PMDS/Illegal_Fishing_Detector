"""Test unitari MARCS (solo libreria standard unittest).

Uso, dalla radice del repo con la venv del progetto:
    python -m unittest discover -s test -v

Cosa controllano: feature e spostamenti, filtro ormeggio, salti impossibili, statistiche con maschera,
pavimento di sigma, salvataggio e caricamento (anche del v1), forme e indici
dell'inferenza, finestre scorrevoli, a contrario, soglie, funzioni di Pietro corrette, e che il notebook
Colab abbia le stesse funzioni degli script, sia Python valido e, eseguito con le
impostazioni di Colab (tf_keras), dia gli stessi numeri dello script.
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "valutazione"))

import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402

tf = til.tf
NB_PATH = REPO / "training" / "colab" / "MARCS_colab.ipynb"
V1_DIR = REPO / "training" / "checkpoints" / "300s"
V2_DIR = REPO / "training" / "checkpoints" / "300s_v2"
V3_DIR = REPO / "training" / "checkpoints" / "300s_v3"
NODO_MS = 0.514444
M_PER_GRADO = np.pi / 180 * til.EARTH_RADIUS_M


def traccia(n, lat0=55.5, lon0=11.0, sog=10.0, cog=0.0, dt=300, mmsi=1, inizio="2024-03-20 00:00:00"):
    """Traccia dritta a velocita' e rotta costanti, un punto ogni dt secondi."""
    t = pd.Timestamp(inizio) + pd.to_timedelta(np.arange(n) * dt, unit="s")
    d = np.arange(n) * sog * NODO_MS * dt
    lat = lat0 + np.degrees(d * np.cos(np.radians(cog)) / til.EARTH_RADIUS_M)
    lon = lon0 + np.degrees(d * np.sin(np.radians(cog)) / (til.EARTH_RADIUS_M * np.cos(np.radians(lat0))))
    return pd.DataFrame({"MMSI": mmsi, "Timestamp": t, "Latitude": lat, "Longitude": lon,
                         "SOG": float(sog), "COG": float(cog)})


def nave_ferma(n, raggio_m, sog, lat0=57.44, lon0=10.54, seed=0, mmsi=2):
    """Punti sparsi entro raggio_m metri da un centro, con SOG costante."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, n)
    r = raggio_m * np.sqrt(rng.uniform(0, 1, n)) * 0.95
    df = traccia(n, lat0, lon0, 0.0, 0.0, mmsi=mmsi)
    df["Latitude"] = lat0 + np.degrees(r * np.cos(a) / til.EARTH_RADIUS_M)
    df["Longitude"] = lon0 + np.degrees(r * np.sin(a) / (til.EARTH_RADIUS_M * np.cos(np.radians(lat0))))
    df["SOG"] = float(sog)
    return df


def stats_finte():
    """Statistiche plausibili per le 8 feature del v2 (da sequenze sintetiche)."""
    xs, ms = [], []
    for k, (sog, cog) in enumerate([(10, 0), (12, 90), (5, 200), (20, 300), (0.3, 45)]):
        x, m, _ = til.window_to_raw_sequence(traccia(32, sog=sog, cog=cog), 32, til.FEATURE_ORDER, 3600, False)
        xs.append(x); ms.append(m)
    return til.compute_stats_from_sequences(np.stack(xs), np.stack(ms), til.FEATURE_ORDER)


# --------------------------------------------------------------------------- dati
class TestFeature(unittest.TestCase):
    def test_spostamenti_verso_nord_e_verso_est(self):
        fo = til.FEATURE_ORDER
        atteso = 10 * NODO_MS * 300                       # 1543 m in 5 minuti a 10 nodi
        x, m, esito = til.window_to_raw_sequence(traccia(32, cog=0), 32, fo, 3600, False)
        self.assertEqual(esito, "ok")
        self.assertTrue(np.allclose(x[1:, fo.index("dN")], atteso, rtol=1e-3))
        self.assertTrue(np.allclose(x[1:, fo.index("dE")], 0, atol=0.5))
        x, _, _ = til.window_to_raw_sequence(traccia(32, cog=90), 32, fo, 3600, False)
        self.assertTrue(np.allclose(x[1:, fo.index("dE")], atteso, rtol=1e-3))
        self.assertTrue(np.allclose(x[1:, fo.index("dN")], 0, atol=0.5))
        for f in ("dN", "dE", "delta_t"):                # primo punto: misurate dal punto prima -> 0
            self.assertEqual(x[0, fo.index(f)], 0.0)
        self.assertTrue(np.allclose(x[1:, fo.index("delta_t")], 300))

    def test_riempimento(self):
        fo = til.FEATURE_ORDER
        x, m, esito = til.window_to_raw_sequence(traccia(20), 32, fo, 3600, False)
        self.assertEqual(esito, "ok")
        self.assertEqual(m.sum(), 20)
        self.assertTrue(np.all(m[20:] == 0))
        for f in ("dN", "dE", "delta_t"):
            self.assertTrue(np.all(x[20:, fo.index(f)] == 0))
        for f in ("Latitude", "Longitude", "SOG"):
            self.assertTrue(np.all(x[20:, fo.index(f)] == x[19, fo.index(f)]))

    def test_buco_scartato(self):
        df = traccia(32)
        df.loc[10:, "Timestamp"] += pd.Timedelta(hours=2)
        _, _, esito = til.window_to_raw_sequence(df, 32, til.FEATURE_ORDER, 3600, False)
        self.assertEqual(esito, "gap")


class TestOrmeggio(unittest.TestCase):
    def test_ormeggiata(self):
        df = nave_ferma(32, 10, 0.0)
        self.assertTrue(til.is_moored(df.Latitude, df.Longitude, df.SOG))
        _, _, esito = til.window_to_raw_sequence(df, 32, til.FEATURE_ORDER, 3600, drop_moored=True)
        self.assertEqual(esito, "ormeggiata")
        _, _, esito = til.window_to_raw_sequence(df, 32, til.FEATURE_ORDER, 3600, drop_moored=False)
        self.assertEqual(esito, "ok")

    def test_all_ancora_resta(self):
        df = nave_ferma(32, 150, 0.3)                    # gira attorno all'ancora per 150 m
        self.assertFalse(til.is_moored(df.Latitude, df.Longitude, df.SOG))

    def test_lenta_ma_in_moto_resta(self):
        df = nave_ferma(32, 10, 1.0)                     # posizione quasi ferma ma SOG 1 nodo
        self.assertFalse(til.is_moored(df.Latitude, df.Longitude, df.SOG))

    def test_in_movimento(self):
        df = traccia(32)
        self.assertFalse(til.is_moored(df.Latitude, df.Longitude, df.SOG))


class TestSaltiImpossibili(unittest.TestCase):
    """Filtro v3: punti in cui la nave salta oltre V_MAX_IMPLICITA_NODI e torna dov'era."""

    def tolti(self, lat, lon=None, dt=300):
        lat = np.asarray(lat, dtype=float)
        lon = np.full(lat.size, 10.63) if lon is None else np.asarray(lon, dtype=float)
        return np.flatnonzero(til.punti_impossibili(lat, lon, np.arange(lat.size) * dt)).tolist()

    def test_andata_e_ritorno(self):
        base = np.full(8, 57.69)
        for i in (3, 0, 7):                              # in mezzo, primo e ultimo punto
            la = base.copy()
            la[i] = 51.02                                # Skagen -> Dover -> Skagen in 10 minuti
            self.assertEqual(self.tolti(la), [i])
        la = base.copy()
        la[[1, 5]] = 51.02
        self.assertEqual(self.tolti(la), [1, 5])
        self.assertEqual(self.tolti([57.69, 51.02, 57.69]), [1])

    def test_non_si_tocca(self):
        base = np.full(8, 57.69)
        la = base.copy(); la[4:] = 51.02
        self.assertEqual(self.tolti(la), [])             # salto senza ritorno
        la = base.copy(); la[3:5] = 51.02
        self.assertEqual(self.tolti(la), [])             # due punti lontani di fila
        la = base.copy(); la[1::2] = 51.02
        self.assertEqual(self.tolti(la), [])             # due navi con lo stesso MMSI che si alternano
        self.assertEqual(self.tolti([57.69, 51.02]), [])  # due punti: non si sa quale e' sbagliato
        # traghetto veloce a 45 nodi, e un punto spostato di 3 km che torna (circa 39 nodi): veri
        df = traccia(8, sog=45)
        self.assertEqual(self.tolti(df.Latitude, df.Longitude), [])
        la = base.copy(); la[3] += 0.03
        self.assertEqual(self.tolti(la), [])

    def test_finestra_di_training(self):
        fo, v = til.FEATURE_ORDER, til.V_MAX_IMPLICITA_NODI
        df = traccia(32)
        df.loc[10, "Latitude"] = 51.02
        x, m, esito = til.window_to_raw_sequence(df, 32, fo, 3600, False, v)
        self.assertEqual(esito, "ok")
        self.assertEqual(m.sum(), 31)
        # il punto dopo lo spike si misura dal punto prima: 10 minuti e due passi di strada
        self.assertAlmostEqual(float(x[10, fo.index("delta_t")]), 600.0)
        self.assertAlmostEqual(float(x[10, fo.index("dN")]), 2 * 10 * NODO_MS * 300, delta=2)
        # senza v_max_kn (inferenza) la finestra resta com'e'
        x0, m0, _ = til.window_to_raw_sequence(df, 32, fo, 3600, False)
        self.assertEqual(m0.sum(), 32)
        self.assertLess(float(x0[10, fo.index("dN")]), -500_000)
        # salto senza ritorno: con il filtro la finestra si scarta, come per i buchi
        d = traccia(32)
        d.loc[20:, "Latitude"] -= 4
        self.assertEqual(til.window_to_raw_sequence(d, 32, fo, 3600, False, v)[2], "salto")
        self.assertEqual(til.window_to_raw_sequence(d, 32, fo, 3600, False)[2], "ok")

    def test_costruzione_sequenze_conta(self):
        uno = traccia(64, mmsi=1)
        uno.loc[10, "Latitude"] = 51.02                   # spike: va via
        due = traccia(32, mmsi=2, lat0=56.5)
        due.loc[20:, "Latitude"] -= 4                     # salto senza ritorno: finestra scartata
        with tempfile.TemporaryDirectory() as tmp:
            pd.concat([uno, due]).to_csv(os.path.join(tmp, "block_2024-03-20_to_2024-03-31_clean_300s.csv"),
                                         index=False)
            x, m, conti = til.build_sequences_from_csvs(tmp, 32, til.FEATURE_ORDER, 3600, drop_moored=False,
                                                        v_max_kn=til.V_MAX_IMPLICITA_NODI)
            self.assertEqual((conti["ok"], conti["salto"], conti["punti_impossibili_tolti"]), (2, 1, 1))
            self.assertEqual(m.sum(), 63)
            _, m0, conti0 = til.build_sequences_from_csvs(tmp, 32, til.FEATURE_ORDER, 3600, drop_moored=False)
            self.assertEqual((conti0["ok"], conti0["salto"], conti0["punti_impossibili_tolti"]), (3, 0, 0))

    def test_nella_configurazione(self):
        conf = til.model_config_dict(til.cfg, stats_finte(), til.FEATURE_ORDER)
        self.assertEqual(conf["v_max_implicita_nodi"], til.V_MAX_IMPLICITA_NODI)


class TestStatistiche(unittest.TestCase):
    def test_maschera_e_primo_punto(self):
        fo = til.FEATURE_ORDER
        x = np.zeros((2, 4, len(fo)), np.float32)
        m = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], np.float32)
        x[..., fo.index("delta_t")] = [[0, 300, 300, 9e6], [0, 300, 9e6, 9e6]]
        x[..., fo.index("Latitude")] = [[55, 56, 57, 999], [58, 59, 999, 999]]
        s = til.compute_stats_from_sequences(x, m, fo)
        self.assertAlmostEqual(s["delta_t"]["mean"], 300.0)          # niente t=0, niente righe mascherate
        self.assertEqual(s["delta_t"]["std"], 1e-6)                  # std nulla -> pavimento
        self.assertAlmostEqual(s["Latitude"]["mean"], 57.0)          # posizione: anche t=0

    def test_normalizza_e_torna_indietro(self):
        stats = stats_finte()
        x, _, _ = til.window_to_raw_sequence(traccia(32, sog=7, cog=33), 32, til.FEATURE_ORDER, 3600, False)
        xn = til.normalize_sequences(x[None], stats, til.FEATURE_ORDER)
        back = inf.denormalizza(xn, stats, til.FEATURE_ORDER)[0]
        self.assertTrue(np.allclose(back, x, rtol=1e-5, atol=1e-3))


class TestPavimentoSigma(unittest.TestCase):
    def test_conversione_unita_fisiche(self):
        stats = stats_finte()
        fo = til.FEATURE_ORDER
        p = til.sigma_floor_normalized(stats, fo)
        self.assertAlmostEqual(p[fo.index("Latitude")], 500 / M_PER_GRADO / stats["Latitude"]["std"], places=8)
        lon = 500 / (M_PER_GRADO * np.cos(np.radians(stats["Latitude"]["mean"]))) / stats["Longitude"]["std"]
        self.assertAlmostEqual(p[fo.index("Longitude")], lon, places=8)
        self.assertAlmostEqual(p[fo.index("dN")], 10 / stats["dN"]["std"], places=8)
        self.assertAlmostEqual(p[fo.index("SOG")], 0.1 / stats["SOG"]["std"], places=8)

    def test_il_generativo_rispetta_il_pavimento(self):
        stats = stats_finte()
        conf = til.model_config_dict(til.cfg, stats, til.FEATURE_ORDER)
        model = til.build_model_from_config(conf, random_seed=1)
        cell = model.cell
        rng = np.random.default_rng(0)
        z = tf.constant(rng.normal(0, 3, (64, conf["encoded_latent_size"])), tf.float32)
        h = tf.constant(rng.normal(0, 3, (64, conf["rnn_hidden_size"])), tf.float32)
        scala = cell.generative(z, h).scale.numpy()
        self.assertTrue(np.all(scala >= np.array(conf["generative_sigma_min"], np.float32) * (1 - 1e-6)))


# --------------------------------------------------------------------------- modello
class TestConfigurazione(unittest.TestCase):
    def test_salva_e_ricarica(self):
        stats = stats_finte()
        conf = json.loads(json.dumps(til.model_config_dict(til.cfg, stats, til.FEATURE_ORDER)))
        self.assertEqual(conf["feature_order"], til.FEATURE_ORDER)
        self.assertEqual(conf["data_dim"], 8)
        m1 = til.build_model_from_config(conf, random_seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            wp = os.path.join(tmp, "w.weights.h5")
            m1.save_weights(wp)
            m2 = til.build_model_from_config(conf, weights_path=wp)
        for a, b in zip(m1.weights, m2.weights):
            self.assertTrue(np.array_equal(a.numpy(), b.numpy()))

    def test_senza_config_e_il_v1(self):
        with tempfile.TemporaryDirectory() as tmp:
            conf = til.load_model_config(tmp)
        self.assertEqual(conf["model_tag"], "v1")
        self.assertEqual(conf["feature_order"], til.FEATURE_ORDER_V1)
        self.assertIsNone(conf["moored_radius_m"])

    @unittest.skipUnless((V1_DIR / "weights" / "weights_epoch040.weights.h5").exists(), "manca il checkpoint v1")
    def test_carica_il_v1(self):
        model, conf, stats = inf.carica_modello(str(V1_DIR), 40)
        self.assertEqual(conf["data_dim"], 6)
        self.assertEqual(model.cell.data_feat_extractor.layers[0].kernel.shape[0], 6)

    @unittest.skipUnless((V2_DIR / "config.json").exists() and (V2_DIR / "weights").glob("*.h5"), "manca il v2")
    def test_carica_il_v2(self):
        if not list((V2_DIR / "weights").glob("*.h5")):
            self.skipTest("v2 senza pesi")
        model, conf, stats = inf.carica_modello(str(V2_DIR), "best")
        self.assertEqual(conf["feature_order"], til.FEATURE_ORDER)
        self.assertEqual(len(conf["generative_sigma_min"]), 8)


class TestBaseDritta(unittest.TestCase):
    """v4: il generativo parte dalla regola "va dritta" e la rete impara la correzione."""

    @classmethod
    def setUpClass(cls):
        cls.stats = stats_finte()
        cls.fo = til.FEATURE_ORDER
        cfg = til.Config(base_generativa="dritta")
        cls.conf = json.loads(json.dumps(til.model_config_dict(cfg, cls.stats, cls.fo)))
        cls.model = til.build_model_from_config(cls.conf, random_seed=7)

    def test_senza_base_per_i_modelli_vecchi(self):
        conf = til.model_config_dict(til.cfg, self.stats, self.fo)
        self.assertIsNone(conf["base_generativa"])
        self.assertIsNone(conf["base_stats"])
        m = til.build_model_from_config(conf, random_seed=1)
        self.assertIsNone(m.cell.media_base(tf.zeros((2, 8))))
        m1 = til.build_model_from_config(til.CONFIG_V1, random_seed=1)      # config senza i campi
        self.assertIsNone(m1.cell.media_base(tf.zeros((2, 6))))

    def test_media_base_va_dritta(self):
        fo = self.fo
        x, _, _ = til.window_to_raw_sequence(traccia(3, sog=10, cog=90), 32, fo, 3600, False)
        xn = til.normalize_sequences(x[1:2], self.stats, fo)                # punto 1: delta_t 300 s
        b = inf.denormalizza(self.model.cell.media_base(tf.constant(xn)).numpy()[None], self.stats, fo)[0, 0]
        self.assertAlmostEqual(b[fo.index("dN")], 0.0, delta=0.5)
        self.assertAlmostEqual(b[fo.index("dE")], 10 * NODO_MS * 300, delta=0.5)
        self.assertAlmostEqual(b[fo.index("SOG")], 10.0, places=3)
        self.assertAlmostEqual(b[fo.index("delta_t")], 300.0, places=2)
        # la posizione di base e' il punto dopo della traccia dritta
        self.assertAlmostEqual(b[fo.index("Latitude")], x[2, fo.index("Latitude")], delta=1e-5)
        self.assertAlmostEqual(b[fo.index("Longitude")], x[2, fo.index("Longitude")], delta=1e-5)

    def test_la_rete_aggiunge_la_correzione(self):
        cell = self.model.cell
        rng = np.random.default_rng(0)
        z = tf.constant(rng.normal(0, 1, (4, self.conf["encoded_latent_size"])), tf.float32)
        h = tf.constant(rng.normal(0, 1, (4, self.conf["rnn_hidden_size"])), tf.float32)
        b = tf.constant(rng.normal(0, 1, (4, 8)), tf.float32)
        d = cell.generative(z, h, base=b).mean().numpy() - cell.generative(z, h).mean().numpy()
        self.assertTrue(np.allclose(d, b.numpy(), atol=1e-5))

    def test_salva_ricarica_e_inferenza(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "weights"))
            self.model.save_weights(os.path.join(tmp, "weights", "weights_best.weights.h5"))
            json.dump(self.conf, open(os.path.join(tmp, "config.json"), "w"))
            json.dump(self.stats, open(os.path.join(tmp, "normalization_stats.json"), "w"))
            model, conf, stats = inf.carica_modello(tmp, "best")
        x = tf.constant(np.random.default_rng(1).normal(0, 1, (3, 8)), tf.float32)
        self.assertTrue(np.allclose(model.cell.media_base(x).numpy(), self.model.cell.media_base(x).numpy()))
        fin = inf.finestre_da_traccia(traccia(40), conf, stats)
        out = inf.punteggi_a_lotti(model, fin["x"], fin["mask"], campioni=4)
        self.assertEqual(out["elbo"].shape, (2, 31))
        self.assertTrue(np.isfinite(out["elbo"][fin["mask"][:, 1:] > 0]).all())
        p = np.asarray(inf.funzioni_inferenza(model, 4)["proietta"](fin["x"][:1], 20, 5, True))
        self.assertEqual(p.shape, (1, 5, 8))

    def test_v5_tempo_vero_del_punto_nuovo(self):
        """v5 ("dritta_tempo"): con il punto osservato la base usa il suo delta_t (ping dopo 600 s
        invece di 300: 3086 m invece di 1543), il delta_t della base resta quello di prima; in
        previsione usa il delta_t previsto. La v4 ("dritta") non guarda il punto nuovo."""
        fo = self.fo
        conf5 = dict(self.conf, base_generativa="dritta_tempo")
        cell5 = til.build_model_from_config(conf5, random_seed=7).cell
        x, _, _ = til.window_to_raw_sequence(traccia(3, sog=10, cog=90), 32, fo, 3600, False)
        x[2, fo.index("delta_t")] = 600.0
        xn = til.normalize_sequences(x, self.stats, fo)
        x_prev, x_t = tf.constant(xn[1:2]), tf.constant(xn[2:3])
        rng = np.random.default_rng(0)
        z = tf.constant(rng.normal(0, 1, (1, self.conf["encoded_latent_size"])), tf.float32)
        h = tf.constant(rng.normal(0, 1, (1, self.conf["rnn_hidden_size"])), tf.float32)
        rete = cell5.generative(z, h).mean().numpy()                       # solo la correzione
        den = lambda v: inf.denormalizza(np.asarray(v)[None], self.stats, fo)[0, 0]
        b = inf.denormalizza((cell5.generativa(z, h, x_prev, x_t).mean().numpy() - rete)[None],
                             self.stats, fo)[0, 0]
        self.assertAlmostEqual(b[fo.index("dE")], 10 * NODO_MS * 600, delta=0.5)
        self.assertAlmostEqual(b[fo.index("dN")], 0.0, delta=0.5)
        self.assertAlmostEqual(b[fo.index("delta_t")], 300.0, places=2)
        # in previsione: il tempo e' il delta_t previsto (base della v4 + correzione della rete)
        dt_prev = den(cell5.generative(z, h, base=cell5.media_base(x_prev)).mean().numpy())[fo.index("delta_t")]
        b = inf.denormalizza((cell5.generativa(z, h, x_prev).mean().numpy() - rete)[None], self.stats, fo)[0, 0]
        self.assertAlmostEqual(b[fo.index("dE")], 10 * NODO_MS * max(dt_prev, 0.0), delta=0.5)
        # v4: il punto nuovo non conta
        c4 = self.model.cell
        self.assertTrue(np.allclose(c4.generativa(z, h, x_prev, x_t).mean().numpy(),
                                    c4.generativa(z, h, x_prev).mean().numpy()))
        # salva, ricarica e inferenza con la v5
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "weights"))
            m5 = til.build_model_from_config(conf5, random_seed=7)
            m5.save_weights(os.path.join(tmp, "weights", "weights_best.weights.h5"))
            json.dump(conf5, open(os.path.join(tmp, "config.json"), "w"))
            json.dump(self.stats, open(os.path.join(tmp, "normalization_stats.json"), "w"))
            model, conf, stats = inf.carica_modello(tmp, "best")
        self.assertEqual(model.cell.tipo_base, "dritta_tempo")
        fin = inf.finestre_da_traccia(traccia(40), conf, stats)
        out = inf.punteggi_a_lotti(model, fin["x"], fin["mask"], campioni=4)
        self.assertTrue(np.isfinite(out["elbo"][fin["mask"][:, 1:] > 0]).all())
        p = np.asarray(inf.funzioni_inferenza(model, 4)["proietta"](fin["x"][:1], 20, 5, True))
        self.assertEqual(p.shape, (1, 5, 8))
        self.assertTrue(np.isfinite(p).all())

    def test_base_sconosciuta_o_feature_mancanti(self):
        conf = dict(self.conf, base_generativa="curva")
        with self.assertRaises(ValueError):
            til.build_model_from_config(conf)
        conf = dict(til.CONFIG_V1, base_generativa="dritta", base_stats=self.stats)
        with self.assertRaises(ValueError):
            til.build_model_from_config(conf)


class TestInferenza(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stats = stats_finte()
        cls.conf = til.model_config_dict(til.cfg, cls.stats, til.FEATURE_ORDER)
        cls.model = til.build_model_from_config(cls.conf, random_seed=5)
        cls.fo = til.FEATURE_ORDER

    def test_forme(self):
        fin = inf.finestre_da_traccia(traccia(70), self.conf, self.stats)
        self.assertEqual(fin["x"].shape, (3, 32, 8))                 # 32 + 32 + 6 punti
        self.assertEqual(fin["righe"], [(0, 32), (32, 64), (64, 70)])
        self.assertEqual(fin["mask"][2].sum(), 6)
        out = inf.punteggi_a_lotti(self.model, fin["x"], fin["mask"], campioni=4)
        for k in ("post", "elbo", "prior"):
            self.assertEqual(out[k].shape, (3, 31))
        for k in ("pred_prior", "pred_post"):
            self.assertEqual(out[k].shape, (3, 31, 8))
        p = inf.funzioni_inferenza(self.model, 4)["proietta"](fin["x"][:2], 20, 12, True)
        self.assertEqual(tuple(p.shape), (2, 12, 8))
        p = inf.funzioni_inferenza(self.model, 4)["proietta"](fin["x"][:2], 20, 12, True, True)
        self.assertEqual(tuple(p.shape), (4, 2, 12, 8))             # le 4 traiettorie una per una

    def test_finestre_spezzate_ai_buchi(self):
        df = traccia(40)
        df.loc[20:, "Timestamp"] += pd.Timedelta(hours=3)
        fin = inf.finestre_da_traccia(df, self.conf, self.stats)
        self.assertEqual(fin["righe"], [(0, 20), (20, 40)])

    def test_posizioni_da_spostamenti(self):
        fo = self.fo
        ultimo = np.zeros((1, 8)); ultimo[0, fo.index("Latitude")] = 55.0; ultimo[0, fo.index("Longitude")] = 10.0
        fut = np.zeros((1, 3, 8)); fut[0, :, fo.index("dN")] = 1000.0
        lat, lon = inf.posizioni_previste(ultimo, fut, fo)
        self.assertTrue(np.allclose(lat[0], 55 + np.arange(1, 4) * 1000 / M_PER_GRADO, atol=1e-7))
        self.assertTrue(np.allclose(lon[0], 10.0))
        fut = np.zeros((1, 2, 8)); fut[0, :, fo.index("dE")] = 1000.0
        lat, lon = inf.posizioni_previste(ultimo, fut, fo)
        passo = 1000 / (M_PER_GRADO * np.cos(np.radians(55.0)))
        self.assertTrue(np.allclose(lon[0], 10 + np.arange(1, 3) * passo, atol=1e-7))

    def test_indice_e_storia_di_predict_nth(self):
        """predict_nth_future_point prende il passo n-esimo (indice n-1) della proiezione
        fatta con tutta la storia, e mette in Lat/Lon la posizione dagli spostamenti.
        (Con una traiettoria sola la previsione centrale e' quella traiettoria.)"""
        chiamate = []
        D = 8

        def proietta_finta(x, n_storia, n_futuro, con_storia=True, tutte=False):
            chiamate.append((x.shape, n_storia, n_futuro, con_storia, tutte))
            p = np.arange(n_futuro * D, dtype=np.float32).reshape(1, n_futuro, D) / 100.0
            return p[None] if tutte else p

        chiave = (id(self.model), 7)
        inf._FUNZIONI_INFERENZA[chiave] = {"proietta": proietta_finta}
        try:
            ctx = traccia(20)
            p = inf.predict_nth_future_point(ctx, self.model, self.stats, self.fo, 3, self.conf, campioni=7)
        finally:
            del inf._FUNZIONI_INFERENZA[chiave]
        self.assertEqual(chiamate, [((1, 20, D), 20, 3, True, True)])
        fut = np.arange(3 * D, dtype=np.float32).reshape(1, 3, D) / 100.0
        altre = [j for j, f in enumerate(self.fo) if f not in ("Latitude", "Longitude")]
        self.assertTrue(np.allclose(p[altre], fut[0, 2, altre]))
        x_raw, _, _ = til.window_to_raw_sequence(ctx, 32, self.fo, 3600, False)
        lat, lon = inf.posizioni_previste(x_raw[None, 19], inf.denormalizza(fut, self.stats, self.fo), self.fo)
        p_lat = p[self.fo.index("Latitude")] * self.stats["Latitude"]["std"] + self.stats["Latitude"]["mean"]
        self.assertAlmostEqual(p_lat, lat[0, 2], places=6)

    def test_previsione_centrale(self):
        """Tre traiettorie a ventaglio (dritta, 60 gradi a sinistra, 60 a destra): la media resta
        indietro, la previsione centrale e' la traiettoria dritta, con il suo indice."""
        fo = self.fo
        ultimo = np.zeros((1, 8)); ultimo[0, fo.index("Latitude")] = 55.0; ultimo[0, fo.index("Longitude")] = 10.0
        fut = np.zeros((3, 1, 4, 8))
        for k, ang in enumerate((-60.0, 0.0, 60.0)):
            fut[k, 0, :, fo.index("dN")] = 1000.0 * np.cos(np.radians(ang))
            fut[k, 0, :, fo.index("dE")] = 1000.0 * np.sin(np.radians(ang))
        lat, lon, j = inf.previsione_centrale(ultimo, fut, fo)
        self.assertEqual(j.tolist(), [[1, 1, 1, 1]])
        la_d, lo_d = inf.posizioni_previste(ultimo, fut[1], fo)
        self.assertTrue(np.allclose(lat, la_d) and np.allclose(lon, lo_d))
        la_m, _ = inf.posizioni_previste(ultimo, fut.mean(0), fo)
        self.assertLess(la_m[0, -1] - 55.0, 0.75 * (lat[0, -1] - 55.0))     # la media fa 2/3 della strada

    @unittest.skipUnless((V1_DIR / "weights" / "weights_epoch040.weights.h5").exists(), "manca il checkpoint v1")
    def test_la_storia_conta(self):
        """Stessi ultimi punti, storia diversa -> previsione diversa (molto piu' del rumore)."""
        model, conf, stats = inf.carica_modello(str(V1_DIR), 40)
        fo = conf["feature_order"]
        a = traccia(20, cog=0)
        b = pd.concat([traccia(18, cog=90, lat0=a.Latitude.iloc[18] - 0.02, lon0=a.Longitude.iloc[18] - 0.3),
                       a.iloc[18:]], ignore_index=True)
        b["Timestamp"] = a["Timestamp"]
        xa = til.normalize_sequences(til.window_to_raw_sequence(a, 32, fo, 3600, False)[0][None, :20], stats, fo)
        xb = til.normalize_sequences(til.window_to_raw_sequence(b, 32, fo, 3600, False)[0][None, :20], stats, fo)
        pr = inf.funzioni_inferenza(model, 256)["proietta"]
        pa1, pa2, pb = (np.asarray(pr(x, 20, 1, True))[0, 0] for x in (xa, xa, xb))
        p0 = np.asarray(pr(xa, 20, 1, False))[0, 0]                  # memoria vuota (vecchio notebook)
        rumore = np.abs(pa1 - pa2).sum()
        self.assertGreater(np.abs(pa1 - pb).sum(), 3 * rumore)
        self.assertGreater(np.abs(pa1 - p0).sum(), 10 * rumore)


class TestFinestraScorrevole(unittest.TestCase):
    """Una finestra per ogni punto, che finisce su di lui (inferenza_locale.finestre_scorrevoli)."""

    @classmethod
    def setUpClass(cls):
        cls.stats = stats_finte()
        cls.conf = til.model_config_dict(til.cfg, cls.stats, til.FEATURE_ORDER)
        cls.model = til.build_model_from_config(cls.conf, random_seed=5)
        cls.fo = til.FEATURE_ORDER

    def traccia_mista(self):
        """40 punti fermi in porto, 30 in movimento, buco di 3 ore, altri 20 in movimento."""
        ferma = nave_ferma(40, 10, 0.0, lat0=55.40, lon0=11.0, mmsi=1)
        mossa = traccia(50, mmsi=1, lat0=55.40, lon0=11.0, inizio="2024-03-20 03:20:00")
        mossa.loc[30:, "Timestamp"] += pd.Timedelta(hours=3)
        return pd.concat([ferma, mossa], ignore_index=True)

    def test_uguali_a_window_to_raw_sequence(self):
        df = self.traccia_mista()
        fin = inf.finestre_scorrevoli(df, self.conf, self.stats)
        self.assertEqual(fin["x"].shape, (90, 32, 8))
        self.assertTrue(np.array_equal(fin["punto"], np.arange(90)))
        atteso = np.concatenate([np.minimum(np.arange(70), 31), np.arange(20)])   # pezzi 0-69 e 70-89
        self.assertTrue(np.array_equal(fin["storia"], atteso))
        d = fin["df"]
        for k, (i, st) in enumerate(zip(fin["punto"], fin["storia"])):
            w = d.iloc[i - st:i + 1]
            x, m, _ = til.window_to_raw_sequence(w, 32, self.fo, 3600, drop_moored=False)
            orm = til.is_moored(w["Latitude"], w["Longitude"], w["SOG"], self.conf["moored_radius_m"],
                                self.conf["moored_sog_max"])
            with self.subTest(punto=int(i)):
                self.assertTrue(np.array_equal(x, fin["raw"][k]))
                self.assertTrue(np.array_equal(m, fin["mask"][k]))
                self.assertEqual(fin["esiti"][k], "ormeggiata" if orm else "ok")
        self.assertEqual(fin["esiti"][39], "ormeggiata")
        self.assertEqual(fin["esiti"][40], "ok")              # la finestra comprende il primo punto mosso

    def test_salto_impossibile_tolto_prima(self):
        df = traccia(40)
        df.loc[20, ["Latitude", "Longitude"]] = [51.02, 1.62]
        fin = inf.finestre_scorrevoli(df, self.conf, self.stats)
        self.assertEqual((len(fin["df"]), len(fin["tolti"]), len(fin["x"])), (39, 1, 39))

    def punteggi_finti(self, finta, campioni=3):
        chiave = (id(self.model), campioni)
        inf._FUNZIONI_INFERENZA[chiave] = {"punteggi": finta}
        return chiave

    def test_punteggio_dell_ultimo_punto(self):
        """Il punteggio di ogni punto e' il passo della sua finestra in cui c'e' proprio lui:
        con un punteggio finto uguale alla latitudine normalizzata del punto, ogni punto deve
        ritrovare la sua (con le finestre scorrevoli e con quelle consecutive)."""
        j = self.fo.index("Latitude")
        chiave = self.punteggi_finti(lambda x, mask: {"elbo": np.asarray(x)[:, 1:, j]})
        try:
            df = self.traccia_mista()
            soglie = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": 0.0, "n_punti": 0,
                      "celle": {}}
            for scorrevole in (True, False):
                r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats,
                                                dict(soglie, scorrevole=scorrevole), campioni=3,
                                                scorrevole=scorrevole)
                lat_norm = (r.Latitude.to_numpy() - self.stats["Latitude"]["mean"]) / self.stats["Latitude"]["std"]
                ok = np.isfinite(r.punteggio.to_numpy())
                with self.subTest(scorrevole=scorrevole):
                    self.assertGreater(ok.sum(), 40)
                    self.assertTrue(np.allclose(r.punteggio.to_numpy()[ok], lat_norm[ok], atol=1e-5))
                    self.assertTrue((r.esito_finestra[~ok].isin(["ormeggiata"]) | (r.storia[~ok] == 0)).all())
        finally:
            del inf._FUNZIONI_INFERENZA[chiave]

    def test_soglie_dai_punti_con_abbastanza_storia(self):
        """Finestre scorrevoli: le soglie vengono da tutti i punti validi con almeno
        STORIA_MIN_SOGLIE punti di storia, anche delle finestre non piene. Consecutive: tutti i
        punti validi dopo il riscaldamento."""
        T, D = 32, 8
        x = np.zeros((3, T, D), np.float32)
        x[..., 0] = 100 * np.arange(3)[:, None] + np.arange(T)[None, :]       # punteggio finto 100*w + t
        m = np.ones((3, T), np.float32)
        m[2, 20:] = 0                                                         # la terza non e' piena
        chiave = self.punteggi_finti(lambda xx, mask: {"elbo": np.asarray(xx)[:, 1:, 0]})
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p = os.path.join(tmp, "v.npz")
                np.savez(p, x=x, mask=m)
                s = inf.soglie_da_validazione(self.model, self.conf, self.stats, p, campioni=3, scorrevole=True)
                k = inf.STORIA_MIN_SOGLIE
                attesi = np.concatenate([np.arange(k, 32), 100 + np.arange(k, 32), 200 + np.arange(k, 20)])
                self.assertEqual((s["n_punti"], s["scorrevole"], s["storia_min"]), (len(attesi), True, k))
                self.assertAlmostEqual(s["globale"], np.quantile(attesi, inf.QUANTILE_SOSPETTO))
                s = inf.soglie_da_validazione(self.model, self.conf, self.stats, p, campioni=3, scorrevole=False)
                k = inf.PASSI_RISCALDAMENTO + 1
                attesi = np.concatenate([np.arange(k, 32), 100 + np.arange(k, 32), 200 + np.arange(k, 20)])
                self.assertEqual((s["n_punti"], s["scorrevole"], s["storia_min"]), (len(attesi), False, k))
                self.assertAlmostEqual(s["globale"], np.quantile(attesi, inf.QUANTILE_SOSPETTO))
        finally:
            del inf._FUNZIONI_INFERENZA[chiave]


class TestContrario(unittest.TestCase):
    def test_vettore_noto(self):
        v = [0] * 10 + [1] * 6 + [0] * 10
        # Con l'epsilon di Pietro (0.0091):
        # 6 sospetti in 6 punti: NFA = 300 * 0.1^6 = 3e-4 < 0.0091 -> anomalo.
        # 6 sospetti in una finestra di 8: NFA ~ 0.007 < 0.0091 -> anche le finestre da 8 che li
        # contengono tutti (inizio 8, 9, 10): segmento anomalo dagli indici 8 a 17.
        # In 10 punti: NFA ~ 0.044 -> no.
        atteso = np.zeros(26); atteso[8:18] = 1
        self.assertTrue(np.array_equal(inf.contrario_detection(v, epsilon=0.0091), atteso))
        # Con l'epsilon di default (1e-9, GeoTrackNet) 6 sospetti non bastano: ne servono 12 di
        # fila (300 * 0.1^12 = 3e-10 < 1e-9; con 11: 3e-9 -> no).
        self.assertFalse(inf.contrario_detection(v).any())
        v12 = [0] * 10 + [1] * 12 + [0] * 10
        v11 = [0] * 10 + [1] * 11 + [0] * 10
        self.assertTrue(inf.contrario_detection(v12, epsilon=1e-9)[10:22].all())
        self.assertFalse(inf.contrario_detection(v11, epsilon=1e-9).any())

    def test_nessun_sospetto_e_sospetto_isolato(self):
        self.assertFalse(inf.contrario_detection([0] * 30).any())
        self.assertFalse(inf.contrario_detection([0] * 15 + [1] + [0] * 14).any())

    def test_nfa_e_combinazioni(self):
        self.assertEqual(inf.nCr(10, 3), 120)
        self.assertEqual(inf.nCr(5, 7), 0)
        self.assertAlmostEqual(inf.NFA(6, 6, 0.1), 300 * 1e-6)
        self.assertLess(inf.NFA(10, 8, 0.1), inf.NFA(10, 5, 0.1))

    def test_versione_a_matrice_uguale(self):
        from test_anomalie import contrario_matrice
        rng = np.random.default_rng(1)
        S = (rng.uniform(size=(300, 32)) < rng.uniform(0.02, 0.5, size=(300, 1))).astype(int)
        for eps in (1e-1, 9.1e-3, 1e-6):
            A = contrario_matrice(inf, S, eps)
            B = np.stack([inf.contrario_detection(s, eps) for s in S])
            self.assertTrue(np.array_equal(A, B))


class TestSoglie(unittest.TestCase):
    def test_celle_e_ripiego(self):
        rng = np.random.default_rng(0)
        # cella piena (55.05, 10.05) con 200 punti, cella scarsa (56.05, 11.05) con 10
        p = np.concatenate([rng.normal(10, 1, 200), rng.normal(0, 1, 10)])
        lat = np.concatenate([np.full(200, 55.05), np.full(10, 56.05)])
        lon = np.concatenate([np.full(200, 10.05), np.full(10, 11.05)])
        s = inf.calcola_soglie(p, lat, lon, cella_deg=0.1, quantile=0.1, min_punti=50)
        json.dumps(s)
        self.assertEqual(list(s["celle"]), ["550_100"])
        self.assertAlmostEqual(s["celle"]["550_100"], np.quantile(p[:200], 0.1))
        self.assertAlmostEqual(s["globale"], np.quantile(p, 0.1))
        sg = inf.soglia_per_punti(s, [55.07, 56.02, 40.0], [10.01, 11.09, 0.0])
        self.assertTrue(np.allclose(sg, [s["celle"]["550_100"], s["globale"], s["globale"]]))
        self.assertEqual(s["quantile_estremo"], inf.QUANTILE_ESTREMO)
        self.assertAlmostEqual(s["estrema"], np.quantile(p, inf.QUANTILE_ESTREMO))
        self.assertLess(s["estrema"], s["globale"])


@unittest.skipUnless((V1_DIR / "weights" / "weights_epoch040.weights.h5").exists(), "manca il checkpoint v1")
class TestFunzioniPietro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats = inf.carica_modello(str(V1_DIR), 40)
        cls.fo = cls.conf["feature_order"]
        cls.soglie = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": 0.0, "n_punti": 0, "celle": {},
                      "scorrevole": True}

    def test_evaluate_prediction_accuracy(self):
        df = pd.concat([traccia(70, mmsi=1, cog=0), traccia(70, mmsi=2, cog=180, lat0=56.5)], ignore_index=True)
        r = inf.evaluate_prediction_accuracy(df, self.model, self.stats, self.fo, 300, 1, 20, self.conf,
                                             campioni=4, plot=False)
        self.assertEqual(len(r["distanza_km"]), 4)                   # 2 finestre di 32 per nave
        self.assertTrue(all(len(v) == 4 for v in r.values()))
        self.assertTrue(np.allclose(r["regola_dritta_distanza_km"], 0, atol=0.01))   # traccia dritta nord-sud

    def test_detect_anomaly_future_prediction(self):
        df = traccia(21)
        out = inf.detect_anomaly_future_prediction(df.iloc[:20], df.iloc[20:21], self.model, self.stats, self.fo,
                                                   conf=self.conf, soglie=self.soglie, campioni=4)
        self.assertIsInstance(out, (bool, np.bool_))
        with self.assertRaises(ValueError):
            inf.detect_anomaly_future_prediction(df.iloc[:20], df.iloc[20:21], self.model, self.stats, self.fo,
                                                 prediction_steps=2, conf=self.conf, soglie=self.soglie)
        with self.assertRaises(ValueError):
            inf.detect_anomaly_future_prediction(df.iloc[:20], df.iloc[20:21], self.model, self.stats, self.fo,
                                                 conf=self.conf, soglie=None)

    def test_rileva_anomalie_traccia_salta_le_ormeggiate(self):
        conf = dict(self.conf, moored_radius_m=30.0, moored_sog_max=0.5)
        ferma = nave_ferma(32, 10, 0.0, mmsi=1)
        mossa = traccia(40, mmsi=1, inizio="2024-03-20 02:40:00")
        r = inf.rileva_anomalie_traccia(pd.concat([ferma, mossa], ignore_index=True), self.model, conf,
                                        self.stats, dict(self.soglie, scorrevole=False), campioni=4,
                                        scorrevole=False)
        self.assertEqual(len(r), 72)
        self.assertTrue((r.esito_finestra[:32] == "ormeggiata").all())
        self.assertTrue(r.punteggio[:32].isna().all())
        self.assertTrue((r.esito_finestra[32:] == "ok").all())
        # finestre 32-63 e 64-71: il primo punto di ogni finestra non ha punteggio
        self.assertTrue(r.punteggio[[32, 64]].isna().all())
        self.assertTrue(np.isfinite(r.punteggio[33:64]).all() and np.isfinite(r.punteggio[65:]).all())
        self.assertFalse(r.sospetto[32:32 + inf.PASSI_RISCALDAMENTO + 1].any())

    def test_ormeggiate_con_finestre_scorrevoli(self):
        """Finestra scorrevole: ogni punto ha l'esito della finestra che finisce su di lui. Il
        primo punto in movimento ha 31 punti di storia (la sosta) e viene giudicato subito:
        nessun punto cieco dove con le finestre consecutive ripartiva la memoria."""
        conf = dict(self.conf, moored_radius_m=30.0, moored_sog_max=0.5)
        ferma = nave_ferma(32, 10, 0.0, mmsi=1)
        mossa = traccia(40, mmsi=1, inizio="2024-03-20 02:40:00")
        soglie = dict(self.soglie, globale=1e9)
        r = inf.rileva_anomalie_traccia(pd.concat([ferma, mossa], ignore_index=True), self.model, conf,
                                        self.stats, soglie, campioni=4)
        self.assertEqual(len(r), 72)
        self.assertTrue((r.esito_finestra[:32] == "ormeggiata").all())
        self.assertTrue(r.punteggio[:32].isna().all() and not r.sospetto[:32].any())
        self.assertTrue((r.esito_finestra[32:] == "ok").all())
        self.assertTrue(np.isfinite(r.punteggio[32:]).all())
        self.assertTrue((r.storia[32:] == 31).all())
        self.assertTrue(r.sospetto[32:].all())

    def test_avviso_se_le_soglie_sono_di_un_altro_modo(self):
        """Soglie e rilevamento devono usare lo stesso modo (finestre scorrevoli o consecutive):
        se no esce un avviso. Le soglie senza il campo "scorrevole" sono quelle fatte prima, con
        le finestre consecutive."""
        df = traccia(40)
        senza_campo = {k: v for k, v in self.soglie.items() if k != "scorrevole"}
        for soglie, scorrevole, modo in ((self.soglie, False, "scorrevoli"), (senza_campo, True, "consecutive"),
                                         (dict(self.soglie, scorrevole=False), True, "consecutive")):
            with self.subTest(soglie=soglie.get("scorrevole"), scorrevole=scorrevole):
                with self.assertWarnsRegex(UserWarning, f"soglie calcolate con finestre {modo}"):
                    inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, soglie, campioni=2,
                                                scorrevole=scorrevole)
        for soglie, scorrevole in ((self.soglie, True), (senza_campo, False),
                                   (dict(self.soglie, scorrevole=False), False)):
            with self.subTest(soglie=soglie.get("scorrevole"), scorrevole=scorrevole):
                with warnings.catch_warnings(record=True) as avvisi:
                    warnings.simplefilter("always")
                    inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, soglie, campioni=2,
                                                scorrevole=scorrevole)
                self.assertFalse([a for a in avvisi if "soglie calcolate" in str(a.message)])

    def test_punto_estremo(self):
        """Sotto la soglia estrema un punto e' anomalia anche da solo; i primi passi no."""
        conf = dict(self.conf, moored_radius_m=30.0, moored_sog_max=0.5)
        df = traccia(32)
        k = inf.PASSI_RISCALDAMENTO + 1
        tutto_estremo = dict(self.soglie, globale=1e9, estrema=1e9)
        r = inf.rileva_anomalie_traccia(df, self.model, conf, self.stats, tutto_estremo, campioni=4)
        self.assertTrue(r.estremo[k:].all() and r.anomalia[k:].all())
        self.assertFalse(r.estremo[:k].any())
        niente_estremo = dict(self.soglie, globale=1e9, estrema=-1e9)
        r = inf.rileva_anomalie_traccia(df, self.model, conf, self.stats, niente_estremo, campioni=4)
        self.assertFalse(r.estremo.any())
        self.assertTrue(r.sospetto[k:].all())
        # detect_anomaly_future_prediction: con la soglia estrema decide lei, non quella della cella
        for estrema, atteso in ((-1e9, False), (1e9, True)):
            out = inf.detect_anomaly_future_prediction(df.iloc[:20], df.iloc[20:21], self.model, self.stats,
                                                       self.fo, conf=self.conf, campioni=4,
                                                       soglie=dict(self.soglie, globale=1e9, estrema=estrema))
            self.assertEqual(bool(out), atteso)

    def test_salto_impossibile_in_inferenza(self):
        """Il punto impossibile esce prima del modello e torna nel risultato come anomalia."""
        df = traccia(40)
        df.loc[20, ["Latitude", "Longitude"]] = [51.02, 1.62]
        fin = inf.finestre_da_traccia(df, self.conf, self.stats)
        self.assertEqual((len(fin["df"]), len(fin["tolti"])), (39, 1))
        self.assertEqual(fin["righe"], [(0, 32), (32, 39)])
        r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, self.soglie, campioni=4)
        self.assertEqual(len(r), 40)
        self.assertTrue(r.Timestamp.is_monotonic_increasing)
        self.assertEqual(r.salto_impossibile.to_numpy().nonzero()[0].tolist(), [20])
        self.assertTrue(r.anomalia[20] and r.esito_finestra[20] == "salto" and np.isnan(r.punteggio[20]))
        self.assertAlmostEqual(r.Latitude[20], 51.02)
        self.assertTrue(np.isfinite(r.punteggio[21]))      # dopo il salto la traccia continua normale
        # con v_max_implicita_nodi None nella configurazione non si toglie niente
        fin = inf.finestre_da_traccia(df, dict(self.conf, v_max_implicita_nodi=None), self.stats)
        self.assertEqual((len(fin["df"]), len(fin["tolti"])), (40, 0))

    def test_evaluate_prediction_accuracy_senza_salti(self):
        df = traccia(70, mmsi=1, cog=0)
        df.loc[31, "Latitude"] = 51.02                     # sarebbe il punto vero della prima finestra
        r = inf.evaluate_prediction_accuracy(df, self.model, self.stats, self.fo, 300, 1, 20, self.conf,
                                             campioni=4, plot=False)
        self.assertEqual(len(r["distanza_km"]), 2)
        self.assertTrue(np.allclose(r["regola_dritta_distanza_km"], 0, atol=0.01))

    def test_contrario_su_tutta_la_traccia(self):
        """Un tratto sospetto a cavallo di due finestre e' un'anomalia sola: l'a contrario gira
        su tutta la traccia, non finestra per finestra."""
        df = traccia(96)                                   # 3 finestre: punti 0-31, 32-63, 64-95
        c = self.soglie["cella_deg"]
        lat, lon = df["Latitude"].to_numpy(), df["Longitude"].to_numpy()
        chiavi = [f"{i}_{j}" for i, j in zip(np.floor(lat / c).astype(int), np.floor(lon / c).astype(int))]
        scelte = {chiavi[25], chiavi[32], chiavi[40]}      # 3 celle di fila attorno al taglio
        soglie = dict(self.soglie, globale=-1e9, celle={k: 1e9 for k in scelte}, scorrevole=False)
        r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, soglie,
                                        epsilon=1e-9, campioni=4, scorrevole=False)
        nelle_celle = np.array([k in scelte for k in chiavi])
        riscaldamento = np.zeros(96, dtype=bool)
        for i0 in (0, 32, 64):
            riscaldamento[i0:i0 + inf.PASSI_RISCALDAMENTO + 1] = True
        atteso = nelle_celle & ~riscaldamento
        self.assertTrue(np.array_equal(r.sospetto.to_numpy(), atteso))
        prima, dopo = atteso[:32].sum(), atteso[32:64].sum()
        self.assertTrue(8 <= prima < 12 and 8 <= dopo < 12, (prima, dopo))
        # finestra per finestra (com'era prima) nessuna delle due meta' basterebbe
        self.assertFalse(inf.contrario_detection(atteso[:32].astype(int), 1e-9).any())
        self.assertFalse(inf.contrario_detection(atteso[32:64].astype(int), 1e-9).any())
        # su tutta la traccia si': tutti i sospetti del tratto sono anomalia, in un segmento solo
        # (l'a contrario marca la finestra significativa intera, quindi anche qualche punto ai
        # bordi), e lontano dal tratto niente
        self.assertTrue(r.anomalia[atteso].all())
        idx = np.flatnonzero(r.anomalia.to_numpy())
        self.assertTrue(np.all(np.diff(idx) == 1))
        ultimo = np.flatnonzero(atteso)[-1]
        self.assertFalse(r.anomalia[ultimo + inf.MAX_SEQUENCE_LENGTH:].any())

    def test_contrario_con_finestre_scorrevoli(self):
        """Con la finestra scorrevole i punti 32-35 non sono piu' ciechi: il riscaldamento
        resta solo all'inizio della traccia."""
        df = traccia(96)
        c = self.soglie["cella_deg"]
        lat, lon = df["Latitude"].to_numpy(), df["Longitude"].to_numpy()
        chiavi = [f"{i}_{j}" for i, j in zip(np.floor(lat / c).astype(int), np.floor(lon / c).astype(int))]
        scelte = {chiavi[25], chiavi[32], chiavi[40]}
        soglie = dict(self.soglie, globale=-1e9, celle={k: 1e9 for k in scelte})
        r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, soglie, epsilon=1e-9, campioni=4)
        nelle_celle = np.array([k in scelte for k in chiavi])
        atteso = nelle_celle.copy()
        atteso[:inf.PASSI_RISCALDAMENTO + 1] = False
        self.assertTrue(np.array_equal(r.sospetto.to_numpy(), atteso))
        self.assertTrue(atteso[32:32 + inf.PASSI_RISCALDAMENTO + 1].all())    # prima erano ciechi
        self.assertTrue(r.anomalia[atteso].all())
        self.assertTrue(np.array_equal(r.storia.to_numpy(), np.minimum(np.arange(96), 31)))

    def test_nave_ferma_fuori_dal_contrario(self):
        """Nave quasi ferma (lei e il punto prima sotto SOG_FERMO_CONTRARIO): i suoi sospetti non
        danno allarmi a contrario, il punto estremo si'; appena riparte l'a contrario torna."""
        self.assertEqual(inf.SOG_FERMO_CONTRARIO, 1.0)
        tutti = dict(self.soglie, globale=1e9, celle={}, estrema=-1e9)     # ogni punto e' sospetto, nessuno estremo
        lenta = traccia(64, sog=0.8)                       # 0,8 nodi: 3,8 km in 32 punti, non ormeggiata
        r = inf.rileva_anomalie_traccia(lenta, self.model, self.conf, self.stats, tutti, epsilon=1e-9, campioni=4)
        self.assertTrue((r.esito_finestra == "ok").all())
        self.assertTrue(r.sospetto[inf.PASSI_RISCALDAMENTO + 1:].all())
        self.assertTrue(r.fermo.all())
        self.assertFalse(r.anomalia.any())
        # il punto estremo resta: con la soglia estrema altissima ogni sospetto e' anomalo da solo
        r = inf.rileva_anomalie_traccia(lenta, self.model, self.conf, self.stats, dict(tutti, estrema=1e9),
                                        epsilon=1e-9, campioni=4)
        self.assertTrue(np.array_equal(r.anomalia.to_numpy(), r.sospetto.to_numpy()))
        # con la regola spenta (None) gli stessi sospetti danno l'allarme a contrario
        vecchio = inf.SOG_FERMO_CONTRARIO
        inf.SOG_FERMO_CONTRARIO = None
        try:
            r = inf.rileva_anomalie_traccia(lenta, self.model, self.conf, self.stats, tutti, epsilon=1e-9, campioni=4)
        finally:
            inf.SOG_FERMO_CONTRARIO = vecchio
        self.assertFalse(r.fermo.any())
        self.assertTrue(r.anomalia[inf.PASSI_RISCALDAMENTO + 1:].all())
        # riparte a 6 nodi dal punto 48: da li' l'a contrario torna (puo' marcare qualche punto prima,
        # fino a MAX_SEQUENCE_LENGTH, perche' marca la finestra significativa intera)
        mista = traccia(96, sog=0.8)
        mista.loc[48:, "SOG"] = 6.0
        r = inf.rileva_anomalie_traccia(mista, self.model, self.conf, self.stats, tutti, epsilon=1e-9, campioni=4)
        self.assertTrue(r.fermo[:48].all() and not r.fermo[48:].any())
        self.assertTrue(r.anomalia[48:].all())
        self.assertFalse(r.anomalia[:48 - inf.MAX_SEQUENCE_LENGTH].any())
        # la prova in valutazione/ usa la stessa regola
        from test_anomalie import fermi
        sog = mista["SOG"].to_numpy()[None, :, None]
        self.assertTrue(np.array_equal(fermi(inf, sog, ["SOG"])[0], r.fermo.to_numpy()))


# --------------------------------------------------------------------------- notebook
def celle_codice():
    nb = json.load(open(NB_PATH, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def senza_magie(src):
    return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))


def definizioni(sources):
    """{nome: sorgente} delle funzioni e classi di primo livello."""
    out = {}
    for src in sources:
        tree = ast.parse(src)
        lines = src.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                start = min([d.lineno for d in node.decorator_list] + [node.lineno])
                out[node.name] = "\n".join(lines[start - 1:node.end_lineno])
    return out


def costanti(sources, nomi):
    out = {}
    for src in sources:
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in nomi:
                    out[node.targets[0].id] = ast.get_source_segment(src, node.value)
    return out


# i file da cui genera_notebook.py prende i blocchi del notebook
SCRIPT = [open(REPO / "training" / "solo_training_locale" / f, encoding="utf-8").read()
          for f in ("dati.py", "tabella_corrente.py", "modello.py", "allenamento.py", "train_in_locale.py",
                    "inferenza_locale.py")]
COSTANTI = ["MODEL_TAG", "MAX_DELTA_T_SECONDS", "MOORED_RADIUS_M", "MOORED_SOG_MAX", "EARTH_RADIUS_M",
            "FEATURE_ORDER", "FEATURE_ORDER_V1", "SIGMA_FLOOR_PHYS", "CONFIG_V1", "PASSI_RISCALDAMENTO",
            "QUANTILE_SOSPETTO", "CELLA_GRADI", "MIN_PUNTI_CELLA", "CONTRARIO_EPSILON", "MAX_SEQUENCE_LENGTH",
            "CADENCE_SEC", "V_MAX_IMPLICITA_NODI", "NODO_MS", "FINESTRE_SCORREVOLI",
            "STORIA_MIN_SOGLIE", "VARIANTI", "CATEGORIE", "GRUPPI_NAVE", "GRUPPO_DI_CATEGORIA",
            "NOMI_COLONNE_NAVE", "LUNGHEZZA_MAX_M", "CATEGORIA_DI", "TIPI_VUOTI", "PARAMETRI_TABELLA",
            "GRUPPI_CHIAVE"]

# Eseguito in un processo a parte con TF_USE_LEGACY_KERAS=1 (come su Colab): le celle del
# notebook che definiscono funzioni e configurazione, poi un'impronta deterministica del modello.
IMPRONTA = r'''
import json, sys
import numpy as np
def impronta(model, D, T=32):
    cell = model.cell
    tf = sys.modules["tensorflow"]
    x = tf.constant(np.random.default_rng(0).normal(0, 1, (2, T, D)), tf.float32)
    (h, c), lat = cell.get_initial_state(2)
    out = []
    for t in range(1, T):
        xpe = cell.data_feat_extractor(x[:, t - 1])
        r, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
        pr = cell.prior(r)
        q = cell.approx_posterior(r, cell.data_feat_extractor(x[:, t]), prior_mu=pr.loc)
        lat = cell.latent_feat_extractor(q.loc)
        g = cell.generative(lat, r)
        out += [g.loc.numpy(), g.scale.numpy()]
    return np.stack(out).ravel()
'''

ESEGUI_NOTEBOOK = IMPRONTA + r'''
import os, tempfile, types
os.environ["TF_USE_LEGACY_KERAS"] = "1"
try:                                   # su Colab seaborn c'e'; in locale basta un segnaposto
    import seaborn
except ImportError:
    sys.modules["seaborn"] = types.SimpleNamespace(set_style=lambda *a, **k: None)
nb = json.load(open(sys.argv[1], encoding="utf-8"))
salta = ["!pip install", "stato = main(", "carica_modello(CHECKPOINT_DIR"]
ns = {"__name__": "__notebook__"}
tmp = tempfile.mkdtemp()
eseguite = 0
for c in nb["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] == "markdown" and src.startswith("## Esempi su dati veri"):
        break
    if c["cell_type"] != "code" or any(s in src for s in salta):
        continue
    src = src.replace("from google.colab import drive\n", "").replace("drive.mount('/content/drive')\n", "")
    src = src.replace('DRIVE_BASE      = "/content/drive/MyDrive/marcs"', f'DRIVE_BASE      = "{tmp}"')
    exec(compile(src, "<notebook>", "exec"), ns)
    eseguite += 1
ris = {"eseguite": eseguite, "keras": ns["tf"].keras.__name__, "impronte": {}}
for nome, cartella, pesi in json.loads(sys.argv[2]):
    model, conf, stats = ns["carica_modello"](cartella, pesi)
    ris["impronte"][nome] = impronta(model, ns["larghezza_ingresso"](conf)).tolist()
    model.save_weights(os.path.join(sys.argv[3], nome + ".weights.h5"))      # formato tf_keras
    # le funzioni di inferenza del notebook girano
    fin = ns["finestre_da_traccia"](ns["pd"].DataFrame({
        "MMSI": 1, "Timestamp": ns["pd"].date_range("2024-03-20", periods=40, freq="300s"),
        "Latitude": np.linspace(55.5, 55.6, 40), "Longitude": 11.0, "SOG": 10.0, "COG": 0.0}), conf, stats,
        ns["colonne_nave_da_ais"]("Fishing", 24.0))
    o = ns["punteggi_a_lotti"](model, fin["x"], fin["mask"], 4)
    assert o["elbo"].shape == (2, 31), o["elbo"].shape
print("RISULTATO " + json.dumps(ris))
'''


class TestNotebook(unittest.TestCase):
    def test_celle_python_valido(self):
        for i, src in enumerate(celle_codice()):
            with self.subTest(cella=i):
                ast.parse(senza_magie(src))

    def test_funzioni_uguali_agli_script(self):
        nb = definizioni([senza_magie(s) for s in celle_codice()])
        sc = definizioni(SCRIPT)
        mancanti = sorted(set(sc) - set(nb))
        self.assertEqual(mancanti, [], f"funzioni degli script che mancano nel notebook: {mancanti}")
        for nome in sc:
            with self.subTest(funzione=nome):
                self.assertEqual(nb[nome], sc[nome], f"{nome} diversa fra notebook e script")

    def test_costanti_uguali_agli_script(self):
        nb = costanti([senza_magie(s) for s in celle_codice()], COSTANTI)
        sc = costanti(SCRIPT, COSTANTI)
        self.assertEqual(sorted(nb), sorted(COSTANTI))
        for nome in COSTANTI:
            with self.subTest(costante=nome):
                self.assertEqual(nb[nome], sc[nome])

    def test_niente_codice_vecchio(self):
        tutto = "\n".join(celle_codice())
        for vecchio in ("detect_anomalies_for_sequence(", "predicted_means[0, n", "compute_stats_from_csvs(",
                        "dummy_model", "weights_epoch020.weights.h5"):
            self.assertNotIn(vecchio, tutto)

    def test_notebook_con_tf_keras_come_su_colab(self):
        """Le celle del notebook girano con tf_keras (Colab) e, con gli stessi pesi,
        danno gli stessi numeri dello script locale (Keras 3)."""
        modelli = []
        if (V1_DIR / "weights" / "weights_epoch040.weights.h5").exists():
            modelli.append(["v1", str(V1_DIR), 40])
        if (V2_DIR / "weights" / "weights_best.weights.h5").exists():
            modelli.append(["v2", str(V2_DIR), "best"])
        if (V3_DIR / "weights" / "weights_best.weights.h5").exists():
            modelli.append(["v3", str(V3_DIR), "best"])
        for nome in ("v9c_36", "v10c"):           # con la tabella corrente e la fiducia; con il tipo di nave
            cartella = REPO / "training" / "checkpoints" / f"300s_{nome}"
            if (cartella / "weights" / "weights_best.weights.h5").exists():
                modelli.append([nome, str(cartella), "best"])
        if not modelli:
            self.skipTest("nessun checkpoint")
        env = dict(os.environ, TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="3")
        tmp = tempfile.mkdtemp()
        p = subprocess.run([sys.executable, "-c", ESEGUI_NOTEBOOK, str(NB_PATH), json.dumps(modelli), tmp],
                           capture_output=True, text=True, env=env, cwd=str(REPO), timeout=900)
        righe = [l for l in p.stdout.splitlines() if l.startswith("RISULTATO ")]
        self.assertTrue(righe, f"il notebook non e' arrivato in fondo:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
        ris = json.loads(righe[-1][len("RISULTATO "):])
        self.assertIn("tf_keras", ris["keras"])
        ns = {}
        exec(IMPRONTA, ns)
        for nome, cartella, pesi in modelli:
            model, conf, _ = inf.carica_modello(cartella, pesi)
            D = til.larghezza_ingresso(conf)
            locale = ns["impronta"](model, D)
            with self.subTest(modello=nome, verso="pesi locali (Keras 3) caricati su Colab (tf_keras)"):
                self.assertTrue(np.allclose(np.array(ris["impronte"][nome]), locale, rtol=1e-4, atol=1e-5))
            with self.subTest(modello=nome, verso="pesi salvati su Colab (tf_keras) caricati in locale"):
                m2 = til.build_model_from_config(conf, tabella_corrente=model.cell._corrente)
                inf.carica_pesi(m2, os.path.join(tmp, nome + ".weights.h5"))
                self.assertTrue(np.allclose(ns["impronta"](m2, D), locale, rtol=1e-6, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
