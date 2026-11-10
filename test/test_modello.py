"""Test del modello: pavimento della sigma, configurazione e caricamento, base "va dritta" con l'ora vera,
tabella corrente e fiducia, training da terminale (anche ripreso) e il modello del repository
(training/solo_training_locale: modello.py, tabella_corrente.py, allenamento.py, train_in_locale.py).

    python -m unittest discover -s test -v
"""

import contextlib
import io
import json
import os
import tempfile
import unittest

import numpy as np

from comuni import (FO, MODELLO_DIR, M_PER_GRADO, NODO_MS, c_e_il_modello, chiave, conf_finta, inf,
                    leggi_tabella_corrente, modello_finto, salva_cartella, salva_tabella_corrente, stats_finte,
                    tabella, tf, til, traccia)
import tabella_corrente as tc  # noqa: E402


def den(v, stats):
    """Un punto normalizzato (1, D) -> vettore in unita' fisiche."""
    return inf.denormalizza(np.asarray(v)[None], stats, FO)[0, 0]


def latente_e_memoria(conf, n=1, seme=0):
    rng = np.random.default_rng(seme)
    z = tf.constant(rng.normal(0, 1, (n, conf["encoded_latent_size"])), tf.float32)
    h = tf.constant(rng.normal(0, 1, (n, conf["rnn_hidden_size"])), tf.float32)
    return z, h


class TestPavimentoSigma(unittest.TestCase):
    def test_conversione_unita_fisiche(self):
        stats = stats_finte()
        p = til.sigma_floor_normalized(stats, FO)
        self.assertAlmostEqual(p[FO.index("Latitude")], 500 / M_PER_GRADO / stats["Latitude"]["std"], places=8)
        lon = 500 / (M_PER_GRADO * np.cos(np.radians(stats["Latitude"]["mean"]))) / stats["Longitude"]["std"]
        self.assertAlmostEqual(p[FO.index("Longitude")], lon, places=8)
        self.assertAlmostEqual(p[FO.index("dN")], 10 / stats["dN"]["std"], places=8)
        self.assertAlmostEqual(p[FO.index("SOG")], 0.1 / stats["SOG"]["std"], places=8)

    def test_il_generativo_rispetta_il_pavimento(self):
        model, conf, _, _ = modello_finto(seme=1)
        rng = np.random.default_rng(0)
        z = tf.constant(rng.normal(0, 3, (64, conf["encoded_latent_size"])), tf.float32)
        h = tf.constant(rng.normal(0, 3, (64, conf["rnn_hidden_size"])), tf.float32)
        scala = model.cell.generative(z, h).scale.numpy()
        self.assertTrue(np.all(scala >= np.array(conf["generative_sigma_min"], np.float32) * (1 - 1e-6)))


class TestConfigurazione(unittest.TestCase):
    def test_salva_e_ricarica(self):
        m1, conf, stats, tab = modello_finto(seme=3)
        self.assertEqual(conf["feature_order"], FO)
        self.assertEqual(conf["data_dim"], 8)
        with tempfile.TemporaryDirectory() as tmp:
            salva_cartella(tmp, m1, conf, stats, tab)
            m2, conf2, stats2 = inf.carica_modello(tmp, "best")
            m3, _ = til.modello_da_cartella(tmp, "best")
        self.assertEqual((conf2, stats2), (conf, stats))
        for a, b, c in zip(m1.weights, m2.weights, m3.weights):
            self.assertTrue(np.array_equal(a.numpy(), b.numpy()) and np.array_equal(a.numpy(), c.numpy()))

    def test_config_di_un_altro_modello(self):
        _, conf, _, tab = modello_finto()
        for altra in (dict(conf, base_generativa="dritta"), dict(conf, base_corrente=None),
                      dict(conf, base_corrente=dict(conf["base_corrente"], fiducia=False))):
            with self.assertRaises(ValueError):
                til.build_model_from_config(altra, tabella_corrente=tab)
        with self.assertRaises(ValueError):
            til.build_model_from_config(conf)                     # senza tabella

    def test_parametri(self):
        model, _, _, _ = modello_finto()
        n = til.conta_parametri(model)
        self.assertEqual(n["fiducia"], 2 * (32 + 64) + 2)       # Dense(2) su latente codificato + memoria
        self.assertEqual(n["totale"], sum(v for k, v in n.items() if k != "totale"))


class TestBaseDritta(unittest.TestCase):
    """Il generativo parte dalla regola "va dritta" (stessa SOG e COG, spostamento = SOG x tempo) e la rete
    impara la correzione. Con la tabella vuota la base e' proprio questa."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats, _ = modello_finto(seme=7)
        cls.cell = cls.model.cell

    def test_media_base_va_dritta(self):
        x, _, _ = til.window_to_raw_sequence(traccia(3, sog=10, cog=90), 32, FO, 3600, False)
        xn = til.normalize_sequences(x[1:2], self.stats, FO)                # punto 1: delta_t 300 s
        b = den(self.cell.media_base(tf.constant(xn)).numpy(), self.stats)
        self.assertAlmostEqual(b[FO.index("dN")], 0.0, delta=0.5)
        self.assertAlmostEqual(b[FO.index("dE")], 10 * NODO_MS * 300, delta=0.5)
        self.assertAlmostEqual(b[FO.index("SOG")], 10.0, places=3)
        self.assertAlmostEqual(b[FO.index("delta_t")], 300.0, places=2)
        # la posizione di base e' il punto dopo della traccia dritta
        self.assertAlmostEqual(b[FO.index("Latitude")], x[2, FO.index("Latitude")], delta=1e-5)
        self.assertAlmostEqual(b[FO.index("Longitude")], x[2, FO.index("Longitude")], delta=1e-5)

    def test_la_rete_aggiunge_la_correzione(self):
        z, h = latente_e_memoria(self.conf, 4)
        b = tf.constant(np.random.default_rng(1).normal(0, 1, (4, 8)), tf.float32)
        d = self.cell.generative(z, h, base=b).mean().numpy() - self.cell.generative(z, h).mean().numpy()
        self.assertTrue(np.allclose(d, b.numpy(), atol=1e-5))

    def test_tempo_vero_del_punto_nuovo(self):
        """Con il punto osservato la base usa il suo delta_t (ping dopo 600 s invece di 300: 3086 m invece di
        1543), il delta_t della base resta quello di prima; in previsione usa il delta_t previsto."""
        x, _, _ = til.window_to_raw_sequence(traccia(3, sog=10, cog=90), 32, FO, 3600, False)
        x[2, FO.index("delta_t")] = 600.0
        xn = til.normalize_sequences(x, self.stats, FO)
        x_prev, x_t = tf.constant(xn[1:2]), tf.constant(xn[2:3])
        z, h = latente_e_memoria(self.conf)
        rete = self.cell.generative(z, h).mean().numpy()                  # solo la correzione
        b = den(self.cell.generativa(z, h, x_prev, x_t).mean().numpy() - rete, self.stats)
        self.assertAlmostEqual(b[FO.index("dE")], 10 * NODO_MS * 600, delta=0.5)
        self.assertAlmostEqual(b[FO.index("dN")], 0.0, delta=0.5)
        self.assertAlmostEqual(b[FO.index("delta_t")], 300.0, places=2)
        # in previsione il tempo e' il delta_t previsto (base col delta_t di prima + correzione della rete)
        prima = self.cell.generative(z, h, base=self.cell.media_base(x_prev)).mean().numpy()
        dt_prev = den(prima, self.stats)[FO.index("delta_t")]
        b = den(self.cell.generativa(z, h, x_prev).mean().numpy() - rete, self.stats)
        self.assertAlmostEqual(b[FO.index("dE")], 10 * NODO_MS * max(dt_prev, 0.0), delta=0.5)


class TestBaseCorrente(unittest.TestCase):
    """La base segue il giro medio delle navi passate nella stessa casella con la stessa direzione; la rete
    decide quanto fidarsi (fiducia), in previsione la fiducia e' fissa a 1."""

    LAT, LON = 55.51, 11.01                        # in mezzo a una casella da 0,02 gradi

    @classmethod
    def setUpClass(cls):
        cls.stats = stats_finte()
        cls.tab = tabella([(cls.LAT, cls.LON, 90.0, -8.0, -10.0)])
        cls.conf = conf_finta(cls.stats, cls.tab)

    def cella(self, tab=None):
        return til.build_model_from_config(self.conf, random_seed=7,
                                           tabella_corrente=self.tab if tab is None else tab).cell

    def punto(self, sog, cog=90.0, dt=300.0):
        """Un punto normalizzato (1, 8) in mezzo alla casella della tabella."""
        r = np.zeros((1, 1, len(FO)), np.float32)
        r[0, 0, FO.index("Latitude")], r[0, 0, FO.index("Longitude")] = self.LAT, self.LON
        r[0, 0, FO.index("SOG")], r[0, 0, FO.index("delta_t")] = sog, dt
        r[0, 0, FO.index("COG_sin")], r[0, 0, FO.index("COG_cos")] = np.sin(np.radians(cog)), np.cos(np.radians(cog))
        return tf.constant(til.normalize_sequences(r, self.stats, FO)[0])

    def test_tabella_vuota_e_va_dritta(self):
        cell = self.cella(tabella())
        x = tf.constant(np.random.default_rng(0).normal(0, 1, (6, 8)), tf.float32)
        self.assertTrue(np.allclose(cell.media_base_corrente(x).numpy(), cell.media_base(x).numpy(), atol=1e-4))

    def test_giro_della_tabella(self):
        """10 nodi verso est, giro -8 gradi: 1543 m lungo 82 gradi, COG nuova 80; sotto 1 nodo niente giro,
        a 1,5 nodi meta' giro."""
        cell = self.cella()
        b = den(cell.media_base_corrente(self.punto(10.0)).numpy(), self.stats)
        d = 10 * NODO_MS * 300
        self.assertAlmostEqual(b[FO.index("dN")], d * np.cos(np.radians(82)), delta=1.0)
        self.assertAlmostEqual(b[FO.index("dE")], d * np.sin(np.radians(82)), delta=1.0)
        self.assertAlmostEqual(np.degrees(np.arctan2(b[FO.index("COG_sin")], b[FO.index("COG_cos")])), 80.0,
                               delta=0.01)
        b = den(cell.media_base_corrente(self.punto(0.5)).numpy(), self.stats)
        self.assertAlmostEqual(b[FO.index("dN")], 0.0, delta=0.05)
        b = den(cell.media_base_corrente(self.punto(1.5)).numpy(), self.stats)
        self.assertAlmostEqual(np.degrees(np.arctan2(b[FO.index("dE")], b[FO.index("dN")])), 86.0, delta=0.05)
        # direzione in un altro settore della stessa casella: nessun giro
        b = den(cell.media_base_corrente(self.punto(10.0, cog=0.0)).numpy(), self.stats)
        self.assertAlmostEqual(b[FO.index("dE")], 0.0, delta=0.5)

    def test_fiducia(self):
        """Fiducia appresa a zero = segue la tabella (= fiducia 1); fiducia 0 = va dritta; il Dense conta."""
        cell = self.cella()
        z, h = latente_e_memoria(self.conf)
        xp, xt = self.punto(10.0), self.punto(10.0)
        rete = cell.generative(z, h).mean().numpy()
        base = lambda **k: den(cell.generativa(z, h, xp, xt, **k).mean().numpy() - rete, self.stats)  # noqa: E731
        appresa, uno, zero = base(), base(fiducia=1.0), base(fiducia=0.0)
        self.assertTrue(np.allclose(appresa, uno, atol=1e-3))
        self.assertAlmostEqual(appresa[FO.index("dN")], 10 * NODO_MS * 300 * np.cos(np.radians(82)), delta=1.0)
        self.assertAlmostEqual(zero[FO.index("dN")], 0.0, delta=0.5)
        cell.fiducia.bias.assign([-1.0, -1.0])                 # fiducia appresa 0
        self.assertTrue(np.allclose(base(), zero, atol=1e-3))

    def test_salva_ricarica_e_previsione(self):
        m = til.build_model_from_config(self.conf, random_seed=7, tabella_corrente=self.tab)
        m.cell.fiducia.bias.assign([-0.6, -0.8])
        with tempfile.TemporaryDirectory() as tmp:
            salva_cartella(tmp, m, self.conf, self.stats, self.tab)
            model, conf, stats = inf.carica_modello(tmp, "best")
        self.assertEqual(model.cell.fiducia_previsione, 1.0)
        self.assertTrue(np.allclose(model.cell.fiducia.bias.numpy(), [-0.6, -0.8]))
        xp = self.punto(10.0)
        self.assertTrue(np.allclose(model.cell.media_base_corrente(xp).numpy(),
                                    m.cell.media_base_corrente(xp).numpy()))
        fin = inf.finestre_da_traccia(traccia(40), conf, stats)
        out = inf.punteggi_a_lotti(model, fin["x"], fin["mask"], campioni=4)
        self.assertTrue(np.isfinite(out["elbo"][fin["mask"][:, 1:] > 0]).all())
        p = np.asarray(inf.funzioni_inferenza(model, 4)["proietta"](fin["x"][:1], 20, 5, True))
        self.assertEqual(p.shape, (1, 5, 8))
        self.assertTrue(np.isfinite(p).all())


class TestTabella(unittest.TestCase):
    """Costruzione della tabella dai passi di training, file e ricerca (numpy e TensorFlow uguali)."""

    LAT, LON = 55.51, 11.01

    def raw(self, n):
        """n passi uguali nella stessa casella: nave a 10 nodi verso est (COG 90) che si sposta lungo 82 gradi
        e ha COG 80 al punto dopo."""
        d = 10 * NODO_MS * 300
        uno = lambda v0, v1: np.tile([[v0, v1]], (n, 1)).astype(np.float64)  # noqa: E731
        return {"Latitude": uno(self.LAT, self.LAT), "Longitude": uno(self.LON, self.LON), "SOG": uno(10, 10),
                "COG_sin": uno(1.0, np.sin(np.radians(80))), "COG_cos": uno(0.0, np.cos(np.radians(80))),
                "dN": uno(0, d * np.cos(np.radians(82))), "dE": uno(0, d * np.sin(np.radians(82)))}

    def test_costruzione(self):
        tab = tc.costruisci_tabella(self.raw(40), np.ones((40, 2), bool))
        self.assertEqual([lv["passo"] for lv in tab["livelli"]], [0.02, 0.05, 0.1])
        a = 40 / (40 + 10)                                   # attenuazione n / (n + 10)
        for lv in tab["livelli"]:
            self.assertEqual(lv["chiavi"].tolist(), [chiave(self.LAT, self.LON, 90.0, lv["passo"])])
            self.assertAlmostEqual(float(np.degrees(lv["d"][0])), -8 * a, places=4)
            self.assertAlmostEqual(float(np.degrees(lv["dc"][0])), -10 * a, places=4)
        # sotto n_min = 5 punti la casella-settore non entra; navi lente (SOG < 1 nodo) non contano
        self.assertTrue(all(len(lv["chiavi"]) == 0
                            for lv in tc.costruisci_tabella(self.raw(4), np.ones((4, 2), bool))["livelli"]))
        lente = self.raw(40)
        lente["SOG"][:] = 0.5
        self.assertTrue(all(len(lv["chiavi"]) == 0
                            for lv in tc.costruisci_tabella(lente, np.ones((40, 2), bool))["livelli"]))

    def test_file_e_ricerca(self):
        tab = tc.costruisci_tabella(self.raw(40), np.ones((40, 2), bool))
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "tabella_corrente.npz")
            salva_tabella_corrente(tab, p)
            letta = leggi_tabella_corrente(p)
        self.assertEqual((letta["S"], letta["parametri"]), (tab["S"], tab["parametri"]))
        lat = np.array([self.LAT, self.LAT, 40.0])
        lon = np.array([self.LON, self.LON, 0.0])
        cog = np.radians([90.0, 0.0, 90.0])                  # nella casella; altro settore; altra casella
        d, dc = tc.cerca_in_tabella(letta, lat, lon, cog)
        self.assertAlmostEqual(float(d[0]), float(tab["livelli"][0]["d"][0]), places=6)
        self.assertEqual((d[1], d[2], dc[1], dc[2]), (0, 0, 0, 0))
        d_tf, dc_tf = tc.TabellaTF(letta).giri(*(tf.constant(v, tf.float32) for v in (lat, lon, cog)))
        self.assertTrue(np.allclose(d_tf.numpy(), d, atol=1e-6) and np.allclose(dc_tf.numpy(), dc, atol=1e-6))


class TestTraining(unittest.TestCase):
    """train_in_locale.main su poche sequenze finte: una epoca, poi ripreso fino alla seconda."""

    def test_training_e_ripresa(self):
        stats = stats_finte()
        xs, ms = [], []
        for k in range(48):
            x, m, _ = til.window_to_raw_sequence(traccia(32, sog=4 + k % 9, cog=(37 * k) % 360, lat0=55 + k / 50),
                                                 32, FO, 3600, False)
            xs.append(x)
            ms.append(m)
        x = til.normalize_sequences(np.stack(xs), stats, FO)
        m = np.stack(ms)
        with tempfile.TemporaryDirectory() as tmp:
            seq, mod = os.path.join(tmp, "seq"), os.path.join(tmp, "modello")
            os.makedirs(seq)
            np.savez(os.path.join(seq, "sequences.npz"), x=x[:32], mask=m[:32])
            np.savez(os.path.join(seq, "sequences_validation.npz"), x=x[32:], mask=m[32:])
            with open(os.path.join(seq, "normalization_stats.json"), "w") as f:
                json.dump(stats, f)
            with contextlib.redirect_stdout(io.StringIO()):
                til.main(["--sequenze", seq, "--cartella", mod, "--epoche", "1", "--batch", "16"])
                til.main(["--sequenze", seq, "--cartella", mod, "--epoche", "2", "--batch", "16"])
            log = open(os.path.join(mod, "training_log.csv")).read().splitlines()
            self.assertEqual([r.split(",")[0] for r in log], ["epoch", "1", "2"])
            for f in ("config.json", "normalization_stats.json", "tabella_corrente.npz", "partenza.json",
                      "last_epoch.json", "weights/weights_best.weights.h5", "weights/weights_epoch002.weights.h5"):
                self.assertTrue(os.path.exists(os.path.join(mod, f)), f)
            with open(os.path.join(mod, "dati_usati.json")) as f:
                dati = json.load(f)
            self.assertEqual(len(dati["riprese"]), 1)
            self.assertEqual(dati["riprese"][0]["epoche"], 2)
            model, conf, _ = inf.carica_modello(mod, "best")
            tab = leggi_tabella_corrente(os.path.join(mod, "tabella_corrente.npz"))
            self.assertEqual(conf, conf_finta(stats, tab) | {"epochs": 2, "batch_size": 16})
            fin = inf.finestre_da_traccia(traccia(40), conf, stats)
            out = inf.punteggi_a_lotti(model, fin["x"], fin["mask"], campioni=4)
            self.assertTrue(np.isfinite(out["elbo"][fin["mask"][:, 1:] > 0]).all())


@unittest.skipUnless(c_e_il_modello(), "manca il modello del repository (training/checkpoints/300s)")
class TestModelloDelRepository(unittest.TestCase):
    def test_config_e_pesi(self):
        model, conf, stats = inf.carica_modello(str(MODELLO_DIR), "best")
        tab = leggi_tabella_corrente(str(MODELLO_DIR / "tabella_corrente.npz"))
        atteso = json.loads(json.dumps(til.model_config_dict(til.Config(), stats, tab, 300)))
        self.assertEqual(conf, atteso)
        self.assertEqual(til.conta_parametri(model)["totale"], 86802)
        self.assertEqual(tab["parametri"], tc.PARAMETRI_TABELLA)
        fin = inf.finestre_scorrevoli(traccia(40), conf, stats)
        out = inf.punteggi_a_lotti(model, fin["x"][-2:], fin["mask"][-2:], campioni=4)
        self.assertTrue(np.isfinite(out["elbo"][fin["mask"][-2:, 1:] > 0]).all())


if __name__ == "__main__":
    unittest.main()
