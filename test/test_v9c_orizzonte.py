"""Test della v9c ("base corrente" con fiducia), del punteggio a orizzonte con il cancello, dei buchi nel
segnale e della loro valutazione in valutazione/test_anomalie.py. Usano gli aiuti di test_marcs.py.

Uso, dalla radice del repo con la venv del progetto:
    python -m unittest discover -s test -v
"""
import json
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training" / "solo_training_locale"))
sys.path.insert(0, str(REPO / "test"))
import train_in_locale as til  # noqa: E402
import inferenza_locale as inf  # noqa: E402
from test_marcs import NODO_MS, stats_finte, traccia  # noqa: E402

tf = til.tf
CK = REPO / "training" / "checkpoints"
V5_DIR = CK / "300s_v5"
V9C_DIR = CK / "300s_v9c_36"


def chiave(lat, lon, cog_gradi, passo, S=32):
    """Chiave casella-settore come la calcola la cella (float32 come TF)."""
    f = np.float32
    sett = int(np.floor((cog_gradi % 360) / (360 / S))) % S
    iy = int(np.floor(f(lat) / f(passo))) + 100000
    ix = int(np.floor(f(lon) / f(passo))) + 100000
    return (iy * 1000000 + ix) * S + sett


def tabella(celle=(), passo=0.02, S=32):
    """celle: (lat, lon, cog, giro dello spostamento, giro della COG), gradi. Vuota: nessun giro."""
    righe = sorted((chiave(la, lo, c, passo, S), np.radians(gs), np.radians(gc)) for la, lo, c, gs, gc in celle)
    return {"S": S, "parametri": {"sog_giro": [1.0, 2.0]},
            "livelli": [(passo, np.array([r[0] for r in righe], np.int64), np.array([r[1] for r in righe], np.float32),
                         np.array([r[2] for r in righe], np.float32))]}


class TestBaseCorrente(unittest.TestCase):
    """v9: la base segue il giro medio delle navi passate nella stessa casella con la stessa direzione;
    v9c: la rete decide quanto fidarsi (fiducia), in previsione la fiducia e' fissa."""

    LAT, LON = 55.51, 11.01                        # in mezzo a una casella da 0,02 gradi

    @classmethod
    def setUpClass(cls):
        cls.stats = stats_finte()
        cls.fo = til.FEATURE_ORDER
        cfg = til.Config(base_generativa="dritta_tempo")
        cls.conf5 = json.loads(json.dumps(til.model_config_dict(cfg, cls.stats, cls.fo)))
        cls.conf9 = dict(cls.conf5, base_corrente={"file": "tabella_corrente.npz", "sog_giro": [1.0, 2.0],
                                                   "fiducia": True, "fiducia_previsione": 1.0})
        cls.tab = tabella([(cls.LAT, cls.LON, 90.0, -8.0, -10.0)])

    def punto(self, sog, cog=90.0, dt=300.0):
        """Un punto normalizzato (1, 8) in mezzo alla casella della tabella."""
        fo = self.fo
        r = np.zeros((1, 1, len(fo)), np.float32)
        r[0, 0, fo.index("Latitude")], r[0, 0, fo.index("Longitude")] = self.LAT, self.LON
        r[0, 0, fo.index("SOG")], r[0, 0, fo.index("delta_t")] = sog, dt
        r[0, 0, fo.index("COG_sin")], r[0, 0, fo.index("COG_cos")] = np.sin(np.radians(cog)), np.cos(np.radians(cog))
        return tf.constant(til.normalize_sequences(r, self.stats, fo)[0])

    def den(self, v):
        return inf.denormalizza(np.asarray(v)[None], self.stats, self.fo)[0, 0]

    def test_tabella_vuota_e_la_v5(self):
        cell = til.build_model_from_config(self.conf9, random_seed=7, tabella_corrente=tabella()).cell
        x = tf.constant(np.random.default_rng(0).normal(0, 1, (6, 8)), tf.float32)
        self.assertTrue(np.allclose(cell.media_base_corrente(x).numpy(), cell.media_base(x).numpy(), atol=1e-4))

    def test_giro_della_tabella(self):
        """10 nodi verso est, giro -8 gradi: 1543 m lungo 82 gradi, COG nuova 80; sotto 1 nodo niente giro,
        a 1,5 nodi meta' giro."""
        fo = self.fo
        cell = til.build_model_from_config(self.conf9, random_seed=7, tabella_corrente=self.tab).cell
        b = self.den(cell.media_base_corrente(self.punto(10.0)).numpy())
        d = 10 * NODO_MS * 300
        self.assertAlmostEqual(b[fo.index("dN")], d * np.cos(np.radians(82)), delta=1.0)
        self.assertAlmostEqual(b[fo.index("dE")], d * np.sin(np.radians(82)), delta=1.0)
        self.assertAlmostEqual(np.degrees(np.arctan2(b[fo.index("COG_sin")], b[fo.index("COG_cos")])), 80.0, delta=0.01)
        b = self.den(cell.media_base_corrente(self.punto(0.5)).numpy())
        self.assertAlmostEqual(b[fo.index("dN")], 0.0, delta=0.05)
        b = self.den(cell.media_base_corrente(self.punto(1.5)).numpy())
        d = 1.5 * NODO_MS * 300
        self.assertAlmostEqual(np.degrees(np.arctan2(b[fo.index("dE")], b[fo.index("dN")])), 86.0, delta=0.05)
        # direzione in un altro settore della stessa casella: nessun giro
        b = self.den(cell.media_base_corrente(self.punto(10.0, cog=0.0)).numpy())
        self.assertAlmostEqual(b[fo.index("dE")], 0.0, delta=0.5)

    def test_fiducia(self):
        """Fiducia appresa a zero = segue la tabella (= fiducia 1); fiducia 0 = base v5; il Dense conta."""
        fo = self.fo
        cell = til.build_model_from_config(self.conf9, random_seed=7, tabella_corrente=self.tab).cell
        rng = np.random.default_rng(0)
        z = tf.constant(rng.normal(0, 1, (1, self.conf9["encoded_latent_size"])), tf.float32)
        h = tf.constant(rng.normal(0, 1, (1, self.conf9["rnn_hidden_size"])), tf.float32)
        xp, xt = self.punto(10.0), self.punto(10.0)
        rete = cell.generative(z, h).mean().numpy()
        base = lambda **k: self.den(cell.generativa(z, h, xp, xt, **k).mean().numpy() - rete)
        appresa, uno, zero = base(), base(fiducia=1.0), base(fiducia=0.0)
        self.assertTrue(np.allclose(appresa, uno, atol=1e-3))
        self.assertAlmostEqual(appresa[fo.index("dN")], 10 * NODO_MS * 300 * np.cos(np.radians(82)), delta=1.0)
        self.assertAlmostEqual(zero[fo.index("dN")], 0.0, delta=0.5)
        cell.fiducia.bias.assign([-1.0, -1.0])                 # fiducia appresa 0
        self.assertTrue(np.allclose(base(), zero, atol=1e-3))
        cell.fiducia.bias.assign([0.0, 0.0])

    def test_salva_ricarica_e_previsione(self):
        m = til.build_model_from_config(self.conf9, random_seed=7, tabella_corrente=self.tab)
        m.cell.fiducia.bias.assign([-0.6, -0.8])
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "weights"))
            m.save_weights(os.path.join(tmp, "weights", "weights_best.weights.h5"))
            json.dump(self.conf9, open(os.path.join(tmp, "config.json"), "w"))
            json.dump(self.stats, open(os.path.join(tmp, "normalization_stats.json"), "w"))
            til.salva_tabella_corrente(self.tab, os.path.join(tmp, "tabella_corrente.npz"))
            model, conf, stats = inf.carica_modello(tmp, "best")
        self.assertEqual(model.cell.fiducia_previsione, 1.0)
        self.assertTrue(np.allclose(model.cell.fiducia.bias.numpy(), [-0.6, -0.8]))
        xp = self.punto(10.0)
        self.assertTrue(np.allclose(model.cell.media_base_corrente(xp).numpy(), m.cell.media_base_corrente(xp).numpy()))
        with self.assertRaises(ValueError):
            til.build_model_from_config(self.conf9)                       # senza tabella
        fin = inf.finestre_da_traccia(traccia(40), conf, stats)
        out = inf.punteggi_a_lotti(model, fin["x"], fin["mask"], campioni=4)
        self.assertTrue(np.isfinite(out["elbo"][fin["mask"][:, 1:] > 0]).all())
        p = np.asarray(inf.funzioni_inferenza(model, 4)["proietta"](fin["x"][:1], 20, 5, True))
        self.assertEqual(p.shape, (1, 5, 8))
        self.assertTrue(np.isfinite(p).all())

    @unittest.skipUnless((V9C_DIR / "tabella_corrente.npz").exists(), "checkpoint v9c non presente")
    def test_carica_la_v9c_vera(self):
        model, conf, stats = inf.carica_modello(str(V9C_DIR), "best")
        self.assertTrue(model.cell.usa_fiducia)
        self.assertEqual(model.cell.fiducia_previsione, 1.0)
        fin = inf.finestre_scorrevoli(traccia(40), conf, stats)
        out = inf.punteggi_a_lotti(model, fin["x"][-2:], fin["mask"][-2:], campioni=4)
        self.assertTrue(np.isfinite(out["elbo"][fin["mask"][-2:, 1:] > 0]).all())


@unittest.skipUnless((V5_DIR / "config.json").exists(), "checkpoint v5 non presente")
class TestOrizzonte(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats = inf.carica_modello(str(V5_DIR), "best")
        cls.soglie = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": -1e9, "n_punti": 0,
                      "celle": {}, "estrema": -1e9, "scorrevole": True}
        cls.so = {"minuti": 30, "passi": 6, "traiettorie": 4, "sog_cancello": 2.0, "quantile": 5e-4,
                  "origine_min": inf.PASSI_RISCALDAMENTO, "soglia": 1e9}

    def test_passi(self):
        self.assertEqual(inf.passi_orizzonte(self.conf), 6)
        self.assertEqual(inf.passi_orizzonte(dict(self.conf, cadence_sec=30)), 60)
        self.assertEqual(inf.passi_orizzonte(self.conf, minuti=60), 12)

    def test_forme_e_punti_mancanti(self):
        fin = inf.finestre_da_traccia(traccia(40), self.conf, self.stats)     # finestre di 32 e di 8 punti
        P = inf.punteggi_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"],
                                   np.array([[3, 25, 26], [0, 1, 3]]), traiettorie=4)
        self.assertEqual(P.shape, (2, 3))
        self.assertTrue(np.isfinite(P[0, :2]).all())
        self.assertTrue(np.isnan(P[0, 2]))                 # 26 + 6 = 32: fuori dalla finestra
        self.assertTrue(np.isfinite(P[1, :2]).all())       # 0 + 6 e 1 + 6 dentro gli 8 punti
        self.assertTrue(np.isnan(P[1, 2]))                 # 3 + 6 = 9: oltre i punti veri
        self.assertTrue((P[np.isfinite(P)] <= 0).all())

    def test_inversione_di_rotta(self):
        """Nave che dal punto 11 torna indietro: dopo 30 minuti e' 18 km da dove il modello la aspettava."""
        dritta = traccia(32)
        p10 = dritta.iloc[10]
        indietro = traccia(22, lat0=p10.Latitude, lon0=p10.Longitude, cog=180.0, inizio=str(p10.Timestamp))
        inversa = pd.concat([dritta.iloc[:11], indietro.iloc[1:]], ignore_index=True)
        P = []
        for df in (dritta, inversa):
            fin = inf.finestre_da_traccia(df, self.conf, self.stats)
            tf.random.set_seed(0)
            P.append(inf.punteggi_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"],
                                            np.array([[10]]), traiettorie=8)[0, 0])
        self.assertLess(P[1], -10.0)
        self.assertLess(P[1], 3 * P[0])

    def test_soglia(self):
        fin = inf.finestre_da_traccia(traccia(64), self.conf, self.stats)
        so = inf.soglia_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"], traiettorie=4)
        self.assertEqual(so["n_punti"], 2 * (32 - 6 - inf.PASSI_RISCALDAMENTO))
        self.assertTrue(np.isfinite(so["soglia"]))
        json.dumps(so)
        with self.assertRaises(ValueError):
            inf.soglia_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"], traiettorie=4,
                                 sog_cancello=100.0)

    def test_fuori_rotta_e_cancello(self):
        """Con la soglia altissima ogni punto con l'origine valida e la nave a >= 2 nodi e' fuori rotta."""
        H = self.so["passi"]
        soglie = dict(self.soglie, orizzonte=self.so)
        r = inf.rileva_anomalie_traccia(traccia(40, sog=10), self.model, self.conf, self.stats, soglie, campioni=4)
        k = H + inf.PASSI_RISCALDAMENTO
        self.assertTrue(r.fuori_rotta[k:].all() and not r.fuori_rotta[:k].any())
        self.assertTrue(np.isfinite(r.punteggio_orizzonte[k:]).all() and r.punteggio_orizzonte[:k].isna().all())
        self.assertTrue(np.array_equal(r.anomalia.to_numpy(), r.fuori_rotta.to_numpy()))
        lenta = inf.rileva_anomalie_traccia(traccia(40, sog=1.5), self.model, self.conf, self.stats, soglie,
                                            campioni=4)
        self.assertFalse(lenta.fuori_rotta.any())
        self.assertTrue(lenta.punteggio_orizzonte.isna().all())
        senza = inf.rileva_anomalie_traccia(traccia(40, sog=10), self.model, self.conf, self.stats, self.soglie,
                                            campioni=4)
        self.assertFalse(senza.fuori_rotta.any() or senza.anomalia.any())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cons = inf.rileva_anomalie_traccia(traccia(40, sog=10), self.model, self.conf, self.stats,
                                               dict(soglie, scorrevole=False), campioni=4, scorrevole=False)
        self.assertTrue(any("orizzonte" in str(x.message) for x in w))
        self.assertFalse(cons.fuori_rotta.any())

    def test_buco_nel_segnale(self):
        """Punto estremo dopo 25 minuti senza ping: buco nel segnale, non anomalia; con BUCO_SEGNALE_S None
        torna anomalia. L'a contrario e' spento (tutti i punti 'fermi') per guardare solo il punto estremo."""
        df = traccia(40, sog=10)
        df.loc[20:, "Timestamp"] += np.timedelta64(20, "m")
        tutto_estremo = dict(self.soglie, globale=1e9, estrema=1e9)
        vecchi = inf.SOG_FERMO_CONTRARIO, inf.BUCO_SEGNALE_S
        inf.SOG_FERMO_CONTRARIO = 1e9
        try:
            r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, tutto_estremo, campioni=4)
            inf.BUCO_SEGNALE_S = None
            r0 = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, tutto_estremo, campioni=4)
        finally:
            inf.SOG_FERMO_CONTRARIO, inf.BUCO_SEGNALE_S = vecchi
        k = inf.PASSI_RISCALDAMENTO + 1
        self.assertTrue(r.estremo[k:].all())
        self.assertEqual(np.flatnonzero(r.buco_segnale.to_numpy()).tolist(), [20])
        atteso = r.estremo.to_numpy().copy()
        atteso[20] = False
        self.assertTrue(np.array_equal(r.anomalia.to_numpy(), atteso))
        self.assertFalse(r0.buco_segnale.any())
        self.assertTrue(np.array_equal(r0.anomalia.to_numpy(), r0.estremo.to_numpy()))


V1_DIR = CK / "300s"


@unittest.skipUnless((V1_DIR / "weights" / "weights_epoch040.weights.h5").exists() and (V5_DIR / "config.json").exists(),
                     "checkpoint v1 o v5 non presente")
class TestOrizzonteSoloSeServe(unittest.TestCase):
    """soglie_da_validazione: l'orizzonte c'e' per default solo se il modello ha Lat/Lon/dN/dE. La v1 non
    ha dN e dE: le sue soglie restano senza orizzonte (prima della correzione andavano in errore)."""

    def soglie(self, cartella, pesi, **kw):
        model, conf, stats = inf.carica_modello(str(cartella), pesi)
        fin = inf.finestre_da_traccia(traccia(64), conf, stats)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sequences_validation.npz")
            np.savez(p, x=fin["x"], mask=fin["mask"])
            return inf.soglie_da_validazione(model, conf, stats, p, campioni=2, **kw)

    def test_v1_senza_orizzonte(self):
        self.assertNotIn("orizzonte", self.soglie(V1_DIR, "40"))
        with self.assertRaises(ValueError):
            self.soglie(V1_DIR, "40", orizzonte=True)

    def test_v5_con_orizzonte(self):
        self.assertIn("orizzonte", self.soglie(V5_DIR, "best"))
        self.assertNotIn("orizzonte", self.soglie(V5_DIR, "best", orizzonte=False))
        self.assertNotIn("orizzonte", self.soglie(V5_DIR, "best", scorrevole=False))   # finestre consecutive: non serve


@unittest.skipUnless((V5_DIR / "config.json").exists(), "checkpoint v5 non presente")
class TestValutazioneOrizzonte(unittest.TestCase):
    """valutazione/test_anomalie.py: fuori rotta e buchi segnano gli stessi punti di rileva_anomalie_traccia."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        spec = importlib.util.spec_from_file_location("test_anomalie_valutazione", REPO / "valutazione" / "test_anomalie.py")
        cls.ta = importlib.util.module_from_spec(spec)
        prima = list(sys.path)
        spec.loader.exec_module(cls.ta)
        sys.path[:] = prima
        cls.model, cls.conf, cls.stats = inf.carica_modello(str(V5_DIR), "best")
        cls.so = {"minuti": 30, "passi": 6, "traiettorie": 4, "sog_cancello": 2.0, "quantile": 5e-4,
                  "origine_min": inf.PASSI_RISCALDAMENTO, "soglia": 1e9}

    def grezza(self, df):
        x, m, esito = til.window_to_raw_sequence(df, 32, til.FEATURE_ORDER, None, drop_moored=False)
        self.assertEqual(esito, "ok")
        return x[None], m[None]

    def test_fuori_rotta_come_rileva(self):
        soglie = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": -1e9, "n_punti": 0, "celle": {},
                  "estrema": -1e9, "scorrevole": True, "orizzonte": self.so}
        for sog in (10.0, 1.5):
            df = traccia(32, sog=sog)
            raw, m = self.grezza(df)
            F, V = self.ta.fuori_rotta(inf, self.model, self.conf, self.stats, raw, m, self.so, til.FEATURE_ORDER)
            r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, soglie, campioni=4)
            with self.subTest(sog=sog):
                self.assertTrue(np.array_equal(F[0], r.fuori_rotta.to_numpy()))
                self.assertTrue(np.array_equal(V[0], np.isfinite(r.punteggio_orizzonte.to_numpy())))
                self.assertEqual(int(V.sum()), 32 - 6 - inf.PASSI_RISCALDAMENTO if sog >= 2 else 0)

    def test_buchi_come_rileva(self):
        df = traccia(32, sog=10)
        df.loc[20:, "Timestamp"] += np.timedelta64(20, "m")
        raw, _ = self.grezza(df)
        self.assertEqual(np.flatnonzero(self.ta.buchi(inf, raw, til.FEATURE_ORDER)[0]).tolist(), [20])
        vecchio = inf.BUCO_SEGNALE_S
        inf.BUCO_SEGNALE_S = None
        try:
            self.assertFalse(self.ta.buchi(inf, raw, til.FEATURE_ORDER).any())
        finally:
            inf.BUCO_SEGNALE_S = vecchio


class TestVisoreStati(unittest.TestCase):
    """valutazione/visore_inferenza.py: una lettera per punto, con fuori rotta e buchi nel segnale."""

    def test_lettere(self):
        import importlib.util
        prima = list(sys.path)
        sys.path.insert(0, str(REPO / "valutazione"))
        try:
            spec = importlib.util.spec_from_file_location("visore_inferenza", REPO / "valutazione" / "visore_inferenza.py")
            vis = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(vis)
        finally:
            sys.path[:] = prima
        F, T = False, True
        #        salto estremo buco fuori anomalia sospetto esito          punteggio storia  atteso
        righe = [(T, F, F, F, T, F, "salto", np.nan, -1, "x"),
                 (F, T, T, F, T, T, "ok", -20.0, 10, "a"),     # buco, ma anche a contrario: e' un'anomalia
                 (F, T, T, F, F, T, "ok", -20.0, 10, "b"),     # buco e basta: segnalato, non anomalia
                 (F, T, F, F, T, T, "ok", -20.0, 10, "e"),
                 (F, F, F, T, T, F, "ok", 5.0, 10, "f"),
                 (F, F, F, F, F, T, "ok", -2.0, 10, "s"),
                 (F, F, F, F, F, F, "ormeggiata", np.nan, 10, "m"),
                 (F, F, F, F, F, F, "ok", 5.0, 10, "o"),
                 (F, F, F, F, F, F, "ok", 5.0, 2, "-")]
        det = pd.DataFrame(righe, columns=["salto_impossibile", "estremo", "buco_segnale", "fuori_rotta", "anomalia",
                                           "sospetto", "esito_finestra", "punteggio", "storia", "atteso"])
        self.assertEqual(vis.stato_punti(det, len(det), np.arange(len(det))), "".join(det["atteso"]))


NUOVE_COSTANTI = ["ORIZZONTE_MINUTI", "ORIZZONTE_TRAIETTORIE", "SOG_CANCELLO_ORIZZONTE", "QUANTILE_ORIZZONTE",
                  "BUCO_SEGNALE_S", "SOG_FERMO_CONTRARIO", "FEATURE_ORIZZONTE"]

IMPRONTA_BASE = r'''
def impronta_base(model, D, T=32):
    """Medie del generativo con la base del modello: fiducia appresa e, per la v9c, fiducia 1."""
    cell = model.cell
    tf = sys.modules["tensorflow"]
    rng = np.random.default_rng(1)
    x = tf.constant(rng.normal(0, 0.5, (3, T, D)), tf.float32)
    (h, c), lat = cell.get_initial_state(3)
    out = []
    for t in range(1, T):
        xpe = cell.data_feat_extractor(x[:, t - 1])
        r, (h, c) = cell.rnn_cell(tf.concat([xpe, lat], -1), states=[h, c])
        pr = cell.prior(r)
        q = cell.approx_posterior(r, cell.data_feat_extractor(x[:, t]), prior_mu=pr.loc)
        lat = cell.latent_feat_extractor(q.loc)
        out.append(cell.generativa(lat, r, x[:, t - 1], x[:, t]).mean().numpy())
        if getattr(cell, "usa_fiducia", False):
            out.append(cell.generativa(lat, r, x[:, t - 1], x[:, t], fiducia=1.0).mean().numpy())
    return np.stack(out).ravel()
'''


class TestNotebookV9c(unittest.TestCase):
    """Il notebook Colab ha le costanti nuove uguali agli script e, con tf_keras (Colab), la base del
    generativo della v5 e della v9c (tabella corrente e fiducia) da' gli stessi numeri dello script (Keras 3)."""

    def test_costanti_nuove_uguali_agli_script(self):
        import test_marcs as tm
        nb = tm.costanti([tm.senza_magie(s) for s in tm.celle_codice()], NUOVE_COSTANTI)
        sc = tm.costanti(tm.SCRIPT, NUOVE_COSTANTI)
        self.assertEqual(sorted(nb), sorted(NUOVE_COSTANTI))
        for nome in NUOVE_COSTANTI:
            with self.subTest(costante=nome):
                self.assertEqual(nb[nome], sc[nome])

    def test_v5_e_v9c_con_tf_keras_come_su_colab(self):
        import subprocess
        import test_marcs as tm
        modelli = [[n, str(d), "best"] for n, d in (("v5", V5_DIR), ("v9c", V9C_DIR))
                   if (d / "weights" / "weights_best.weights.h5").exists()]
        if not modelli:
            self.skipTest("checkpoint v5 e v9c non presenti")
        esegui = tm.ESEGUI_NOTEBOOK.replace(
            '    ris["impronte"][nome] = impronta(model, ns["larghezza_ingresso"](conf)).tolist()\n',
            '    ris["impronte"][nome] = impronta(model, ns["larghezza_ingresso"](conf)).tolist()\n'
            '    ris.setdefault("base", {})[nome] = impronta_base(model, ns["larghezza_ingresso"](conf)).tolist()\n')
        self.assertNotEqual(esegui, tm.ESEGUI_NOTEBOOK)
        env = dict(os.environ, TF_USE_LEGACY_KERAS="1", TF_CPP_MIN_LOG_LEVEL="3")
        tmp = tempfile.mkdtemp()
        p = subprocess.run([sys.executable, "-c", IMPRONTA_BASE + esegui, str(tm.NB_PATH), json.dumps(modelli), tmp],
                           capture_output=True, text=True, env=env, cwd=str(REPO), timeout=900)
        righe = [l for l in p.stdout.splitlines() if l.startswith("RISULTATO ")]
        self.assertTrue(righe, f"il notebook non e' arrivato in fondo:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}")
        ris = json.loads(righe[-1][len("RISULTATO "):])
        self.assertIn("tf_keras", ris["keras"])
        ns = {}
        exec(tm.IMPRONTA + IMPRONTA_BASE, ns)
        for nome, cartella, pesi in modelli:
            model, conf, _ = inf.carica_modello(cartella, pesi)
            for chiave, f in (("impronte", ns["impronta"]), ("base", ns["impronta_base"])):
                with self.subTest(modello=nome, impronta=chiave, verso="pesi locali caricati su Colab"):
                    self.assertTrue(np.allclose(np.array(ris[chiave][nome]), f(model, conf["data_dim"]),
                                                rtol=1e-4, atol=1e-4))
            tab = None
            if conf.get("base_corrente"):
                tab = til.leggi_tabella_corrente(os.path.join(cartella, conf["base_corrente"]["file"]))
            m2 = til.build_model_from_config(conf, tabella_corrente=tab)
            inf.carica_pesi(m2, os.path.join(tmp, nome + ".weights.h5"))
            with self.subTest(modello=nome, verso="pesi salvati su Colab caricati in locale"):
                self.assertTrue(np.allclose(ns["impronta_base"](m2, conf["data_dim"]),
                                            ns["impronta_base"](model, conf["data_dim"]), rtol=1e-6, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
