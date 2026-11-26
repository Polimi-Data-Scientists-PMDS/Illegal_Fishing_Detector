"""Test dell'inferenza e del rilevamento (inferenza/inferenza_locale.py, inferenza/rileva_anomalie.py) e
della loro coerenza con la valutazione (valutazione/valuta_modello.py).

Cosa controllano: forme e indici delle finestre e delle previsioni, finestre scorrevoli, a contrario,
soglie per cella e soglie.json del modello, rilevamento sulle tracce (ormeggi, salti impossibili, punti
estremi, navi ferme, buchi nel segnale), punteggio a orizzonte e fuori rotta, rilevamento da terminale.
I test con il modello del repository (training/checkpoints/300s) si saltano se manca.

    python -m unittest discover -s test -v
"""

import contextlib
import io
import json
import os
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

from comuni import (FO, MODELLO_DIR, M_PER_GRADO, c_e_il_modello, inf, modello_finto, nave_ferma,
                    salva_cartella, tf, til, traccia)


class TestInferenza(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats, _ = modello_finto(seme=5)
        cls.fo = FO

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

    @unittest.skipUnless(c_e_il_modello(), "manca il modello del repository")
    def test_la_storia_conta(self):
        """Stessi ultimi punti, storia diversa -> previsione diversa (molto piu' del rumore)."""
        model, conf, stats = inf.carica_modello(str(MODELLO_DIR), "best")
        fo = conf["feature_order"]
        a = traccia(20, cog=0)
        b = pd.concat([traccia(18, cog=90, lat0=a.Latitude.iloc[18] - 0.02, lon0=a.Longitude.iloc[18] - 0.3),
                       a.iloc[18:]], ignore_index=True)
        b["Timestamp"] = a["Timestamp"]
        xa = til.normalize_sequences(til.window_to_raw_sequence(a, 32, fo, 3600, False)[0][None, :20], stats, fo)
        xb = til.normalize_sequences(til.window_to_raw_sequence(b, 32, fo, 3600, False)[0][None, :20], stats, fo)
        pr = inf.funzioni_inferenza(model, 256)["proietta"]
        pa1, pa2, pb = (np.asarray(pr(x, 20, 1, True))[0, 0] for x in (xa, xa, xb))
        rumore = np.abs(pa1 - pa2).sum()
        self.assertGreater(np.abs(pa1 - pb).sum(), 3 * rumore)


class TestFinestraScorrevole(unittest.TestCase):
    """Una finestra per ogni punto, che finisce su di lui (inferenza_locale.finestre_scorrevoli)."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats, _ = modello_finto(seme=5)
        cls.fo = FO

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
                      "celle": {}, "estrema": -1e9}
            for scorrevole in (True, False):
                r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats,
                                                dict(soglie, scorrevole=scorrevole), campioni=3,
                                                scorrevole=scorrevole)
                lat_norm = (r.Latitude.to_numpy() - self.stats["Latitude"]["mean"]) / self.stats["Latitude"]["std"]
                ok = np.isfinite(r.punteggio.to_numpy())
                with self.subTest(scorrevole=scorrevole):
                    self.assertGreater(ok.sum(), 40)
                    # tolleranza: latitudine in float32 (circa 4e-6 gradi) normalizzata; fra due punti vicini
                    # la differenza e' circa 0,09
                    self.assertTrue(np.allclose(r.punteggio.to_numpy()[ok], lat_norm[ok], atol=1e-4))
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
        # Con epsilon 0.0091:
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
        from valuta_modello import contrario_matrice
        rng = np.random.default_rng(1)
        S = (rng.uniform(size=(300, 32)) < rng.uniform(0.02, 0.5, size=(300, 1))).astype(int)
        for eps in (1e-1, 9.1e-3, 1e-6):
            A = contrario_matrice(S, eps)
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


@unittest.skipUnless(c_e_il_modello(), "manca il modello del repository (training/checkpoints/300s)")
class TestRilevamento(unittest.TestCase):
    """Rilevamento sulle tracce e funzioni di previsione con il modello del repository."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats = inf.carica_modello(str(MODELLO_DIR), "best")
        cls.fo = cls.conf["feature_order"]
        cls.soglie = {"cella_deg": 0.1, "quantile": 0.1, "min_punti": 50, "globale": 0.0, "n_punti": 0, "celle": {},
                      "estrema": -1e9,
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
        se no esce un avviso. Le soglie senza il campo "scorrevole" valgono come fatte con le
        finestre consecutive."""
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
        # finestra per finestra nessuna delle due meta' basterebbe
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
        """Con la finestra scorrevole i punti 32-35 hanno la loro storia e possono dare allarmi: il
        riscaldamento resta solo all'inizio della traccia."""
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
        self.assertTrue(atteso[32:32 + inf.PASSI_RISCALDAMENTO + 1].all())    # con le finestre consecutive sarebbero di riscaldamento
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
        # la valutazione (valutazione/valuta_modello.py) usa la stessa regola
        from valuta_modello import quasi_fermi
        self.assertTrue(np.array_equal(quasi_fermi(mista["SOG"].to_numpy()[None])[0], r.fermo.to_numpy()))


@unittest.skipUnless(c_e_il_modello(), "manca il modello del repository (training/checkpoints/300s)")
class TestOrizzonte(unittest.TestCase):
    """Punteggio a orizzonte: dove doveva essere la nave secondo il modello 30 minuti prima."""

    @classmethod
    def setUpClass(cls):
        cls.model, cls.conf, cls.stats = inf.carica_modello(str(MODELLO_DIR), "best")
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
        """Nave nel Kattegat che dal punto 11 torna indietro: dopo 30 minuti e' 18 km da dove il modello la
        aspettava. Il punteggio e' la distanza divisa per la larghezza del ventaglio delle traiettorie."""
        dritta = traccia(32, lat0=56.0, lon0=11.6)
        p10 = dritta.iloc[10]
        indietro = traccia(22, lat0=p10.Latitude, lon0=p10.Longitude, cog=180.0, inizio=str(p10.Timestamp))
        inversa = pd.concat([dritta.iloc[:11], indietro.iloc[1:]], ignore_index=True)
        P = []
        for df in (dritta, inversa):
            fin = inf.finestre_da_traccia(df, self.conf, self.stats)
            tf.random.set_seed(0)
            P.append(inf.punteggi_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"],
                                            np.array([[10]]), traiettorie=8)[0, 0])
        self.assertGreater(P[0], -5.0)
        self.assertLess(P[1], -50.0)

    def test_soglia(self):
        fin = inf.finestre_da_traccia(traccia(64), self.conf, self.stats)
        so = inf.soglia_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"], traiettorie=4)
        self.assertEqual(so["n_punti"], 2 * (32 - 6 - inf.PASSI_RISCALDAMENTO))
        self.assertTrue(np.isfinite(so["soglia"]))
        json.dumps(so)
        with self.assertRaises(ValueError):
            inf.soglia_orizzonte(self.model, self.conf, self.stats, fin["x"], fin["mask"], traiettorie=4,
                                 sog_cancello=100.0)

    def test_soglie_con_e_senza_orizzonte(self):
        """soglie_da_validazione: con le finestre scorrevoli c'e' anche la soglia a orizzonte."""
        fin = inf.finestre_da_traccia(traccia(64), self.conf, self.stats)
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sequences_validation.npz")
            np.savez(p, x=fin["x"], mask=fin["mask"])
            soglie = lambda **kw: inf.soglie_da_validazione(self.model, self.conf, self.stats, p,  # noqa: E731
                                                            campioni=2, **kw)
            self.assertIn("orizzonte", soglie())
            self.assertNotIn("orizzonte", soglie(orizzonte=False))
            self.assertNotIn("orizzonte", soglie(scorrevole=False))      # finestre consecutive: non serve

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

    def test_valutazione_giudica_gli_stessi_punti(self):
        """valuta_modello: il punteggio a orizzonte c'e' negli stessi punti del rilevamento sulle tracce
        (origine dopo il riscaldamento, nave a >= 2 nodi all'origine)."""
        import valuta_modello as vm
        soglie = dict(self.soglie, orizzonte=self.so)
        for sog in (10.0, 1.5):
            df = traccia(32, sog=sog)
            raw, m, esito = til.window_to_raw_sequence(df, 32, FO, None, drop_moored=False)
            self.assertEqual(esito, "ok")
            P = vm.punteggi_orizzonte(self.model, self.conf, self.stats, raw[None], m[None], 4)[0]
            H = int(inf.passi_orizzonte(self.conf, vm.ORIZZONTE_MINUTI))
            cancello = np.pad(raw[:-H, FO.index("SOG")] >= vm.SOG_CANCELLO, (H, 0))
            r = inf.rileva_anomalie_traccia(df, self.model, self.conf, self.stats, soglie, campioni=4)
            with self.subTest(sog=sog):
                self.assertTrue(np.array_equal(np.isfinite(P) & cancello, np.isfinite(r.punteggio_orizzonte)))
                self.assertEqual(int((np.isfinite(P) & cancello).sum()),
                                 32 - 6 - inf.PASSI_RISCALDAMENTO if sog >= 2 else 0)


class TestSoglieDelModello(unittest.TestCase):
    """soglie.json nella cartella del modello: si calcola la prima volta, poi si legge finche' pesi e
    parametri sono quelli."""

    def test_calcola_legge_e_ricalcola(self):
        model, conf, stats, tab = modello_finto(seme=3)
        fin = inf.finestre_da_traccia(pd.concat([traccia(64, mmsi=1), traccia(64, mmsi=2, cog=90, lat0=56.0)]),
                                      conf, stats)
        with tempfile.TemporaryDirectory() as tmp:
            salva_cartella(tmp, model, conf, stats, tab)
            np.savez(os.path.join(tmp, "sequences_validation.npz"), x=fin["x"], mask=fin["mask"])
            with contextlib.redirect_stdout(io.StringIO()) as out:
                s1 = inf.soglie_del_modello(model, conf, stats, tmp)
            self.assertIn("calcolate", out.getvalue())
            self.assertEqual(s1["pesi_sha1"],
                             inf.impronta_file(os.path.join(tmp, "weights", "weights_best.weights.h5")))
            self.assertIn("orizzonte", s1)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                s2 = inf.soglie_del_modello(model, conf, stats, tmp)
            self.assertIn("lette", out.getvalue())
            self.assertEqual(json.loads(json.dumps(s1)), s2)
            # pesi cambiati: le soglie salvate non valgono piu'
            model.cell.fiducia.bias.assign([0.5, 0.5])
            model.save_weights(os.path.join(tmp, "weights", "weights_best.weights.h5"))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                s3 = inf.soglie_del_modello(model, conf, stats, tmp)
            self.assertIn("si ricalcolano", out.getvalue())
            self.assertNotEqual(s3["pesi_sha1"], s1["pesi_sha1"])
            # senza sequenze di validazione non si possono calcolare
            os.remove(os.path.join(tmp, "sequences_validation.npz"))
            with self.assertRaises(FileNotFoundError), contextlib.redirect_stdout(io.StringIO()):
                inf.soglie_del_modello(model, conf, stats, tmp, ricalcola=True)


class TestRilevaAnomalieDaTerminale(unittest.TestCase):
    """inferenza/rileva_anomalie.py su un CSV con due navi e un modello in una cartella qualsiasi."""

    def test_csv_in_csv_out(self):
        import rileva_anomalie
        model, conf, stats, tab = modello_finto(seme=3)
        uno = traccia(40, mmsi=111)
        uno.loc[20, ["Latitude", "Longitude"]] = [51.02, 1.62]           # salto impossibile
        due = traccia(30, mmsi=222, cog=90, lat0=56.0)
        with tempfile.TemporaryDirectory() as tmp:
            cartella = os.path.join(tmp, "modello")
            salva_cartella(cartella, model, conf, stats, tab)
            fin = inf.finestre_da_traccia(traccia(64, mmsi=9), conf, stats)
            np.savez(os.path.join(cartella, "sequences_validation.npz"), x=fin["x"], mask=fin["mask"])
            csv, out = os.path.join(tmp, "tracce.csv"), os.path.join(tmp, "uscita", "anomalie.csv")
            pd.concat([due, uno]).to_csv(csv, index=False)
            with contextlib.redirect_stdout(io.StringIO()) as testo:
                rileva_anomalie.main(["--csv", csv, "--out", out, "--modello", cartella])
                rileva_anomalie.main(["--csv", csv, "--out", out + "2", "--modello", cartella, "--mmsi", "111"])
            r = pd.read_csv(out)
            r1 = pd.read_csv(out + "2")
            self.assertTrue(os.path.exists(os.path.join(cartella, "soglie.json")))
        self.assertIn("2 navi, 70 punti", testo.getvalue())
        self.assertEqual(len(r), 70)
        self.assertEqual(r.MMSI.unique().tolist(), [222, 111])
        for c in ("esito_finestra", "storia", "punteggio", "soglia", "sospetto", "estremo", "fermo",
                  "punteggio_orizzonte", "fuori_rotta", "buco_segnale", "salto_impossibile", "anomalia"):
            self.assertIn(c, r.columns)
        n111 = r[r.MMSI == 111].reset_index(drop=True)
        self.assertEqual(np.flatnonzero(n111.salto_impossibile).tolist(), [20])
        self.assertTrue(n111.anomalia[20])
        # stesso seme: una nave da sola da' gli stessi risultati che insieme alle altre
        pd.testing.assert_frame_equal(r1, n111)

    def test_colonne_mancanti(self):
        import rileva_anomalie
        with tempfile.TemporaryDirectory() as tmp:
            csv = os.path.join(tmp, "tracce.csv")
            traccia(10).drop(columns="COG").to_csv(csv, index=False)
            with self.assertRaises(SystemExit):
                rileva_anomalie.main(["--csv", csv, "--out", os.path.join(tmp, "o.csv")])


if __name__ == "__main__":
    unittest.main()
