"""Test dei dati del modello: feature e spostamenti, filtro ormeggio, salti impossibili, statistiche e
normalizzazione (training/solo_training_locale/dati.py).

    python -m unittest discover -s test -v
"""

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from comuni import NODO_MS, conf_finta, inf, nave_ferma, stats_finte, tabella, til, traccia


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
    """Filtro dei punti in cui la nave salta oltre V_MAX_IMPLICITA_NODI e torna dov'era."""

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
        conf = conf_finta(stats_finte(), tabella())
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


if __name__ == "__main__":
    unittest.main()
