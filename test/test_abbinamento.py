"""Test dell'abbinamento SAR-AIS (matching/prepara_ais.py e matching/abbina.py).

Uso, dalla radice del repo:
    python -m unittest discover -s test -p test_abbinamento.py -v

Solo libreria standard: non servono TensorFlow, pandas o dati veri.
"""

import csv
import gzip
import io
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "matching"))

import abbina as ab  # noqa: E402
import prepara_ais as pa  # noqa: E402

T0 = ab.epoca("2025-07-01T05:40:00Z")


def traccia_dritta(mmsi, lat, lon, sog_nodi, cog, da=-600, a=600, passo=10):
    """Traccia a velocita' e rotta costanti, centrata su (lat, lon) all'istante T0."""
    tr = ab.Traccia(mmsi, tipo_nave="Fishing", lunghezza="20")
    v = sog_nodi * ab.NODO_MS
    for dt in range(da, a + 1, passo):
        la, lo = ab.sposta(lat, lon, cog, v * dt)
        tr.messaggi.append(ab.Messaggio(T0 + dt, la, lo, sog_nodi, cog))
    tr.chiudi()
    return tr


def ril(detect_id, lat, lon, scena="s1", durata=24):
    return ab.Rilevamento(detect_id, scena, T0 - durata / 2, T0 + durata / 2, lon, lat)


class TestStima(unittest.TestCase):
    def test_interpolazione_sulla_traccia(self):
        tr = traccia_dritta("1", 55.5, 11.0, 10, 90, passo=60)
        s = ab.stima_posizione(tr, T0 + 30, ab.Parametri())
        atteso = ab.sposta(55.5, 11.0, 90, 10 * ab.NODO_MS * 30)
        self.assertEqual(s.metodo, "interpolata")
        self.assertLess(ab.distanza_m(s.lat, s.lon, *atteso), 5)

    def test_proiezione_con_rotta_se_manca_il_messaggio_dopo(self):
        tr = traccia_dritta("1", 55.5, 11.0, 12, 0, da=-600, a=-120)
        s = ab.stima_posizione(tr, T0, ab.Parametri())
        self.assertEqual(s.metodo, "da_rotta")
        self.assertLess(ab.distanza_m(s.lat, s.lon, 55.5, 11.0), 5)
        self.assertEqual(s.eta_s, 120)

    def test_niente_stima_se_il_dato_e_troppo_vecchio(self):
        tr = traccia_dritta("1", 55.5, 11.0, 12, 0, da=-3600, a=-1800)
        self.assertIsNone(ab.stima_posizione(tr, T0, ab.Parametri()))

    def test_doppioni_tolti(self):
        tr = ab.Traccia("1")
        tr.messaggi = [ab.Messaggio(T0, 55, 11, 1, 0), ab.Messaggio(T0, 55, 11, 1, 0), ab.Messaggio(T0 + 5, 55, 11, 1, 0)]
        tr.chiudi()
        self.assertEqual(tr.tempi, [T0, T0 + 5])


class TestAbbinamento(unittest.TestCase):
    def stati(self, rilevamenti, tracce, **kw):
        righe = ab.abbina(rilevamenti, {t.mmsi: t for t in tracce}, ab.Parametri(**kw))
        return {r["detect_id"]: r for r in righe}

    def test_nave_sotto_il_rilevamento(self):
        r = self.stati([ril("a", 55.5, 11.0)], [traccia_dritta("111", 55.5, 11.0, 8, 45)])
        self.assertEqual(r["a"]["stato"], "abbinata")
        self.assertEqual(r["a"]["mmsi"], "111")

    def test_nave_veloce_spostata_dal_doppler_resta_abbinata(self):
        # 15 nodi: spostamento in azimut fino a 70 s * 7.7 m/s ~ 540 m, piu' 500 m di base
        lat, lon = ab.sposta(55.5, 11.0, 0, 800)
        r = self.stati([ril("a", lat, lon)], [traccia_dritta("111", 55.5, 11.0, 15, 90)])
        self.assertEqual(r["a"]["stato"], "abbinata")

    def test_nave_ferma_a_800_m_non_e_abbinata(self):
        lat, lon = ab.sposta(55.5, 11.0, 0, 800)
        r = self.stati([ril("a", lat, lon)], [traccia_dritta("111", 55.5, 11.0, 0, 0)])
        self.assertEqual(r["a"]["stato"], "senza_ais")
        self.assertEqual(r["a"]["nave_ais_piu_vicina_m"], 800)
        self.assertEqual(r["a"]["navi_ais_vicine"], 1)

    def test_rilevamento_lontano_da_tutto(self):
        r = self.stati([ril("a", 56.5, 12.0)], [traccia_dritta("111", 55.5, 11.0, 8, 45)])
        self.assertEqual(r["a"]["stato"], "senza_ais")
        self.assertEqual(r["a"]["navi_ais_vicine"], 0)

    def test_due_navi_vicine_ambigua(self):
        lat2, lon2 = ab.sposta(55.5, 11.0, 90, 120)
        lat_m, lon_m = ab.sposta(55.5, 11.0, 90, 60)
        r = self.stati([ril("a", lat_m, lon_m)],
                       [traccia_dritta("111", 55.5, 11.0, 0, 0), traccia_dritta("222", lat2, lon2, 0, 0)])
        self.assertEqual(r["a"]["stato"], "ambigua")
        self.assertEqual({r["a"]["mmsi"], r["a"]["secondo_mmsi"]}, {"111", "222"})

    def test_una_nave_due_rilevamenti_il_piu_vicino_vince(self):
        lat_b, lon_b = ab.sposta(55.5, 11.0, 0, 300)
        r = self.stati([ril("a", 55.5, 11.0), ril("b", lat_b, lon_b)], [traccia_dritta("111", 55.5, 11.0, 0, 0)])
        self.assertEqual(r["a"]["stato"], "abbinata")
        self.assertEqual(r["b"]["stato"], "contesa")
        self.assertEqual(r["b"]["secondo_mmsi"], "111")

    def test_scene_diverse_usano_il_loro_istante(self):
        # la nave va verso est a 10 nodi; la seconda scena e' 10 minuti dopo
        tr = traccia_dritta("111", 55.5, 11.0, 10, 90, da=-600, a=1200)
        lat2, lon2 = ab.sposta(55.5, 11.0, 90, 10 * ab.NODO_MS * 600)
        d2 = ab.Rilevamento("b", "s2", T0 + 600 - 12, T0 + 600 + 12, lon2, lat2)
        r = self.stati([ril("a", 55.5, 11.0), d2], [tr])
        self.assertEqual(r["a"]["mmsi"], "111")
        self.assertEqual(r["b"]["mmsi"], "111")
        self.assertLess(r["b"]["distanza_m"], 20)


class TestLettura(unittest.TestCase):
    def test_sar_e_ais_da_file(self):
        with tempfile.TemporaryDirectory() as d:
            sar = os.path.join(d, "sar.csv")
            with open(sar, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(ab.COLONNE_SAR)
                w.writerow(["x1", "s1", "2025-07-01 05:39:48", "2025-07-01 05:40:12", "11.0", "55.5"])
            ais = os.path.join(d, "ais.csv.gz")
            with gzip.open(ais, "wt", newline="") as f:
                w = csv.writer(f)
                w.writerow(pa.COLONNE_USCITA)
                w.writerow(["2025-07-01T05:39:55Z", "111", "55.5", "11.0", "0.1", "0", "", "Fishing", "20"])
                w.writerow(["2025-07-01T09:00:00Z", "111", "56.0", "11.0", "0.1", "0", "", "Fishing", "20"])
            rilevamenti = ab.leggi_sar(sar)
            tracce = ab.leggi_ais([ais], ab.finestre_scene(rilevamenti, 900))
            self.assertEqual(len(tracce["111"].messaggi), 1)   # quello delle 9 e' fuori finestra
            righe = ab.abbina(rilevamenti, tracce)
            self.assertEqual(righe[0]["stato"], "abbinata")

    def test_detect_id_ripetuto_blocca(self):
        with tempfile.TemporaryDirectory() as d:
            sar = os.path.join(d, "sar.csv")
            with open(sar, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(ab.COLONNE_SAR)
                for _ in range(2):
                    w.writerow(["x1", "s1", "2025-07-01T05:39:48Z", "2025-07-01T05:40:12Z", "11.0", "55.5"])
            with self.assertRaises(SystemExit):
                ab.leggi_sar(sar)


class TestPreparaAIS(unittest.TestCase):
    INTESTAZIONE = ["# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude", "Navigational status",
                    "ROT", "SOG", "COG", "Heading", "IMO", "Callsign", "Name", "Ship type", "Cargo type",
                    "Width", "Length", "Type of position fixing device", "Draught", "Destination", "ETA",
                    "Data source type", "A", "B", "C", "D"]

    def riga(self, ts, tipo, mmsi, lat, lon):
        r = dict.fromkeys(self.INTESTAZIONE, "")
        r.update({"# Timestamp": ts, "Type of mobile": tipo, "MMSI": mmsi, "Latitude": lat, "Longitude": lon,
                  "SOG": "9.5", "COG": "180.2", "Ship type": "Fishing", "Length": "24"})
        return [r[c] for c in self.INTESTAZIONE]

    def test_zip_filtrato(self):
        with tempfile.TemporaryDirectory() as d:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(self.INTESTAZIONE)
            w.writerow(self.riga("01/07/2025 05:40:12", "Class A", "219000001", "55.5", "11.0"))  # tenuta
            w.writerow(self.riga("01/07/2025 05:40:13", "Base Station", "2190001", "55.5", "11.0"))  # tipo
            w.writerow(self.riga("01/07/2025 05:40:14", "Class B", "219000002", "60.0", "11.0"))   # fuori area
            w.writerow(self.riga("01/07/2025 05:40:15", "Class B", "219000003", "91.0", "181.0"))  # non valida
            zp = os.path.join(d, "aisdk-2025-07-01.zip")
            with zipfile.ZipFile(zp, "w") as z:
                z.writestr("aisdk-2025-07-01.csv", buf.getvalue())
            out = os.path.join(d, "out.csv.gz")
            conti = pa.prepara_zip(zp, out)
            with gzip.open(out, "rt", newline="") as f:
                righe = list(csv.DictReader(f))
        self.assertEqual(conti, {"lette": 4, "tenute": 1, "tipo": 1, "fuori_area": 2, "non_valide": 0})
        self.assertEqual(righe[0]["timestamp"], "2025-07-01T05:40:12Z")
        self.assertEqual(righe[0]["mmsi"], "219000001")
        self.assertEqual(righe[0]["sog"], "9.5")

    def test_epoca_dma(self):
        self.assertEqual(pa.epoca_dma("01/07/2025 05:40:12"), ab.epoca("2025-07-01T05:40:12Z"))
        self.assertIsNone(pa.epoca_dma("2025-07-01 05:40:12"))


class TestUrlDMA(unittest.TestCase):
    def test_cartella_per_anno_fino_al_26_febbraio_2025(self):
        from datetime import date
        self.assertEqual(pa.url_giorno(date(2025, 2, 26)), "http://aisdata.ais.dk/2025/aisdk-2025-02-26.zip")
        self.assertEqual(pa.url_giorno(date(2025, 2, 27)), "http://aisdata.ais.dk/aisdk-2025-02-27.zip")
        self.assertEqual(pa.url_giorno(date(2024, 7, 10)), "http://aisdata.ais.dk/2024/aisdk-2024-07-10.zip")


if __name__ == "__main__":
    unittest.main()
