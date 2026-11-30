"""Test per la Demo UI unificata SAR + AIS + MARCS (`demo_ui/`)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO / "demo_ui"
sys.path.insert(0, str(DEMO_DIR))
import prepara_dati_demo as prep  # noqa: E402


class TestDemoUI(unittest.TestCase):
    def test_file_statici_presenti(self):
        for nome in ("index.html", "styles.css", "app.js", "prepara_dati_demo.py", "README.md"):
            self.assertTrue((DEMO_DIR / nome).is_file(), f"manca demo_ui/{nome}")
        html = (DEMO_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn("data/demo_bundle.js", html)
        self.assertIn("app.js", html)

    def test_costruisci_da_csv_reali(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            abb = td / "anomalie_rilevamenti.csv"
            abb.write_text(
                "detect_id,scene_id,tempo_scena,detect_lat,detect_lon,stato,mmsi,distanza_m,tolleranza_m,"
                "metodo,eta_ais_s,sog_nodi,tipo_nave,lunghezza,n_candidati,secondo_mmsi,secondo_distanza_m,"
                "navi_ais_vicine,nave_ais_piu_vicina_m,esito_marcs,anomalie_traccia,anomalie_vicino_passaggio,"
                "fuori_rotta,salti_impossibili,buchi_segnale,punteggio_meno_soglia_min,buco_ais_al_passaggio_min\n"
                "DET_1,SC_1,2025-07-01T05:30:00Z,56.10,10.50,abbinata,219000111,240,650,interpolazione,12,8.5,"
                "Fishing,28,1,,,14,240,valutata,3,2,1,0,0,-8.4,1.2\n"
                "DET_2,SC_1,2025-07-01T05:30:00Z,56.50,11.20,senza_ais,,,,,,,,0,,,19,4300,,,,,,,,,\n",
                encoding="utf-8",
            )
            punti = td / "anomalie_punti.csv"
            punti.write_text(
                "detect_id,MMSI,Timestamp,Latitude,Longitude,SOG,COG,esito_finestra,storia,punteggio,soglia,"
                "sospetto,estremo,fermo,punteggio_orizzonte,fuori_rotta,buco_segnale,salto_impossibile,anomalia\n"
                "DET_1,219000111,2025-07-01 05:25:00,56.098,10.499,8.4,10,ok,16,12.1,7.5,False,False,False,-10.0,False,False,False,False\n"
                "DET_1,219000111,2025-07-01 05:30:00,56.100,10.500,8.5,12,ok,17,-15.2,7.5,True,True,False,-130.0,True,False,False,True\n",
                encoding="utf-8",
            )
            infra = td / "stable_infrastructure.csv"
            infra.write_text(
                "infra_id,region,n_windows,geom\n"
                "1,denmark,4,POINT(7.84 55.48)\n",
                encoding="utf-8",
            )
            out_json = td / "bundle.json"
            bundle = prep.costruisci_da_reali(abb, punti, infra, None)
            prep.scrivi_bundle(bundle, out_json)

            self.assertEqual(bundle["meta"]["modalita"], "reale")
            self.assertEqual(len(bundle["rilevamenti"]), 2)
            self.assertEqual(len(bundle["infrastrutture"]), 1)
            self.assertEqual(len(bundle["marcs"]["tracce"]), 1)
            self.assertEqual(bundle["rilevamenti"][0]["track_index"], 0)
            self.assertEqual(bundle["rilevamenti"][1]["stato"], "senza_ais")
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_json.with_suffix(".js").is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["infrastrutture"][0]["lat"], 55.48)

    def test_demo_da_visore_se_presente(self):
        visore_html = REPO / "visore" / "visore_inferenza.html"
        if not visore_html.is_file():
            self.skipTest("visore_inferenza.html non presente")
        vis = prep.estrai_visore(visore_html)
        bundle = prep.costruisci_demo_da_visore(vis, seed=42)
        self.assertEqual(bundle["meta"]["modalita"], "demo_ibrida")
        self.assertGreaterEqual(len(bundle["infrastrutture"]), 100)
        self.assertGreater(len(bundle["rilevamenti"]), len(vis["tracce"]))
        self.assertTrue(any(r["stato"] == "senza_ais" for r in bundle["rilevamenti"]))


if __name__ == "__main__":
    unittest.main()
