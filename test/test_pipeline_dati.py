"""Test della pipeline dei dati MARCS (download, pulizia, merge, resample).

Uso, dalla radice del repo con la venv del progetto:
    python -m unittest discover -s test -v            # tutti i test
    cd test && python -m unittest test_pipeline_dati -v

Cosa controllano: il filtro dei salti impossibili di clean_ais.py e' lo stesso del
training e del notebook Colab del dataset; toglie il punto che salta e non tocca il
resto (traghetti veloci, confini fra navi); la pipeline intera su un giorno AIS finto
(pulizia -> merge -> resample) con --salti togli e --salti no; le opzioni da terminale,
anche nelle forme vecchie. Non scarica niente e non usa TensorFlow.
"""

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
LOCALE = REPO / "dataset_dnmk" / "locale"
sys.path.insert(0, str(LOCALE))

import clean_ais      # noqa: E402
import download_ais   # noqa: E402
import merge_ais      # noqa: E402
import resample       # noqa: E402

TRAIN = REPO / "training" / "solo_training_locale" / "dati.py"  # filtro e costanti del training stanno in dati.py
NB_DATASET = REPO / "dataset_dnmk" / "colab" / "MARCS_dataset_colab.ipynb"
NODO_MS = 1852.0 / 3600.0
M_PER_GRADO = np.pi / 180 * 6_371_000.0


def definizioni(sources):
    """{nome: sorgente} delle funzioni di primo livello."""
    out = {}
    for src in sources:
        lines = src.splitlines()
        for node in ast.parse(src).body:
            if isinstance(node, ast.FunctionDef):
                out[node.name] = "\n".join(lines[node.lineno - 1:node.end_lineno])
    return out


def costanti(sources, nomi):
    out = {}
    for src in sources:
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in nomi:
                    out[node.targets[0].id] = ast.get_source_segment(src, node.value)
    return out


def celle_notebook_dataset():
    nb = json.loads(Path(NB_DATASET).read_text(encoding="utf-8"))
    return ["\n".join(l for l in "".join(c["source"]).splitlines() if not l.lstrip().startswith(("!", "%")))
            for c in nb["cells"] if c["cell_type"] == "code"]


def zitto(funzione, *args, **kwargs):
    """Chiama senza stampare (la pipeline stampa molto)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return funzione(*args, **kwargs)


def nave(mmsi, n, lat0, lon0, sog=10.0, cog=0.0, dt=30, inizio="2024-03-20 00:00:00"):
    """Traccia di una nave che va dritta verso nord a sog nodi, un punto ogni dt secondi."""
    t = pd.date_range(inizio, periods=n, freq=f"{dt}s")
    lat = lat0 + np.arange(n) * sog * NODO_MS * dt / M_PER_GRADO
    return pd.DataFrame({"Timestamp": t, "MMSI": mmsi, "Latitude": lat, "Longitude": lon0,
                         "SOG": sog, "COG": cog})


# --------------------------------------------------------------------------- stesse funzioni
class TestStesseFunzioni(unittest.TestCase):
    FILTRO = ["velocita_fra_punti_nodi", "punti_impossibili"]

    def test_filtro_uguale_al_training(self):
        cl = definizioni([Path(LOCALE / "clean_ais.py").read_text(encoding="utf-8")])
        tr = definizioni([Path(TRAIN).read_text(encoding="utf-8")])
        for nome in self.FILTRO:
            with self.subTest(funzione=nome):
                self.assertEqual(cl[nome], tr[nome], f"{nome} diversa fra clean_ais.py e dati.py (training)")

    def test_costanti_uguali_al_training(self):
        nomi = ["V_MAX_IMPLICITA_NODI", "EARTH_RADIUS_M", "NODO_MS"]
        cl = costanti([Path(LOCALE / "clean_ais.py").read_text(encoding="utf-8")], nomi)
        tr = costanti([Path(TRAIN).read_text(encoding="utf-8")], nomi)
        for nome in nomi:
            with self.subTest(costante=nome):
                self.assertEqual(cl[nome], tr[nome])

    def test_notebook_dataset_uguale_a_clean_ais(self):
        cl_src = Path(LOCALE / "clean_ais.py").read_text(encoding="utf-8")
        nb = definizioni(celle_notebook_dataset())
        cl = definizioni([cl_src])
        for nome in self.FILTRO + ["togli_salti_impossibili", "is_validation", "optimize_floats"]:
            with self.subTest(funzione=nome):
                self.assertIn(nome, nb)
                self.assertEqual(nb[nome], cl[nome], f"{nome} diversa fra notebook del dataset e clean_ais.py")
        nomi = ["V_MAX_IMPLICITA_NODI", "EARTH_RADIUS_M", "NODO_MS", "SALTI", "SOG_MAX", "COG_NA",
                "VAL_FRACTION", "MIN_POINTS", "INTERVAL", "VESSEL_TYPES", "COLS_KEEP"]
        nbc = costanti(celle_notebook_dataset(), nomi)
        clc = costanti([cl_src], nomi)
        for nome in nomi:
            with self.subTest(costante=nome):
                self.assertEqual(nbc.get(nome), clc[nome])

    def test_notebook_dataset_salva_come_clean_ais(self):
        nb = definizioni(celle_notebook_dataset())["save_block_clean"]
        cl = definizioni([Path(LOCALE / "clean_ais.py").read_text(encoding="utf-8")])["save_block"]
        corpo = lambda src: [l.strip() for l in src.splitlines()[1:] if l.strip() and not l.strip().startswith("print(")]
        self.assertEqual(corpo(nb), [l.replace("apply_min_points(df, min_points)", "apply_min_points_clean(df)")
                                     for l in corpo(cl)])

    def test_notebook_dataset_usa_il_filtro(self):
        tutto = "\n".join(celle_notebook_dataset())
        self.assertIn("togli_salti_impossibili(df, v_max_kn)", tutto)
        self.assertIn('v_max_kn=V_MAX_IMPLICITA_NODI if SALTI == "togli" else None', tutto)


# --------------------------------------------------------------------------- filtro per nave
class TestToglieSalti(unittest.TestCase):
    def test_salto_tolto_resto_intatto(self):
        a = nave(111, 60, 57.0, 10.0)                 # nave normale a 10 nodi
        a.loc[30, ["Latitude", "Longitude"]] = [51.0, 1.6]   # un punto allo Stretto di Dover e ritorno
        b = nave(222, 60, 55.0, 15.0, sog=45.0)       # traghetto veloce vero: 45 nodi
        c = nave(333, 60, 54.6, 11.5)                 # nave lontana: il confine 222->333 non e' un salto
        df = pd.concat([a, b, c], ignore_index=True)
        out, tolti = clean_ais.togli_salti_impossibili(df)
        self.assertEqual(tolti, 1)
        self.assertEqual(len(out), 179)
        self.assertFalse(((out.MMSI == 111) & (out.Latitude < 52)).any())
        self.assertEqual(out.groupby("MMSI").size().to_dict(), {111: 59, 222: 60, 333: 60})

    def test_salto_sul_primo_punto_del_giorno(self):
        a = nave(111, 40, 57.0, 10.0)
        a.loc[0, ["Latitude", "Longitude"]] = [51.0, 1.6]
        out, tolti = clean_ais.togli_salti_impossibili(a)
        self.assertEqual(tolti, 1)
        self.assertEqual(out.index[0], 1)

    def test_senza_filtro(self):
        a = nave(111, 40, 57.0, 10.0)
        a.loc[20, ["Latitude", "Longitude"]] = [51.0, 1.6]
        out, tolti = clean_ais.togli_salti_impossibili(a, None)
        self.assertEqual((tolti, len(out)), (0, 40))

    def test_v_max_piu_basso(self):
        b = nave(222, 40, 55.0, 15.0, sog=45.0)
        b.loc[20, "Latitude"] += 0.05                 # 5,6 km in 30 s: oltre 50 nodi andata e ritorno
        self.assertEqual(clean_ais.togli_salti_impossibili(b)[1], 1)
        # a 40 nodi tutta la nave e' "troppo veloce": nessun punto e' isolato, non si toglie niente
        self.assertEqual(clean_ais.togli_salti_impossibili(nave(222, 40, 55.0, 15.0, sog=45.0), 40.0)[1], 0)


# --------------------------------------------------------------------------- pipeline intera
def giorno_grezzo(path, mmsi_training, mmsi_validazione):
    """Un CSV giornaliero nel formato della Danish Maritime Authority (stesso ordine delle
    colonne), 4 ore di dati ogni 30 s per due navi; la prima ha un salto a Dover alle 02:00."""
    righe = []
    for mmsi, lat0, lon0 in ((mmsi_training, 57.0, 10.0), (mmsi_validazione, 55.0, 12.0)):
        d = nave(mmsi, 480, lat0, lon0)
        if mmsi == mmsi_training:
            d.loc[240, ["Latitude", "Longitude"]] = [51.0, 1.6]
        righe.append(d)
    d = pd.concat(righe, ignore_index=True)
    grezzo = pd.DataFrame({
        "# Timestamp": d.Timestamp.dt.strftime("%d/%m/%Y %H:%M:%S"),
        "Type of mobile": "Class A", "MMSI": d.MMSI, "Latitude": d.Latitude.round(6),
        "Longitude": d.Longitude.round(6), "Navigational status": "Under way using engine",
        "ROT": 0.0, "SOG": d.SOG, "COG": d.COG, "Heading": 0})
    stazione = grezzo.iloc[:5].copy()
    stazione["Type of mobile"] = "Base Station"      # si scarta: non e' una nave
    pd.concat([grezzo, stazione]).to_csv(path, index=False)


class TestPipelineCompleta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mmsi = list(range(219000001, 219000400))
        cls.m_tr = next(m for m in mmsi if not clean_ais.is_validation(m))
        cls.m_va = next(m for m in mmsi if clean_ais.is_validation(m))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.grezzi = os.path.join(cls.tmp.name, "dataset_completo")
        cls.pulito = os.path.join(cls.tmp.name, "dataset_pulito")
        os.makedirs(cls.grezzi)
        giorno_grezzo(os.path.join(cls.grezzi, "aisdk-2024-03-20.csv"), cls.m_tr, cls.m_va)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def leggi(self, cadenza, split, quale):
        return pd.read_csv(os.path.join(self.pulito, f"{cadenza}s", split, quale))

    def pipeline(self, salti, rifai):
        extra = ["--rifai"] if rifai else []
        zitto(clean_ais.main, ["--cartella", self.grezzi, "--pulito", self.pulito, "--salti", salti] + extra)
        zitto(merge_ais.main, ["--pulito", self.pulito] + extra)
        zitto(resample.main, ["--pulito", self.pulito, "--cadenze", "300"] + extra)
        giorno = self.leggi(30, "training", "aisdk-2024-03-20_clean_30s.csv")
        blocco = self.leggi(300, "training", "block_2024-03-20_to_2024-03-20_clean_300s.csv")
        val = self.leggi(300, "validation", "block_2024-03-20_to_2024-03-20_clean_300s.csv")
        return giorno, blocco, val

    def test_con_e_senza_filtro(self):
        # 1) --salti togli: il punto a Dover sparisce gia' a 30 s e quindi anche a 300 s
        giorno, blocco, val = self.pipeline("togli", rifai=False)
        self.assertEqual(list(giorno.columns), merge_ais.OUT_COLS)
        self.assertEqual(set(giorno.MMSI), {self.m_tr})
        self.assertEqual(len(giorno), 479)
        self.assertGreater(giorno.Latitude.min(), 56.9)
        self.assertGreater(blocco.Latitude.min(), 56.9)
        # a 300 s il punto delle 02:00 manca e la decimazione riparte dal primo dopo (02:00:30)
        self.assertEqual(len(blocco), 48)
        self.assertNotIn("2024-03-20 02:00:00", set(blocco.Timestamp))
        self.assertIn("2024-03-20 02:00:30", set(blocco.Timestamp))
        self.assertEqual((set(val.MMSI), len(val)), ({self.m_va}, 48))
        # 2) senza --rifai i file gia' fatti restano com'erano anche con --salti no
        giorno, _, _ = self.pipeline("no", rifai=False)
        self.assertEqual(len(giorno), 479)
        # 3) --salti no --rifai: il salto resta e arriva fino ai blocchi a 300 s
        giorno, blocco, val = self.pipeline("no", rifai=True)
        self.assertEqual(len(giorno), 480)
        self.assertAlmostEqual(blocco.Latitude.min(), 51.0, places=4)
        self.assertEqual(len(blocco), 48)
        self.assertEqual(len(val), 48)

    def test_file_singolo_e_minimo_punti(self):
        pulito = os.path.join(self.tmp.name, "solo_file")
        zitto(clean_ais.main, ["--file", os.path.join(self.grezzi, "aisdk-2024-03-20.csv"),
                               "--pulito", pulito, "--intervallo", "60", "--min-punti", "300"])
        # 239 punti a 60 s: sotto --min-punti 300 nessuna nave resta; il file ha comunque
        # l'intestazione (prima usciva del tutto vuoto: con zero righe la maschera di
        # validazione diventava di interi e sceglieva colonne invece di righe)
        for split in ("training", "validation"):
            vuoto = pd.read_csv(Path(pulito, "60s", split, "aisdk-2024-03-20_clean_60s.csv"))
            self.assertEqual(list(vuoto.columns), merge_ais.OUT_COLS, split)
            self.assertEqual(len(vuoto), 0, split)
        zitto(clean_ais.main, ["--file", os.path.join(self.grezzi, "aisdk-2024-03-20.csv"),
                               "--pulito", pulito, "--intervallo", "60"])
        tr = pd.read_csv(os.path.join(pulito, "60s", "training", "aisdk-2024-03-20_clean_60s.csv"))
        self.assertEqual(len(tr), 239)


    def test_download_passa_le_opzioni_alla_pulizia(self):
        """download_ais --pulisci con le opzioni di clean_ais. Il giorno c'e' gia' nella cartella
        dei grezzi, quindi non si scarica niente: si vede solo che le opzioni arrivano."""
        pulito = os.path.join(self.tmp.name, "da_download")
        p = subprocess.run([sys.executable, str(LOCALE / "download_ais.py"), "--periodo", "2024-03-20", "2024-03-20",
                            "--grezzi", self.grezzi, "--pulisci", "--pulito", pulito, "--salti", "no",
                            "--intervallo", "120"], capture_output=True, text=True, timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout[-2000:] + p.stderr[-2000:])
        self.assertIn("[skip] aisdk-2024-03-20.csv", p.stdout)
        self.assertIn("salti impossibili non filtrati", p.stdout)
        tr = pd.read_csv(os.path.join(pulito, "120s", "training", "aisdk-2024-03-20_clean_120s.csv"))
        self.assertEqual(len(tr), 120)                    # 4 ore a 120 s, salto compreso
        self.assertAlmostEqual(tr.Latitude.min(), 51.0, places=4)

# --------------------------------------------------------------------------- opzioni da terminale
class TestOpzioni(unittest.TestCase):
    def test_clean_forme_vecchie_e_nuove(self):
        p = clean_ais.parser_opzioni()
        a = p.parse_args(["30"])
        self.assertEqual((a.cadenza, a.cartella, a.salti, a.v_max), (30, clean_ais.COMPLETO_DIR, "togli", 50.0))
        self.assertEqual(p.parse_args(["--folder", "x"]).cartella, "x")
        a = p.parse_args(["--intervallo", "60", "--salti", "no", "--v-max", "40", "--sog-max", "45",
                          "--min-punti", "5", "--pulito", "y", "--rifai"])
        self.assertEqual((a.intervallo, a.salti, a.v_max, a.sog_max, a.min_punti, a.pulito, a.rifai),
                         (60, "no", 40.0, 45.0, 5, "y", True))
        with self.assertRaises(SystemExit):
            zitto(clean_ais.main, ["30", "--intervallo", "60"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            p.parse_args(["--salti", "forse"])

    def test_merge_e_resample(self):
        a = merge_ais.parser_opzioni().parse_args(["60"])
        self.assertEqual((a.cadenza, a.min_punti, a.max_buco_giorni, a.rifai), (60, 32, 2, False))
        a = resample.parser_opzioni().parse_args(["60", "120"])
        self.assertEqual(a.cadenze_vecchie, [60, 120])
        a = resample.parser_opzioni().parse_args(["--cadenze", "300", "--min-punti", "10", "--base", "60"])
        self.assertEqual((a.cadenze, a.min_punti, a.base), ([300], 10, 60))
        with self.assertRaises(SystemExit):
            zitto(resample.main, ["--cadenze", "30"])     # non piu' grossa della base

    def test_blocchi_con_buco_massimo(self):
        f = [f"aisdk-2024-03-{g:02d}_clean_30s.csv" for g in (20, 21, 23, 27)]
        self.assertEqual([len(b) for b in merge_ais.build_blocks(f)], [3, 1])
        self.assertEqual([len(b) for b in merge_ais.build_blocks(f, 1)], [2, 1, 1])
        self.assertEqual([len(b) for b in merge_ais.build_blocks(f, 4)], [4])

    def test_download(self):
        p = download_ais.parser_opzioni()
        a, extra = p.parse_known_args(["--clean", "--salti", "no", "--v-max", "40"])
        self.assertTrue(a.pulisci)
        self.assertEqual(extra, ["--salti", "no", "--v-max", "40"])
        a, extra = p.parse_known_args(["--periodo", "2024-03-20", "2024-03-21", "--periodo", "2024-05-01", "2024-05-01"])
        self.assertEqual(download_ais.periodi_da_opzioni(a.periodo),
                         [(pd.Timestamp("2024-03-20").date(), pd.Timestamp("2024-03-21").date()),
                          (pd.Timestamp("2024-05-01").date(), pd.Timestamp("2024-05-01").date())])
        self.assertEqual(len(download_ais.periodi_da_opzioni(None)), len(download_ais.PERIODS))
        with self.assertRaises(SystemExit):
            download_ais.periodi_da_opzioni([("2024-03-21", "2024-03-20")])
        cmd = download_ais.comando_pulizia("/grezzi", ["--salti", "no"])
        self.assertEqual(cmd[2:], ["--cartella", "/grezzi", "--salti", "no"])
        self.assertTrue(cmd[1].endswith("clean_ais.py"))
        # opzioni della pulizia senza --pulisci, o sbagliate: si ferma prima di scaricare
        with tempfile.TemporaryDirectory() as tmp:
            grezzi = os.path.join(tmp, "g")
            with self.assertRaises(SystemExit):
                download_ais.main(["--salti", "no", "--grezzi", grezzi])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                download_ais.main(["--pulisci", "--salti", "forse", "--grezzi", grezzi])
            self.assertFalse(os.path.exists(grezzi))


if __name__ == "__main__":
    unittest.main()
