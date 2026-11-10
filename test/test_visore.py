"""Test del visore (visore/crea_visore.py): con il modello del repository e i dati di validazione la pagina
si crea, i dati dentro hanno la forma che la pagina si aspetta e lo stampo senza dati resta lo stampo."""

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from comuni import REPO, c_e_il_modello

sys.path.insert(0, str(REPO / "visore"))
import crea_visore  # noqa: E402

CI_SONO_I_DATI = any((REPO / "dataset_dnmk" / "dataset_pulito" / "300s" / "validation").glob("block_*.csv"))


class TestVisore(unittest.TestCase):
    def test_stampo_con_segnaposto(self):
        pagina = (REPO / "visore" / "modello_pagina.html").read_text(encoding="utf-8")
        self.assertEqual(pagina.count("const D = __DATI__;"), 1)

    @unittest.skipUnless(c_e_il_modello() and CI_SONO_I_DATI, "servono il modello del repository e i CSV di validazione a 300 s")
    def test_pagina_con_una_traccia(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "visore.html"
            with contextlib.redirect_stdout(io.StringIO()):
                dati = crea_visore.main(["--tracce", "1", "--campioni", "8", "--out", str(out)])
            testo = out.read_text(encoding="utf-8")
        self.assertNotIn("const D = __DATI__;", testo)
        inizio = testo.index("const D = ") + len("const D = ")
        D = json.loads(testo[inizio:testo.index(";\n", inizio)].replace("<\\/", "</"))
        self.assertEqual(D, json.loads(json.dumps(dati)))
        self.assertEqual(D["modelli"], ["300s"])
        self.assertEqual(len(D["tracce"]), 1)
        scenari = D["tracce"][0]["scenari"]
        self.assertEqual(set(scenari), set(crea_visore.TEST))
        for tipo, sc in scenari.items():
            n = len(sc["lat"])
            m = sc["modelli"]["300s"]
            self.assertEqual(len(m["stato"]), n)
            self.assertEqual(len(m["punt"]), n)
            self.assertTrue(set(m["stato"]) <= set("xefabsom-"))
            self.assertEqual(len(m["orig"]), len(m["err"]))
            self.assertTrue(len(m["orig"]) > 0)
            if tipo != "nessuna":
                self.assertEqual(sc["i0"], max(40, len(scenari["nessuna"]["lat"]) // 2))


if __name__ == "__main__":
    unittest.main()
