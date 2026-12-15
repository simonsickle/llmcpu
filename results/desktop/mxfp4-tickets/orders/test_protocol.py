"""Small offline corruption tests using the archived controls as format fixtures."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import analyze
import guard
from protocol import Controls,F32,HERE,NAMES,first_prefill

ROUTES = HERE.parent/"routes"


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = Controls(ROUTES,Path("."))

    def fixture(self,key,ordered=True):
        ref = self.ref
        ctrl = ref.stable if ordered else ref.plain
        obs = ctrl["observed"] if ordered else ctrl["runs"]["observed"]
        doc = ref.metadata(key,ref.binary,ref.single["cpus"])
        doc.update({k:ctrl[k] for k in ("occupied","shared","order","hints","hint_sha256","swa_tokens")})
        doc.update(prefill=ref.single["prefill"],rows=obs["rows"],scores_sha256=obs["scores_sha256"])
        lines = [line for line in obs["markers"] if not line.startswith("llmcpu verification order")]
        if doc["no_f32"]:
            lines.remove(F32)
        doc["markers"] = sorted(lines+[f"llmcpu verification order {doc['stable']}"])
        doc["comparison"] = ref.analyze(doc)
        return deepcopy(doc)

    def test_good(self):
        doc = self.fixture("f32")
        self.ref.check("f32",doc)
        self.assertEqual(analyze.match(doc),"singleton")
        self.assertEqual(doc["comparison"]["ordinary"]["changed_layers"],53)

    def test_bad_metadata(self):
        doc = self.fixture("f32")
        for key, bad in (("binary_sha256","f"*64),("stable",13),("cpus",[0,1,4]),
                         ("steps",32),("controls",{}),("sources",{}),("no_f32",True)):
            with self.assertRaises(ValueError):
                self.ref.check("f32",dict(doc,**{key:bad}))

    def test_missing_mask(self):
        doc = self.fixture("without-f32",False)
        doc["markers"].remove("llmcpu verification order 13")
        with self.assertRaises(ValueError):
            self.ref.check("without-f32",doc)

    def test_dispatch(self):
        doc = self.fixture("f32-disabled",False)
        doc["markers"].append(F32)
        with self.assertRaises(ValueError):
            self.ref.check("f32-disabled",doc)

    def test_corrupt_multiplicity(self):
        doc = self.fixture("attention",False)
        doc["shared"][0][0] = "ffffffff"
        with self.assertRaises(ValueError):
            self.ref.check("attention",doc)

    def test_coordinates(self):
        doc = self.fixture("quant",False)
        c = doc["comparison"]["singleton"]
        self.assertEqual(c["first_change"],[8,17])
        self.assertEqual(sum(c["by_layer"]),53)
        self.assertEqual(sum(c["by_pair"]),53)
        self.assertEqual(c["changed_winners"],[[25,1131,69974],[27,279,793]])
        self.assertEqual(analyze.route_change(doc,self.ref.stable,c),"8–9 / 17 / 14 (0→1), 21 (2→1)")
        self.assertEqual(analyze.match(doc),"ordinary")

    def test_original_rows(self):
        doc = self.fixture("bf16")
        doc["rows"][4][1] = "b"*64
        with self.assertRaises(ValueError):
            self.ref.analyze(doc)

    def test_bad_summary(self):
        doc = self.fixture("f32")
        doc["comparison"]["ordinary"]["changed_layers"] = 0
        with self.assertRaises(ValueError):
            self.ref.check("f32",doc)

    def test_short_stream(self):
        with self.assertRaises(ValueError):
            first_prefill(b"x\n"*72)

    def test_required_counterexamples(self):
        docs = {key:self.fixture(key,key=="f32") for key in NAMES}
        self.assertTrue(guard.verify(self.ref,docs))
        docs["f32-disabled"] = self.fixture("f32-disabled")
        with self.assertRaises(ValueError):
            guard.verify(self.ref,docs)
        del docs["f32-disabled"]
        with self.assertRaises(ValueError):
            guard.verify(self.ref,docs)


if __name__=="__main__":
    if sys.argv[1:2]==["--routes"]:
        ROUTES = Path(sys.argv[2])
        del sys.argv[1:3]
    unittest.main()
