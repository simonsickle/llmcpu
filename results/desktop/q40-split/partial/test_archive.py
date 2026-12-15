"""Negative controls using original smoke trials and in-memory variants only."""
from copy import deepcopy
import unittest

import archive as a
from proof import driver, NATIVE, verify_direct, verify_guard


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smoke = a.read(a.HERE / "raw", ("smoke",))["smoke"]
        cls.doc = driver.load(a.HERE / "raw/tails54-smoke/pp31.json")

    def test_native(self):
        self.assertEqual(verify_guard((NATIVE / "guard.log").read_text()), (445088, 320, 429))
        with self.assertRaises(ValueError):
            verify_guard((NATIVE / "guard.log").read_text().replace("320", "319"))
        with self.assertRaises(ValueError):
            verify_direct(3, (NATIVE / "direct1.log").read_text())
        with self.assertRaises(ValueError):
            verify_direct(0, (NATIVE / "direct0.log").read_text().replace("disabled", "active"))

    def test_coverage(self):
        self.assertEqual(a.coverage(31, 0)["x1"], 729)
        self.assertEqual(a.coverage(31, 1)["small_hit"], 4728)
        self.assertEqual(a.coverage(31, 2)["pad2"], 729)
        self.assertEqual(a.coverage(31, 3)["x1"], 0)
        self.assertEqual(a.coverage(47, 2)["capacity"], 729)
        self.assertEqual(a.coverage(63, 1)["capacity"], 4398)
        self.assertEqual(a.coverage(63, 3)["capacity"], 5127)
        for n in (11, 16, 27, 32):
            self.assertEqual(a.coverage(n, 0), a.coverage(n, 3))

    def test_trial_guards(self):
        a.record(self.doc, 31, 3, 2)
        for field, value in (("capacity",1), ("small_hit",4727), ("pad2",730), ("x1",729),
                             ("on",False), ("cpu_ns",0), ("major",False), ("wall_ns",5)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                doc = deepcopy(self.doc)
                doc["profile"]["samples"][1][field] = value
                a.record(doc, 31, 3, 2)

    def test_identity(self):
        for path, value in ((("profile","top"),7), (("profile","logits_sha256"),"a"*64),
                            (("build","binary"),"b"*64), (("settings","strict"),1),
                            (("profile","evidence"),[]), (("settings","tail_mask"),1)):
            with self.subTest(key=path), self.assertRaises(ValueError):
                doc = deepcopy(self.doc)
                doc[path[0]][path[1]] = value
                a.record(doc, 31, 3, 2)
        bad = deepcopy(self.doc)
        bad["profile"]["summary"]["wall_ns"]["paired"] += 0.5
        with self.assertRaises(ValueError):
            a.record(bad, 31, 3, 2)

    def test_transcripts_and_labels(self):
        files, log = self.smoke
        a.ingest({"smoke": self.smoke}, False)
        for inputs in ({"smoke": (files, log + b" ")}, {"1": self.smoke},
                       {"smoke": ({15: files[15]},log)}, {"new": self.smoke}):
            with self.assertRaises(ValueError):
                a.ingest(inputs, False)
        with self.assertRaises(ValueError):
            a.ingest({"smoke": self.smoke}, True)

    def test_all_lengths_in_memory(self):
        # Exercise the complete combined schedule without writing reports.
        data = {"smoke": self.smoke}
        key = "3"
        mode, pairs, lengths = a.SPEC[key]
        examples = {}
        for n in lengths:
            doc = deepcopy(self.doc)
            doc["settings"] = driver.settings(mode)
            p = doc["profile"]
            ref = a.REFS.get(n, self.doc["profile"])
            p.update(n=n, batch=n, ubatch=n, pairs=pairs, input_sha256=driver.sha_ids(p["basis"][-n:]),
                     top=ref["top"], logits_sha256=ref["logits_sha256"], evidence=driver.required(n,mode))
            p["samples"] = [dict(p["samples"][0], on=side=="B", wall_ns=10 if side=="B" else 20,
                                 **a.coverage(n, mode if side=="B" else 0)) for side in "ABBABAAB"*2]
            p["summary"] = driver.summarize(p["samples"], n)
            examples[n] = doc
        raw = {n:a.canonical(item).encode() for n,item in examples.items()}
        data[key] = raw, a.transcript({n:item["profile"] for n,item in examples.items()})
        records = a.ingest(data, False)
        result = a.render(records)
        for p in records[key].values():
            wall = p["summary"]["wall_ns"]
            self.assertEqual((wall["paired"], wall["wins"], wall["block_wins"]), (2, 8, 4))
        self.assertIn(b"2.0000", result)
        self.assertIn(b"5,127", result)


if __name__ == "__main__":
    unittest.main()
