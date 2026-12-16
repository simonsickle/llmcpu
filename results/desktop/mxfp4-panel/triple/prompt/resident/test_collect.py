"""Recheck the comparison with pilot timings and synthetic memory observations."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_resident as cases

r = c.r


def files(doc):
    return {c.RAW[0]:r.encode(doc),c.RAW[1]:r.console(doc)}


def save(folder,doc):
    path = folder/"trial.json"
    path.write_bytes(r.encode(doc))
    path.with_suffix(".trial.json").write_bytes(r.encode(doc["trial"]))
    path.with_suffix(".log").write_bytes(r.console(doc))
    return path


class Replay(unittest.TestCase):
    def setUp(self):
        self.doc = cases.fixture()

    def test_comparison(self):
        trial = self.doc["trial"]
        for row in trial["rows"]:
            if row["n"]==128 and row["arm"]=="triple" and row["pair"]>=0:
                row["clocks"]["prompt_ms"] /= 2
        trial["summary"] = r.p.summary(trial,r.p.validate(r.PROOF,r.PINS))
        record = c.replay(files(self.doc))
        self.assertEqual(record["first_use"],128)
        text = c.report(record).decode()
        self.assertIn("All GGUF pages were present",text)
        self.assertIn("128 | Pilot | 19.69 | 20.42 | 1.0911× | 3/6",text)
        self.assertIn("128 | Follow-up | 19.69 | 40.",text)
        self.assertEqual(text.count("12/12"),5)

    def test_partial_and_active(self):
        last = self.doc["observations"][-1]
        last["before"]["resident"] -= 4
        last["after"]["processes"][last["arm"]].update(majflt=1,read_bytes=4096)
        last["after"]["processes"]["triple"].update(majflt=2,read_bytes=8192)
        with self.assertRaises(ValueError):
            c.observations(self.doc)
        self.doc["summary"] = r.summary(self.doc)
        record = c.replay(files(self.doc))
        self.assertIn("did not meet the full residency criterion",c.report(record).decode())
        self.assertEqual(record["groups"]["767 A"],
                         dict(samples=12,full=11,missing=4,majflt=1,read_bytes=4096))
        self.assertEqual(record["memory"]["read_bytes"],12288)
        self.assertEqual(record["memory"]["majflt"],3)

    def test_changed_work(self):
        trial = self.doc["trial"]
        with self.assertRaises(ValueError):
            c.same_work(r.ORIGINAL,r.ORIGINAL)
        for k in ("input_sha256","output_sha256","text_sha256","n","pair","place","cached"):
            bad = deepcopy(trial)
            bad["rows"][3][k] = None
            with self.subTest(k=k), self.assertRaises(ValueError):
                c.same_work(bad,r.ORIGINAL)
        trial["summary"]["metrics"]["767"]["prompt_ms"]["wins"] += 1
        with self.assertRaises(ValueError):
            c.same_work(trial,r.ORIGINAL)

    def test_probe_order(self):
        first = self.doc["observations"][6]
        first["before"]["ns"] = self.doc["trial"]["rows"][6]["clocks"]["start_ns"]
        with self.assertRaises(ValueError):
            c.observations(self.doc)

    def test_sidecars(self):
        with TemporaryDirectory() as tmp:
            path = save(Path(tmp),self.doc)
            self.assertEqual(c.pair(path),files(self.doc))
            path.with_suffix(".trial.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.pair(path)
            save(Path(tmp),self.doc)
            path.with_suffix(".trial.rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.pair(path)

    def test_immutable(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for k in c.TOOLS:
                source = c.HERE/k
                if not source.is_file():
                    source = Path(r.__file__).parent/k
                (folder/k).write_bytes(source.read_bytes())
            path = save(folder,self.doc)
            c.archive(folder,add=path)
            c.archive(folder,compare=path)
            path.with_suffix(".log").write_bytes(b"edited\n")
            with self.assertRaises(ValueError):
                c.archive(folder,add=path)
            with self.assertRaises(ValueError):
                c.replay(c.pair(path))
            c.archive(folder)
            (folder/"summary.md").write_bytes(b"edited\n")
            with self.assertRaises(ValueError):
                c.archive(folder)


if __name__=="__main__":
    unittest.main()
