"""Exercise report import, rejection, coverage and independent clock calculations."""
from copy import deepcopy
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as a
import commands as c
from test_commands import answers,fixture


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        self.dst = self.src/"archive"
        self.dst.mkdir()
        for name in a.FIXED:
            (self.dst/name).write_text(name)
        ref = c.reference
        def fake(tag):
            return (*ref(tag)[:2],answers()[0])
        control = patch.object(c,"reference",side_effect=fake)
        control.start()
        self.addCleanup(control.stop)
        self.raw = {}
        for tag in c.LABELS:
            proof = None
            for phase in ("check","time"):
                doc = fixture(tag,phase,proof)
                proof = c.encode(doc)
                name = f"cli140-{tag}-{phase}"
                self.raw[name+".json"] = proof
                self.raw[name+".log"] = c.console(doc)
        for k,v in self.raw.items():
            (self.src/k).write_bytes(v)
        self.packed = {k:gzip.compress(v,mtime=0) for k,v in self.raw.items()}

    def test_append(self):
        for name in a.CASES:
            a.main(["--add",str(self.src/(name+".json")),"--compare",str(self.src)],self.dst)
        a.main(["--complete","--compare",str(self.src)],self.dst)
        expected,keys = a.generate(self.dst,self.packed)
        self.assertEqual(keys,a.CASES.keys())
        self.assertEqual(expected["summary.md"],(self.dst/"summary.md").read_bytes())
        (self.dst/"summary.md").write_bytes(b"modified")
        with self.assertRaises(ValueError):
            a.main([],self.dst)

    def test_incomplete(self):
        p = self.src/"cli140-granite-check.json"
        with self.assertRaises(ValueError):
            a.main(["--complete","--add",str(p)],self.dst)
        p.with_suffix(".rejected.json").touch()
        with self.assertRaises(ValueError):
            a.main(["--add",str(p)],self.dst)
        self.assertFalse((self.dst/"raw").exists())
        with self.assertRaises(ValueError):
            a.generate(self.dst,{k:v for k,v in self.packed.items() if "-time." in k})
        with self.assertRaises(ValueError):
            a.generate(self.dst,self.packed|{"cli140-q3-time.log":gzip.compress(b"partial")})
        with self.assertRaises(ValueError):
            a.generate(self.dst,self.packed|{"cli140-q3-check.json":self.packed["cli140-granite-check.json"]})

    def test_ratio(self):
        checked = c.validate(self.raw["cli140-q3-time.json"],self.raw["cli140-q3-check.json"])
        a.intervals(checked)
        for metric in ("first","last","whole"):
            doc = deepcopy(checked)
            doc["summary"][metric]["AB"] += 1
            with self.assertRaises(ValueError):
                a.intervals(doc)


if __name__=="__main__":
    unittest.main()
