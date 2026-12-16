"""Rehearse incremental imports with in-memory variations on the archived model checks."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect
import scores as run
import test_scores

shared = run.load(run.STUDY/"serve/test_collect.py","022d3f68018578b8733e8be73159e709172a5f397c243668143273e788e234c6")
PINS = run.HERE/"after.sha256"


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = shared.data(collect.study,test_scores.example,PINS)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parent = self.root/"study"
        self.target = collect.ScoreArchive(self.parent/"serve")
        self.target.folder.mkdir(parents=True)
        for name in self.target.fixed:
            (self.target.folder/name).write_bytes((run.HERE/name).read_bytes())
        (self.parent/"build.json").write_text(json.dumps(dict(binary=test_scores.SERVER)))
        (self.parent/"after.sha256").write_bytes(PINS.read_bytes())
        self.files = {}
        for key,(raw,log) in self.data.items():
            name = self.root/(self.target.labels[key]+".json")
            name.write_bytes(raw)
            name.with_suffix(".log").write_bytes(log)
            self.files[key] = name

    def call(self,*args):
        with redirect_stdout(StringIO()):
            self.target.main(list(map(str,args)))

    def test_import(self):
        self.call("--initialize","--add",self.files["check"],"--server-sha",test_scores.SERVER,"--pins",PINS)
        self.call("--add",self.files["avx2"],self.files["time"],"--complete","--require","avx2")
        self.call("--complete","--compare",self.root)
        archive = self.target.folder
        captures = json.loads((archive/"captures.json").read_bytes())["captures"]
        parent = json.loads((run.PRIOR/"captures.json").read_bytes())["captures"]
        for key in ("check","avx2"):
            reference = parent[key]["files"][self.target.base.names(key)[0]]["sha256"]
            self.assertEqual(captures[key]["reductions_sha256"],reference)
            for tag in ("tile","pack","mask","rows"):
                self.assertEqual(captures[key][tag+"_sha256"],parent[key][tag+"_sha256"])
        table = (archive/"summary.md").read_text()
        self.assertIn("| 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 |",table)
        self.assertIn("| 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |",table)
        self.assertIn("Total time across the measured requests",table)
        self.files["time"].with_suffix(".log").write_text("changed")
        with self.assertRaisesRegex(ValueError,"Cannot replace"):
            self.call("--compare",self.root)

    def test_rejections(self):
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.files["time"])
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.files["check"],"--complete")
        self.files["time"].with_suffix(".rejected.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError,"Unresolved rejection"):
            self.call("--initialize","--add",*self.files.values())
        self.assertFalse((self.target.folder/"raw").exists())

    def test_changed_transcript(self):
        self.files["check"].with_suffix(".log").write_text("changed")
        with self.assertRaisesRegex(ValueError,"Changed console"):
            self.call("--initialize","--add",self.files["check"])
        self.assertFalse((self.target.folder/"raw").exists())


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    args,rest = parser.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
