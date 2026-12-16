"""Test incremental recording, proof dependencies and integrity without starting a model."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect
import dense
from test_dense import fixture, SERVER

PINS = dense.HERE/"after.sha256"


class Records(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"serve"
        self.folder.mkdir()
        for name in collect.FIXED:
            (self.folder/name).write_bytes((dense.HERE/name).read_bytes())
        manifest = PINS.read_bytes()
        (self.root/"after.sha256").write_bytes(manifest)
        (self.root/"build.json").write_text(json.dumps(dict(binary=SERVER)))
        self.p, _ = dense.adapter(manifest)
        self.paths = {}
        for short,alias in collect.MODELS.items():
            automatic,timed,_ = fixture(self.p,manifest,alias)
            fallback,_,_ = fixture(self.p,manifest,alias,avx2=True)
            for kind,doc in (("check",automatic),("avx2-check",fallback),("time",timed)):
                key = short+"-"+kind
                f = self.root/("dense98-"+key+".json")
                f.write_bytes(json.dumps(doc).encode())
                f.with_suffix(".log").write_bytes(dense.transcript(self.p,doc))
                self.paths[key] = str(f)

    def call(self,*args):
        with redirect_stdout(StringIO()):
            collect.main(list(args),self.folder)

    def start(self):
        self.call("--initialize","--add",self.paths["q2-check"],"--compare",str(self.root))

    def test_all(self):
        self.start()
        self.assertRaises(ValueError,self.call,"--complete")
        self.call("--add",*self.paths.values(),"--complete","--require","avx2","--pins",str(PINS))
        self.call("--server-sha",SERVER,"--compare",str(self.root),"--complete","--require","avx2")
        data = json.loads((self.folder/"captures.json").read_bytes())
        self.assertEqual(set(data["captures"]),set(collect.LABELS))
        self.assertEqual(data["captures"]["q4-time"]["results"]["queue_s"]["paired"],1.5)

    def test_missing_and_log(self):
        for key in ("q2-time","q4-avx2-check"):
            self.assertRaises(ValueError,self.call,"--initialize","--add",self.paths[key])
        Path(self.paths["q4-check"]).with_suffix(".log").write_text("replacement")
        self.assertRaises(ValueError,self.call,"--initialize","--add",self.paths["q4-check"])
        self.assertFalse((self.folder/"raw").exists())

    def test_timing_proof(self):
        self.start()
        f = Path(self.paths["q2-time"])
        raw = json.loads(f.read_bytes())
        raw["proof_sha256"] = dense.digest(Path(self.paths["q4-check"]).read_bytes())
        f.write_bytes(json.dumps(raw).encode())
        self.assertRaises(ValueError,self.call,"--add",str(f))
        self.call("--require","q2-check")
        self.assertRaises(ValueError,self.call,"--require","q2-time")

    def test_fallback_prompts(self):
        self.start()
        f = Path(self.paths["q2-avx2-check"])
        doc = json.loads(f.read_bytes())
        for run in doc["rounds"][0].values():
            for row in run["rows"]:
                row["ids"][2] = 7
        self.p.verify(doc)
        f.write_bytes(json.dumps(doc).encode())
        self.assertRaisesRegex(ValueError,"Different fallback prompts",self.call,"--add",str(f))

    def test_integrity(self):
        self.start()
        self.assertRaises(ValueError,self.call,"--server-sha","2"*64)
        f = Path(self.paths["q2-check"])
        f.write_bytes(f.read_bytes()+b"\n")
        self.assertRaises(ValueError,self.call,"--add",str(f))
        self.assertRaises(ValueError,self.call,"--compare",str(self.root))
        (self.folder/"summary.md").write_text("changed")
        self.assertRaises(ValueError,self.call)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args, extra = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*extra])
