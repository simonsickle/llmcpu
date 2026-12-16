"""Exercise the immutable prefill archive with synthetic captures in a temporary directory."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


def data(study,example,pins):
    payloads = {}
    run = study.run
    with run.driver(run.read_pins(pins)) as (p,_,bank,anchors):
        for key in ("check","avx2","time"):
            proof = payloads["check"][0] if key=="time" else None
            doc = example(p,bank,anchors,proof,key=="avx2")
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
            with redirect_stdout(StringIO()) as console:
                run.show(p,doc,raw)
            payloads[key] = (raw,console.getvalue().encode())
    return payloads


class Cases:
    """Shared between ordinary vs tiled attention and tiled vs packed keys."""
    @classmethod
    def setUpClass(cls):
        cls.payloads = data(cls.study,cls.fixture,cls.pins)
        if cls.study.base:
            cls.reference = data(cls.study.base,cls.original,cls.pins)

    def prepare(self,study,folder,records,base=None):
        target = folder/"serve"
        target.mkdir(parents=True)
        for name in study.fixed:
            (target/name).write_bytes((study.folder/name).read_bytes())
        (folder/"build.json").write_text(json.dumps(dict(binary=self.server)))
        (folder/"after.sha256").write_bytes(self.pins.read_bytes())
        paths = {}
        for key,(raw,log) in records.items():
            path = self.root/(study.labels[key]+".json")
            path.write_bytes(raw)
            path.with_suffix(".log").write_bytes(log)
            paths[key] = path
        return self.archive(target,study.run,"fa97" if not base else "pack97",base),paths

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        baseline = None
        if self.study.base:
            baseline,paths = self.prepare(self.study.base,self.root/"base",self.reference)
            with redirect_stdout(StringIO()):
                baseline.main(["--initialize","--add",str(paths["check"]),str(paths["avx2"])])
        self.target,self.paths = self.prepare(self.study,self.root/"trial",self.payloads,baseline)

    def call(self,*args):
        with redirect_stdout(StringIO()):
            self.target.main(list(map(str,args)))

    def test_append(self):
        self.call("--initialize","--add",self.paths["check"],"--pins",self.pins,"--server-sha",self.server)
        with self.assertRaises(ValueError):
            self.call("--complete")
        self.call("--add",self.paths["avx2"],"--require","avx2")
        self.call("--add",self.paths["time"],"--complete","--require","avx2")
        self.call("--compare",self.root,"--complete","--require","avx2")
        page = self.target.folder/"summary.md"
        self.assertIn("2.0000×",page.read_text())
        index = json.loads((self.target.folder/"captures.json").read_bytes())["captures"]
        check = index["check"]["files"][self.target.names("check")[0]]
        self.assertEqual(index["time"]["proof_sha256"],check["sha256"])
        if self.study.base:
            for key in ("check","avx2"):
                self.assertIn("tile_sha256",index[key])
        self.paths["time"].with_suffix(".log").write_bytes(b"edited\n")
        with self.assertRaises(ValueError):
            self.call("--compare",self.root)
        with self.assertRaises(ValueError):
            self.call("--add",self.paths["time"])
        page.write_text("changed")
        with self.assertRaises(ValueError):
            self.call()

    def test_prerequisites(self):
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.paths["time"])
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.paths["check"],"--require","avx2")
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.paths["check"],"--server-sha","2"*64)
        check = self.paths["check"]
        check.with_suffix(".log").write_bytes(b"edited\n")
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",check)
        self.assertFalse((self.target.folder/"raw").exists())

    def test_trajectory(self):
        doc = json.loads(self.payloads["check"][0])
        other = deepcopy(doc)
        self.compare(doc,other)
        other["rows"][0]["tokens"][0] += 1
        with self.assertRaises(ValueError):
            self.compare(doc,other)
        other = deepcopy(doc)
        other["summary"]["scores"]["4096"][0] = "0"*64
        with self.assertRaises(ValueError):
            self.compare(doc,other)


def settings(folder):
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=folder/"after.sha256")
    return parser.parse_known_args()


if __name__=="__main__":
    import sys
    import collect
    import prefill
    import test_prefill
    args,rest = settings(prefill.HERE)
    class Archive(Cases,unittest.TestCase):
        study = collect.Archive(prefill.HERE,prefill,"fa97")
        archive = collect.Archive
        compare = staticmethod(collect.compare)
        fixture = staticmethod(test_prefill.example)
        pins = args.pins
        server = test_prefill.SERVER
    unittest.main(argv=[sys.argv[0],*rest])
