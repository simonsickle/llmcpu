"""Replay synthetic launch records without opening a model or starting a server."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_holds as example

r = c.r
PINS = c.HERE/"launch.sha256"


def metadata(folder):
    names = c.archive.INPUTS.values()
    if (folder/"base.txt").exists():
        return {k:(folder/k).read_bytes() for k in names}
    files = {k:(folder/k).read_bytes() for k in names if k not in ("base.txt","release.patch.gz")}
    files.update({"base.txt":(folder/"base").read_bytes(),
                  "release.patch.gz":gzip.compress((folder/"release.patch").read_bytes(),mtime=0)})
    return files


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS.parent)
        cls.pins = PINS.read_bytes()
        cls.docs,cls.raw = {},{}
        for key,(tag,phase) in c.CASES.items():
            refs = [cls.raw[c.name(tag+"-"+k,"json")] for k in ("check","avx2")] if phase=="time" else []
            doc = example.fixture(tag,cls.pins,phase,*refs)
            cls.docs[key] = doc
            cls.raw[c.name(key,"json")] = r.encode(doc)
            cls.raw[c.name(key,"log")] = r.console(doc)

    def test_inputs(self):
        c.manifest(self.meta,None)
        for k,v in (("base.txt",b"9"*64+b"\n"),("parent.sha256",b""),("source.sha256",b""),
                    ("before.sha256",b""),("after.sha256",b""),("native.log",b"FAIL\n"),
                    ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(name=k), self.assertRaises(ValueError):
                c.manifest(self.meta|{k:v},None)
        info = json.loads(self.meta["build.json"])
        for k,v in (("server","0"*64),("options",{}),("command","c++ -march=native"),
                    ("units",{}),("inputs",{}),("headers",{}),("base","1"*64),("parent","2"*64)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(info|{k:v})},None)

    def test_originals(self):
        self.assertEqual(set(c.replay(self.raw,self.pins)),set(c.CASES))
        for name,body in self.raw.items():
            with self.subTest(missing=name), self.assertRaises(ValueError):
                c.replay({k:v for k,v in self.raw.items() if k!=name},self.pins)
            with self.subTest(altered=name), self.assertRaises(ValueError):
                c.replay(self.raw|{name:body+b" "},self.pins)
        with self.assertRaises(ValueError):
            c.replay(self.raw|{"unknown":b""},self.pins)

    def test_append(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base/"archive"
            folder.mkdir()
            (folder/"raw").mkdir()
            first = "granite-check"
            files = [base/c.name(k,"json") for k in c.CASES]
            for name,body in self.raw.items():
                (base/name).write_bytes(body)
                if name.startswith("holds175-"+first):
                    (folder/"raw"/(name+".gz")).write_bytes(gzip.compress(body,mtime=0))
            for name in c.archive.TOOLS:
                (folder/name).write_bytes(b"fixture\n")
            for name,body in self.meta.items():
                (folder/name).write_bytes(body)
            raw = {p.stem:p.read_bytes() for p in (folder/"raw").iterdir()}
            output,seen = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),raw)
            self.assertEqual(list(seen),[first])
            for name,body in output.items():
                (folder/name).write_bytes(body)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--add",str(base/c.name("granite-time","json"))],folder)
            c.archive.main(["--add",*map(str,files),"--complete","--compare",str(base)],folder)
            c.archive.main(["--complete"],folder)
            self.assertIn("First to last reply",(folder/"summary.md").read_text())
            (folder/"summary.md").write_text("altered\n")
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)

    def test_routes(self):
        a,b = [1]*256,[2]*256
        old = [a+b+[0], a+b+[1], [], []]
        last = [2,4,-1,-1]
        self.assertEqual(c.route(old,last,a+b+[2]),(1,512))
        self.assertEqual(c.route(old,last,a+a+[2]),(2,0))
        self.assertEqual(c.route(old,last,a+b),(1,256))
        full = old[:2]+[b+[0],b+[1]]
        self.assertEqual(c.route(full,[2,4,3,1],[7]*257),(3,0))
        self.assertEqual(c.route(full,[2,4,3,1],a+a+[2]),(1,256))

    def test_scores(self):
        for key in ("granite-check","q3-avx2"):
            doc = self.docs[key]
            c.diagnostics(doc)
            for field,bad in (("index",9),("cached",1),("slot",5),("ids",[1,2]),("trace",[])):
                changed = deepcopy(doc)
                changed["launches"][-1]["rows"][-1][field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    c.diagnostics(changed)
            for field,bad in (("vmhwm_kib",[]),("prefix",[]),("stdout","bad")):
                changed = deepcopy(doc)
                changed["launches"][-1][field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    c.diagnostics(changed)
            for field in ("total","peak_kib","slots","cached","best"):
                changed = deepcopy(doc)
                changed["summary"]["edges"]["four"][field] = -1
                with self.subTest(field=field), self.assertRaises(ValueError):
                    c.diagnostics(changed)

    def test_timing(self):
        doc = self.docs["q3-time"]
        c.balance(doc)
        for field in c.METRICS:
            for k in doc["summary"][field]:
                bad = deepcopy(doc)
                bad["summary"][field][k] = -1
                with self.subTest(metric=field,key=k), self.assertRaises(ValueError):
                    c.balance(bad)
        for k,v in (("clock_ns",[]),("pair",4),("arm","four"),("send_ns",[1]*8)):
            bad = deepcopy(doc)
            bad["launches"][0][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                c.balance(bad)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--pins",default=PINS,type=Path)
    args,rest = p.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[__file__,*rest])
