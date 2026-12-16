"""Replay synthetic launch records without opening a model or starting a server."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_rewind as example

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
        for key in c.CASES:
            refs = [cls.raw[c.name(k,"json")] for k in ("check","avx2")] if key=="time" else []
            doc = example.fixture(cls.pins,key,*refs)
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
            first = "check"
            files = [base/c.name(k,"json") for k in c.CASES]
            for name,body in self.raw.items():
                (base/name).write_bytes(body)
                if name.startswith("ring195-"+first):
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
                c.archive.main(["--add",str(base/c.name("time","json"))],folder)
            c.archive.main(["--add",*map(str,files),"--complete","--compare",str(base)],folder)
            c.archive.main(["--complete"],folder)
            self.assertIn("Whole command including shutdown",(folder/"summary.md").read_text())
            (folder/"summary.md").write_text("altered\n")
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)

    def test_rollback_and_scores(self):
        for phase in ("check","avx2"):
            doc = self.docs[phase]
            c.inspect(doc)
            for field,bad in (("generated",99),("cached",0),("evaluated",255+512),("prompt_tokens",766),
                              ("answer","0"),("text_sha256","1"*64),("scores",[])):
                other = deepcopy(doc)
                other["launches"][-1]["rows"][2][field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    c.inspect(other)
            for field,bad in (("reads",["layer"]),("prefix",[]),("stdout","0"),("dense",True)):
                other = deepcopy(doc)
                other["launches"][-1][field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    c.inspect(other)
            for field in ("cached","generated","fp32","fresh","reused","rewinds","answers"):
                other = deepcopy(doc)
                other["summary"][field] = None
                with self.subTest(field=field), self.assertRaises(ValueError):
                    c.inspect(other)
            other = deepcopy(doc)
            other["launches"][0]["inputs"][2]["pieces"][384]["id"] = -1
            with self.assertRaises(ValueError):
                c.inspect(other)

    def test_comparison(self):
        a = self.docs["check"]
        b = deepcopy(a)
        self.assertEqual(c.cross_cpu(a,b),dict(histories=4,vectors=4))
        row = b["launches"][0]["rows"][1]
        row["scores"][0] = "different"
        self.assertEqual(c.cross_cpu(a,b),dict(histories=4,vectors=3))
        row["output_sha256"] = "different"
        self.assertEqual(c.cross_cpu(a,b),dict(histories=3,vectors=3))
        b["launches"][0]["inputs"][0]["date"] = "different"
        with self.assertRaises(ValueError):
            c.cross_cpu(a,b)

    def test_clocks(self):
        proof = self.docs["check"]
        doc = self.docs["time"]
        c.inspect(doc,proof)
        for key in c.METRICS:
            for field in doc["summary"]["metrics"][key]:
                altered = deepcopy(doc)
                altered["summary"]["metrics"][key][field] = -1
                with self.subTest(interval=key,field=field), self.assertRaises(ValueError):
                    c.inspect(altered,proof)
        for k,v in (("whole_ns",0),("line_ns",[1,3,3,4]),("line_ns",[1,2,3])):
            altered = deepcopy(doc)
            altered["launches"][0]["clocks"][k] = v
            with self.assertRaises(ValueError):
                c.inspect(altered,proof)
        swapped = deepcopy(doc)
        swapped["launches"][0],swapped["launches"][1] = swapped["launches"][1],swapped["launches"][0]
        with self.assertRaises(ValueError):
            c.inspect(swapped,proof)

    def test_rejected(self):
        with TemporaryDirectory() as tmp:
            f = Path(tmp)/c.name("check","json")
            f.with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.archive.pair(f)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--pins",default=PINS,type=Path)
    args,rest = p.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[__file__,*rest])
