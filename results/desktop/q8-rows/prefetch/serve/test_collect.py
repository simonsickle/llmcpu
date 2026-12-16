"""Model-free checks of the kernel receipt, score provenance and paired clocks."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_stream as examples


def metadata(pins):
    folder = pins.parent
    if (folder/"base.txt").is_file():
        return {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()}
    meta = {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values() if k not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


def runs(pins,mode):
    check,avx2 = (examples.fixture(pins,mode,k) for k in ("check","avx2"))
    timed = examples.fixture(pins,mode,"time",c.r.encode(check),c.r.encode(avx2))
    def pair(doc):
        key = mode+"-"+doc["phase"]
        return {c.name(key,"json"):c.r.encode(doc),c.name(key,"log"):c.r.console(doc)}
    return pair(check),pair(avx2),pair(timed)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS)
        cls.pins = PINS.read_bytes()
        cls.mapped,cls.repack = (runs(cls.pins,k) for k in ("mapped","repack"))
        cls.raw = {k:v for pair in (*cls.mapped,*cls.repack) for k,v in pair.items()}

    def test_sources(self):
        c.manifest(self.meta,None)
        for k,bad in (("base.txt",b"a"*64+b"\n"),("native.log",b""),("parent.sha256",b""),("source.sha256",b""),
                      ("before.sha256",b""),("after.sha256",b""),("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{k:bad},None)

    def test_build(self):
        original = json.loads(self.meta["build.json"])
        def reject(info):
            with self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(info)},None)
        for k,bad in (("options",{}),("units",{}),("generated",{}),("identity",{}),("server","e"*64),
                      ("source","a"*64),("patch","0"*64),("checker",original["server"])):
            reject(original|{k:bad})
        for fn in original["identity"]["functions"]:
            info = deepcopy(original)
            info["identity"]["functions"][fn]["sha256"] = "e"*64
            reject(info)
        for unit in original["units"]:
            info = deepcopy(original)
            info["units"][unit]["includes"] = []
            reject(info)

    def test_prerequisites(self):
        a,b,timing = self.mapped
        x,y,_ = self.repack
        for bad in (a,b,a|y,b|x,x|y):
            with self.assertRaises(ValueError):
                c.replay(bad|timing,self.pins)
        for bad in ({"unknown.log":b""},{c.name("mapped-check","log"):b""},x|{c.name("mapped-check","json"):b""}):
            with self.assertRaises(ValueError):
                c.replay(a|bad,self.pins)
        records = c.replay(self.raw,self.pins)
        self.assertEqual(records.keys(),c.CASES.keys())
        text = c.report(records)
        self.assertEqual(text.count(b"| t0_8 | t1_16 |"),30)
        self.assertEqual(text.count(b"| plain | unroll |"),30)

    def test_balance(self):
        for subset in c.ORDER[::2],c.ORDER[1::2]:
            for column in zip(*subset,strict=True):
                self.assertEqual(set(column),set("ABCD"))
            for a in "ABCD":
                for b in "ABCD":
                    self.assertEqual(sum(a+b in order for order in subset),int(a!=b))
        data = {"A":[2]*8,"B":[1 if s.index("A")<s.index("B") else 4 for s in c.ORDER]}
        p = c.paired(data,"A","B")
        self.assertEqual((p["paired"],p["wins"],p["left_first"],p["right_first"],p["overall"]),(1.25,4,2,.5,.8))
        self.assertEqual(c.paired(data|{"B":[2]*8},"A","B")["wins"],0)

    def test_scores(self):
        original = self.raw[c.name("mapped-check","json")]
        for field in ("tokens","text","ids","cache_n"):
            doc = json.loads(original)
            row = doc["rows"][-1]
            row[field] = row[field]+("x" if field=="text" else 1 if field=="cache_n" else [1])
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.work(doc)
        doc = json.loads(original)
        doc["launches"]["unroll"]["trace"][1] += "0"
        with self.assertRaises(ValueError):
            c.work(doc)

    def test_samples(self):
        original = self.raw[c.name("mapped-time","json")]
        for k in ("paired","overall","left_first","right_first","wins","ratios","extra"):
            doc = json.loads(original)
            doc["summary"]["total"]["body"]["comparisons"]["unroll/t1_16"][k] = -1
            with self.subTest(field=k),self.assertRaises(ValueError):
                c.verify_times(doc)
        for k,bad in (("pair",2),("place",1),("name","brief"),("arm","unroll"),("clock",[])):
            doc = json.loads(original)
            doc["rows"][12][k] = bad
            with self.subTest(field=k),self.assertRaises(ValueError):
                c.verify_times(doc)

    def test_readback(self):
        with TemporaryDirectory() as work,redirect_stdout(StringIO()):
            root = Path(work)
            folder = root/"archive"
            folder.mkdir()
            opts = []
            for key,k in c.archive.INPUTS.items():
                path = root/key
                path.write_bytes(self.meta[k] if key!="patch" else gzip.decompress(self.meta[k]))
                opts += ["--"+key,str(path)]
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            for filename,body in self.mapped[0].items():
                (root/filename).write_bytes(body)
            opts += ["--add",str(root/c.name("mapped-check","json")),"--compare",str(root),"--require","mapped-check"]
            c.main(opts,folder)
            c.main([],folder)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)
            (root/c.name("mapped-check","rejected.json")).write_bytes(b"rejected")
            with self.assertRaises(ValueError):
                c.main(opts,folder)
            (folder/"summary.md").write_bytes(b"changed\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    a,rest = cli.parse_known_args()
    PINS = a.pins
    unittest.main(argv=[sys.argv[0],*rest])
