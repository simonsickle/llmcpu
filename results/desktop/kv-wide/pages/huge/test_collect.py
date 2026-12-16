"""Offline mutation tests using the driver fixtures and the measured build receipt."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_huge as examples

r = c.r


def capture(doc):
    return {c.name(doc["phase"],"json"):r.encode(doc), c.name(doc["phase"],"log"):r.console(doc)}


def metadata(path):
    folder = path.parent
    if (folder/"base.txt").is_file():
        return {name:(folder/name).read_bytes() for name in c.archive.INPUTS.values()}
    meta = {name:(folder/name).read_bytes() for name in c.archive.INPUTS.values()
            if name not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS)
        cls.pins = examples.PINS = PINS.read_bytes()
        cls.proof = examples.fixture()
        cls.avx2 = examples.fixture(phase="avx2")
        cls.time = examples.fixture(r.encode(cls.proof),r.encode(cls.avx2))
        cls.raw = capture(cls.proof)|capture(cls.avx2)|capture(cls.time)

    def test_manifest(self):
        meta = self.meta
        c.manifest(meta,None)
        for key,bad in (("base.txt",b"0"*64+b"\n"),("parent.sha256",b""),("source.sha256",b""),
                        ("before.sha256",b""),("after.sha256",b""),("native.log",b"PASS\n"),
                        ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(meta|{key:bad},None)

    def test_build(self):
        info = json.loads(self.meta["build.json"])
        for k,v in (("server","9"*64),("command","c++ -O3 -march=native"),("source","8"*64),
                    ("database","missing"),("patch","a"*64),("headers",{}),("options",{}),("tools",{})):
            altered = c.build.encode(info|{k:v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":altered},None)

    def test_append_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key,value in self.raw.items():
                (root/key).write_bytes(value)
            folder = root/"archive"
            folder.mkdir()
            files = {f:(c.HERE/f).read_bytes() if (c.HERE/f).is_file() else b"fixture\n"
                     for f in c.archive.TOOLS}
            for f,body in (self.meta|files).items():
                (folder/f).write_bytes(body)
            (folder/"raw").mkdir()
            for f,body in self.raw.items():
                if f.startswith("huge193-check"):
                    (folder/"raw"/(f+".gz")).write_bytes(gzip.compress(body,mtime=0))
            packed = {p.stem:p.read_bytes() for p in (folder/"raw").iterdir()}
            generated,records = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),packed)
            self.assertEqual(list(records),["check"])
            for f,body in generated.items():
                (folder/f).write_bytes(body)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder=folder)
            with self.assertRaises(ValueError):
                c.main(["--add",str(root/"huge193-time.json")],folder=folder)
            c.main(["--add",str(root/"huge193-avx2.json"),str(root/"huge193-time.json"),
                            "--compare",str(root),"--complete"],folder=folder)
            c.main(["--complete"],folder=folder)
            self.assertIn("First to last token",(folder/"summary.md").read_text())
            (folder/"summary.md").write_text("edited\n")
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder=folder)

    def test_originals(self):
        raw = self.raw
        c.replay(raw,self.pins)
        for k in raw:
            with self.subTest(missing=k), self.assertRaises(ValueError):
                c.replay({s:v for s,v in raw.items() if s!=k},self.pins)
            with self.subTest(altered=k), self.assertRaises(ValueError):
                c.replay(raw|{k:raw[k]+b" "},self.pins)
        with self.assertRaises(ValueError):
            c.replay(raw|{"extra":b""},self.pins)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"huge193-check.json"
            p.with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.archive.pair(p)

    def test_wrong_work_or_pair_order(self):
        for phase in (self.proof,self.time):
            for k in ("cached","prompt","fp32","generated","requests"):
                doc = deepcopy(phase)
                doc["summary"][k] += 1
                with self.subTest(k=k), self.assertRaises(ValueError):
                    c.independent(doc)
            for key in ("n","cached","pair"):
                doc = deepcopy(phase)
                doc["rows"][0][key] += 1
                with self.subTest(key=key), self.assertRaises(ValueError):
                    c.independent(doc)
        doc = deepcopy(self.time)
        item = next(x for x in doc["rows"] if x["pair"]==2)
        item["place"] = 1-item["place"]
        with self.assertRaises(ValueError):
            c.balance(doc)

    def test_gate(self):
        shut = examples.fixture(advised=False)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"launch.sha256").write_bytes(self.pins)
            (root/"raw").mkdir()
            (root/"raw/huge193-check.json.gz").write_bytes(gzip.compress(r.encode(shut)))
            self.assertEqual(c.required(root,["--complete"]),c.CASES)
            fallback = root/"huge193-avx2.json"
            fallback.write_bytes(r.encode(self.avx2))
            self.assertEqual(c.required(root,["--complete","--add",str(fallback)]),c.CASES[:2])
        records = c.replay(capture(shut)|capture(self.avx2),self.pins)
        self.assertIn(b"without a speed estimate",c.report(records))
        with self.assertRaises(ValueError):
            c.replay(self.raw|capture(shut),self.pins)

    def test_memory(self):
        # If an adjacent region merged, conservatively assign the first
        # MiB of huge pages to that region.
        sample = dict(vma_kib=c.KIB+1024,huge_kib=10240)
        self.assertEqual(c.bounds(sample,"huge_kib"),(9216,10240))
        for field,value in (("vma_kib",1),("rss_kib",0),("huge_kib",0),("hinted",False)):
            doc = deepcopy(self.proof)
            doc["launches"]["huge"]["memory"]["4097"][field] = value
            doc["summary"]["memory"]["huge"]["4097"][field] = value
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.memory(doc)
        doc = deepcopy(self.time)
        doc["summary"]["setup"]["4095"]["pages"] += 1
        with self.assertRaises(ValueError):
            c.balance(doc)

    def test_score_and_output(self):
        doc = deepcopy(self.proof)
        trace = doc["launches"]["huge"]["trace"]
        i = next(i for i,x in enumerate(trace) if x.startswith("llmcpu slots scores "))
        trace[i] = trace[i][:-1]+("1" if trace[i][-1]=="0" else "0")
        with self.assertRaises(ValueError):
            c.independent(doc)
        doc = deepcopy(self.time)
        doc["rows"][-1]["text"] += " extra"
        with self.assertRaises(ValueError):
            c.independent(doc)

    def test_clocks(self):
        for field in c.INTERVALS:
            for key in ("pages_ms","huge_ms","ratios","median_ratio","wins","combined","pages_first","huge_first"):
                doc = deepcopy(self.time)
                s = doc["summary"]["metrics"]["7169"][field]
                s[key] = [] if key=="ratios" else s[key]+1
                with self.subTest(field=field,key=key), self.assertRaises(ValueError):
                    c.balance(doc)
        doc = deepcopy(self.time)
        item = next(x for x in doc["rows"] if x["pair"]==5)
        item["clocks"]["arrival_ns"][0] = 0
        with self.assertRaises(ValueError):
            c.balance(doc)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
