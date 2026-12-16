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
import test_pages as examples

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
        cls.pins = PINS.read_bytes()
        cls.proof = examples.fixture(cls.pins,"check")
        cls.avx2 = examples.fixture(cls.pins,"avx2")
        cls.time = examples.fixture(cls.pins,"time",r.encode(cls.proof),r.encode(cls.avx2))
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
                if f.startswith("pages167-check"):
                    (folder/"raw"/(f+".gz")).write_bytes(gzip.compress(body,mtime=0))
            packed = {p.stem:p.read_bytes() for p in (folder/"raw").iterdir()}
            generated,records = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),packed)
            self.assertEqual(list(records),["check"])
            for f,body in generated.items():
                (folder/f).write_bytes(body)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--add",str(root/"pages167-time.json")],folder=folder)
            c.archive.main(["--add",str(root/"pages167-avx2.json"),str(root/"pages167-time.json"),
                            "--compare",str(root),"--complete"],folder=folder)
            c.archive.main(["--complete"],folder=folder)
            self.assertIn("Minor faults",(folder/"summary.md").read_text())
            (folder/"summary.md").write_text("edited\n")
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)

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
            p = Path(tmp)/"pages167-check.json"
            p.with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.archive.pair(p)

    def test_diagnostics(self):
        for phase in self.proof,self.avx2:
            for key in "mapped_bytes","clears","fp32":
                bad = deepcopy(phase)
                bad["summary"]["article"][key] += 1
                with self.subTest(key=key), self.assertRaises(ValueError):
                    c.independent(bad)
            for marker in "llmcpu KV pages mapped ","llmcpu KV pages cleared ","llmcpu slots scores ","llmcpu delivered ":
                bad = deepcopy(phase)
                traces = next(x for x in bad["launches"] if x["arm"]=="pages")["evidence"]
                i = next(i for i,line in enumerate(traces) if line.startswith(marker))
                traces[i] = traces[i][:-1]+("0" if traces[i][-1]!="0" else "1")
                with self.subTest(marker=marker), self.assertRaises(ValueError):
                    c.independent(bad)

    def test_wrong_memory_or_answer(self):
        for case in c.CONTEXTS:
            altered = deepcopy(self.proof)
            row = next(x for x in altered["launches"] if x["case"]==case)
            row["vmhwm_kib"] = [0]*len(row["vmhwm_kib"])
            with self.subTest(case=case), self.assertRaises(ValueError):
                c.independent(altered)
        for phase in (self.proof,self.time):
            altered = deepcopy(phase)
            altered["launches"][-1]["stdout"] += "!"
            with self.assertRaises(ValueError):
                c.independent(altered)

    def test_clocks(self):
        for field in c.INTERVALS:
            for key in ("plain","pages","ratios","paired","wins","combined","plain_first","pages_first"):
                doc = deepcopy(self.time)
                s = doc["summary"]["short8192"][field]
                s[key] = [] if key=="ratios" else s[key]+1
                with self.subTest(field=field,key=key), self.assertRaises(ValueError):
                    c.balance(doc)
        for key,value in (("pair",0),("clock_ns",[0,1,2]),("arm","other")):
            doc = deepcopy(self.time)
            doc["launches"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.balance(doc)
        for key in ("minflt","utime"):
            doc = deepcopy(self.time)
            doc["launches"][-1]["usage"][key] += 10
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.balance(doc)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
