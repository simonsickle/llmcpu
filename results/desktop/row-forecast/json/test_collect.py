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
import test_records as examples

r = c.r


def capture(doc):
    key = doc["config"]["key"]+"-"+doc["phase"]
    return {c.name(key,"json"):r.encode(doc), c.name(key,"log"):r.console(doc)}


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
        cls.raw = {}
        for tag in c.MODELS:
            check = examples.fixture(cls.pins,tag,"check")
            avx2 = examples.fixture(cls.pins,tag,"avx2")
            timing = examples.fixture(cls.pins,tag,"time",r.encode(check),r.encode(avx2))
            cls.raw.update(capture(check)|capture(avx2)|capture(timing))
        cls.proof,cls.time = check,timing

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
                    ("database","missing"),("patch","a"*64),("headers",{}),("units",{}),("options",{}),("tools",{})):
            altered = c.build.encode(info|{k:v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":altered},None)

    def test_append(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key,value in self.raw.items():
                (root/key).write_bytes(value)
            folder = root/"archive"
            folder.mkdir()
            for k in c.archive.TOOLS:
                (folder/k).write_bytes((c.HERE/k).read_bytes() if (c.HERE/k).is_file() else b"fixture\n")
            for k,data in self.meta.items():
                (folder/k).write_bytes(data)
            (folder/"raw").mkdir()
            packed = {k:gzip.compress(v,mtime=0) for k,v in self.raw.items() if k.startswith("json196-q2-check")}
            for k,v in packed.items():
                (folder/"raw"/(k+".gz")).write_bytes(v)
            generated,_ = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),packed)
            for k,v in generated.items():
                (folder/k).write_bytes(v)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--add",str(root/"json196-q2-time.json")],folder=folder)
            add = [str(root/k) for k in self.raw if k.endswith(".json") and k not in packed]
            c.archive.main(["--add",*add,"--compare",str(root),"--complete"],folder=folder)
            c.archive.main(["--complete"],folder=folder)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.archive.main([],folder=folder)
            (root/"json196-q3-time.rejected.json").write_text("{}")
            with self.assertRaises(ValueError):
                c.archive.pair(root/"json196-q3-time.json")

    def test_originals(self):
        records = c.replay(self.raw,self.pins)
        self.assertEqual(set(records),set(c.CASES))
        for k in ("json196-q3-check.log","json196-q2-avx2.json","json196-q3-time.log"):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.replay(self.raw|{k:self.raw[k]+b" "},self.pins)
        with self.assertRaises(ValueError):
            c.replay({k:v for k,v in self.raw.items() if "q3-check" not in k},self.pins)

    def test_committed_only(self):
        rows = ["llmcpu slots view 0 3 0 1 0 3 0"]
        hashes = [c.digest(bytes([i])) for i in range(4)]
        rows += [f"llmcpu slots scores 0 {i+1} 0 151936 {h}" for i,h in enumerate(hashes[:3])]
        rows += ["llmcpu delivered 8","llmcpu delivered 9","llmcpu slots view 0 1 0 3 0 1 0",
                 f"llmcpu slots scores 0 3 0 151936 {hashes[3]}","llmcpu delivered 10"]
        ids,committed,s = c.consume(iter(rows),3)
        self.assertEqual((ids,committed),([8,9,10],[hashes[0],hashes[1],hashes[3]]))
        self.assertEqual((s["accepted"],s["offered"],s["widths"]),(1,2,[3]))
        with self.assertRaises(ValueError):
            c.consume(iter(rows[:3]+rows[4:]),3)

    def test_scores(self):
        for key in ("accepted","offered","matches","markers","probes","forecasts"):
            changed = deepcopy(self.proof)
            changed["summary"]["csv"]["arms"]["auto"][key] += 1
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.diagnostics(changed)
        changed = deepcopy(self.proof)
        changed["rounds"][0]["runs"]["old"]["rows"][1]["text"] += "!"
        with self.assertRaises(ValueError):
            c.diagnostics(changed)

    def test_score_drift_and_grade(self):
        changed = deepcopy(self.proof)
        events = changed["rounds"][0]["runs"]["auto"]["events"]
        i = events.index("llmcpu verified batch 3")
        events[i+3] = events[i+3][:-64]+"a"*64
        changed["summary"] = r.analyze(changed,self.pins)
        c.diagnostics(changed)
        csv = changed["summary"]["csv"]
        self.assertEqual(csv["arms"]["auto"]["matches"],csv["answer"]-1)
        csv["strict"] = not csv["strict"]
        with self.assertRaises(ValueError):
            c.diagnostics(changed)

    def test_pairs(self):
        for key in ("ratios","wins","paired","combined","a_first","b_first"):
            changed = deepcopy(self.time)
            changed["summary"]["code"]["pairs"]["old/auto"][key] = -1
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.intervals(changed)
        for field in ("order","cases"):
            changed = deepcopy(self.time)
            changed["rounds"][0][field].reverse()
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.intervals(changed)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
