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
import test_medium as examples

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
        cls.proof = examples.fixture(cls.pins)
        cls.time = examples.fixture(cls.pins,"time",r.encode(cls.proof))
        cls.raw = capture(cls.proof)|capture(cls.time)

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
                if f.startswith("mid204-check"):
                    (folder/"raw"/(f+".gz")).write_bytes(gzip.compress(body,mtime=0))
            packed = {p.stem:p.read_bytes() for p in (folder/"raw").iterdir()}
            generated,records = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),packed)
            self.assertEqual(list(records),["check"])
            for f,body in generated.items():
                (folder/f).write_bytes(body)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)
            c.archive.main(["--add",str(root/"mid204-time.json"),"--compare",str(root),"--complete"],folder=folder)
            c.archive.main(["--complete"],folder=folder)
            self.assertIn("First to last token",(folder/"summary.md").read_text())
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
            p = Path(tmp)/"mid204-check.json"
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

    def test_trace_and_proof(self):
        doc = deepcopy(self.time)
        doc["proof_sha256"] = "f"*64
        with self.assertRaises(ValueError):
            r.validate(r.encode(doc),self.pins,r.encode(self.proof))
        for phase in (self.time,self.proof):
            doc = deepcopy(phase)
            doc["launches"]["mid"]["trace"].remove(r.MID)
            with self.assertRaises(ValueError):
                c.independent(doc)
            with self.assertRaises(ValueError):
                r.validate(r.encode(doc),self.pins,r.encode(self.proof) if phase is self.time else None)

    def test_early_selection(self):
        doc = deepcopy(self.proof)
        trace = doc["launches"]["mid"]["trace"]
        i = trace.index(c.EVENTS[0])
        trace[:] = trace[i:i+3] + trace[:i] + trace[i+3:]
        with self.assertRaises(ValueError):
            c.independent(doc)

    def test_score_and_output(self):
        doc = deepcopy(self.proof)
        trace = doc["launches"]["mid"]["trace"]
        i = next(i for i,x in enumerate(trace) if x.startswith("llmcpu slots scores "))
        trace[i] = trace[i][:-1]+("1" if trace[i][-1]=="0" else "0")
        with self.assertRaises(ValueError):
            c.independent(doc)
        doc = deepcopy(self.time)
        doc["rows"][-1]["text"] += " extra"
        with self.assertRaises(ValueError):
            c.independent(doc)

    def test_mixed_order_and_ties(self):
        doc = deepcopy(self.time)
        steps = {"paired":(6,8,13,11,7,9,15,18), "mid":(6,16,13,11,14,3,5,6)}
        for row in doc["rows"]:
            if row["n"]==1025 and row["pair"]>=0:
                ms = steps[row["arm"]][row["pair"]]
                row["clocks"].update(prompt_ms=1,decode_ms=31*ms,wall_ns=(2+31*ms)*10**6,
                                     arrival_ns=[(1+i*ms)*10**6 for i in range(32)])
        doc["summary"] = r.summary(doc,self.proof)
        c.independent(doc)
        self.assertEqual(doc["summary"]["metrics"]["1025"]["body_ms"],
                         dict(paired_ms=310,mid_ms=263.5,ratios=[1,.5,1,1,.5,3,3,3],
                              wins=3,median_ratio=1,combined=87/74,paired_first=2,mid_first=.75))

    def test_clocks(self):
        for field in c.INTERVALS:
            for key in ("paired_ms","mid_ms","ratios","median_ratio","wins","combined","paired_first","mid_first"):
                doc = deepcopy(self.time)
                s = doc["summary"]["metrics"]["1793"][field]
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
