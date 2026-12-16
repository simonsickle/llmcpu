"""Test the independent arithmetic, input binding and append-only archive."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import unittest

import collect as c
import test_gemv as t


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files = {}
        for model in c.gemv.MODELS:
            a,b = (t.fixture(model,mode) for mode in ("check","avx2"))
            timing = t.fixture(model,"time",a,b)
            cls.clock = json.loads(timing)
            for data in (a,b,timing):
                report = json.loads(data)
                tag = model+"-"+report["phase"]
                cls.files[c.name(tag,"json")] = data
                cls.files[c.name(tag,"log")] = c.gemv.console(report)

    def test_replay(self):
        captures = c.archive.replay(self.files,t.PINS)
        self.assertEqual(captures.keys(),c.CASES.keys())
        table = c.report(captures).decode()
        self.assertIn("mapped Q5_K",table)
        self.assertNotIn("Q4_K",table)
        self.assertEqual(table.count("4/8"),24)
        self.assertEqual(table.count("eight A/B"),2)
        for key,width in c.gemv.WIDTH.items():
            self.assertEqual(captures[key+"-check"]["summary"]["fp32"],128*width)
            self.assertEqual(captures[key+"-avx2"]["summary"]["markers"]["x4"],0)
            self.assertEqual(captures[key+"-time"]["summary"]["total"]["wall"]["paired"],1.25)

    def test_reject_incomplete(self):
        for name in ("q2-time","q2-check","danube-avx2"):
            files = self.files.copy()
            files.pop(c.name(name,"json"))
            if name!="q2-time":
                files.pop(c.name(name,"log"))
            with self.assertRaises(ValueError):
                c.archive.replay(files,t.PINS)
        files = self.files|{c.name("q2-check","log"):b"unrelated"}
        with self.assertRaises(ValueError):
            c.archive.replay(files,t.PINS)

    def test_independent_clocks(self):
        c.verify_times(self.clock)
        for attr in ("plain","x4","paired","plain_first","x4_first","wins","overall","ratios"):
            doc = deepcopy(self.clock)
            row = doc["summary"]["total"]["wall"]
            row[attr] = row[attr][::-1][1:] if attr=="ratios" else row[attr]+1
            with self.subTest(attr=attr),self.assertRaises(ValueError):
                c.verify_times(doc)
        for attr in ("order","column","end"):
            doc = deepcopy(self.clock)
            launch = doc["launches"][-1]
            if attr=="order":
                launch["arm"]="x4"
            if attr=="column":
                launch["rows"][-1]["clock"].pop()
            if attr=="end":
                launch["rows"][-1]["clock"][-1]+=100
            with self.subTest(attr=attr),self.assertRaises(ValueError):
                c.verify_times(doc)

    def test_receipt(self):
        # Rebuild a mock receipt around the real source hashes. No model needed.
        g,b = c.gemv,c.build
        files = g.table(t.PINS)
        server = files.pop(g.BINARY)
        files.pop(g.DRIVER)
        before = files|g.BEFORE
        del before[g.NEW]
        delta = "".join(f"diff --git a/{k} b/{k}\n" for k in sorted(g.CHANGES)).encode()
        units = {k:dict(command=f"cc -O3 -DNDEBUG -o out -c $ROOT/{k}",object=str(i)*64,includes=v)
                 for i,(k,v) in enumerate(b.UNITS.items())}
        receipt = dict(options=b.OPTIONS,generated=dict.fromkeys(b.GENERATED,"b"*64),units=units,
                       database="c"*64,server=server,checker="d"*64,patch=g.digest(delta),
                       source=g.digest(g.ledger(files)),tools=dict.fromkeys(("cc","c++","cmake","ninja"),"v"))
        meta = {"launch.sha256":t.PINS,"base.txt":b"b"*64+b"\n","native.log":c.native.expected(),
                "parent.sha256":g.ledger(before),"source.sha256":g.ledger(files),"before.sha256":g.ledger(g.BEFORE),
                "after.sha256":g.ledger({k:files[k] for k in g.CHANGES}),"release.patch.gz":gzip.compress(delta),
                "build.json":b.encode(receipt)}
        self.assertEqual(c.manifest(meta,None)["server"],server)
        for name,v in meta.items():
            if name=="base.txt":
                continue
            bad = gzip.compress(delta+b"z") if name.endswith(".gz") else v+b"\n"
            with self.subTest(name=name),self.assertRaises(ValueError):
                c.manifest(meta|{name:bad},None)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    t.PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
