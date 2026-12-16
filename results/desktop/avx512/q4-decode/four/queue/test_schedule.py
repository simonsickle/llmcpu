"""Replay prior model traces with simulated controls, dispatch and clocks."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import schedule as g


def fixture(key,phase,proof=None,fallback=None):
    m = g.config(key,PINS,phase)
    control,_ = g.reference(key,m["avx2"])
    doc = dict(phase=phase,config=m,launches=[],proofs={})
    if phase=="time":
        doc["proofs"] = dict(check=g.digest(proof),avx2=g.digest(fallback))
    for i,(pair,arm) in enumerate(g.schedule(m)):
        e = deepcopy(control)
        e.update(pair=pair,arm=arm,**g.contract(m,arm))
        if arm=="queue" and not m["avx2"]:
            e["kernels"] = sorted([*e["kernels"],g.MARKER])
        if pair:
            e["trace"] = []
            rows = {r["name"]:r for r in e["rows"]}
            e["rows"] = [rows[name] for name in g.tasks(m,pair)]
            step = 2 if arm=="fixed" else 1 if pair in (1,4,5) else 4
            for j,row in enumerate(e["rows"][1:]):
                count = len(row["tokens"])
                clock = [1000*(i+1)+300*j+k*step for k in range(count+2)]
                row.update(clock=clock,prompt_ms=step*1000,predicted_ms=(count-1)*step*1000)
        doc["launches"].append(e)
    doc["summary"] = g.summary(doc["launches"],phase=="time")
    return g.encode(doc)


class Queued(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof = fixture("q3","check")
        cls.fallback = fixture("q3","avx2")
        cls.timing = fixture("q3","time",cls.proof,cls.fallback)

    def reject(self,doc):
        refs = (self.proof,self.fallback) if doc["phase"]=="time" else ()
        with self.assertRaises(ValueError):
            g.validate(g.encode(doc),PINS,*refs)

    def test_previous_outputs(self):
        for key in ("q2","q3"):
            for phase in ("check","avx2"):
                doc = g.validate(fixture(key,phase),PINS)
                old,h = g.reference(key,phase=="avx2")
                self.assertEqual(doc["config"]["reference_sha256"],h)
                self.assertEqual(doc["summary"]["fp32"],old["metrics"]["tokens_predicted_total"]*151936)
                self.assertEqual(len(g.console(doc).splitlines()),3)
                wide = int(phase=="check")
                self.assertEqual(doc["summary"]["markers"],dict(fixed=0,queue=wide))
                self.assertEqual(doc["summary"]["x4_markers"],dict(fixed=wide,queue=wide))
                for e in doc["launches"]:
                    self.assertEqual(e["controls"]["LLMCPU_Q4_GEMV4"],"1")
                    self.assertEqual(e["controls"].get("LLMCPU_Q4_QUEUE"),"1" if e["arm"]=="queue" else None)

    def test_against_reference(self):
        for what in ("score","ids","text","anchor"):
            with self.subTest(mutation=what):
                doc = json.loads(self.proof)
                # Even agreement between both arms must fail on a reference mismatch.
                for e in doc["launches"]:
                    row = e["rows"][1]
                    if what=="score":
                        e["trace"][1] = e["trace"][1][:-64]+"f"*64
                    if what=="ids":
                        row["ids"][2] += 1
                    if what=="text":
                        row["text"] += "?"
                        row["text_sha256"] = g.digest(row["text"].encode())
                if what=="anchor":
                    doc["config"]["reference_sha256"] = "0"*64
                self.reject(doc)

    def test_dispatch(self):
        for what in ("base","switch","inactive","avx2","duplicated","x4","unknown","q6","arm","mask","stop"):
            with self.subTest(mutation=what):
                doc = json.loads(self.fallback if what=="avx2" else self.proof)
                a,b = doc["launches"]
                if what=="base": a["controls"].pop("LLMCPU_Q4_GEMV4")
                if what=="switch": b["controls"].pop("LLMCPU_Q4_QUEUE")
                if what=="inactive": b["kernels"].remove(g.MARKER)
                if what in ("avx2","duplicated"): b["kernels"] = sorted([*b["kernels"],g.MARKER])
                if what=="x4": b["kernels"].remove(g.Q4)
                if what=="unknown": a["kernels"] = sorted([*a["kernels"],g.MARKER])
                if what=="q6": b["controls"]["LLMCPU_Q6_GEMV"] = "1"
                if what=="arm": b["arm"] = "fixed"
                if what=="mask": b["affinity"] = [0,1,2]
                if what=="stop": a["rows"][1]["stop"] = "eos"
                self.reject(doc)

    def test_balanced_rounds(self):
        doc = g.validate(self.timing,PINS,self.proof,self.fallback)
        runs = doc["launches"]
        self.assertEqual([e["arm"] for e in runs[::2]],["fixed","queue","queue","fixed","fixed","queue"])
        for i in range(6):
            a,b = runs[2*i:2*i+2]
            self.assertEqual({a["arm"],b["arm"]},{"fixed","queue"})
            for e in (a,b):
                self.assertEqual(e["rows"][1]["name"],"brief" if i%2 else "cache")
        self.assertEqual(doc["summary"]["total"]["body"],dict(fixed=220,queue=275,paired=1.25,
                         ratios=[2,.5,.5,2,2,.5],wins=3,overall=.8,fixed_first=2,queue_first=.5))
        self.assertEqual(len(g.console(doc).splitlines()),13)

    def test_timing_mutations(self):
        for what in ("order","short","first","overlap","server","summary","cached","tokens","extra","refs","id"):
            with self.subTest(mutation=what):
                doc = json.loads(self.timing)
                e = doc["launches"][1]
                _,r,s = e["rows"]
                if what=="order": e["rows"][1:] = [s,r]
                if what=="short": r["clock"].pop()
                if what=="first": r["clock"][1] = r["clock"][0]
                if what=="overlap": s["clock"][0] = r["clock"][-1]
                if what=="server": s["predicted_ms"] = 1e10
                if what=="summary": doc["summary"]["total"]["first"]["wins"] = 5
                if what=="cached": e["metrics"]["prompt_tokens_cached_total"] = 1
                if what=="tokens": r["tokens"][0] += 1
                if what=="extra": e["trace"] = ["llmcpu delivered 2"]
                if what=="refs": doc["proofs"]["avx2"] = g.digest(self.proof)
                if what=="id": doc["config"]["server_sha256"] = "1"*64
                self.reject(doc)

    def test_prerequisites(self):
        wrong = fixture("q2","check")
        for normal,avx2 in ((None,None),(self.proof,None),(self.fallback,self.proof),(wrong,self.fallback)):
            with self.assertRaises(ValueError):
                g.validate(self.timing,PINS,normal,avx2)

    def test_inventory(self):
        for what in ("duplicate","missing","changed","moved","absent","driver"):
            with self.subTest(mutation=what):
                data = g.table(PINS)
                if what=="missing": data.pop("scripts/local.py")
                if what=="changed": data["scripts/local.py"] = "f"*64
                if what=="moved": data["scripts/different.py"] = data.pop("scripts/local.py")
                if what=="absent": data["src/desktop/tiles.hpp"] = g.PARENT["src/desktop/tiles.hpp"]
                if what=="driver": data[g.DRIVER] = "a"*64
                with self.assertRaises(ValueError):
                    g.identity(PINS+PINS if what=="duplicate" else g.ledger(data))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
