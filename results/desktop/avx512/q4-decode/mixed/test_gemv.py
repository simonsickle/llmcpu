"""Offline checks using previous real Q4_K traces, simulated launch settings and synthetic times."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import gemv as g


def fixture(key,phase,proof=None,fallback=None):
    m = g.config(key,PINS,phase)
    control,_ = g.reference(key,m["avx2"])
    runs = []
    doc = dict(phase=phase,config=m,launches=runs,proofs={})
    if phase=="time":
        doc["proofs"] = dict(check=g.digest(proof),avx2=g.digest(fallback))
    for i,(pair,arm) in enumerate(g.schedule(m)):
        e = deepcopy(control)
        e.update(pair=pair,arm=arm,**g.run.contract(m,arm))
        if not m["avx2"]:
            if arm in ("q4","both"):
                e["kernels"].append(g.Q4)
            if arm in ("q6","both"):
                e["kernels"].append(g.Q6)
            e["kernels"].sort()
        if pair:
            e["trace"] = []
            by_name = {r["name"]:r for r in e["rows"]}
            e["rows"] = [by_name[name] for name in g.run.tasks(m,pair)]
            a_first = g.ORDERS[pair-1].index("plain")<g.ORDERS[pair-1].index("both")
            step = dict(plain=2,q4=1,q6=3,both=1 if a_first else 4)[arm]
            for j,r in enumerate(e["rows"][1:],1):
                n = len(r["tokens"])
                c = [1000*(i+1)+300*j+k*step for k in range(n+2)]
                r.update(clock=c,prompt_ms=step*1000,predicted_ms=(n-1)*step*1000)
        runs.append(e)
    doc["summary"] = g.summary(runs,phase=="time")
    return g.encode(doc)


class FourWay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal = fixture("q3","check")
        cls.fallback = fixture("q3","avx2")
        cls.timing = fixture("q3","time",cls.normal,cls.fallback)

    def reject(self,doc):
        deps = [self.normal,self.fallback] if doc["phase"]=="time" else []
        with self.assertRaises(ValueError):
            g.validate(g.encode(doc),PINS,*deps)

    def test_williams_balance(self):
        orders = g.ORDERS
        self.assertEqual(len(orders),8)
        self.assertTrue(all(sorted(row)==sorted(g.ARMS) for row in orders))
        for subset in (orders[::2],orders[1::2]):
            for column in zip(*subset):
                self.assertEqual(set(column),set(g.ARMS))
            edges = Counter((a,b) for row in subset for a,b in zip(row,row[1:]))
            self.assertEqual(edges,Counter(permutations(g.ARMS,2)))
        for a,b in permutations(g.ARMS,2):
            self.assertEqual(sum(r.index(a)<r.index(b) for r in orders),4)

    def test_reference(self):
        for key in g.MODELS:
            for phase in ("check","avx2"):
                doc = g.validate(fixture(key,phase),PINS)
                old,h = g.reference(key,phase=="avx2")
                self.assertEqual(doc["config"]["reference_sha256"],h)
                self.assertEqual(doc["summary"]["fp32"],old["metrics"]["tokens_predicted_total"]*151936)
                self.assertEqual(doc["summary"]["eos"],1)
                self.assertEqual(len(g.console(doc).splitlines()),5)
                counts = doc["summary"]["markers"]
                for marker in ("q4","q6"):
                    self.assertEqual({a for a in counts if counts[a][marker]},
                                     {marker,"both"} if phase=="check" else set())

    def test_mutated_reference(self):
        # All four agree with one another. They must still match the public baseline.
        for what in ("inputs","scores","anchor"):
            doc = json.loads(self.normal)
            for e in doc["launches"]:
                if what=="inputs":
                    e["rows"][1]["ids"][1] += 1
                if what=="scores":
                    e["trace"][1] = e["trace"][1].rsplit(" ",1)[0]+" "+"9"*64
            if what=="anchor":
                doc["config"]["reference_sha256"] = "b"*64
            with self.subTest(what=what):
                self.reject(doc)
        with patch.dict(g.ANCHORS,{"gemv.py":"a"*64}),self.assertRaises(ValueError):
            g.pinned("gemv.py")

    def test_switches(self):
        for target in ("q4","q6","both","plain","avx2","controls","settings","clock","marker","duplicate"):
            with self.subTest(target=target):
                doc = json.loads(self.fallback if target=="avx2" else self.normal)
                plain,q4,q6,both = doc["launches"]
                if target=="plain": plain["kernels"].append(g.Q6)
                if target=="avx2": both["kernels"].append(g.Q6)
                if target=="q4": q4["kernels"].remove(g.Q4)
                if target=="q6": q6["kernels"].remove(g.Q6)
                if target=="both": both["kernels"].remove(g.Q4)
                if target=="controls": q6["controls"]["LLMCPU_Q4_GEMV4"] = "1"
                if target=="settings": q4["controls"]["LLMCPU_Q6_GEMV"] = "0"
                if target=="clock": both["rows"][-1]["clock"] = [1,2]
                if target=="marker": both["controls"].pop("LLMCPU_Q6_GEMV")
                if target=="duplicate": both["kernels"].append(g.Q6)
                for e in doc["launches"]:
                    e["kernels"].sort()
                self.reject(doc)

    def test_relative_orders(self):
        doc = g.validate(self.timing,PINS,self.normal,self.fallback)
        self.assertEqual(len(g.console(doc).splitlines()),33)
        for task in ("cache","brief","total"):
            for k in ("first","body","wall","decode","prefill"):
                q = doc["summary"][task][k]
                self.assertEqual(len(q["comparisons"]),6)
                b = q["comparisons"]["plain/both"]
                self.assertEqual((b["paired"],b["wins"],b["overall"]), (1.25,4,.8))
                self.assertEqual([b["left_first"],b["right_first"]],[2,.5])
                self.assertEqual(q["comparisons"]["plain/q4"]["paired"],2)
                self.assertEqual(q["comparisons"]["q4/q6"]["paired"],1/3)
        totals = doc["summary"]["total"]
        self.assertEqual(totals["body"]["medians"]["plain"],220)
        self.assertEqual(totals["wall"]["medians"]["q6"],342)
        self.assertEqual(totals["prefill"]["medians"]["q4"],2)

    def test_clock_integrity(self):
        for what in ("order","timing","trace","missing","start","fake","warm","tokens","activation","late","ratio"):
            with self.subTest(what=what):
                doc = json.loads(self.timing)
                launches = doc["launches"]
                e = launches[2]
                r = e["rows"][1]
                if what=="order": launches[:2] = launches[1::-1]
                if what=="timing": r["clock"][1] = r["clock"][0]
                if what=="trace": e["trace"].append("llmcpu delivered 3")
                if what=="missing": launches.pop()
                if what=="start": r["clock"][0] = 1
                if what=="fake": r["prompt_ms"] = 10**8
                if what=="warm": e["rows"][0]["prompt_ms"] = 1
                if what=="tokens": r["tokens"].pop()
                if what=="activation": e["kernels"].remove(g.Q6)
                if what=="late": e["rows"][1:] = e["rows"][:0:-1]
                if what=="ratio": doc["summary"]["total"]["body"]["comparisons"]["q6/both"]["wins"] += 1
                self.reject(doc)

    def test_proofs_and_pins(self):
        for proofs in ((None,None),(self.normal,None),(self.fallback,self.normal),(fixture("q2","check"),self.fallback)):
            with self.assertRaises(ValueError):
                g.validate(self.timing,PINS,*proofs)
        for pin in (PINS+PINS,g.SOURCE,PINS.replace(b"driver/gemv.py",b"driver/fake.py")):
            with self.assertRaises(ValueError):
                g.identity(pin)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
