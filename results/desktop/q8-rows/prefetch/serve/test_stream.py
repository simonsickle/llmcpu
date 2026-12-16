"""Exercise the four-server protocol without a model using synthetic clocks and scores."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path
import gzip
import json
import sys
import unittest

import stream as p


PINS = None


def trace(rows):
    lines = []
    for row in rows:
        n = len(row["ids"])
        for j,t in enumerate(row["tokens"]):
            first,pos = int(j==0),n-1+j
            score = p.digest(p.encode([row["name"],pos,t]))
            lines.extend([f"llmcpu slots view 0 {n if first else 1} 0 {0 if first else pos} {first} 1 {n if first else 0}",
                          f"llmcpu slots scores 0 {pos} {first} {p.WIDTH} {score}",
                          f"llmcpu delivered {t}"])
    return lines


def fixture(pins,mode="mapped",phase="check",proof=None,fallback=None):
    m = p.config(mode,pins,phase)
    if phase=="time" and proof is fallback is None:
        proof,fallback = (p.encode(fixture(pins,mode,k)) for k in ("check","avx2"))
    answers,refs,a = p.prerequisites(m,pins,proof,fallback)
    doc = dict(phase=phase,config=m,proofs=refs,launches={},rows=[])
    bank = json.loads(gzip.decompress(p.BANK.read_bytes()))["launches"][0]["rows"]
    source = {r["name"]:r for r in bank}
    for i,(pair,place,arm,name) in enumerate(p.schedule(phase)):
        row = deepcopy(source[name])
        if name=="warm":
            row.update(cap=32,predicted_n=18,text=p.WARM_TEXT,text_sha256=p.digest(p.WARM_TEXT.encode()),
                       tokens=list(p.WARM_IDS))
        row.update(deepcopy(p.PROMPTS[name]),prompt_n=len(p.PROMPTS[name]["ids"]),pair=pair,place=place,
                   arm=arm,parked_ticks={k:0 for k in p.ARMS if k!=arm})
        if pair:
            n = len(row["tokens"])
            interval = {"plain":8,"unroll":6,"t0_8":4,"t1_16":10}[arm]+place
            start = 4096*(i+1)
            arrivals = [start+80+k*interval for k in range(n)]
            row.update(clock=[start,*arrivals,arrivals[-1]+20],prompt_ms=60000,
                       predicted_ms=1000*interval*(n-1))
        doc["rows"].append(row)
    for arm in p.ARMS:
        kernels = ["llmcpu greedy AVX2","llmcpu Q8_0 GEMV queue grain 128"]
        if m["avx2"]:
            kernels += ["llmcpu Q8_0 GEMV AVX2-FMA","llmcpu Q8_0 prompt AVX2-FMA"]
        else:
            kernels += ["llmcpu Q8_0 16-token prompt AVX-512 VNNI","llmcpu Q8_0 GEMV AVX-512 VNNI",
                        "llmcpu Q8_0 rows AVX-512 VNNI"]
            if arm!="plain":
                kernels.append(p.MARKERS[arm])
        own = [r for r in doc["rows"] if r["arm"]==arm]
        doc["launches"][arm] = dict(**p.contract(m,arm),kernels=sorted(kernels),metrics=p.g.totals(own),
                                  masks={"0,2,4":8},slot=dict(p.SLOT),exit_status=0,repacked=False,
                                  trace=[] if phase=="time" else trace(own))
    doc["summary"] = p.summary(doc,answers,a)
    return doc


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = tuple(p.encode(fixture(PINS,"mapped",phase)) for phase in ("check","avx2"))
        cls.timed = p.encode(fixture(PINS,"mapped","time",*cls.refs))

    def reject(self,doc):
        refs = self.refs if doc["phase"]=="time" else ()
        with self.assertRaises(ValueError):
            p.validate(p.encode(doc),PINS,*refs)

    def test_pins(self):
        src = p.table(PINS)
        for key in [*p.BEFORE,"scripts/local.py",p.DRIVER]:
            with self.subTest(key=key),self.assertRaises(ValueError):
                p.identity(p.ledger(src|{key:p.BEFORE.get(key,"f"*64)}))

    def test_replay(self):
        for mode in p.MODES:
            refs = tuple(p.encode(fixture(PINS,mode,phase)) for phase in ("check","avx2"))
            for i,raw in enumerate(refs):
                d = p.validate(raw,PINS)
                self.assertEqual(d["summary"]["markers"],dict(plain=0,unroll=1-i,t0_8=1-i,t1_16=1-i))
                self.assertEqual(d["summary"]["fp32"],130*p.WIDTH)
                self.assertEqual(d["summary"]["prompts"],335)
            trial = p.validate(p.encode(fixture(PINS,mode,"time",*refs)),PINS,*refs)
            self.assertEqual(len(trial["rows"]),76)
            self.assertEqual(trial["launches"]["plain"]["metrics"]["prompt_tokens_total"],2815)
            self.assertEqual(len(p.console(trial).splitlines()),77)
            records = trial["summary"]["total"]["body"]["comparisons"]
            self.assertEqual(len(records),6)
            self.assertEqual(records["plain/t0_8"]["wins"],8)
            self.assertEqual(records["unroll/t1_16"]["wins"],0)

    def test_orders(self):
        self.assertEqual(Counter((a,b) for row in p.ORDER for a,b in zip(row,row[1:])),
                         dict.fromkeys(permutations(p.ARMS,2),2))
        for parity in (0,1):
            for col in zip(*p.ORDER[parity::2]):
                self.assertEqual(set(col),set(p.ARMS))

    def test_scores(self):
        doc = json.loads(self.refs[0])
        doc["launches"]["unroll"]["trace"][1] = "llmcpu slots scores 0 24 1 151936 "+"9"*64
        self.reject(doc)

    def test_prompt_substitution(self):
        doc = json.loads(self.refs[0])
        for row in doc["rows"]:
            row["ids"][2] = 199
        self.reject(doc)

    def test_markers(self):
        for i in (0,1):
            doc = json.loads(self.refs[i])
            e = doc["launches"]["t0_8"]
            e["kernels"] = sorted(e["kernels"]+[p.MARKERS["t0_8"]])
            self.reject(doc)

    def test_repack_fallback(self):
        doc = fixture(PINS,"repack")
        for e in doc["launches"].values():
            e.update(repacked=True,kernels=["llmcpu greedy AVX2"])
        doc["summary"] = p.summary(doc,{})
        self.assertEqual(p.validate(p.encode(doc),PINS)["summary"]["markers"],dict.fromkeys(p.ARMS,0))
        doc["launches"]["plain"]["repacked"] = False
        self.reject(doc)

    def test_cache(self):
        doc = json.loads(self.timed)
        doc["launches"]["plain"]["metrics"]["prompt_tokens_cached_total"] = 1
        self.reject(doc)

    def test_idle(self):
        doc = json.loads(self.timed)
        row = doc["rows"][-1]
        row["parked_ticks"]["plain"] = 99999
        self.reject(doc)

    def test_overlap(self):
        doc = json.loads(self.timed)
        first,second = doc["rows"][12:14]
        second["clock"][0] = first["clock"][-1]
        self.reject(doc)

    def test_seal(self):
        with self.assertRaises(ValueError):
            p.validate(self.timed,PINS,self.refs[0],p.encode(fixture(PINS,"repack","avx2")))

    def test_ratios(self):
        doc = json.loads(self.timed)
        doc["summary"]["total"]["body"]["comparisons"]["unroll/t0_8"]["left_first"] += 0.01
        self.reject(doc)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
