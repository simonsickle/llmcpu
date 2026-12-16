"""Exercise replay with genuine four-row score traces and synthetic settings and clocks."""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import sys
import unittest

import ahead as g


PINS = None


def fixture(key,phase,proof=None,fallback=None):
    m = g.config(key,PINS,phase)
    baseline,_ = g.reference(key,m["avx2"])
    doc = dict(phase=phase,config=m,launches=[],proofs={})
    if phase=="time":
        doc["proofs"] = dict(check=g.digest(proof),avx2=g.digest(fallback))
    steps = dict(x4=[4]*6,t0_2=[2,2,4,8,2,8],t1_6=[8,8,8,2,2,2])
    for i,(pair,arm) in enumerate(g.schedule(m)):
        e = deepcopy(baseline)
        e.update(pair=pair,arm=arm,**g.contract(m,arm))
        if arm!="x4" and not m["avx2"]:
            e["kernels"] = sorted([*e["kernels"],g.MARKERS[arm]])
        if pair:
            e["trace"] = []
            rows = {r["name"]:r for r in e["rows"]}
            e["rows"] = [rows[name] for name in g.tasks(m,pair)]
            delta = steps[arm][pair-1]
            for j,row in enumerate(e["rows"][1:]):
                n = len(row["tokens"])
                start = 10000*(i+1)+2000*j
                step = delta*(2 if row["name"]=="brief" else 1)
                # Keep startup and the stream terminator above all token
                # gaps, to catch accidental inclusion of either endpoint.
                tokens = [start+11*delta+k*step for k in range(n)]
                row.update(clock=[start,*tokens,tokens[-1]+17*delta],
                           prompt_ms=1000*delta,predicted_ms=1000*step*(n-1))
        doc["launches"].append(e)
    doc["summary"] = g.summary(doc["launches"],phase=="time")
    return g.encode(doc)


class Ahead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = fixture("q3","check")
        cls.avx2 = fixture("q3","avx2")
        cls.refs = (cls.check,cls.avx2)
        cls.timed = fixture("q3","time",*cls.refs)

    def reject(self,doc):
        refs = self.refs if doc["phase"]=="time" else ()
        with self.assertRaises(ValueError):
            g.validate(g.encode(doc),PINS,*refs)

    def test_pins(self):
        src = g.table(PINS)
        self.assertEqual(g.digest(g.ledger({**{k:h for k,h in src.items() if k not in (g.BINARY,g.DRIVER)},
                                            **g.BEFORE})),g.PARENT_SHA)
        for changed in (*g.BEFORE,g.DRIVER,"scripts/local.py"):
            with self.subTest(key=changed),self.assertRaises(ValueError):
                g.identity(g.ledger(src|{changed:g.BEFORE.get(changed,"e"*64)}))
        with self.assertRaises(ValueError):
            g.identity(PINS+PINS)

    def test_reference(self):
        for key in g.MODELS:
            for phase in ("check","avx2"):
                doc = g.validate(fixture(key,phase),PINS)
                original,h = g.reference(key,phase=="avx2")
                wide = int(phase=="check")
                self.assertEqual(doc["config"]["reference_sha256"],h)
                self.assertEqual(doc["config"]["screen_sha256"],g.digest(g.pinned("prefetch/timings.tsv")))
                self.assertEqual(doc["summary"]["markers"],dict(x4=0,t0_2=wide,t1_6=wide))
                self.assertEqual(doc["summary"]["x4_markers"],dict.fromkeys(g.ARMS,wide))
                self.assertEqual(doc["summary"]["fp32"],original["metrics"]["tokens_predicted_total"]*151936)
                for e in doc["launches"]:
                    self.assertEqual(e["trace"],original["trace"])
                    self.assertEqual(e["controls"]["LLMCPU_Q4_GEMV4"],"1")
                    self.assertEqual(e["controls"].get("LLMCPU_Q4_PREFETCH"),None if e["arm"]=="x4" else e["arm"])
                self.assertEqual(len(g.console(doc).splitlines()),4)

    def test_shared_mutations(self):
        # Even a matching change across all three arms must fail.
        for name in ("score","ids","text","anchor"):
            doc = json.loads(self.check)
            for e in doc["launches"]:
                r = e["rows"][1]
                if name=="score":
                    e["trace"][1] = e["trace"][1][:-64]+"0"*64
                if name=="ids":
                    r["ids"][1] += 1
                if name=="text":
                    r["text"] += "!"
                    r["text_sha256"] = g.digest(r["text"].encode())
            if name=="anchor":
                doc["config"]["reference_sha256"] = "1"*64
            with self.subTest(name=name):
                self.reject(doc)

    def test_dispatch(self):
        for change in ("missing","wrong","both","disabled","fallback","base","q4","control","other","arm","mask"):
            doc = json.loads(self.avx2 if change=="fallback" else self.check)
            a,b,c = doc["launches"]
            m,n = g.MARKERS["t0_2"],g.MARKERS["t1_6"]
            if change in ("missing","wrong"): b["kernels"].remove(m)
            if change in ("both","wrong"): b["kernels"] = sorted(b["kernels"]+[n])
            if change=="disabled": c["controls"].pop("LLMCPU_Q4_PREFETCH")
            if change=="fallback": c["kernels"] = sorted(c["kernels"]+[n])
            if change=="base": a["kernels"] = sorted(a["kernels"]+[m])
            if change=="q4": c["kernels"].remove(g.Q4)
            if change=="control": a["controls"].pop("LLMCPU_Q4_GEMV4")
            if change=="other": b["controls"]["LLMCPU_Q4_QUEUE"] = "1"
            if change=="arm": c["arm"] = "x4"
            if change=="mask": a["affinity"] = [1,2,4]
            with self.subTest(change=change):
                self.reject(doc)

    def test_order_and_intervals(self):
        doc = g.validate(self.timed,PINS,*self.refs)
        self.assertEqual(len(g.console(doc).splitlines()),19)
        seq = [e["arm"] for e in doc["launches"]]
        order = [tuple(seq[i:i+3]) for i in range(0,len(seq),3)]
        self.assertCountEqual(order,list(permutations(g.ARMS)))
        for i in range(2):
            for column in zip(*order[i::2],strict=True):
                self.assertCountEqual(column,g.ARMS)
        for e in doc["launches"]:
            self.assertEqual(e["rows"][1]["name"],"cache" if e["pair"]%2 else "brief")
        total = doc["summary"]["total"]
        self.assertEqual(total["body"]["t0_2"],dict(x4=173*4,variant=173*3,paired=1.5,
                          ratios=[2,2,1,.5,2,.5],wins=3,overall=24/26,x4_first=2,variant_first=.5))
        self.assertEqual(total["gap"]["t1_6"]["x4"],8)
        self.assertEqual(total["gap"]["t1_6"]["variant"],10)
        self.assertEqual(total["gap"]["t1_6"]["x4_first"],.5)
        self.assertEqual(total["gap"]["t1_6"]["variant_first"],2)
        self.assertEqual(total["first"]["t0_2"]["x4"],88)

    def test_invalid_clocks(self):
        for key in ("order","short","overlap","server","cache","tokens","extra","proof","gap","wins","empty"):
            doc = json.loads(self.timed)
            e = doc["launches"][1]
            _,r,s = e["rows"]
            if key=="order": e["rows"][1:] = [s,r]
            if key=="short": r["clock"].pop()
            if key=="overlap": s["clock"][0] = r["clock"][-1]
            if key=="server": s["predicted_ms"] = 1e10
            if key=="cache": e["metrics"]["prompt_tokens_cached_total"] = 1
            if key=="tokens": r["tokens"][0] += 1
            if key=="extra": e["trace"] = ["llmcpu delivered 9"]
            if key=="proof": doc["proofs"]["avx2"] = g.digest(self.check)
            if key=="gap": doc["summary"]["total"]["gap"]["t1_6"]["x4"] = 10
            if key=="wins": doc["summary"]["cache"]["first"]["t0_2"]["wins"] = 6
            if key=="empty": doc["launches"].pop()
            with self.subTest(key=key):
                self.reject(doc)

    def test_wrong_proof(self):
        for deps in ((None,None),(self.check,None),self.refs[::-1],(fixture("q2","check"),self.avx2)):
            with self.assertRaises(ValueError):
                g.validate(self.timed,PINS,*deps)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
