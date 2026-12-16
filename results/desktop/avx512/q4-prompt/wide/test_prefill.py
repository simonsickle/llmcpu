"""Model-free checks of prompt lengths, score comparisons and timing calculations."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import prefill as p


def fixture(pins,key,phase,proof=None,fallback=None):
    m = p.config(key,pins,phase)
    refs = dict(check=p.digest(proof),avx2=p.digest(fallback)) if phase=="time" else {}
    order = p.schedule(m)
    source = list(range(719))
    now = 1

    def entry(pair,arm,seq):
        nonlocal now
        isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
        markers = ["llmcpu greedy AVX2","llmcpu Q4_K raw GEMV "+isa,
                   "llmcpu Q4_K tiled "+isa+" 128x256 separate tail 2"]
        if arm=="w16" and not m["avx2"]:
            markers.append(p.MARKER)
        rows,trace = [],[]
        for name in seq:
            warm = name=="warm"
            n = 26 if warm else int(name)
            tokens = [19,151645] if warm else [10,11,12,13]
            answer = "4" if warm else "Readers can visit the"
            row = dict(name=name,prompt="user "+p.QUESTIONS[name],ids=source[-n:],tokens=tokens,text=answer,
                       text_sha256=p.digest(answer.encode()),stop="eos" if warm else "limit",prompt_n=n,cache_n=0,
                       cap=p.CAPS[name],ignore_eos=not warm,predicted_n=len(tokens))
            if not warm:
                row["source_ids"] = source
            if not pair:
                for j,t in enumerate(tokens):
                    pos = n-1+j
                    h = p.digest(p.encode([name,j]))
                    trace += [f"llmcpu slots view 0 1 0 {pos} 0 1 0" if j else f"llmcpu slots view 0 {n} 0 0 1 1 {n}",
                              f"llmcpu slots scores 0 {pos} {int(j==0)} 151936 {h}",f"llmcpu delivered {t}"]
            elif not warm:
                # W16 halves prompt time in A-first rounds and loses in B-first
                # rounds. This separates the paired median from the ratio of sums.
                duration = n*(2 if arm=="plain" else 1 if pair in (1,4,5) else 4)
                row.update(clock=[now]+[now+duration+j for j in range(1,6)],
                           prompt_ms=duration*1000,predicted_ms=3000)
                now = row["clock"][-1]+1
            rows.append(row)
        return dict(pair=pair,arm=arm,affinity=p.g.CPUS,exit_status=0,kernels=sorted(markers),
                    metrics=p.totals(rows),trace=trace,rows=rows,
                    slot=dict(id=0,n_ctx=2048,speculative=False,is_processing=False),**p.contract(m,arm))

    runs = []
    for pair,arm in order:
        run = entry(pair,arm,p.tasks(m,pair))
        if p.probes(m,pair,arm):
            run["probes"] = [entry(pair,arm,[k]) for k in p.PROBES]
        runs.append(run)
    return p.encode(dict(phase=phase,config=m,proofs=refs,launches=runs,summary=p.summary(runs,bool(m["pairs"]))))


class Prefill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal = fixture(PINS,"q2","check")
        cls.restricted = fixture(PINS,"q2","avx2")
        cls.clock = fixture(PINS,"q2","time",cls.normal,cls.restricted)

    def reject(self,doc,*args):
        with self.assertRaises(ValueError):
            p.validate(p.encode(doc),PINS,*args)

    def test_work(self):
        for key in ("q2","q3"):
            for phase,seq in (("check",p.CHECK),("avx2",p.REDUCED)):
                doc = p.validate(fixture(PINS,key,phase),PINS)
                n = 2+4*len(seq)
                self.assertEqual(doc["summary"],dict(requests=1+len(seq),prompts=26+sum(map(int,seq)),
                                 outputs=n,eos=1,fp32=n*151936,markers=dict(plain=0,w16=int(phase=="check"))))
                self.assertEqual(len(p.console(doc).splitlines()),3)
                self.assertEqual([r["prompt_n"] for r in doc["launches"][1]["rows"][1:]],list(map(int,seq)))

    def test_short_and_tail_guards(self):
        for field in ("short","tail","prefix","suffix","source","slot","markers","control","clock","arm","reuse","token","order"):
            with self.subTest(field=field):
                doc = json.loads(self.normal)
                a,b = doc["launches"]
                row = next(r for r in b["rows"] if r["name"]=="513")
                if field=="short": b["probes"].pop()
                if field=="tail": row["ids"] = row["ids"][1:]
                if field=="prefix": row["ids"] = row["source_ids"][:513]
                if field=="suffix": row["source_ids"][-1] = 0
                if field=="source": row["source_ids"][0] = 1
                if field=="slot": a["slot"]["n_ctx"] = 1024
                if field=="markers": b["kernels"].remove(p.MARKER)
                if field=="control": b["controls"]["LLMCPU_FOLD4_W16"] = "01"
                if field=="clock": row["prompt_ms"] = 1
                if field=="arm": a["controls"]["LLMCPU_Q4_GEMV4"] = "1"
                if field=="reuse": row["cache_n"] = 256
                if field=="token": row["tokens"][-1] = 55
                if field=="order": a["rows"].reverse()
                self.reject(doc)

    def test_isolated_shape_matches_entire_reference(self):
        for field in ("length","marker","pos","score","order","stop","foreign","trace"):
            with self.subTest(field=field):
                doc = json.loads(self.normal)
                b = doc["launches"][1]
                probe = b["probes"][1]
                if field=="length": probe["rows"][0]["prompt_n"] = 15
                if field=="marker": probe["kernels"].remove(p.MARKER)
                if field=="pos": probe["trace"][0] = "llmcpu slots view 0 15 0 0 1 1 15"
                if field=="score": probe["trace"][1] = probe["trace"][1][:-64]+"c"*64
                if field=="order": b["probes"].reverse()
                if field=="stop": probe["rows"][0]["stop"] = "eos"
                if field=="foreign": probe["kernels"] = sorted(probe["kernels"]+["llmcpu Q4_K dense x4 AVX-512 VNNI"])
                if field=="trace": b["trace"][-2] = b["trace"][-2][:-64]+"d"*64
                self.reject(doc)

    def test_fallback_stays_narrow(self):
        doc = json.loads(self.restricted)
        for marker in (p.MARKER,"llmcpu Q8_0 rows AVX-VNNI","llmcpu Q4_K raw GEMV AVX-512 VNNI"):
            current = deepcopy(doc)
            row = current["launches"][1]
            row["kernels"] = sorted(row["kernels"]+[marker])
            self.reject(current)

    def test_paired_and_aggregate(self):
        doc = p.validate(self.clock,PINS,self.normal,self.restricted)
        self.assertEqual(len(p.console(doc).splitlines()),13)
        for name,total in (("short",80),("long",1593),("total",1673),("697",697)):
            s = doc["summary"][name]
            self.assertEqual(s["tokens"],total)
            self.assertEqual(s["tps"],dict(plain=0.5,w16=0.625))
            self.assertEqual(s["prefill"],dict(plain=2*total,w16=2.5*total,paired=1.25,
                             ratios=[2,0.5,0.5,2,2,0.5],plain_first=2,w16_first=0.5,overall=0.8,wins=3))
        for i in (0,4,8):
            a,b,c,d = [r["rows"][1:] for r in doc["launches"][i:i+4]]
            self.assertEqual([x["name"] for x in a],[x["name"] for x in b])
            self.assertEqual([x["name"] for x in c],[x["name"] for x in d])
            self.assertEqual([x["name"] for x in a],[x["name"] for x in c[::-1]])

    def test_proof_and_clock_guards(self):
        doc = json.loads(self.clock)
        self.reject(doc)
        self.reject(doc,self.restricted,self.normal)
        self.reject(doc,self.normal,fixture(PINS,"q3","avx2"))
        for field in ("proof","overlap","milliseconds","hidden","count","rate","order","digest","scope"):
            with self.subTest(field=field):
                current = deepcopy(doc)
                e = current["launches"][0]
                row = e["rows"][1]
                if field=="proof": current["proofs"]["check"] = "a"*64
                if field=="overlap": row["clock"][-1] = e["rows"][2]["clock"][0]
                if field=="milliseconds": row["prompt_ms"] *= 4
                if field=="hidden": e["trace"] = ["llmcpu delivered 12"]
                if field=="count": row["tokens"].pop()
                if field=="rate": current["summary"]["short"]["tps"]["w16"] = 5
                if field=="order": current["launches"].reverse()
                if field=="digest": row["tokens"][0] = 37
                if field=="scope": current["summary"]["long"]["prefill"]["paired"] = 1
                self.reject(current,self.normal,self.restricted)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
