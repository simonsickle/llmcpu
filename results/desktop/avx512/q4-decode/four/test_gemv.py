"""Offline protocol mutations. All scores, requests and clocks here are synthetic."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import unittest

import gemv as g


def fixture(key,phase,proof=None,fallback=None):
    m = g.config(key,PINS,phase)
    runs = []
    doc = dict(config=m,phase=phase,launches=runs,proofs={})
    if m["pairs"]:
        doc["proofs"] = dict(check=g.digest(proof),avx2=g.digest(fallback))
    for i,(pair,arm) in enumerate(g.schedule(m)):
        markers = ["llmcpu greedy AVX2"]
        if phase=="avx2":
            markers += ["llmcpu Q4_K raw GEMV AVX2","llmcpu Q4_K tiled AVX2 128x256 fma tail 2"]
        else:
            markers += ["llmcpu Q4_K raw GEMV AVX-512 VNNI","llmcpu Q4_K tiled AVX-512 VNNI 128x256 fma tail 2"]
            if arm=="x4":
                markers.append(g.MARKER)
        rows,trace = [],[]
        for j,name in enumerate(g.tasks(m,pair)):
            warm = name=="warm"
            n = {"warm":23,"cache":41,"brief":271}[name]
            answer = "4" if warm else name
            tokens = [19,151645] if warm else list(range(g.CAPS[name]))
            r = dict(name=name,prompt="assistant "+g.QUESTIONS[name],ids=list(range(n)),text=answer,
                     text_sha256=g.digest(answer.encode()),tokens=tokens,stop="eos" if warm else "limit",
                     cap=g.CAPS[name],ignore_eos=not warm,prompt_n=n,cache_n=0,predicted_n=len(tokens))
            if not pair:
                for k,tok in enumerate(tokens):
                    pos = n-1+k
                    h = g.digest(g.encode([name,k]))
                    trace.extend([f"llmcpu slots view 0 {n} 0 0 1 1 {n}" if not k else f"llmcpu slots view 0 1 0 {pos} 0 1 0",
                                  f"llmcpu slots scores 0 {pos} {int(not k)} 151936 {h}",f"llmcpu delivered {tok}"])
            elif not warm:
                # Stagger launch times and request times to detect overlapping intervals.
                duration = 2 if arm=="plain" else 1 if pair in (1,4,5) else 4
                c = [1000*(i+1)+300*j+k*duration for k in range(len(tokens)+2)]
                r.update(clock=c,prompt_ms=1000*duration,predicted_ms=1000*duration*(len(tokens)-1))
            rows.append(r)
        runs.append(dict(pair=pair,arm=arm,rows=rows,affinity=g.CPUS,trace=trace,
                         slot=dict(id=0,n_ctx=2048,is_processing=False,speculative=False),exit_status=0,
                         metrics=g.totals(rows),kernels=sorted(markers),**g.contract(m,arm)))
    doc["summary"] = g.summary(runs,phase=="time")
    return g.encode(doc)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal = fixture("q3","check")
        cls.fallback = fixture("q3","avx2")
        cls.timed = fixture("q3","time",cls.normal,cls.fallback)

    def reject(self,doc):
        args = [self.normal,self.fallback] if doc["phase"]=="time" else []
        with self.assertRaises(ValueError):
            g.validate(g.encode(doc),PINS,*args)

    def test_counts(self):
        for key in ("q2","q3"):
            for phase,requests,n,prompts in (("check",3,114,335),("avx2",2,50,64)):
                doc = g.validate(fixture(key,phase),PINS)
                self.assertEqual(doc["summary"],dict(requests=requests,prompts=prompts,outputs=n,
                                 eos=1,fp32=n*151936,markers=dict(plain=0,x4=int(phase=="check"))))
                self.assertEqual(len(g.console(doc).splitlines()),3)

    def test_controls(self):
        for key in ("change","extra","avx","marker","tiled","wrong","slot","workers","flags","profile","trace","exit","model"):
            with self.subTest(key=key):
                doc = json.loads(self.fallback if key=="avx" else self.normal)
                a,b = doc["launches"]
                if key=="change": b["controls"]["LLMCPU_Q4_GEMV4"] = "0"
                if key=="extra": a["controls"]["LLMCPU_Q4_GEMV4"] = "0"
                if key=="avx": b["kernels"].append(g.MARKER)
                if key=="marker": b["kernels"].remove(g.MARKER)
                if key=="tiled": b["kernels"]=[s for s in b["kernels"] if not s.startswith("llmcpu Q4_K tiled ")]
                if key=="wrong": a["kernels"].append(g.MARKER)
                if key=="slot": b["slot"]["speculative"] = True
                if key=="workers": a["affinity"] = [0,2]
                if key=="flags": a["flags"].remove("--no-repack")
                if key=="profile": a["controls"]["LLMCPU_GROUPED_KV"] = "0"
                if key=="trace": b["controls"].pop("LLMCPU_TEST_SLOT_LOGITS")
                if key=="exit": a["exit_status"] = 2
                if key=="model": doc["config"]["model_sha256"] = "b"*64
                self.reject(doc)

    def test_scores_and_stops(self):
        for key in ("score","position","eos","missing","width","order","delivered","stop","count",
                    "text","prompt","cache","decision","trace","summary","clock"):
            with self.subTest(key=key):
                doc = json.loads(self.normal)
                a,b = doc["launches"]
                warm,short,long = b["rows"]
                s = b["trace"]
                if key=="score": s[4] = s[4].rsplit(" ",1)[0]+" "+"9"*64
                if key=="position": s[1] = s[1].replace(" 22 "," 23 ")
                if key=="eos": s[5] = "llmcpu delivered 0"
                if key=="missing": del s[-3:]
                if key=="width": s[1] = s[1].replace(" 151936 "," 151935 ")
                if key=="order": s[0],s[1] = s[1],s[0]
                if key=="delivered": short["tokens"][4] += 1
                if key=="stop": warm["stop"] = "limit"
                if key=="count": b["metrics"]["n_decode_total"] -= 1
                if key=="text": long.update(text="other",text_sha256=g.digest(b"other"))
                if key=="prompt": long["ids"][-1] += 1
                if key=="cache": long["cache_n"] = 1
                if key=="decision": warm["predicted_n"] = 1
                if key=="trace": s.append("llmcpu delivered 4")
                if key=="summary": doc["summary"]["fp32"] += 1
                if key=="clock": short["clock"] = [1,2]
                self.reject(doc)

    def test_timing(self):
        doc = g.validate(self.timed,PINS,self.normal,self.fallback)
        self.assertEqual(len(g.console(doc).splitlines()),13)
        for name in ("cache","brief","total"):
            for metric in ("first","wall","body","decode"):
                stats = doc["summary"][name][metric]
                self.assertEqual(stats["ratios"],[2,.5,.5,2,2,.5])
                self.assertEqual([stats[k] for k in ("paired","wins","plain_first","x4_first","overall")],
                                 [1.25,3,2,.5,.8])
        self.assertEqual(doc["summary"]["total"]["body"]["plain"],220)
        self.assertEqual(doc["summary"]["total"]["wall"]["plain"],228)

    def test_clock_and_trace_mutations(self):
        for key in ("extra","trace","answer","summary","launch","order","proof","timestamps",
                    "overlap","warm","negative","server","shape","startup"):
            with self.subTest(key=key):
                doc = json.loads(self.timed)
                run = doc["launches"][-1]
                warm,row,other = run["rows"]
                if key=="extra": run["controls"]["LLMCPU_TEST_IDS"] = "1"
                if key=="trace": run["trace"] = ["llmcpu delivered 4"]
                if key=="answer": row["tokens"][1] = 99
                if key=="summary": doc["summary"]["total"]["body"]["paired"] = 2
                if key=="launch": doc["launches"].pop()
                if key=="order": run["rows"][1:] = [other,row]
                if key=="proof": doc["proofs"]["check"] = g.digest(self.fallback)
                if key=="timestamps": row["clock"][2] = row["clock"][1]
                if key=="overlap": other["clock"][0] = row["clock"][-1]
                if key=="warm": warm["prompt_ms"] = 5
                if key=="negative": other["predicted_ms"] = -1
                if key=="server": row["prompt_ms"] = 10**9
                if key=="shape": row["clock"].pop()
                if key=="startup": row["clock"][0] = 1
                self.reject(doc)

    def test_prerequisites(self):
        wrong = fixture("q2","check")
        for proof,fallback in ((None,None),(self.normal,None),(self.fallback,self.normal),(wrong,self.fallback)):
            with self.assertRaises(ValueError):
                g.validate(self.timed,PINS,proof,fallback)
        with self.assertRaises(ValueError):
            g.validate(self.normal,PINS,self.normal,self.fallback)

    def test_input_order_and_manifest(self):
        with self.assertRaises(ValueError):
            g.validate(self.normal+b"\n",PINS)
        for pins in (PINS+PINS,PINS.replace(b"driver/gemv.py",b"driver/fake.py"),b"b"*64+b"  ../src\n"):
            with self.assertRaises(ValueError):
                g.identity(pins)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
