"""Offline checks with synthetic scores, counters, replies and times."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import gemv as g


def fixture(key,phase,proof=None,fallback=None):
    m = g.config(key,PINS,phase)
    runs = []
    refs = dict(check=g.digest(proof),avx2=g.digest(fallback)) if m["pairs"] else {}
    for i,(pair,arm) in enumerate(g.schedule(m)):
        isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
        markers = ["llmcpu greedy AVX2",g.INDEX,"llmcpu Q4_K raw GEMV "+isa,
                   "llmcpu Q4_K tiled "+isa+" 128x256 fma tail 2"]
        if not m["avx2"]:
            markers.append(g.DENSE)
            if arm=="x4":
                markers.append(g.MARKER)
        rows,trace = [],[]
        for j,name in enumerate(g.tasks(m,pair)):
            n = dict(warm=23,cache=41,brief=271)[name]
            tokens = list(range(g.CAPS[name]))
            r = dict(name=name,prompt="user "+g.QUESTIONS[name],ids=list(range(n)),text=name,
                     text_sha256=g.digest(name.encode()),tokens=tokens,stop="limit",cap=len(tokens),
                     ignore_eos=True,prompt_n=n,cache_n=0,predicted_n=len(tokens))
            if not pair:
                for k,tok in enumerate(tokens):
                    p = n-1+k
                    h = g.digest(g.encode([name,k]))
                    trace.extend([f"llmcpu slots view 0 {n} 0 0 1 1 {n}" if not k else f"llmcpu slots view 0 1 0 {p} 0 1 0",
                                  f"llmcpu slots scores 0 {p} {int(not k)} {m['width']} {h}",f"llmcpu delivered {tok}"])
            elif name!="warm":
                duration = 2 if arm=="plain" else 1 if pair in (1,4,6,7) else 4
                r.update(clock=[1000*(i+1)+300*j+k*duration for k in range(len(tokens)+2)],
                         prompt_ms=1000*duration,predicted_ms=1000*duration*(len(tokens)-1))
            rows.append(r)
        runs.append(dict(pair=pair,arm=arm,rows=rows,affinity=g.CPUS,trace=trace,
                         slot=dict(id=0,n_ctx=2048,is_processing=False,speculative=False),exit_status=0,
                         metrics=g.totals(rows),kernels=sorted(markers),**g.contract(m,arm)))
    return g.encode(dict(config=m,phase=phase,proofs=refs,launches=runs,summary=g.summary(runs,bool(m["pairs"]))))


class Evidence(unittest.TestCase):
    def test_model_width_and_counts(self):
        for key,width in (("q2",151936),("q3",151936)):
            for phase in ("check","avx2"):
                data = g.validate(fixture(key,phase),PINS)
                self.assertEqual(data["summary"],dict(requests=3,prompts=335,outputs=128,eos=0,fp32=128*width,
                                                      markers=dict(plain=0,x4=int(phase=="check"))))
                self.assertEqual(data["config"]["width"],width)
                for launch in data["launches"]:
                    self.assertIn("--no-repack",launch["flags"])
                    self.assertEqual(launch["controls"]["LLMCPU_Q4_GEMV4"],"1")
                    self.assertEqual(launch["kernels"].count(g.DENSE),int(phase=="check"))
                self.assertEqual(data["launches"][1]["controls"]["LLMCPU_Q4_GEMV4_DP"],"1")
                self.assertNotIn("LLMCPU_Q4_GEMV4_DP",data["launches"][0]["controls"])

    def test_fixed_warmup(self):
        # A multi-token arithmetic answer must
        # receive the same fixed budget. Exercise the real request serializer.
        def events(client,endpoint,d):
            self.assertEqual((endpoint,d["n_predict"],d["ignore_eos"],d["cache_prompt"]),
                             ("/completion",16,True,False))
            for i in range(16):
                yield i+1,dict(index=0,id_slot=0,tokens=[i],content="a",stop=False)
            yield 17,dict(index=0,id_slot=0,tokens=[],content="",stop=True,truncated=False,stop_type="limit",
                          timings=dict(prompt_n=12,predicted_n=16),generation_settings=dict(
                              temperature=0,backend_sampling=False,n_predict=16,ignore_eos=True))

        client = SimpleNamespace(json=lambda url,d:dict(prompt="user "+g.QUESTIONS["warm"],tokens=list(range(12))))
        local = SimpleNamespace(events=events,user_turn=lambda _,q:q,chat_template=lambda _,q,a:dict(
            messages=[dict(role="user",content=q)],reasoning_effort="none"))
        row = g.request(local,client,"warm",False)
        self.assertEqual(row,g.checked_row(row,"warm",{"width":151936},False))
        self.assertEqual(row["name"],"warm")
        self.assertNotIn("prime",g.QUESTIONS)

    def test_changes(self):
        for case in ("marker","avx2","dense","greedy","flag","wrong","model","weights","cache",
                     "base","control","index","slot","zero","wrong marker","duplicated","isa",
                     "prompt","warm","score","width","extra","token","metric","text","summary","order"):
            with self.subTest(case=case):
                doc = json.loads(fixture("q3","avx2" if case=="avx2" else "check"))
                a,b = doc["launches"]
                warm,short,long = b["rows"]
                if case=="marker": b["kernels"].remove(g.MARKER)
                if case=="avx2": b["kernels"]=sorted(b["kernels"]+[g.MARKER])
                if case=="dense": b["kernels"].remove(g.DENSE)
                if case=="base": a["kernels"].remove(g.DENSE)
                if case=="control": a["kernels"]=sorted(a["kernels"]+[g.MARKER])
                if case=="index": b["kernels"].remove(g.INDEX)
                if case=="slot": b["kernels"]=sorted(b["kernels"]+["llmcpu indexed slot rows"])
                if case=="zero": a["controls"]["LLMCPU_Q4_GEMV4_DP"]="0"
                if case=="wrong marker": b["kernels"]=sorted(b["kernels"]+[g.MARKER+" skipped"])
                if case=="duplicated": b["kernels"]=sorted(b["kernels"]+[g.MARKER])
                if case=="isa": b["kernels"].remove("llmcpu Q4_K raw GEMV AVX-512 VNNI")
                if case=="greedy": b["kernels"].remove("llmcpu greedy AVX2")
                if case=="flag": b["controls"].pop("LLMCPU_Q4_GEMV4_DP")
                if case=="wrong": a["controls"].pop("LLMCPU_Q4_GEMV4")
                if case=="model": doc["config"]["model_sha256"]="a"*64
                if case=="weights": a["flags"].remove("--no-repack")
                if case=="cache": short["cache_n"]=1
                if case=="prompt": long["ids"][8]+=1
                if case=="warm": warm["stop"]="eos"
                if case=="score": b["trace"][1]=b["trace"][1].rsplit(" ",1)[0]+" "+"9"*64
                if case=="width": b["trace"][1]=b["trace"][1].replace(" 151936 "," 32000 ")
                if case=="extra": b["trace"].append("llmcpu delivered 4")
                if case=="token": short["tokens"][3]=151936
                if case=="metric": a["metrics"]["n_decode_total"]-=1
                if case=="text": long.update(text="x",text_sha256=g.digest(b"x"))
                if case=="summary": doc["summary"]["fp32"]+=1
                if case=="order": b["rows"].reverse()
                with self.assertRaises(ValueError):
                    g.validate(g.encode(doc),PINS)

    def test_rotations(self):
        for key in g.MODELS:
            a,b = (fixture(key,phase) for phase in ("check","avx2"))
            timing = fixture(key,"time",a,b)
            d = g.validate(timing,PINS,a,b)
            self.assertEqual(len(g.console(d).splitlines()),17)
            self.assertEqual("".join(r["arm"][0] for r in d["launches"]),"pxxpxppxxppxpxxp")
            for metrics in d["summary"].values():
                for s in metrics.values():
                    self.assertEqual(s["ratios"],[2,.5,.5,2,.5,2,2,.5])
                    self.assertEqual([s[k] for k in ("paired","wins","plain_first","x4_first","overall")],
                                     [1.25,4,2,.5,.8])
            for args in ((a,None),(b,a),(None,None)):
                with self.assertRaises(ValueError):
                    g.validate(timing,PINS,*args)
            for case in ("clock","trace","arm","summary","overlap"):
                doc = json.loads(timing)
                run = doc["launches"][-1]
                clock = run["rows"][1]["clock"]
                if case=="clock": clock[1]=clock[0]
                if case=="trace": run["trace"]=["llmcpu delivered 42"]
                if case=="arm": run["arm"]="x4"
                if case=="summary": doc["summary"]["total"]["body"]["wins"]+=1
                if case=="overlap": clock[0]=1
                with self.assertRaises(ValueError):
                    g.validate(g.encode(doc),PINS,a,b)

    def test_pins(self):
        for k in (g.DRIVER,g.BINARY,g.NEW,"scripts/local.py","src/desktop/q4rows_512.hpp"):
            files = g.table(PINS)
            del files[k]
            with self.assertRaises(ValueError):
                g.identity(g.ledger(files))
        files = g.table(PINS)|{"src/desktop/q4rows_512.hpp":g.BEFORE["src/desktop/q4rows_512.hpp"]}
        with self.assertRaises(ValueError):
            g.identity(g.ledger(files))


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
