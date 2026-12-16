"""In-memory checks only. Fabricated times never leave the fixtures."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import hint as h


def example(p, old, proof=None):
    kind = "time" if proof else "check"
    weights = old["settings"]["weights"]
    avx2 = old["settings"]["avx2"]
    cfg = p.config(kind,weights,avx2)
    launches = {}
    for arm in p.arms(kind):
        events = ["llmcpu Q8_0 GEMV "+("AVX2-FMA" if avx2 else "AVX-512 VNNI")]
        launches[arm] = dict(flags=p.flags(weights),env=p.controls(cfg,arm),
                             masks={str(i):1 for i in p.CPUS},exit_status=0,events=events)
    golden = {r["case"]["length"]:r for r in old["rows"]}
    rows = []
    for j,step in enumerate(p.schedule(kind)):
        n,cached,_,_,arm = step
        source = golden[n]
        dt = 2. if arm=="wide" else 1.
        clock = [float(j*100+1+dt*i) for i in range(18)]
        timing = dict(prompt_n=n-cached,cache_n=cached,predicted_n=16,prompt_ms=dt,predicted_ms=15*dt)
        row = dict(case=p.point(*step),tokens=source["tokens"][:],text=source["text"],
                   input_sha256=source["input_sha256"],clock=clock,timings=timing,parked_ticks=0)
        rows.append(row)
        log = launches[arm]["events"]
        for i,token in enumerate(row["tokens"]):
            pos = n+i-1
            first = int(i==0)
            count = n-cached if first else 1
            if not proof:
                log.append(f"llmcpu slots view 0 {count} 0 {cached if first else pos} {first} 1 {count*first}")
            if not avx2 and arm!="plain" and pos>=2048 and p.MARK not in log:
                log.append(p.MARK)
                if arm=="hint":
                    log.append(h.HINT)
            if not proof:
                digest = old["summary"]["scores"][str(n)][i]
                log.append(f"llmcpu slots scores 0 {pos} {first} {p.WIDTH} "+digest)
            log.append("llmcpu delivered "+str(token))
    for arm,launch in launches.items():
        launch["counts"] = p.counts([r for r in rows if r["case"]["arm"]==arm])
    doc = dict(settings=cfg,tools=p.tools(),sources=p.PINS.copy(),server_sha256=h.SERVER,
               bank=deepcopy(old["bank"]),launches=launches,rows=rows,summary={},
               proof_sha256=p.sha(proof) if proof else None)
    doc["summary"] = p.evaluate(doc,proof)
    return doc


class Study(unittest.TestCase):
    def test_available_references(self):
        for n,layout,avx2 in [(n,"mapped",False) for n in (1,2,3,4)]+[(3,"mapped",True),(3,"repack",False)]:
            with self.subTest(workers=n,weights=layout,avx2=avx2), h.driver(n,layout,avx2) as (p,_,old,key):
                self.assertEqual(key.startswith("server/"),n==3)
                cfg = p.config("check",layout,avx2)
                self.assertEqual(cfg["cpus"],{1:[0],2:[0,2],3:[0,2,4],4:[0,2,3,4]}[n])
                doc = example(p,old)
                h.verified(p,old,doc,h.SERVER,cfg)
                self.assertEqual(len(doc["rows"]),24)
                self.assertEqual(doc["summary"]["compared_fp32"],19447808)
                for arm,launch in doc["launches"].items():
                    self.assertEqual(launch["events"].count(p.MARK),int(not avx2 and arm!="plain"))
                    self.assertEqual(launch["events"].count(h.HINT),int(not avx2 and arm=="hint"))
                if avx2:
                    with self.assertRaises(ValueError):
                        p.config("time",layout,True)
                    doc["launches"]["hint"]["events"].append(h.HINT)
                    with self.assertRaises(ValueError):
                        p.verify(doc)

    def test_reject_incomplete_or_false_evidence(self):
        with h.driver(3,"mapped",False) as (p,_,old,_):
            base = example(p,old)
            for edit in (
                lambda d:d["launches"]["plain"]["events"].append(p.MARK),
                lambda d:d["launches"]["wide"]["events"].append(h.HINT),
                lambda d:d["launches"]["hint"]["events"].remove(h.HINT),
                lambda d:d["launches"]["hint"]["events"].append(h.HINT),
                lambda d:d["launches"]["hint"]["env"].pop("LLMCPU_KV512_PREFETCH"),
                lambda d:d["launches"]["hint"]["env"].pop("LLMCPU_KV512"),
                lambda d:d["launches"]["wide"]["env"].update(LLMCPU_KV512_PREFETCH="1"),
                lambda d:d["launches"]["plain"]["env"].update(LLMCPU_KV512="1"),
                lambda d:d["launches"]["plain"]["flags"].remove("--no-repack"),
                lambda d:d["launches"]["hint"]["counts"].update(prompt_tokens_cached_total=0),
                lambda d:d["launches"]["hint"]["masks"].update({"1":1}),
                lambda d:d["launches"]["hint"]["masks"].pop("4"),
                lambda d:d["launches"]["hint"].update(exit_status=-9),
                lambda d:d["settings"].update(mask="0x3"),
                lambda d:d["settings"].update(weights="repack"),
                lambda d:d["rows"][0].update(text="mismatch"),
                lambda d:d["rows"][2]["tokens"].pop(),
                lambda d:d["rows"][1]["timings"].update(cache_n=1),
                lambda d:d["rows"][3]["clock"].__setitem__(0,0.0),
                lambda d:d["rows"].pop(),
                lambda d:d["sources"].update({"src/desktop/kv512.inc":"f"*64}),
                lambda d:d["tools"].update({"hint.py":"f"*64}),
                lambda d:d.update(server_sha256="0"*64),
            ):
                d = deepcopy(base)
                edit(d)
                with self.assertRaises(ValueError):
                    h.verified(p,old,d,h.SERVER,base["settings"])
            for move_pair in (False,True):
                d = deepcopy(base)
                log = d["launches"]["hint"]["events"]
                log.remove(h.HINT)
                if move_pair:
                    log.remove(p.MARK)
                    log.insert(1,p.MARK)
                log.insert(2,h.HINT)
                with self.assertRaises(ValueError):
                    p.verify(d)

    def test_agreement_within_new_build_is_insufficient(self):
        with h.driver(3,"mapped",False) as (p,_,old,_):
            for field in ("score","text","ids"):
                doc = example(p,old)
                if field=="score":
                    for launch in doc["launches"].values():
                        events = launch["events"]
                        i = next(i for i,e in enumerate(events) if e.startswith("llmcpu slots scores "))
                        events[i] = events[i][:-64]+"0"*64
                elif field=="text":
                    for row in doc["rows"]:
                        row["text"] += "!"
                else:
                    doc["bank"]["directory"][0] += 1
                    prompts = p.prompts(doc["bank"])
                    for row in doc["rows"]:
                        row["input_sha256"] = p.ids_hash(prompts[row["case"]["length"]])
                doc["summary"] = p.evaluate(doc)
                p.verify(doc)
                with self.assertRaises(ValueError):
                    h.compare(p,old,doc)

    def test_timing_dependencies_and_balance(self):
        with h.driver(3,"mapped",False) as (p,_,old,_):
            proof = json.dumps(example(p,old)).encode()
            timed = example(p,old,proof)
            h.verified(p,old,timed,h.SERVER,p.config("time","mapped",False),proof)
            self.assertEqual(set(timed["launches"]),{"wide","hint"})
            self.assertEqual(len(timed["rows"]),40)
            for n in (2049,3585):
                stats = timed["summary"][str(n)]["decode"]
                self.assertEqual(stats["ratios"],[2.]*8)
                self.assertEqual(stats["wide_first"],stats["hint_first"])
                rows = [r["case"] for r in timed["rows"] if r["case"]["length"]==n and r["case"]["pair"]>=0]
                self.assertEqual(len(rows),16)
                self.assertEqual([r["arm"] for r in rows if r["place"]==0].count("hint"),4)
            with self.assertRaises(ValueError):
                p.verify(timed,proof+b" ")
            for edit in (
                lambda d:d["rows"][4].update(parked_ticks=2),
                lambda d:d["rows"][4]["case"].update(place=1),
                lambda d:d["launches"]["hint"]["events"].remove(h.HINT),
                lambda d:d["launches"]["wide"]["events"].remove(p.MARK),
                lambda d:d["launches"]["hint"]["env"].update(LLMCPU_TEST_SLOT_LOGITS="1"),
            ):
                d = deepcopy(timed)
                edit(d)
                with self.assertRaises(ValueError):
                    p.verify(d,proof)

    def test_launch(self):
        class Process:
            def poll(self): return None
            def terminate(self): pass
            def wait(self,timeout): return 0

        @contextmanager
        def request(self,path,**kwargs):
            yield BytesIO(b'{"status":"ok"}')

        def answer(self,path):
            if path=="/slots":
                return [dict(id=0,n_ctx=4096,speculative=False,is_processing=False)]
            return dict(default_generation_settings=dict(n_ctx=4096),total_slots=1,
                        model_path=str(args.model),endpoint_metrics=True)

        with h.driver(3,"mapped",False) as (p,serve,_,_):
            sys.path.insert(0,str(h.ROOT/"tests"))
            import slot_replay as rr
            for layout in ("mapped","repack"):
                for restricted,kind in ((False,"check"),(True,"check"),(False,"time")):
                    cfg = p.config(kind,layout,restricted)
                    args = SimpleNamespace(binary=Path("/fake"),model=Path("/unused.gguf"),alias=p.MODEL,
                                           threads=3,mask="0x15",weights=layout,avx2=restricted,scores=kind=="check")
                    with patch.object(rr.local.Client,"request",request),patch.object(rr.local.Client,"json",answer),\
                         patch.object(serve.subprocess,"Popen",return_value=Process()),ExitStack() as stack:
                        for arm in p.arms(kind):
                            launch = {}
                            serve.start(stack,rr,args,cfg,arm,launch)
                            self.assertEqual(launch["env"],p.controls(cfg,arm))
                            self.assertEqual(launch["flags"],p.flags(layout))


if __name__=="__main__":
    unittest.main()
