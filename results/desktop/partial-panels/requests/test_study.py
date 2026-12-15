"""Synthetic server tests. No GGUF, native executable or network access."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run
import study as s

sys.path.insert(0,str(s.ROOT/"scripts"))
import bench_desktop as api
import local

rr = run.module("paired_requests",s.REQUESTS/"run.py")
sys.path.insert(0,str(s.PREFIX))
slots = run.module("slot_checks",s.PREFIX/"run.py")


def simulate(cfg,plan,scores,problem=None):
    i,arm,cases = plan
    model,binary = Path("model.gguf"),Path("server")
    q8 = cfg["model"]==s.Q8
    markers = ["llmcpu greedy AVX2"]
    if q8:
        markers += ["llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI",
                    "llmcpu Q8_0 16-token prompt AVX-512 VNNI"]
    else:
        markers += ["llmcpu Q4_0 raw GEMV AVX-512 VNNI","llmcpu Q4_0 raw rows AVX-512 VNNI",
                    "llmcpu Q4_0 raw prompt AVX-512 VNNI","llmcpu Q4_0 split prompt x2 AVX-512 VNNI",
                    "llmcpu Q6_K dot AVX-512 VNNI","llmcpu Q8_K quantize AVX-512 VNNI"]
    pending = []
    if arm=="on":
        if q8:
            pending.append("llmcpu Q8_0 partial prompt AVX-512 VNNI")
        elif cfg["mode"] in (1,3):
            pending.append("llmcpu Q4_0 padded prompt AVX-512 VNNI")
        if not q8 and cfg["mode"] in (2,3):
            pending.append("llmcpu Q4_0 padded x2 AVX-512 VNNI")
    clock = SimpleNamespace(now=.5)
    clock.perf_counter = lambda:clock.now

    def tokenize(endpoint,data):
        if endpoint=="/detokenize":
            return {"content":"".join(map(chr,data["tokens"]))}
        text = data["content"]
        if text in s.TEXTS:
            return {"tokens":[1]*29}
        return {"tokens":list(map(ord,text))}

    @contextmanager
    def launcher(path,backend,threads,ctx,**kw):
        if (path,backend,threads,ctx,local.runtime())!=(model,"cpu",3,4096,binary):
            raise ValueError("Wrong mock launch")
        if os.environ[cfg["flag"]]!=(str(cfg["mode"]) if arm=="on" else "0"):
            raise ValueError("Wrong mode")
        if ("LLMCPU_TEST_SLOT_LOGITS" in os.environ)!=scores:
            raise ValueError("Tracing differs")
        client = SimpleNamespace(binary=binary,setup=.1,started=0.,pid=1,json=tokenize,
            weights=kw["weights"],checkpoints_disabled=kw["bench"],ubatch_size=kw["ubatch_size"],
            batch=local.batch_options(path,backend,threads,kw["mask"],kw["batch_threads"],kw["batch_mask"]),
            think=False,fast_prefill=False,screen_vocab=False,operators=None)
        yield client
        client.evidence = local.trace_evidence("\n".join(markers).encode())

    def stream(client,endpoint,data):
        n = len(tokenize("/tokenize",dict(content=data["prompt"]))["tokens"])
        if pending and (28<=n<=31 or problem=="control"):
            markers.extend(pending)
            pending.clear()
        for j in range(s.STEPS):
            tok = n*10+j
            if scores:
                value = sha256(f"{n}-{j}".encode()).hexdigest()
                markers.append(f"llmcpu slots view 0 {n if j==0 else 1} 0 {n-1+j if j else 0} {int(j==0)} 1 {0 if j else n}")
                markers.append(f"llmcpu slots scores 0 {n-1+j} {int(j==0)} {s.WIDTH} {value}")
                if problem=="slot":
                    markers.pop()
            markers.append(f"llmcpu delivered {tok+int(problem=='delivery')}")
            clock.now += (.02 if j==0 else .008)
            yield clock.now,dict(tokens=[tok],content="text",stop=j==3,timings=dict(
                cache_n=0,prompt_n=n,predicted_n=4,predicted_ms=24.,prompt_ms=19.,predicted_per_second=125.))
        clock.now += .001

    def masks(pid,opts):
        if pid!=1 or opts!=dict(threads=3,batch_threads=3,mask="0x15",batch_mask="0x15"):
            raise ValueError("Mask options")
    with (patch.object(local,"time",clock),patch.object(local,"events",stream),
          patch.object(local,"running",launcher),patch.dict(os.environ,LLMCPU_TEST_SLOT_LOGITS="1")):
        return run.launch(api,local,SimpleNamespace(check_masks=masks),rr,slots,model,binary,cfg,plan,scores)


def report(alias,mode,kind):
    cfg = s.settings(alias,mode)
    files = {k:sha256((s.HERE/k).read_bytes()).hexdigest() for k in ("run.py","study.py","sources.sha256")}
    files["server"] = "c"*64
    trials = [simulate(cfg,plan,kind=="scores") for plan in s.schedule(kind)]
    doc = dict(settings=cfg,kind=kind,files=files,trials=trials,
               summary=s.summary(trials) if kind=="complete" else {})
    if kind=="scores":
        doc["logits"] = None
    else:
        doc["proof_sha256"] = "d"*64
    return doc


class Tests(unittest.TestCase):
    def test_design(self):
        pairs = list(s.schedule("complete"))[::2]
        self.assertEqual(len(pairs),12)
        for arm in s.ARMS:
            block = [cases[1:-1] for _,first,cases in pairs if first==arm]
            for col in zip(*block):
                self.assertEqual(Counter(col),Counter(s.SIX))
            self.assertEqual(len({(x,y) for row in block for x,y in zip(row,row[1:])}),30)
            self.assertEqual(set(next(c for c in row if c in s.ACTIVE) for row in block),set(s.ACTIVE))

    def test_scores_and_pilot(self):
        for alias,mode in ((s.Q8,1),(s.Q4,1),(s.Q4,2),(s.Q4,3)):
            proof = report(alias,mode,"scores")
            pilot = report(alias,mode,"pilot")
            s.verify(pilot,proof,"d"*64)
            self.assertFalse(pilot["summary"])
            with self.assertRaises(ValueError):
                s.verify(pilot,proof,"a"*64)
        with self.assertRaises(ValueError):
            s.verify(pilot,report(s.Q4,1,"scores"),"d"*64)

    def test_complete(self):
        proof = report(s.Q4,3,"scores")
        timed = report(s.Q4,3,"complete")
        s.verify(timed,proof,"d"*64)
        self.assertEqual(timed["summary"]["active"]["wall_ms"]["pairs"],12)
        self.assertEqual(len(timed["summary"]),9)
        timed["summary"]["active"]["ttft_ms"]["paired"] = -1
        with self.assertRaises(ValueError):
            s.verify(timed,proof,"d"*64)

    def test_invalid_stream(self):
        cfg = s.settings(s.Q8,1)
        plan = list(s.schedule("scores"))[-1]
        for problem in ("delivery","slot","control"):
            with self.subTest(problem=problem),self.assertRaises(ValueError):
                row = simulate(cfg,plan,True,problem)
                s.check_trial(cfg,row,plan,True,{},{})

    def test_tampering(self):
        proof = report(s.Q4,3,"scores")
        for path,value in ((("scores","28",0),"e"*64),(("arm",),"off"),(("kernels",),[]),
                           (("first_use",0,0),0),(("requests",1,"text_sha256"),"a"*64),
                           (("requests",3,"stream_ids",0),-1),(("natural","text"),"other")):
            wrong = deepcopy(proof)
            item = wrong["trials"][1]
            for key in path[:-1]:
                item = item[key]
            item[path[-1]] = value
            with self.subTest(path=path),self.assertRaises(ValueError):
                s.verify(wrong)


if __name__=="__main__":
    unittest.main()
