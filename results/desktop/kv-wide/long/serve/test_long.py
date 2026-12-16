"""Offline checks. No actual executable starts and the synthetic streams stay in memory."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import long as run

SOURCE = None


def example(p, bank, proof=None):
    kind = "time" if proof else "check"
    cfg = p.config(kind,"mapped",False)
    prompts = p.prompts(bank)
    rows, launches = [], {}
    for arm in run.ARMS:
        launches[arm] = dict(flags=p.flags("mapped"),env=p.controls(cfg,arm),
            masks={"0":1,"2":1,"4":1},events=["llmcpu Q8_0 GEMV AVX-512 VNNI"],exit_status=0)
    for j,step in enumerate(p.schedule(kind)):
        n,cached,_,_,arm = step
        log = launches[arm]["events"]
        tokens = list(range(n,n+17))
        dt = 2. if arm=="paired" else 1.
        timing = dict(prompt_n=n-cached,cache_n=cached,predicted_n=17,predicted_ms=16*dt,prompt_ms=dt)
        rows.append(dict(case=p.point(*step),tokens=tokens,text=str(n),timings=timing,
                         input_sha256=p.ids_hash(prompts[n]),clock=[100.*j+1+i*dt for i in range(19)],parked_ticks=0))
        for i,tok in enumerate(tokens):
            first = int(i==0)
            pos = n+i-1
            count = n-cached if first else 1
            if not proof:
                log.append(f"llmcpu slots view 0 {count} 0 {cached if first else pos} {first} 1 {count*first}")
            if count==1 and 2048<=pos<4096 and p.MARK not in log:
                log.extend((p.MARK,p.HINT))
            if count==1 and pos>=4096 and arm=="long" and run.LONG not in log:
                log.append(run.LONG)
            if not proof:
                log.append(f"llmcpu slots scores 0 {pos} {first} {p.WIDTH} "+p.sha(str(tok).encode()))
            log.append("llmcpu delivered "+str(tok))
    for arm,launch in launches.items():
        launch["counts"] = p.counts([r for r in rows if r["case"]["arm"]==arm])
    doc = dict(settings=cfg,tools=p.tools(),sources=p.PINS.copy(),server_sha256="1"*64,
               bank=deepcopy(bank),rows=rows,launches=launches,proof_sha256=p.sha(proof) if proof else None,summary={})
    doc["summary"] = p.evaluate(doc,proof)
    return doc


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.p,cls.server,cls.bank = stack.enter_context(run.driver())
        cls.check = example(cls.p,cls.bank)
        cls.proof = json.dumps(cls.check,separators=(",",":")).encode()
        cls.time = example(cls.p,cls.bank,cls.proof)

    def test_geometry(self):
        p = self.p
        ids = p.prompts(self.bank)
        self.assertEqual([len(ids[n]) for n in ids],[4095,4097,7169])
        for a,b,shared in ((4095,4097,3840),(4097,7169,4096)):
            self.assertEqual(ids[a][:shared],ids[b][:shared])
            self.assertNotEqual(ids[a][shared],ids[b][shared])
        run.verify(p,self.check,"1"*64,"check")
        self.assertEqual(self.check["summary"]["compared_fp32"],12_914_560)
        for arm in run.ARMS:
            work = [(r["timings"]["prompt_n"],r["timings"]["cache_n"])
                    for r in self.check["rows"] if r["case"]["arm"]==arm]
            self.assertEqual(work,[(4095,0),(257,3840),(1,4096),(3073,4096),(1,7168)])
        for args in (("time","mapped",True),("check","repack",False),("smoke","mapped",False)):
            with self.assertRaises(ValueError):
                p.config(*args)

    def test_marker_position(self):
        for kind,report,proof in (("check",self.check,None),("time",self.time,self.proof)):
            for marker in (self.p.MARK,self.p.HINT,run.LONG):
                for shift in (-1,1):
                    doc = deepcopy(report)
                    log = doc["launches"]["long"]["events"]
                    index = log.index(marker)
                    log.remove(marker)
                    log.insert(index+shift,marker)
                    with self.assertRaises(ValueError):
                        run.verify(self.p,doc,"1"*64,kind,proof)

    def test_reject_drift(self):
        for change in (
            lambda d:d["launches"]["paired"]["events"].append(run.LONG),
            lambda d:d["launches"]["long"]["events"].remove(run.LONG),
            lambda d:d["launches"]["long"]["events"].append(run.LONG),
            lambda d:d["launches"]["long"]["env"].pop("LLMCPU_KV512_LONG"),
            lambda d:d["launches"]["paired"]["env"].pop("LLMCPU_KV512_PREFETCH"),
            lambda d:d["launches"]["paired"]["masks"].update({"1":1}),
            lambda d:d["launches"]["long"].update(exit_status=-9),
            lambda d:d["launches"]["long"]["flags"].remove("--no-repack"),
            lambda d:d["launches"]["long"]["counts"].update(prompt_tokens_total=7428),
            lambda d:d["rows"][0]["tokens"].pop(),
            lambda d:d["rows"][3]["timings"].update(cache_n=0),
            lambda d:d["rows"][7].update(text="different"),
            lambda d:d["bank"]["directory"].__setitem__(3,0),
            lambda d:d["sources"].update({"src/desktop/kv512.inc":"0"*64}),
            lambda d:d.update(server_sha256="0"*64),
        ):
            doc = deepcopy(self.check)
            change(doc)
            with self.assertRaises(ValueError):
                run.verify(self.p,doc,"1"*64,"check")
        doc = deepcopy(self.check)
        events = doc["launches"]["long"]["events"]
        i = next(i for i,e in enumerate(events) if e.startswith("llmcpu slots scores 0 4096 "))
        events[i] = events[i][:-64]+"0"*64
        with self.assertRaises(ValueError):
            run.verify(self.p,doc,"1"*64,"check")

    def test_timing(self):
        run.verify(self.p,self.time,"1"*64,"time",self.proof)
        for n in (4097,7169):
            summary = self.time["summary"][str(n)]["decode"]
            self.assertEqual(summary["ratios"],[2.]*8)
            self.assertEqual(summary["paired_ms"],2*summary["long_ms"])
            cases = [r["case"] for r in self.time["rows"] if r["case"]["length"]==n and r["case"]["pair"]>=0]
            self.assertEqual(len(cases),16)
            self.assertTrue(all(c["cached"]==n-1 for c in cases))
            self.assertEqual([c["arm"] for c in cases if c["place"]==0].count("long"),4)
        with self.assertRaises(ValueError):
            run.verify(self.p,self.time,"1"*64,"time",self.proof+b" ")
        doc = deepcopy(self.time)
        next(r for r in doc["rows"] if r["case"]["pair"]>=0)["parked_ticks"] = 2
        with self.assertRaises(ValueError):
            run.verify(self.p,doc,"1"*64,"time",self.proof)

    def test_launcher(self):
        class Stop(Exception): pass
        def stop(*args,**kwargs): raise Stop
        repo = (SOURCE or run.ROOT).resolve()
        sys.path.insert(0,str(repo/"tests"))
        import slot_replay as rr
        self.assertEqual(rr.ROOT,repo)
        if SOURCE:
            self.assertEqual(self.p.source(repo),self.p.PINS)
        args = SimpleNamespace(binary=Path("/unused/llama-server"),model=Path("/unused")/self.p.FILENAME)
        for kind in ("check","time"):
            cfg = self.p.config(kind,"mapped",False)
            for arm in run.ARMS:
                receipt = {}
                with ExitStack() as stack,patch.object(subprocess,"Popen",stop),\
                     patch.object(rr.local,"runtime",return_value=args.binary), self.assertRaises(Stop):
                    self.server.start(stack,rr,args,cfg,arm,receipt)
                env = receipt["env"]
                self.assertEqual(env["LLMCPU_KV512"],"1")
                self.assertEqual(env["LLMCPU_KV512_PREFETCH"],"1")
                self.assertEqual(env.get("LLMCPU_KV512_LONG"),"1" if arm=="long" else None)
                self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1" if kind=="check" else None)
                self.assertEqual(receipt["flags"].count("8192"),2)


if __name__=="__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--source",type=Path)
    opts, rest = parser.parse_known_args()
    SOURCE = opts.source
    unittest.main(argv=[sys.argv[0],*rest])
