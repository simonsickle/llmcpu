"""Fake the server boundary in the timing helper. No models or executable files needed."""
from contextlib import contextmanager,redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import audit
import common
import timing


class Runner(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.args = SimpleNamespace(alias="smollm2-135m",binary=Path("simulation"),steps=32,rounds=4)
        self.tune = common.runtime(Path(os.environ.get("LLMCPU_REPO",".")))
        t = self.tune
        from fetch_desktop import PACKAGES
        files = {self.args.binary.resolve():"a"*64,Path("fake"):next(iter(PACKAGES[self.args.alias][2].values())),
                 Path(t.__file__):"b"*64}
        plans = dict(default=dict(threads=4,mask=None),one_pool=dict(threads=3,mask="0x15"),
                     split=dict(threads=3,mask="0x15",batch_threads=4,batch_mask="0x17",batch_min=128))
        self.shape = dict(available_cpus=list(range(5)),visible_order=[0,2,4,1,3],cpu_max=[400000,100000],
                          mask_policy="nested",settings=dict(os4=plans["default"],os3=dict(threads=3,mask=None),
                                                            mask3=plans["one_pool"],mask4=dict(threads=4,mask="0x17")))
        for obj,k,v in (
          (t.local,"resolve_model",lambda alias:Path("fake")), (t.local,"running",self.serve),
          (t.local,"measure",self.measure),(t,"check_masks",lambda *a:None),(t,"plans",lambda a:(plans,list(range(5)))),
          (t.weight_cache,"identity",lambda p:123), (t.weight_cache,"sha256",files.__getitem__),
          (common,"guest",lambda *a:self.shape),(timing,"counters",self.counters)):
            self.enterContext(patch.object(obj,k,v))
        self.fault, self.tick, self.starts = None,0,0

    def counters(self):
        self.tick+=1
        return [self.tick]*4

    @contextmanager
    def serve(self,model,backend,threads,mask,ctx,weights,bench,record_ids,**opts):
        self.assertTrue(bench and record_ids and weights=="mapped" and backend=="cpu" and ctx==1024)
        t=self.tune
        self.starts+=1
        fixed=os.environ.get("LLMCPU_KV_PARTS")=="4"
        self.arm=("fixed_split" if opts else "fixed3") if fixed else ("plain_split" if opts else "os4")
        self.log=["llmcpu greedy AVX2"]
        if fixed and self.fault!="marker":
            self.log.append("llmcpu KV parts 4 workers 3")
        client=SimpleNamespace(pid=1,binary=t.local.runtime("cpu",None,{}),weights=weights,checkpoints_disabled=True,
            batch=t.local.batch_options(model,backend,threads,mask,**opts),setup=.1,
            json=lambda _,args:{"tokens":list(range(391 if "SELECT" in args["content"] else 364))})
        yield client
        client.evidence=t.local.trace_evidence(("\n".join(self.log)+"\n").encode())

    def measure(self,client,ids,count,expected):
        self.assertEqual(len(ids),expected)
        cost=dict(os4=2.,plain_split=.75,fixed_split=1.,fixed3=1.5)[self.arm]
        ids=list(range(count))
        if ((self.arm=="plain_split" and expected==391) or (self.fault=="ids" and self.arm=="fixed3")):
            ids[-1]+=1
        self.log.extend(f"llmcpu delivered {i}" for i in ids)
        if self.fault=="trace":
            self.log[-1]="llmcpu delivered 400"
        return dict(tokens=ids,wall_s=cost,ttft_s=cost/4,timings=dict(prompt_n=expected,predicted_n=count,
                                                                  prompt_ms=cost*250,predicted_ms=cost*750))

    def test_comparisons(self):
        data=timing.run(self.args,self.tune)
        self.assertEqual(self.starts,16)
        result=audit.timing(data)
        self.assertIsNone(result["wall"]["split_cost"])
        self.assertEqual(result["negative_changed"],["queries"])
        self.assertIsNone(data["summary"]["split_cost"]["both"])
        self.assertIsNone(data["summary"]["plain_vs_default"]["queries"])
        self.assertEqual(data["summary"]["split_cost"]["edit"]["predicted_ms"]["median"],.75)
        self.assertEqual(data["summary"]["split_vs_default"]["both"]["wall_s"]["median"],2.)
        self.assertEqual(data["summary"]["split_vs_single"]["queries"]["prompt_ms"]["median"],1.5)

    def test_bad_timing(self):
        from copy import deepcopy
        data=timing.run(self.args,self.tune)
        for fault in ("enabled","order","control","disallowed","late","stats","cpu"):
            bad=deepcopy(data)
            trial=bad["rounds"][0]
            row=trial["fixed_split"]["requests"]["queries"]
            if fault=="enabled": trial["fixed_split"]["markers"].clear()
            if fault=="order": trial["os4"]=trial.pop("os4")
            if fault=="control": row["output_sha256"]="0"*64
            if fault=="disallowed": bad["summary"]["split_cost"]["both"]=bad["summary"]["split_vs_default"]["both"]
            if fault=="late": row["prompt_n"]=249
            if fault=="stats": bad["summary"]["split_vs_default"]["both"]["wall_s"]["median"]=42.0
            if fault=="cpu": row["cpu_delta"][0]=-1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                audit.timing(bad)

    def test_replay(self):
        from tempfile import TemporaryDirectory
        import replay
        local=self.tune.local
        launches=[]

        @contextmanager
        def serve(model,backend,threads,mask,ctx,weights,bench,record_ids,**opts):
            env={"LLMCPU_TEST_IDS":"1"}
            local.cpu_kernel_options(model,backend,env)
            self.assertEqual(env.get("LLMCPU_TEST_SLOT_LOGITS"),"1")
            self.stock=env["LLMCPU_STOCK"]=="1"
            fixed=env.get("LLMCPU_KV_PARTS")=="4"
            self.assertEqual(env.get("LLMCPU_GREEDY"),"0" if self.stock else None)
            self.drift=threads==3 and not fixed
            self.log=[] if self.stock else ["llmcpu greedy AVX2"]
            if fixed:
                self.log.append("llmcpu KV parts 4 workers 3")
            launches.append((self.stock,fixed))
            client=SimpleNamespace(pid=1,binary=local.runtime("cpu",None,{}),weights=weights,
                checkpoints_disabled=True,batch=local.batch_options(model,backend,threads,mask,**opts),
                setup=.1,json=lambda *a:{"tokens":list(range(800))})
            yield client
            client.evidence=local.trace_evidence(("\n".join(self.log)+"\n").encode())

        def measure(client,ids,count,expected):
            out=[]
            for i in range(count):
                p=expected-1+i
                prompt=int(i==0)
                n=expected if prompt else 1
                h=("a" if self.drift and p>=256 and i else "b")*64
                token=2 if self.drift and p>=258 and i else 1
                self.log.extend([f"llmcpu slots view 0 {n} 0 {0 if prompt else p} {prompt} 1 {n if prompt else 0}",
                                 f"llmcpu slots scores 0 {p} {prompt} 49152 {h}",f"llmcpu delivered {token}"])
                out.append(token)
            return dict(tokens=out,wall_s=.2,ttft_s=.1,timings=dict(prompt_n=expected,predicted_n=count,
                                                                prompt_ms=100.,predicted_ms=100.))

        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            path=Path(tmp)/"out.json"
            args=["replay","smollm2-135m","--repo",os.environ.get("LLMCPU_REPO","."),"--binary","simulation",
                  "--parts","4","--lengths","32","248","509","--out",str(path)]
            with (patch.object(sys,"argv",args),patch.object(local,"running",serve),patch.object(local,"measure",measure)):
                replay.main()
            result=audit.trace(audit.read(path))
        self.assertEqual(len(launches),13)
        self.assertEqual(result["first_score"]["248"],256)
        self.assertEqual(result["first_token"]["248"],258)
        self.assertEqual(result["fixed_runs"],3)

    def test_controls(self):
        for what in ("marker","ids","trace"):
            self.fault=what
            with self.subTest(what=what),self.assertRaises(ValueError):
                timing.run(self.args,self.tune)


if __name__=="__main__":
    unittest.main()
