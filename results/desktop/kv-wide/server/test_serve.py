"""Model-free fixtures for launch, score ownership, aligned rollover and clock evidence."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import protocol as p
import serve

def fixture(kind="check",avx2=False,proof=None,weights="mapped"):
    cfg=p.config(kind,weights,avx2)
    bank={key:[1,2] for key in p.texts()}
    bank.update(directory=[1]*3584,A=[31],B=[32],newline=[35])
    cases=p.prompts(bank)
    launches={}
    for arm in p.ARMS:
        label="AVX2-FMA" if avx2 else "AVX-512 VNNI"
        launches[arm]=dict(flags=p.flags(weights),env=p.controls(cfg,arm),masks={"0":1,"2":1,"4":1},
                           events=["llmcpu Q8_0 GEMV "+label])
    rows=[]
    for j,step in enumerate(p.schedule(kind)):
        n,cached,pair,place,arm=step
        timing=dict(prompt_n=n-cached,cache_n=cached,predicted_n=16,prompt_ms=8.,predicted_ms=12.)
        clock=[float(j*100+i+1) for i in range(18)]
        tokens=list(range(n,n+16))
        rows.append(dict(case=p.point(*step),input_sha256=p.ids_hash(cases[n]),tokens=tokens,text="example",
                         clock=clock,timings=timing,parked_ticks=0))
        log=launches[arm]["events"]
        for i,token in enumerate(tokens):
            is_prompt=int(i==0)
            size=n-cached if is_prompt else 1
            pos=n+i-1
            if kind!="time":
                log.append(f"llmcpu slots view 0 {size} 0 {cached if is_prompt else pos} {is_prompt} 1 {is_prompt*size}")
            if arm=="wide" and not avx2 and pos>=2048 and p.MARK not in log:
                log.append(p.MARK)
            if kind!="time":
                log.append(f"llmcpu slots scores 0 {pos} {is_prompt} {p.WIDTH} "+p.sha(str(token).encode()))
            log.append("llmcpu delivered "+str(token))
    for arm in p.ARMS:
        launches[arm]["counts"]=p.counts([r for r in rows if r["case"]["arm"]==arm])
    src={name:p.PINS.get(name,"1"*64) for name in p.SOURCES}
    doc=dict(settings=cfg,sources=src,server_sha256="0"*64,tools=p.tools(),bank=bank,launches=launches,
             rows=rows,proof_sha256=p.sha(proof) if proof else None,summary={})
    doc["summary"]=p.evaluate(doc,proof)
    return doc


class Study(unittest.TestCase):
    def test_success(self):
        for kind in ("smoke","check"):
            for restricted in (True,False):
                p.verify(fixture(kind,restricted))
        proof=json.dumps(fixture()).encode()
        doc=p.verify(fixture("time",proof=proof),proof)
        self.assertEqual(doc["summary"]["3585"]["decode"]["median"],1.0)
        with self.assertRaises(ValueError):
            p.verify(doc,proof+b" ")

    def test_rejected(self):
        for edit in (
            lambda d:d["launches"]["wide"]["events"].remove(p.MARK),
            lambda d:d["launches"]["plain"]["events"].append(p.MARK),
            lambda d:d["launches"]["wide"]["events"].remove("llmcpu delivered 2033"),
            lambda d:d["launches"]["plain"]["env"].update(LLMCPU_GROUPED_KV="1"),
            lambda d:d["launches"]["wide"]["masks"].pop("0"),
            lambda d:d["rows"][0]["tokens"].pop(),
            lambda d:d["rows"][1].update(text="changed"),
            lambda d:d["rows"][1]["timings"].update(cache_n=256),
            lambda d:d["rows"][2]["clock"].__setitem__(0,0.0),
            lambda d:d["rows"][1]["case"].update(uid="wrong"),
        ):
            doc=fixture()
            edit(doc)
            with self.assertRaises(ValueError):
                p.verify(doc)
        doc=fixture()
        events=doc["launches"]["wide"]["events"]
        events.remove(p.MARK)
        events.insert(2,p.MARK)
        with self.assertRaises(ValueError):
            p.verify(doc)
        doc=fixture()
        events=doc["launches"]["wide"]["events"]
        events[2]=events[2][:-64]+"0"*64
        with self.assertRaises(ValueError):
            p.verify(doc)

    def test_adapter(self):
        root=next(path for path in p.HERE.parents if (path/"tests/slot_replay.py").is_file())
        sys.path.insert(0,str(root/"tests"))
        import slot_replay as rr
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
        for weight in ("mapped","repack"):
            cfg=p.config("check",weight,False)
            args=SimpleNamespace(binary=Path("/fake"),model=Path("/model.gguf"),alias=p.MODEL,
                                 threads=3,mask="0x15",weights=weight,avx2=False,scores=True)
            with patch.object(rr.local.Client,"request",request),patch.object(rr.local.Client,"json",answer),\
                 patch.object(serve.subprocess,"Popen",return_value=Process()),ExitStack() as stack:
                for arm in p.ARMS:
                    launch={}
                    serve.start(stack,rr,args,cfg,arm,launch)
                    self.assertEqual(launch["env"],p.controls(cfg,arm))


if __name__=="__main__":
    unittest.main()
