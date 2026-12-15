"""Verify CLI wiring against a supplied checkout with simulated token IDs and no server."""
from argparse import Namespace
from io import BytesIO
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import sys

import protocol as p
import run
from test_records import fixture


class Socket:
    def __enter__(self): return self
    def __exit__(self,*args): pass
    def bind(self,address): pass
    def getsockname(self): return ("127.0.0.1",12345)


def exercise(repo,driver,batch,local,alias,ctx,avx2,scores):
    model=Path("/mock")/local.MODEL_FILES[alias]
    proof,_,_=fixture(alias,ctx,avx2)
    m=proof["meta"]
    docs=p.documents(ctx)
    ids={text:[1]*(ctx//2+256)+[i+2] for i,(_,text) in enumerate(docs)}
    ids[p.SHORT]=[4,3,2]
    ids[docs[0][1]+"\n"+docs[0][1]]=[1]*ctx
    args=Namespace(alias=alias,ctx=ctx,binary=Path("/placeholder/no-model/no-process"),
                   steps=8,avx2=avx2,scores=scores)
    arms=p.ARMS if scores else p.ARMS[1:]
    for arm in arms:
        log=None
        seen=[]
        reference=proof["rounds"][0][arm]
        template=p.contract(m,arm,scores)

        class Server:
            pid=-1
            def __init__(self,command,**kw):
                nonlocal log
                log=kw["stderr"]
                for line in reference["events"]:
                    log.write((line+"\n").encode())
            def poll(self): return None
            def terminate(self): pass
            def wait(self,**kw): pass

        class Client:
            def __init__(self,*args): pass
            def request(self,route,**kw):
                if route!="/health":
                    raise ValueError("Unexpected route "+route)
                return BytesIO(b'{"status":"ok"}')
            def json(self,route,data=None):
                if route=="/props":
                    return dict(total_slots=1,model_path=str(model),default_generation_settings=dict(n_ctx=ctx))
                if route=="/slots":
                    return [template["slot"]]
                if route=="/tokenize":
                    return dict(tokens=ids[data["content"]])
                raise ValueError("Unexpected route "+route)

        def events(client,route,payload):
            row=reference["rows"][len(seen)]
            cache=row["cache_n"]
            p.need(route=="/completion" and payload==dict(id_slot=0,prompt=row["ids"],
                   cache_prompt=(arm=="reuse" and bool(seen)),n_predict=8,ignore_eos=True,
                   return_tokens=True,seed=1,temperature=0),"Wrong streaming parameters")
            offset=len(p.trace(seen,m,arm,scores))
            seen.append(row)
            for line in p.trace(seen,m,arm,scores)[offset:]:
                log.write((line+"\n").encode())
            for i,t in enumerate(row["tokens"]):
                yield perf_counter(),dict(index=0,id_slot=0,tokens=[t],content="answer" if i==0 else "",
                                          stop=False)
            yield perf_counter(),dict(index=0,id_slot=0,tokens=[],content="",stop=True,truncated=False,
                stop_type="limit",timings=dict(cache_n=cache,prompt_n=row["prompt_n"],predicted_n=8,
                                                prompt_ms=0.0001,predicted_ms=0.0001),
                generation_settings=dict(n_predict=8,temperature=0,ignore_eos=True,backend_sampling=False))

        with (patch.object(run.subprocess,"Popen",Server),patch.object(local.socket,"socket",Socket),
              patch.object(local,"Client",Client),patch.object(local,"events",events),
              patch.object(local,"resolve_model",return_value=model),
              patch.object(run.os.path,"samefile",return_value=True),
              patch.object(run.os,"sched_getaffinity",return_value={0,2,4})):
            run.launch(args,m,arm,model,driver,batch,local,reference["rows"])
    print("PASS simulated",alias,ctx,"AVX2" if avx2 else "AVX-512","proof" if scores else "timing")


def main():
    repo=Path(sys.argv[1]).resolve(strict=True)
    driver,batch,local,_=run.load(repo)
    for alias,contexts in p.CONTEXTS.items():
        for ctx in contexts:
            for reduced,score in ((False,True),(True,True),(False,False)):
                exercise(repo,driver,batch,local,alias,ctx,reduced,score)


if __name__=="__main__":
    main()
