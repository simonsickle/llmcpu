"""Long mapped CPU prefix proof and paired timing. Run with taskset -c 0,2,4."""
import argparse
from contextlib import contextmanager, redirect_stdout
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import protocol as p
from protocol import need


def load(repo):
    sys.path.insert(0,str(repo/"scripts"))
    import batch_prompts as batch
    import local
    import weight_cache as weights
    for name in p.SCRIPTS:
        if name in sys.modules:
            need(Path(sys.modules[name].__file__).resolve()==(repo/"scripts"/(name+".py")).resolve(),
                 "Wrong operator "+name)
    sys.path.insert(0,str(p.STUDY))
    spec=importlib.util.spec_from_file_location("prefix_stream",p.STUDY/"run.py")
    driver=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.local=local
    return driver,batch,local,weights


def requests(args,client,driver,local,arm,rows,name,ids):
    fragments=[]
    stream=local.events
    def capture(*a,**kw):
        for at,part in stream(*a,**kw):
            fragments.append(part["content"])
            yield at,part
    reuse=arm=="reuse" and bool(rows)
    with patch.object(local,"events",capture):
        r=driver.request(client,name,ids,p.STEPS,reuse)
    r["text"]="".join(fragments)
    expected,_=p.audit.reuse(rows[-1] if rows else None,ids,"blocks" if reuse else "fresh")
    need(r["cache_n"]==expected,f"{name} on {arm} cached {r['cache_n']}, expected {expected}")
    if args.scores:
        for key in ("prompt_ms","predicted_ms","ttft_s","wall_s"):
            del r[key]
    rows.append(r)
    return dict(id=name,response=r["text"],stop="limit",prompt_tokens=len(ids),generated_tokens=p.STEPS)


def challenges(ctx,client,rows,send):
    def tokens(text):
        return client.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
    n=ctx//2
    source=rows[0]["ids"]
    long_text=p.documents(ctx)[0][1]
    limit=tokens(long_text+"\n"+long_text)[:ctx-p.STEPS-2]
    need(len(source)>n and len(limit)==ctx-p.STEPS-2 and limit[:n]==source[:n],"Directory geometry")
    send("short",tokens(p.SHORT))
    send("below",source[:n-1])
    send("boundary",source[:n])
    # The answer matches KV, but not the prompt. It cannot complete a reusable block.
    more=source[:n]+rows[-1]["tokens"][:1]
    send("answer",more)
    send("repeat",more)
    send("limit",limit)


def launch(args,m,arm,model,driver,batch,local,ref):
    docs=p.documents(args.ctx)
    items=[batch.Request(i+1,key,text,p.STEPS) for i,(key,text) in enumerate(docs)]
    stdin="".join(json.dumps(dict(id=k,prompt=v))+"\n" for k,v in docs)
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    if args.avx2:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    info={}
    rows=[]
    data=dict(launch=info,rows=rows)
    running=local.running
    popen=subprocess.Popen
    current=None

    def observe(cmd,*a,**kw):
        need(not info and cmd[:3]==[str(args.binary),"-m",str(model)],"Unexpected server or model")
        child=kw["env"]
        need(child["LLMCPU_PREFIX_BLOCKS"]=="1" and "LLMCPU_TEST_IDS" not in child and
             "LLMCPU_TEST_SLOT_LOGITS" not in child,"Unexpected inherited instrumentation")
        if arm=="fresh":
            del child["LLMCPU_PREFIX_BLOCKS"]
        child["LLMCPU_TEST_IDS"]="1"
        if args.scores:
            child["LLMCPU_TEST_SLOT_LOGITS"]="1"
        cmd=cmd+["--no-log-prefix","--no-log-timestamps"]
        flags=cmd[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        info.update(flags=flags,controls={k:v for k,v in child.items() if k.startswith("LLMCPU_")})
        expected=p.contract(m,arm,args.scores)
        p.exact(flags,expected["flags"],"Unexpected command "+repr(flags))
        p.exact(info["controls"],expected["controls"],"Unexpected CPU controls "+repr(info["controls"]))
        return popen(cmd,*a,**kw)

    def send(name,ids):
        return requests(args,current,driver,local,arm,rows,name,ids)

    def complete(client,item,slot,ids,previous=None):
        need(slot==0 and client is current and item==items[len(rows)],"Unexpected request order")
        prior=rows[-1]["ids"] if rows and arm=="reuse" else []
        need(prior==previous,"CLI previous prompt mismatch")
        return send(item.key,ids)

    settings=dict(weights="mapped",mask="0x15",one_shot=True,independent_slots=1,
                  independent_alias=None,independent_prefix=args.alias)

    @contextmanager
    def session(path,backend,threads,ctx,**kw):
        nonlocal current
        need((path,backend,threads,ctx)==(model,"cpu",3,args.ctx) and current is None,"Wrong CPU slot")
        p.exact(kw,settings,"Wrong CLI context or prefix configuration")
        with running(path,backend,threads,ctx,**kw) as client:
            current=client
            need(client.binary==args.binary and os.path.samefile(args.binary,f"/proc/{client.pid}/exe")
                 and client.weights=="mapped" and client.ubatch_size==256 and client.checkpoints_disabled,
                 "Server, weights, checkpoints or microbatch")
            batch.verify_pool(client,1,ctx,model,prefix=arm!="fresh")
            row,=client.json("/slots")
            fields=("id","n_ctx","is_processing","speculative","llmcpu_prefix_block","llmcpu_slot_policy",
                    "llmcpu_prefix_oss","llmcpu_prefix_dense")
            info["slot"]={k:row[k] for k in fields if k in row}
            info["affinity"]=sorted(os.sched_getaffinity(client.pid))
            p.exact(info,p.contract(m,arm,args.scores),"Wrong slot or affinity "+repr(info))
            start=perf_counter()
            yield client
            elapsed=perf_counter()-start
            need(len(rows)==len(items),"Incomplete queue")
            if args.scores:
                challenges(ctx,client,rows,send)
            else:
                data.update(setup_s=client.setup,queue_s=elapsed)

    with (patch.dict(os.environ,env,clear=True),patch.object(local,"runtime",return_value=args.binary),
          patch.object(batch,"complete_ids",complete),patch.object(subprocess,"Popen",observe)):
        if arm=="fresh":
            with session(model,"cpu",3,args.ctx,**settings) as client:
                emitted=list(batch.prefix_queue(client,items,args.ctx,True,False))
        else:
            cmd=["batch_prompts.py",args.alias,"--ctx",str(args.ctx),"--slots","1","--weights","mapped",
                 "--raw","--threads","3","--mask","0x15","--steps",str(p.STEPS),f"--{arm}-prefix"]
            output=StringIO()
            with (patch.object(local,"running",session),patch.object(sys,"argv",cmd),
                  patch.object(sys,"stdin",StringIO(stdin)),redirect_stdout(output)):
                batch.main()
            emitted=[json.loads(line) for line in output.getvalue().splitlines()]
    p.exact(emitted,[dict(id=r["name"],response=r["text"],stop="limit",prompt_tokens=len(r["ids"]),
                          generated_tokens=p.STEPS) for r in rows[:3]],"Unexpected CLI output")
    lines=current.evidence
    driver.check_trace(args,"blocks" if arm=="reuse" else "fresh",rows,lines)
    tags=("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")
    data.update(trace=[s for s in lines if s.startswith(tags)],
                events=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(tags)}))
    p.launch(m,arm,data,args.scores,ref)
    return data


def run(args):
    args.steps=p.STEPS
    args.repo=args.repo.resolve(strict=True)
    args.binary=args.binary.resolve(strict=True)
    need(args.ctx in p.CONTEXTS[args.alias],"Unsupported context")
    need(args.out.parent.is_dir() and not args.out.exists() and not args.out.is_symlink(),"Use a new output")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Select CPUs 0,2,4")
    operator=p.sources(args.repo)
    driver,batch,local,weights=load(args.repo)
    need(local.PREFIX_CONTEXTS[args.alias]==(2048,*p.CONTEXTS[args.alias]),"Wrong client support")
    model=local.resolve_model(args.alias)
    inputs=[model,args.binary,*[args.repo/"scripts"/(s+".py") for s in operator],
            p.HERE/"run.py",p.HERE/"protocol.py",p.STAFF,p.STUDY/"audit.py",
            *[p.STUDY/s for s in p.audit.SOURCES]]
    snapshot=lambda:[weights.identity(f) for f in inputs]
    before=snapshot()
    binary=weights.sha256(args.binary)
    need(args.binary_sha is None or args.binary_sha==binary,"Wrong server SHA-256")
    m=p.metadata(args.alias,args.ctx,args.avx2,binary,operator)
    proof=args.proof.read_bytes() if args.proof else None
    baseline=None
    if proof is not None:
        original=p.audit.decode(proof)
        need(original["scores"] is True,"Provide the score proof")
        p.exact(original["meta"],m,"Proof is for other settings, binary or scripts")
        baseline=p.verify(original,binary,operator)
    need(weights.sha256(model)==m["model_sha256"],"Wrong GGUF digest")
    doc=dict(meta=m,scores=args.scores,proof_sha256=p.sha(proof) if proof else None,rounds=[])
    orders=(p.ARMS,) if args.scores else p.PAIRS
    for i,order in enumerate(orders,1):
        group={}
        for arm in order:
            result=launch(args,m,arm,model,driver,batch,local,baseline)
            need(before==snapshot() and sorted(os.sched_getaffinity(0))==m["workers"],"Input or CPU changed")
            group[arm]=result
            if baseline is None:
                baseline=result["rows"]
            lengths=[len(r["ids"]) for r in result["rows"]]
            hits=[r["cache_n"] for r in result["rows"]]
            detail="" if args.scores else f" queue {result['queue_s']:.6f}s"
            print(f"{i} {arm} prompts {lengths} cache {hits}{detail}",flush=True)
        doc["rounds"].append(group)
    p.verify(doc,binary,operator,proof)
    need(snapshot()==before and weights.sha256(args.binary)==binary,"Changed sources, GGUF or executable")
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(doc,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print("PASS",json.dumps(p.summarize(doc),separators=(",",":")),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias",choices=p.CONTEXTS)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--binary-sha")
    parser.add_argument("--ctx",type=int,choices=(4096,8192),required=True)
    parser.add_argument("--avx2",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scores",action="store_true")
    mode.add_argument("--proof",type=Path)
    run(parser.parse_args())


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ValueError,KeyError,IndexError,TypeError,OSError) as error:
        raise SystemExit("DECLINED long prefix study. "+str(error)) from error
