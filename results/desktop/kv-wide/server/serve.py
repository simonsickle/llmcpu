"""Pair the same resident Qwen3 server with and without the opt-in KV kernel."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import protocol as p
from protocol import need,eq

def start(stack,rr,args,cfg,arm,launch):
    spawn=subprocess.Popen
    processes=[]
    def adapt(argv,*more,**kw):
        need(not processes and argv[:3]==[args.binary,"-m",args.model],"Unexpected process")
        flags=argv[3:].copy()
        flags[flags.index("--ubatch-size")+1]="256"
        flags[flags.index("--no-cache-prompt")]="--cache-prompt"
        flags+="--poll 0 --poll-batch 0 --cpu-strict 1 --cpu-strict-batch 1 --cache-type-k f16 --cache-type-v f16".split()
        safe=flags.copy()
        safe[safe.index("--port")+1]="PORT"
        eq(safe,p.flags(cfg["weights"]),"Different launch flags")
        env=kw["env"]
        need("LLMCPU_KV512" not in env,"Inherited kernel switch")
        if arm=="wide":
            env["LLMCPU_KV512"]="1"
        controls={k:v for k,v in env.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_")) and k!="LLAMA_API_KEY"}
        eq(controls,p.controls(cfg,arm),"Different launch controls")
        launch.update(flags=safe,env=controls)
        kw["env"]=dict(PATH=os.environ["PATH"],LC_ALL="C",LLAMA_API_KEY=env["LLAMA_API_KEY"],**controls)
        # slot_replay.server supplies a private, unlinked temporary file.
        need(os.fstat(kw["stdout"].fileno()).st_nlink==0 and kw["stderr"] is kw["stdout"],
             "Expected an anonymous launch log")
        proc=spawn(argv[:3]+flags,*more,**kw)
        processes.append(proc)
        return proc
    with patch.object(rr,"CTX",4096),patch.object(subprocess,"Popen",adapt):
        client=stack.enter_context(rr.server(args,1,args.binary,"solo"))
    return client,processes[0]


def cpu_masks(pid):
    masks=Counter()
    for task in Path(f"/proc/{pid}/task").iterdir():
        try:
            mask=sorted(os.sched_getaffinity(int(task.name)))
        except ProcessLookupError:
            continue
        masks[",".join(map(str,mask))]+=1
    return dict(masks)


def ticks(proc):
    need(proc.poll() is None,"Parked server stopped")
    fields=Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
    return int(fields[11])+int(fields[12])


def metrics(client):
    with client.request("/metrics") as r:
        fields={line.split()[0].split(":")[1]:float(line.split()[1]) for line in r.read().decode().splitlines()
                if line.startswith("llamacpp:") and "{" not in line}
    for key in ("requests_processing","requests_deferred","spec_decode_num_drafts_total",
                "spec_decode_num_draft_tokens_total"):
        need(fields[key]==0,"Unexpected concurrent or speculative work")
    names=p.counts([])
    need(all(fields[k].is_integer() for k in names),"Nonintegral counters")
    return {k:int(fields[k]) for k in names}


def bank(client):
    out={}
    for key,text in p.texts().items():
        args=dict(content=text,add_special=key=="directory",parse_special=False)
        out[key]=client.json("/tokenize",args)["tokens"][:3584]
    return out


def send(rr,client,parked,case,ids):
    payload=dict(id_slot=0,prompt=ids,n_predict=p.OUTPUTS,temperature=0,seed=1,ignore_eos=True,
                 cache_prompt=bool(case["cached"]),return_tokens=True)
    tokens=[]
    text=[]
    final=None
    before=ticks(parked)
    clock=[time.perf_counter()]
    for when,event in rr.local.events(client,"/completion",payload):
        need(final is None and event["index"]==0 and event["id_slot"] in (-1,0),"Stream association")
        chunk=event["tokens"]
        need(len(chunk)<=1,"Coalesced token stream")
        text.append(event["content"])
        if chunk:
            tokens.extend(chunk)
            clock.append(when)
        if event["stop"]:
            final=event
    clock.append(time.perf_counter())
    delta=ticks(parked)-before
    need(final and final["stop_type"]=="limit" and not final["truncated"] and final["id_slot"]==0 and
         len(tokens)==p.OUTPUTS,"Incomplete answer")
    cfg=final["generation_settings"]
    t=final["timings"]
    need(cfg["temperature"]==0 and cfg["ignore_eos"] and cfg["n_predict"]==p.OUTPUTS and not
         cfg["backend_sampling"] and not t.get("draft_n",0),"Unexpected sampling or draft")
    need(t["prompt_n"]==len(ids)-case["cached"] and t.get("cache_n",0)==case["cached"] and
         t["predicted_n"]==p.OUTPUTS,f"Unexpected prompt reuse on {case['uid']} {t}")
    timings={k:t[k] for k in ("prompt_n","predicted_n","prompt_ms","predicted_ms")}
    timings["cache_n"]=t.get("cache_n",0)
    return dict(case=case,input_sha256=p.ids_hash(ids),tokens=tokens,text="".join(text),
                clock=clock,timings=timings,parked_ticks=delta)


def capture(args,proof):
    need(args.repo and args.binary and p.valid(args.server_sha),"Supply --repo, --binary and --server-sha")
    need(sorted(os.sched_getaffinity(0))==p.CPUS,"Use taskset -c 0,2,4")
    args.repo=args.repo.resolve()
    args.binary=args.binary.resolve()
    args.model=(args.repo/"models"/p.MODEL/p.FILENAME).resolve()
    cfg=p.config(args.action,args.weights,args.avx2)
    args.mask=cfg["mask"]
    args.threads=3
    args.alias=p.MODEL
    args.scores=args.action!="time"
    need(args.scores==(proof is None),"Only timing takes --proof")
    sources=p.source(args.repo)
    need(all(sources[k]==h for k,h in p.PINS.items()),"Original helpers differ")
    doc=dict(settings=cfg,tools=p.tools(),sources=sources,server_sha256=args.server_sha,
             launches={arm:{} for arm in p.ARMS},rows=[],summary={},proof_sha256=p.sha(proof) if proof else None)
    golden={}
    if proof:
        prior=p.verify(p.read(proof))
        eq(prior["settings"],dict(cfg,kind="check"),"Proof settings differ")
        for key in ("tools","sources","server_sha256"):
            eq(prior[key],doc[key],"Proof mismatch "+key)
        doc["bank"]=prior["bank"]
        golden={r["case"]["length"]:(r["tokens"],r["text"]) for r in prior["rows"]}
    def identity():
        return [(s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino,s.st_dev)
                for s in (f.stat() for f in (args.binary,args.model))]
    old=identity()
    need(p.digest(args.binary)==args.server_sha,"Unexpected executable")
    need(args.model.stat().st_size==p.SIZE and p.digest(args.model)==p.GGUF,"Wrong mapped checkpoint")
    sys.path.insert(0,str(args.repo/"tests"))
    import slot_replay as rr
    need(rr.ROOT==args.repo and Path(rr.local.__file__).resolve()==args.repo/"scripts/local.py","Wrong helpers")
    clients={}
    processes={}
    with ExitStack() as stack:
        for arm,launch in doc["launches"].items():
            client,proc=start(stack,rr,args,cfg,arm,launch)
            clients[arm],processes[arm]=client,proc
            enc=bank(client)
            eq(doc.setdefault("bank",enc),enc,"Tokenizer mismatch")
            eq(metrics(client),p.counts([]),"Nonempty server")
        cases=p.prompts(doc["bank"])
        for step in p.schedule(args.action):
            case=p.point(*step)
            n,_,_,_,arm=step
            other="wide" if arm=="plain" else "plain"
            row=send(rr,clients[arm],processes[other],case,cases[n])
            answer=(row["tokens"],row["text"])
            eq(golden.setdefault(n,answer),answer,"Different answer on "+case["uid"])
            doc["rows"].append(row)
        for arm,launch in doc["launches"].items():
            launch["counts"]=metrics(clients[arm])
            launch["masks"]=cpu_masks(processes[arm].pid)
    for arm,client in clients.items():
        doc["launches"][arm]["events"]=client.evidence
    need(old==identity() and args.server_sha==p.digest(args.binary) and p.source(args.repo)==sources and
         p.tools()==doc["tools"],"Inputs changed")
    return doc


def show(doc,raw):
    cfg=doc["settings"]
    print(cfg["kind"],cfg["weights"],"avx2" if cfg["avx2"] else "auto",len(doc["rows"]),"requests")
    if cfg["kind"]=="time":
        for n in p.TARGETS:
            for metric,values in doc["summary"][str(n)].items():
                print(n,metric,json.dumps(values,sort_keys=True))
    else:
        print(doc["summary"]["compared_fp32"],"FP32 values compared")
        for arm in p.ARMS:
            launch=doc["launches"][arm]
            print(arm,launch["events"].count(p.MARK),"paired KV markers",json.dumps(launch["counts"],sort_keys=True))
    print("PASS",p.sha(raw))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("smoke","check","time","audit"))
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--server-sha")
    parser.add_argument("--weights",choices=("mapped","repack"),default="mapped")
    parser.add_argument("--avx2",action="store_true")
    parser.add_argument("--proof",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    proof=args.proof.read_bytes() if args.proof else None
    if args.action=="audit":
        raw=args.out.read_bytes()
        report=p.verify(p.read(raw),proof)
    else:
        need(not args.out.exists() and args.out.parent.is_dir(),"Supply a fresh output path")
        report=capture(args,proof)
        try:
            report["summary"]=p.evaluate(report,proof)
        except Exception:
            rejected=args.out.with_suffix(".rejected.json")
            with rejected.open("xb") as out:
                out.write(json.dumps(report,indent=2,allow_nan=False).encode()+b"\n")
            raise
        raw=json.dumps(report,indent=2,allow_nan=False).encode()+b"\n"
        with args.out.open("xb") as out:
            out.write(raw)
    show(report,raw)
