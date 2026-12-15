"""Compare 32 independent, naturally stopping chat requests on the same eight-slot binary."""
from argparse import ArgumentParser
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import check as audit
from check import c, ck, equal, need, v
import run
import timing


def configure(entry,argv,env,args,arm):
    need("controls" not in entry and argv[:3]==[args.binary,"-m",args.model],"Unexpected server invocation")
    flags=argv[3:].copy()
    flags[flags.index("--port")+1]="PORT"
    equal(flags,v.flags(arm),"Unexpected server arguments")
    need("LLMCPU_SLOT_GAPS" not in env,"Leaked gap selector")
    if arm=="gaps": env["LLMCPU_SLOT_GAPS"]="1"
    if not args.scores: need(env.pop("LLMCPU_TEST_IDS",None)=="1","Missing server controls")
    effective={k:x for k,x in env.items() if k.startswith("LLMCPU_")}
    equal(effective,(v.controls if args.scores else ck.controls)(arm,False),"Unexpected server controls")
    entry.update(flags=flags,controls=effective)


def tokenize(http,client):
    inputs={}
    for key,text,_ in audit.ALL:
        body=http.local.chat_template(client,http.local.user_turn([],text),False)
        prompt=client.json("/apply-template",body)["prompt"]
        tokens=client.json("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"]
        inputs[key]=dict(prompt=prompt,tokens=tokens)
    return inputs


def launch(args,doc,m,inputs,http,chat,pair,arm):
    n=1 if arm=="solo" else 8
    submitted=audit.tasks(pair)
    entry=dict(arm=arm,submitted=submitted)
    doc["launches"].append(entry)
    if pair: entry["pair"]=pair
    popen=subprocess.Popen

    def inject(argv,*a,**kw):
        configure(entry,argv,kw["env"],args,arm)
        return popen(argv,*a,**kw)

    def complete(client,task,slot):
        row=chat.complete(client,task,slot)
        row["end"]=http.CLOCK()
        return row

    def clean(row,zero=None):
        start=row.pop("start")
        end=row.pop("end")
        if zero is not None:
            row["clock_ns"]=[round((t-zero)*1e9) for t in (start,end)]
        return row

    with patch.object(subprocess,"Popen",inject),http.server(args,n,args.binary,"solo" if n==1 else "pool8") as client:
        data=tokenize(http,client)
        if not inputs: inputs.update(data)
        equal(data,inputs,"Different chat prompts or tokenization")
        ids=audit.validate_inputs(inputs,m["width"])
        entry["input_digest"]=c.digest(ids)
        probe=("probe",ids["probe"],audit.CAPS["probe"])
        order=[i%n for i in range(8)]
        entry["warm"]=[clean(complete(client,probe,s)) for s in order]
        tasks=[(key,ids[key],audit.CAPS[key]) for key in submitted]
        before=http.counters(client)
        work,zero=http.schedule(client,tasks,n,complete)
        after=http.counters(client)
        entry["reset"]=[clean(complete(client,probe,s)) for s in reversed(order)]
        entry["rows"]=[clean(r,None if args.scores else zero) for r in work]
        if pair: entry["wall_ns"]=max(r["clock_ns"][1] for r in work)
        def counter(key):
            x=after[key]-before[key]
            need(x>0 and x.is_integer(),"Bad metric "+key)
            return int(x)
        entry["metrics"]=dict(calls=counter("n_decode_total"),prompt=counter("prompt_tokens_total"),
                              tokens=counter("tokens_predicted_total"))
    lines=client.evidence
    entry["ordered"]=lines.count("llmcpu independent rows 3")
    entry["eight"]=lines.count("llmcpu independent eight rows")
    if args.scores:
        entry["trace"]=[x for x in lines if x.startswith(("llmcpu slots ","llmcpu gaps "))]
        entry["delivered"]=[int(x.split()[-1]) for x in lines if x.startswith("llmcpu delivered ")]
        entry["kernels"]=http.check_trace(lines,entry["warm"]+work+entry["reset"],n,"solo" if n==1 else "exact")
    else:
        entry["kernels"]=timing.dispatch(lines,False)
    return entry,ids


def line(e):
    a=e["arm"]
    p=e.get("pair",0)
    t=e.get("wall_ns",0)
    k=e["metrics"]
    eos=sum(row["stop"]=="eos" for row in e["rows"])
    return f'{p} {a} prompts {k["prompt"]} outputs {k["tokens"]} eos {eos} calls {k["calls"]} wall_ns {t}'


def collect(args,doc):
    args.scores=args.mode=="scores"
    args.avx2=False
    args.weights,args.mask,args.threads="repack","0x15",3
    m=audit.metadata(args.alias,args.server_sha,v.source(args.repo))
    need(c.sha((args.repo/audit.CHAT).read_bytes())==audit.CHAT_SHA,"Pinned chat driver changed")
    if args.scores:
        need(not args.proof and args.pairs is None,"Unnecessary timing arguments")
        doc.update(meta=m,inputs={},launches=[])
        inputs=doc["inputs"]
        schedule=[(0,arm,None) for arm in c.ARMS]
    else:
        need(args.proof is not None,"A passing 32-chat proof is required")
        h,profile,inputs,gold,_=audit.proof(args.proof.read_bytes())
        equal(m,profile,"Wrong executable, model, driver or sources for proof")
        args.pairs=args.pairs or 6
        doc.update(meta=audit.timed_meta(h,m,args.pairs),launches=[])
        schedule=ck.order(args.pairs)

    http=run.helpers(args)
    import slot_natural as chat
    need(Path(chat.__file__).resolve()==args.repo/audit.CHAT and chat.replay is http,"Unexpected chat helper")
    args.model=http.local.resolve_model(args.alias)
    files=[args.model,args.binary,args.repo/audit.CHAT,*(args.repo/k for k in m["source"])]
    if args.proof: files.append(args.proof)
    def stamp(path):
        s=path.stat()
        return path.resolve(strict=True),s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns
    def state():
        need(sorted(os.sched_getaffinity(0))==c.CPUS,"Pin 0,2,4")
        return [stamp(path) for path in files]
    start=state()
    need(start[0][3]==m["model_bytes"] and os.access(args.binary,os.X_OK),"Unexpected GGUF size or binary")
    with args.model.open("rb") as model,args.binary.open("rb") as binary:
        fcntl.flock(model,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(binary,"sha256").hexdigest()==args.server_sha,"Wrong server executable")
        need(file_digest(model,"sha256").hexdigest()==m["model_sha256"],"Wrong GGUF")
        for pair,arm,_ in schedule:
            need(state()==start,"Files changed before launch")
            entry,ids=launch(args,doc,m,inputs,http,chat,pair,arm)
            need(state()==start,"Files changed during launch")
            if args.scores: audit.scores(entry,m,ids)
            else: audit.timed_launch(entry,m,ids,gold,pair,arm)
            print(line(entry),flush=True)
    if args.scores: doc["result"]=audit.evaluate(doc)[0]
    else: doc["summary"]=audit.summary(doc["launches"],m,inputs,gold,args.pairs)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("scores","time"))
    p.add_argument("alias",choices=c.MODELS)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--server-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--proof",type=Path)
    p.add_argument("--pairs",type=int,choices=(4,6,8))
    args=p.parse_args()
    need(sys.platform=="linux" and sys.version_info>=(3,11) and args.out.parent.is_dir() and not args.out.exists(),
         "Use Linux Python 3.11+ and a fresh report path")
    args.repo=args.repo.resolve(strict=True)
    args.binary=args.binary.resolve(strict=True)
    doc={}
    with args.out.open("xb") as f:
        try:
            collect(args,doc)
        except Exception as exc:
            doc["invalid"]=str(exc)
            raise
        finally:
            f.write((json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode())
    body=args.out.read_bytes()
    if args.scores: audit.proof(body)
    else: audit.check_timing(body,args.proof.read_bytes())
    print("Verified",args.out.name,c.sha(body),flush=True)


if __name__=="__main__":
    main()
