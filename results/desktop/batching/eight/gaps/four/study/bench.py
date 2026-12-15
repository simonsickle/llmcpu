"""Run the four-slot indexed-attention comparison and proof-gated paired clocks."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Barrier
from unittest.mock import patch

import audit
import paired
import work as w
from work import need, equal


def configure(args,m,entry,argv,env):
    arm,ctx=entry["arm"],entry["ctx"]
    need("controls" not in entry and argv[:3]==[args.binary,"-m",args.model],"Unexpected server invocation")
    flags=argv[3:].copy()
    flags[flags.index("--port")+1]="PORT"
    equal(flags,w.flags(m,arm,ctx),"Wrong server options")
    need("LLMCPU_SLOT_GAPS" not in env,"Inherited gap switch")
    if arm=="gaps": env["LLMCPU_SLOT_GAPS"]="1"
    if not args.scores:
        need(env.pop("LLMCPU_TEST_IDS",None)=="1","Server helper changed")
    controls={k:x for k,x in env.items() if k.startswith("LLMCPU_")}
    equal(controls,w.controls(m,arm,not args.scores),"Unexpected controls")
    entry.update(controls=controls,flags=flags)


def tokenize(http,client):
    result={}
    for key,text in w.prompts().items():
        r={}
        if key in w.CHAT_KEYS:
            body=http.local.chat_template(client,http.local.user_turn([],text),False)
            text=client.json("/apply-template",body)["prompt"]
            r["prompt"]=text
        r["tokens"]=client.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
        result[key]=r
    return result


def metrics(before,after):
    def delta(k):
        d=after[k]-before[k]
        need(d.is_integer() and d>0,"Unexpected counter "+k)
        return int(d)
    return dict(calls=delta("n_decode_total"),prompt=delta("prompt_tokens_total"),tokens=delta("tokens_predicted_total"))


def clean(row,origin=None):
    item={k:x for k,x in row.items() if k not in ("start","first","last","end")}
    if origin is not None:
        item["clock_ns"]=[round((row[k]-origin)*1e9) for k in ("start","end")]
    return item


def wave(http,chat,client,pool,slots,name,jobs,ids):
    if name=="natural":
        def send(client,task,slot):
            row=chat.complete(client,task,slot)
            row["end"]=http.CLOCK()
            return row
        return http.schedule(client,[(key,ids[key],cap) for key,s,n,cap in jobs],slots,send)

    def one(job):
        key,s,n,cap=job
        r=http.turn(client,(key,ids[key],cap),0 if slots==1 else s)
        r["end"]=http.CLOCK()
        return r
    if slots==1 or name in ("warm","reset"):
        return [one(t) for t in jobs],None
    origin=[]
    gate=Barrier(len(jobs),action=lambda:origin.append(http.CLOCK()))
    def worker(job):
        gate.wait(timeout=15)
        return one(job)
    rows=list(pool.map(worker,jobs))
    return rows,origin[0]


def timed_interval(http,chat,client,pool,ctx,pair,group,ids):
    before=http.counters(client)
    work={}
    clocks=[]
    for name,jobs in paired.layout(ctx,pair,group).items():
        rows,zero=wave(http,chat,client,pool,4,name,jobs,ids)
        work[name]=rows
        clocks.append(zero)
    after=http.counters(client)
    origin=clocks[0]
    waves={name:[clean(r,origin) for r in rows] for name,rows in work.items()}
    return dict(waves=waves,starts_ns=[round((t-origin)*1e9) for t in clocks],
                metrics=metrics(before,after),wall_ns=max(r["clock_ns"][-1] for rows in waves.values() for r in rows))


def dispatch(lines,avx2):
    need("llmcpu greedy AVX2" in lines and
         not any(x.startswith(("llmcpu slots ","llmcpu gaps ","llmcpu delivered ","llmcpu verified batch ",
                               "llmcpu verification order","llmcpu simple ","llmcpu suffix ")) for x in lines),
         "Unexpected score instrumentation or sampler")
    if avx2:
        from check_desktop_avx2 import dispatch as selected
        return selected(lines)
    return sorted(set(x for x in lines if re.fullmatch(r"llmcpu [A-Za-z0-9_ -]+ (?:AVX2(?:-FMA)?|AVX-VNNI|AVX-512 VNNI)",x)))


def launch(args,doc,m,inputs,http,chat,ctx,arm,pair,sequence):
    http.CTX=ctx
    slots=1 if arm=="solo" else 4
    policy="solo" if slots==1 else "exact"
    entry=dict(ctx=ctx,arm=arm)
    doc["launches"].append(entry)
    popen=subprocess.Popen
    def inject(argv,*a,**kw):
        configure(args,m,entry,argv,kw["env"])
        return popen(argv,*a,**kw)

    with patch.object(subprocess,"Popen",inject),http.server(args,slots,args.binary,policy) as client:
        data=tokenize(http,client)
        if not inputs: inputs.update(data)
        equal(data,inputs,"Different tokenization or chat template")
        ids=w.inputs(m,data)
        entry["input_digest"]=w.digest(ids)
        workload=w.waves(ctx)
        with ThreadPoolExecutor(max_workers=4) as pool:
            def phase(name):
                rows,_=wave(http,chat,client,pool,slots,name,workload[name],ids)
                return [clean(row) for row in rows]
            if args.scores:
                entry["waves"]={}
                before=http.counters(client)
                for name in workload: entry["waves"][name]=phase(name)
                entry["metrics"]=metrics(before,http.counters(client))
            else:
                entry.update(pair=pair,warm=phase("warm"),intervals={})
                gate=Barrier(4)
                list(pool.map(lambda _:gate.wait(timeout=15),range(4)))
                for group in sequence:
                    entry["intervals"][group]=timed_interval(http,chat,client,pool,ctx,pair,group,ids)
                entry["reset"]=phase("reset")
    lines=client.evidence
    need("llmcpu independent eight rows" not in lines,"Eight-slot work in four slots")
    entry["ordered"]=lines.count("llmcpu independent rows 3")
    if args.scores:
        entry["trace"]=[s for s in lines if s.startswith(("llmcpu slots ","llmcpu gaps "))]
        entry["delivered"]=[int(s.split()[-1]) for s in lines if s.startswith("llmcpu delivered ")]
        rows=[r for batch in entry["waves"].values() for r in batch]
        entry["kernels"]=http.check_trace(lines,rows,slots,policy,args.avx2)
    else:
        entry["kernels"]=dispatch(lines,args.avx2)
    return entry,ids


def line(e):
    prefix=f'{e["ctx"]} {e["arm"]}'
    if "pair" in e:
        values=" ".join(f'{k} {t["wall_ns"]}ns/{t["metrics"]["calls"]}' for k,t in e["intervals"].items())
        return f'{prefix} pair {e["pair"]} {values}'
    m=e["metrics"]
    return f'{prefix} scored {m["tokens"]} prompts {m["prompt"]} calls {m["calls"]}'


def collect(args,doc):
    args.scores=args.mode=="scores"
    args.avx2=args.isa=="avx2"
    args.mask,args.threads="0x15",3
    m=w.metadata(args.alias,args.weights,args.isa,args.server_sha,w.source(args.repo))
    if args.scores:
        need(args.proof is None and args.ctx is None and args.pairs is None,"Scores cover both contexts")
        doc.update(meta=m,inputs={},launches=[])
        inputs=doc["inputs"]
        schedule=[(ctx,arm,0,None) for ctx in w.CONTEXTS for arm in w.ARMS]
    else:
        need(args.proof is not None and args.ctx in w.CONTEXTS,"Pass the full score report and context")
        h,profile,inputs,refs,_=audit.proof(args.proof.read_bytes())
        equal(profile,m,"Wrong proof for model, executable or profile")
        gold=refs[args.ctx]
        args.pairs=args.pairs or 6
        doc.update(meta=paired.metadata(h,m,args.ctx,args.pairs),launches=[])
        schedule=[(args.ctx,arm,pair,sequence) for pair,arm,sequence in paired.order(args.pairs)]

    sys.path.insert(0,str(args.repo/"tests"))
    import slot_replay as http
    import slot_natural as chat
    need(http.ROOT==args.repo and http.CTX==256 and http.WIDTH[args.alias]==m["width"] and
         Path(http.local.__file__).resolve()==args.repo/"scripts/local.py" and
         Path(chat.__file__).resolve()==args.repo/"tests/slot_natural.py" and chat.replay is http,"Wrong helpers")
    args.model=http.local.resolve_model(args.alias)
    files=[args.model,args.binary,*(args.repo/k for k in m["sources"])]
    if args.proof: files.append(args.proof)
    def stamp(p):
        s=p.stat()
        return (p.resolve(strict=True),s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns)
    def state():
        need(sorted(os.sched_getaffinity(0))==w.CPUS,"Use CPUs 0,2,4")
        return [stamp(p) for p in files]
    before=state()
    need(before[0][3]==m["model_bytes"] and os.access(args.binary,os.X_OK),"Unexpected GGUF or server")
    with args.model.open("rb") as gguf,args.binary.open("rb") as server:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(server,"sha256").hexdigest()==args.server_sha,"Wrong server")
        need(file_digest(gguf,"sha256").hexdigest()==m["model_sha256"],"Wrong GGUF")
        for ctx,arm,pair,sequence in schedule:
            need(state()==before,"Changed inputs before launch")
            entry,ids=launch(args,doc,m,inputs,http,chat,ctx,arm,pair,sequence)
            need(state()==before,"Changed inputs during launch")
            if args.scores: audit.scores(entry,m,arm,ctx,ids)
            else: paired.launch(entry,ctx,pair,arm,sequence,m,ids,gold)
            print(line(entry),flush=True)
    if args.scores:
        doc["result"]=audit.evaluate(doc)[0]
    else:
        doc["result"]=paired.summary(doc["launches"],args.ctx,args.pairs,m,ids,gold)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("scores","time"))
    p.add_argument("alias",choices=w.MODELS)
    p.add_argument("weights",choices=w.WEIGHTS)
    p.add_argument("isa",choices=w.ISAS)
    for flag in ("repo","binary","out"): p.add_argument("--"+flag,required=True,type=Path)
    p.add_argument("--server-sha",required=True)
    p.add_argument("--proof",type=Path)
    p.add_argument("--ctx",type=int,choices=w.CONTEXTS)
    p.add_argument("--pairs",type=int,choices=(4,6))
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
            f.write(w.encode(doc)+b"\n")
    raw=args.out.read_bytes()
    if args.scores: audit.proof(raw)
    else: paired.verify(raw,args.proof.read_bytes())
    print("Verified",args.out.name,w.sha(raw),flush=True)


if __name__=="__main__":
    main()
