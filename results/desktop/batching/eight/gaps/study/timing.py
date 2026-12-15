"""Pair eight-slot HTTP queues with gaps disabled and enabled on a fully scored candidate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Barrier
from unittest.mock import patch

import cases as c
from cases import need
import clockcheck as ck
import run
import verify as v


def serve(http,client,job,ids):
    key,slot,n,cap=job
    return http.turn(client,(key,ids[key],cap),slot)


def clean(row,zero=None):
    record={k:v for k,v in row.items() if k not in ck.CLOCKS}
    if zero is not None:
        record["clock_ns"]=[round((row[k]-zero)*1e9) for k in ck.CLOCKS]
    return record


def wave(http,client,pool,tasks,ids):
    queues={}
    for task in tasks: queues.setdefault(task[1],[]).append(task)
    start=[]
    barrier=Barrier(len(queues),action=lambda:start.append(http.CLOCK()))
    def work(jobs):
        barrier.wait(timeout=20)
        return [serve(http,client,task,ids) for task in jobs]
    answers={r["case"]:r for group in pool.map(work,queues.values()) for r in group}
    return start[0],[answers[job[0]] for job in tasks]


def phase(http,client,pool,name,pair,ids):
    before=http.counters(client)
    starts=[]
    raw=[]
    for key in ck.waves(name,pair):
        start,answers=wave(http,client,pool,ck.WORK[key],ids)
        starts.append(start)
        raw.extend(answers)
    after=http.counters(client)

    def delta(k):
        diff=after[k]-before[k]
        need(diff.is_integer() and diff>0,"Invalid counter "+k)
        return int(diff)
    zero=starts[0]
    records=[clean(r,zero) for r in raw]
    return dict(calls=delta("n_decode_total"),prompt=delta("prompt_tokens_total"),
                tokens=delta("tokens_predicted_total"),rows=records,
                wave_starts_ns=[round((s-zero)*1e9) for s in starts],
                wall_ns=max(r["clock_ns"][-1] for r in records))


def dispatch(lines,avx2):
    need("llmcpu greedy AVX2" in lines and
         not any(x.startswith(("llmcpu slots ","llmcpu gaps ","llmcpu delivered ","llmcpu verified batch ",
                               "llmcpu verification order","llmcpu simple ","llmcpu suffix ")) for x in lines),
         "Unexpected scoring controls or sampler")
    if avx2:
        from check_desktop_avx2 import dispatch as avx2_dispatch
        return avx2_dispatch(lines)
    return sorted(set(x for x in lines if re.fullmatch(r"llmcpu [A-Za-z0-9_ -]+ (?:AVX2(?:-FMA)?|AVX-VNNI|AVX-512 VNNI)",x)))


def launch(args,http,entry,layout,pair,arm,ids):
    entry.update(pair=pair,arm=arm,layout=list(layout),phases={})
    popen=subprocess.Popen
    def inject(argv,*a,**kw):
        need("controls" not in entry and argv[:3]==[args.binary,"-m",args.model],"Unexpected server invocation")
        flags=argv[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        v.equal(flags,v.flags(arm),"Server flags")
        env=kw["env"]
        need(env.pop("LLMCPU_TEST_IDS",None)=="1" and "LLMCPU_TEST_SLOT_LOGITS" not in env and
             "LLMCPU_SLOT_GAPS" not in env,"Leaked score or slot settings")
        if arm==ck.B: env["LLMCPU_SLOT_GAPS"]="1"
        controls={k:x for k,x in env.items() if k.startswith("LLMCPU_")}
        v.equal(controls,ck.controls(arm,args.avx2),"Timed launch controls")
        entry.update(controls=controls,flags=flags)
        return popen(argv,*a,**kw)

    with patch.object(subprocess,"Popen",inject),http.server(args,8,args.binary,"pool8") as client:
        entry["warm"]=[clean(serve(http,client,t,ids)) for t in ck.WORK["warm"]]
        with ThreadPoolExecutor(max_workers=8) as pool:
            # Start all eight client threads before the first recorded interval.
            barrier=Barrier(8)
            list(pool.map(lambda _:barrier.wait(timeout=20),range(8)))
            for name in layout:
                entry["phases"][name]=phase(http,client,pool,name,pair,ids)
        entry["reset"]=[clean(serve(http,client,t,ids)) for t in ck.WORK["reset"]]
    lines=client.evidence
    entry["kernels"]=dispatch(lines,args.avx2)
    entry["ordered"]=lines.count("llmcpu independent rows 3")==1
    entry["eight"]=lines.count("llmcpu independent eight rows")==1


def line(entry):
    clocks=" ".join(f'{name} {p["wall_ns"]}ns/{p["calls"]}' for name,p in entry["phases"].items())
    return f'{entry["pair"]} {entry["arm"]} {clocks}'


def collect(args,doc):
    h,m,ids,ref=ck.inputs(args.proof)
    doc.update(meta=ck.metadata(h,m,args.pairs),launches=[])
    if args.server_sha: need(args.server_sha==m["server_sha256"],"Different server from proof")
    v.equal(v.source(args.repo),m["source"],"Snapshot differs from proof")
    args.alias,args.avx2=m["alias"],m["avx2"]
    args.weights,args.mask,args.threads,args.scores="repack","0x15",3,False
    http=run.helpers(args)
    args.model=http.local.resolve_model(args.alias)
    def stamp(path):
        info=path.stat()
        return path.resolve(strict=True),info.st_dev,info.st_ino,info.st_size,info.st_ctime_ns,info.st_mtime_ns
    def state():
        need(sorted(os.sched_getaffinity(0))==c.CPUS,"Use CPUs 0,2,4")
        return [stamp(p) for p in (args.model,args.binary,args.proof,*(args.repo/k for k in m["source"]))]
    start=state()
    need(start[0][3]==m["model_bytes"] and os.access(args.binary,os.X_OK),"Unexpected model or executable")
    with args.model.open("rb") as gguf,args.binary.open("rb") as server:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(server,"sha256").hexdigest()==m["server_sha256"],"Different executable")
        need(file_digest(gguf,"sha256").hexdigest()==m["model_sha256"],"Different GGUF")
        for pair,arm,layout in ck.order(args.pairs):
            need(state()==start,"Input identity changed before launch")
            entry={}
            doc["launches"].append(entry)
            launch(args,http,entry,layout,pair,arm,ids)
            need(state()==start,"Input identity changed during launch")
            ck.check_launch(entry,pair,arm,layout,ref,m)
            print(line(entry),flush=True)
    doc["summary"]=ck.summary(doc["launches"],m,ref,args.pairs)
    return h,m,ref


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof",type=Path,required=True)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--server-sha")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pairs",type=int,choices=(4,6,8),default=6)
    args=p.parse_args()
    need(sys.platform=="linux" and sys.version_info>=(3,11) and not args.out.exists() and args.out.parent.is_dir(),
         "Use Linux Python 3.11+ and a new report path")
    args.binary=args.binary.resolve(strict=True)
    args.repo=args.repo.resolve(strict=True)
    doc={}
    with args.out.open("xb") as f:
        try:
            h,m,ref=collect(args,doc)
        except Exception as exc:
            doc["invalid"]=str(exc)
            raise
        finally:
            f.write((json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode())
    body=args.out.read_bytes()
    result=ck.verify(v.read(body),h,m,ref)
    print("Verified",args.out.name,c.sha(body),json.dumps(ck.brief(result),sort_keys=True),flush=True)


if __name__=="__main__":
    main()
