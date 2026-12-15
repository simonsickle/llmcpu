"""Exercise noncontiguous eight-slot generation with full-vocabulary traces, without timing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Barrier
from unittest.mock import patch

import cases as c
from cases import need
import verify as v


def helpers(args):
    sys.path.insert(0,str(args.repo/"tests"))
    import slot_replay as http
    need(http.ROOT==args.repo and http.CTX==256 and http.WIDTH[args.alias]==c.MODELS[args.alias][0],"Wrong test helpers")
    need(Path(http.local.__file__).resolve()==args.repo/"scripts/local.py","Wrong CLI helper")
    http.MODE["pool8"]=8
    return http


def run_wave(http,client,jobs,ids,serial):
    def send(task):
        key,physical,_,cap=task
        out=http.turn(client,(key,ids[key],cap),0 if serial else physical)
        return {k:out[k] for k in ("case","slot","prompt_n","output_n","input_sha256","output_sha256","tokens")}
    if serial or jobs[0][0].startswith(("warm-","reset-")):
        return [send(t) for t in jobs]
    queues={}
    for row in jobs: queues.setdefault(row[1],[]).append(row)
    gate=Barrier(len(queues))
    def worker(tasks):
        gate.wait(timeout=20)
        return [send(t) for t in tasks]
    with ThreadPoolExecutor(max_workers=len(queues)) as pool:
        outputs={r["case"]:r for batch in pool.map(worker,queues.values()) for r in batch}
    return [outputs[t[0]] for t in jobs]


def launch(args,http,doc,arm):
    serial=arm=="solo"
    n=1 if serial else 8
    entry=dict(arm=arm,rows=[])
    doc["launches"].append(entry)
    popen=subprocess.Popen
    def inject(argv,*more,**kw):
        need("controls" not in entry and argv[:3]==[args.binary,"-m",args.model],"Unexpected server invocation")
        flags=argv[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        v.equal(flags,v.flags(arm),"Server flags")
        entry["flags"]=flags
        # The normal server helper drops inherited tuning flags first.
        env=kw["env"]
        need("LLMCPU_SLOT_GAPS" not in env,"Leaked gap selector")
        if arm=="gaps": env["LLMCPU_SLOT_GAPS"]="1"
        controls={k:x for k,x in env.items() if k.startswith("LLMCPU_")}
        v.equal(controls,v.controls(arm,args.avx2),"Unexpected server controls")
        entry["controls"]=controls
        return popen(argv,*more,**kw)

    client=None
    try:
        with patch.object(subprocess,"Popen",inject),http.server(args,n,args.binary,"solo" if serial else "pool8") as client:
            data={key:client.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
                  for key,text in c.texts(args.profile).items()}
            v.equal(doc.setdefault("tokenization",data),data,"Tokenization changed across arms")
            ids=c.inputs(args.profile,data,c.MODELS[args.alias][0])
            entry["input_digest"]=c.digest(ids)
            before=http.counters(client)
            for phase,jobs in c.waves(args.profile).items():
                if phase=="reset" and args.profile=="full":
                    # A 256-cell slot cannot produce a valid logit at position 256.
                    bad=c.materialize(data["boundary-1"],257)
                    payload=dict(id_slot=0 if serial else 3,prompt=bad,n_predict=1,temperature=0,
                                 seed=1,cache_prompt=False,ignore_eos=True,return_tokens=True)
                    try:
                        client.json("/completion",payload)
                    except RuntimeError as exc:
                        entry["overflow"]=str(exc)
                    else:
                        raise ValueError("Server accepted a 257-ID prompt on a 256-cell stream")
                rows=run_wave(http,client,jobs,ids,serial)
                entry["rows"].extend(rows)
                print(arm,phase,"prompts",sum(r["prompt_n"] for r in rows),"outputs",sum(r["output_n"] for r in rows),flush=True)
            after=http.counters(client)
            def delta(k):
                difference=after[k]-before[k]
                need(difference.is_integer() and difference>0,"Unexpected metric "+k)
                return int(difference)
            entry["metrics"]=dict(calls=delta("n_decode_total"),prompt=delta("prompt_tokens_total"),
                                  tokens=delta("tokens_predicted_total"))
    finally:
        if client is not None and hasattr(client,"evidence"):
            lines=client.evidence
            entry["trace"]=[x for x in lines if x.startswith(("llmcpu slots ","llmcpu gaps "))]
            entry["ordered"]=lines.count("llmcpu independent rows 3")
            entry["eight"]=lines.count("llmcpu independent eight rows")
            entry["delivered"]=[int(x.split()[-1]) for x in lines if x.startswith("llmcpu delivered ")]
    expected="exact" if any(s.startswith("llmcpu slots order ") for s in entry["trace"]) else "solo"
    entry["kernels"]=http.check_trace(lines,entry["rows"],n,expected,args.avx2)
    result,_=v.parse_scores(entry,doc["meta"],ids)
    print(arm,"validated",json.dumps(result,sort_keys=True),flush=True)


def run(args,doc):
    sources=v.source(args.repo)
    meta=v.metadata(args.variant,args.alias,args.profile,args.server_sha,sources,args.avx2)
    doc.update(meta=meta,launches=[])
    http=helpers(args)
    args.model=http.local.resolve_model(args.alias)
    args.mask,args.weights,args.threads,args.scores="0x15","repack",3,True
    def stamp(p):
        s=p.stat()
        return p.resolve(strict=True),s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns
    def snapshot():
        need(sorted(os.sched_getaffinity(0))==c.CPUS,"Use CPUs 0,2,4")
        return [stamp(p) for p in (args.model,args.binary,*(args.repo/k for k in sources))]
    before=snapshot()
    need(before[0][3]==meta["model_bytes"] and os.access(args.binary,os.X_OK),"GGUF size or binary")
    with args.model.open("rb") as gguf,args.binary.open("rb") as server:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(server,"sha256").hexdigest()==args.server_sha,"Wrong executable")
        need(file_digest(gguf,"sha256").hexdigest()==meta["model_sha256"],"Wrong GGUF")
        for arm in c.ARMS:
            need(snapshot()==before,"Source, executable or model changed")
            launch(args,http,doc,arm)
            need(snapshot()==before,"Source, executable or model changed")
    doc["result"]=v.evaluate(doc)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=c.MODES)
    p.add_argument("alias",choices=c.MODELS)
    p.add_argument("profile",choices=c.SETS)
    p.add_argument("--repo",required=True,type=Path)
    p.add_argument("--binary",required=True,type=Path)
    p.add_argument("--server-sha",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--capture-only",action="store_true",help="Return success for measured rejections, but not invalid captures")
    args=p.parse_args()
    need(sys.platform=="linux" and sys.version_info>=(3,11) and args.out.parent.is_dir() and not args.out.exists(),
         "Use Linux Python 3.11+ and a fresh output file")
    args.repo=args.repo.resolve(strict=True)
    args.binary=args.binary.resolve(strict=True)
    doc={}
    with args.out.open("xb") as f:
        try:
            run(args,doc)
        except Exception as error:
            doc["invalid"]=str(error)
            raise
        finally:
            f.write((json.dumps(doc,allow_nan=False,separators=(",",":"))+"\n").encode())
    result=v.check(args.out,args.server_sha,args.repo)
    print("PASS" if result["passed"] else "REJECT",args.out.name,c.sha(args.out.read_bytes()),
          json.dumps(result,sort_keys=True),flush=True)
    if not args.capture_only and not result["passed"]:sys.exit(1)


if __name__=="__main__":
    main()
