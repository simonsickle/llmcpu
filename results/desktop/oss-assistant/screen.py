"""Record assistant proposals one committed ID at a time, then score offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import capture
from capture import require

SMOL="smollm2-135m-q4-0"
SMOL_SHA="bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03"
PILOT_SHA="e9cbce7ddf08d25a46cead4c847d42473ba587c8de191e6ebabdfbe38569f3b7"
PILOT="results/desktop/mxfp4-mapped/raw/oss49-time-32-v3.json"
# Freeze before scoring evaluation rows. Intentional always-on and confidence-gated controls.
POLICIES={"one-gap3":(1,3.0,1),"one-all":(1,0.0,1),"three-gap3":(3,3.0,3),"three-all":(3,0.0,3)}


def rows(data):
    doc=json.loads(data)
    if sha256(data).hexdigest()==PILOT_SHA:
        require(doc["meta"]["sha256"]["model"]==capture.SHA,"Pilot model")
        r=doc["rounds"][0]["mapped"]["requests"][0]
        return [dict(key="pilot",role="dev",prompt=doc["prompt"],output=r["ids"],timing=r)]
    capture.verify(doc)
    return doc["requests"]


def screen(a,data):
    sys.path.insert(0,str(a.repo.resolve()/"scripts"))
    import local
    import weight_cache
    prompts=rows(data)
    exe=a.exe.resolve(strict=True)
    smol=local.resolve_model(SMOL)
    vocab=local.resolve_model(capture.TARGET)
    before=[weight_cache.identity(p) for p in (exe,smol,vocab)]
    require(before[2]["bytes"]==capture.SIZE and weight_cache.sha256(vocab)==capture.SHA,"Wrong tokenizer file")
    require(before[1]["bytes"]==91_893_088 and weight_cache.sha256(smol)==SMOL_SHA,"Wrong draft model")
    require(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    log=dict(control_sha256=sha256(data).hexdigest(),exe_sha256=weight_cache.sha256(exe),
             target_sha256=capture.SHA,draft_sha256=SMOL_SHA,workers=[0,2,4],runs=[])
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    env.update(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_AVX512="1")
    with tempfile.TemporaryFile(mode="w+t") as stderr:
        with subprocess.Popen([exe,smol,vocab],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                              stderr=stderr,text=True,env=env,bufsize=1) as p:
            def reply(line=None):
                if line is not None:
                    p.stdin.write(line+"\n")
                    p.stdin.flush()
                result=p.stdout.readline()
                if not result:
                    stderr.seek(0)
                    raise RuntimeError(stderr.read()[-3000:])
                return json.loads(result)
            try:
                log.update(reply())
                for row in prompts:
                    prompt=row["prompt"]
                    # Strict half-duplex protocol. The child sees exactly one new committed
                    # token before each reply, even at positions a policy would skip.
                    start=time.monotonic_ns()
                    ack=reply("P "+str(len(prompt))+" "+" ".join(map(str,prompt)))
                    require(ack["prompt"]==len(prompt),"Bad prompt acknowledgement")
                    record=dict(key=row["key"],reset_us=ack["us"],steps=[])
                    for t in row["output"][:-1]:
                        call=reply("N "+str(t))
                        require(call["id"]==t,"Lost synchronization")
                        record["steps"].append(call)
                    record["wall_us"]=(time.monotonic_ns()-start)//1000
                    log["runs"].append(record)
                    print(row["key"],len(record["steps"]),"anchors",record["wall_us"],"us",flush=True)
                log.update(reply("Q"))
                p.stdin.close()
                require(not p.stdout.read() and p.wait(timeout=20)==0,"Extra output or draft failure")
            finally:
                if p.poll() is None:
                    p.kill()
        stderr.seek(0)
        log["markers"]=sorted(set(s.strip() for s in stderr if s.startswith("llmcpu ")))
    require(before==[weight_cache.identity(p) for p in (exe,smol,vocab)],"Exe or weights changed")
    return log


def validate(data,log):
    require(log["control_sha256"]==sha256(data).hexdigest() and
            log["target_sha256"]==capture.SHA and log["draft_sha256"]==SMOL_SHA and
            log["workers"]==[0,2,4],"Provenance")
    require(log["setup_us"]>0 and log["peak_kib"]>0,"Missing startup metrics")
    require("llmcpu Q4_0 raw rows AVX-512 VNNI" in log["markers"],"Missing mapped Q4_0 marker")
    for r,rec in zip(rows(data),log["runs"],strict=True):
        require(r["key"]==rec["key"] and rec["reset_us"]>=0 and rec["wall_us"]>0,"Unexpected request")
        require([a["id"] for a in rec["steps"]]==r["output"][:-1],"Target sequence mismatch")
        past=0
        for step in rec["steps"]:
            require(step["old"]==past and 0<=step["keep"]<=min(step["old"],step["base"]),"KV mismatch")
            require(len(step["roll"])<=3,"Length overflow")
            last=0
            if step["roll"]:
                require(1<=step["base"]-step["keep"]<=256 and step["base"]<=1022,"KV bound")
                past=step["base"]
            for k in step["roll"]:
                require(0<=k["token"]<49152 and math.isfinite(k["gap"]) and k["gap"]>=0,"Draft error")
                require(len(k["proposal"])<=4 and all(type(t) is int and 0<=t<201088
                        for t in k["proposal"]),"Proposal IDs")
                require(last<k["us"]<=step["us"],"Invalid time")
                last=k["us"]


def select(step,remaining,policy):
    k,gap,cap=POLICIES[policy]
    tokens=[]
    for r in step["roll"][:k]:
        if r["gap"]<gap:
            break
        if r["proposal"]:
            tokens=r["proposal"][:min(cap,remaining-1)]  # reserve one verified target token
    return tokens


def accepted(proposal,actual):
    n=0
    for a,b in zip(proposal,actual):
        if a!=b:
            break
        n+=1
    return n


def score(target,steps,policy):
    anchor=0
    events=[]
    while anchor<len(target)-1:
        remaining=len(target)-1-anchor
        proposal=select(steps[anchor],remaining,policy)
        matches=accepted(proposal,target[anchor+1:])
        require(matches<=len(proposal)<remaining,"Invalid bonus reservation")
        events.append(dict(index=anchor,proposal=proposal,match=matches))
        anchor+=1+matches
    require(anchor==len(target)-1,"Overrun")
    return events


def summary(data,log,role,policy):
    batches=Counter()
    hits=offers=anchors=0
    control_us=assistant_us=0
    for r,rec in zip(rows(data),log["runs"],strict=True):
        if role!="all" and r["role"]!=role:
            continue
        anchors+=len(rec["steps"])
        control_us+=r["timing"]["predicted_ms"]*1000
        assistant_us+=rec["reset_us"]
        # Teacher-forced cost proxy. Charge all positions including gaps and skipped hits.
        # For one candidate count the elapsed time through just the first prediction.
        for step in rec["steps"]:
            assistant_us+=step["roll"][0]["us"] if POLICIES[policy][0]==1 and step["roll"] else step["us"]
        for e in score(r["output"],rec["steps"],policy):
            hits+=e["match"]
            offers+=len(e["proposal"])
            batches[1+len(e["proposal"])]+=1
    require(anchors==sum(batches.values())+hits and offers+sum(batches.values())==sum(b*c for b,c in batches.items()),
            "Target call accounting")
    t1=control_us/anchors
    result=dict(anchors=anchors,batches=dict(sorted(batches.items())),hits=hits,offers=offers,
                control_us=round(control_us),assistant_us=assistant_us,
                break_even_extra_per_offer=(hits-assistant_us/t1)/offers if offers else None)
    return result


def tables(data,log):
    validate(data,log)
    print("Markers",log["markers"])
    roles=["dev","prose","code","all"] if len(log["runs"])==6 else ["dev"]
    for role in roles:
        for policy in POLICIES:
            print(role,policy,json.dumps(summary(data,log,role,policy),separators=(",",":")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--exe",type=Path,default=Path("build/oss50-proposal/draft"))
    p.add_argument("--control",type=Path,default=Path(PILOT))
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--audit",type=Path)
    a=p.parse_args()
    data=a.control.read_bytes()
    if a.audit:
        log=json.loads(a.audit.read_bytes())
    else:
        require(not a.out.exists() and a.out.parent.is_dir(),"Provide a fresh output path")
        log=screen(a,data)
        with a.out.open("x") as f:
            json.dump(log,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    tables(data,log)
