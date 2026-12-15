"""Audit synthetic mapped expert passes. No model file or remote calls."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess

D=Path(__file__).resolve().parent
MARKS=sorted(["llmcpu MXFP4 AVX-VNNI","llmcpu MXFP4 rows AVX-512 VNNI",
              "llmcpu MXFP4 hot slots=2 min=4 matrices=72 bytes=634521600",
              "llmcpu MXFP4 hot convert AVX-512 VNNI rows=64",
              "llmcpu MXFP4 hot reuse AVX-512 VNNI rows=64"])

def require(ok,msg):
    if not ok: raise ValueError(msg)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def convert(item,steps,stable,reverse):
    require(item["stable"]==stable and item["reverse"]==reverse,"launch order")
    require(sorted(item["trace"])==MARKS,"unexpected dispatch markers")
    bind=item["bind_ns"]
    require(type(bind) is int and bind>0 and len(item["pairs"])==steps,"trial count")
    raw=[]
    hot=[]
    for i,row in enumerate(item["pairs"]):
        t,first,base,candidate,active,n=row
        require(all(type(v) is int for v in row) and t==i and first==(t+reverse)%2,"pair order")
        require(base>0 and candidate>0 and n==72*2880*4,"duration or output")
        require(active==(0 if t<3 else 144 if t<8 else stable*72),"scheduled hits")
        raw.append(base)
        hot.append(candidate)
    # Each launch includes binding plus conversion, on top of warmed raw graphs.
    total=[sum(raw[:i])/(sum(hot[:i])+bind) for i in range(1,steps+1)]
    recovery=next((i for i in range(4,steps+1) if min(total[i-1:])>=1),None)
    return dict(raw_ms=sum(raw)*1e-6,cache_ms=(sum(hot)+bind)*1e-6,
                total=total[-1],first8=total[7],admission_ms=(hot[3]-raw[3])*1e-6,
                steady=sum(raw[8:])/sum(hot[8:]),recovery=recovery)

def schedule(modes,rounds):
    if modes==[2]:
        return [(2,r%2) for r in range(rounds)]
    require(modes==[0,1,2],"unknown sensitivity case")
    return [(stable,r%2) for r in range(rounds) for stable in (modes if r%2==0 else modes[::-1])]

def analyze(doc):
    require(doc["cpus"]==[0,2,4] and doc["steps"] in (16,32,64,128,256) and
            doc["rounds"] in (2,4,6,8,12) and len(doc["binary"])==64,"configuration")
    groups={s:[] for s in doc["modes"]}
    order=schedule(doc["modes"],doc["rounds"])
    for item,(stable,reverse) in zip(doc["trials"],order,strict=True):
        groups[stable].append(convert(item,doc["steps"],stable,reverse))
    summary={}
    for stable,trials in groups.items():
        record={key:median(t[key] for t in trials) for key in trials[0] if key!="recovery"}
        for key in ("total","steady"):
            record[key+"_wins"]=sum(t[key]>1 for t in trials)
            record[key+"_raw_first"]=median(t[key] for t in trials[::2])
            record[key+"_cache_first"]=median(t[key] for t in trials[1::2])
        record["sustained_by_step"]=[t["recovery"] for t in trials]
        summary[str(stable)]=record
    return summary

def launch(exe,steps,stable,reverse):
    env=dict(PATH=os.environ["PATH"],LLMCPU_STOCK="0",LLMCPU_TRACE="1",
             LLMCPU_MX_CACHE="2",LLMCPU_MX_CACHE_MIN="4")
    p=subprocess.run([exe,str(steps),str(stable),str(reverse)],env=env,text=True,
                     capture_output=True,timeout=180)
    require(p.returncode==0,p.stderr[-1800:])
    rows=p.stdout.splitlines()
    item=dict(stable=stable,reverse=reverse,bind_ns=int(rows[0]),
              pairs=[list(map(int,r.split())) for r in rows[1:]],
              trace=[s for s in p.stderr.splitlines() if s.startswith("llmcpu MXFP4")])
    print(stable,reverse,convert(item,steps,stable,reverse),flush=True)
    return item

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,default=D/"flow")
    p.add_argument("--steps",type=int,choices=(16,32,64,128,256),default=32)
    p.add_argument("--rounds",type=int,choices=(2,4,6,8,12),default=4)
    p.add_argument("--drift",action="store_true",help="Also switch one or both hot IDs after eight steps")
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--audit",type=Path)
    args=p.parse_args()
    if args.audit:
        doc=json.loads(args.audit.read_bytes())
        require(doc["summary"]==analyze(doc),"summary mismatch")
    else:
        require(not args.out.exists(),"select a fresh output file")
        cpus=sorted(os.sched_getaffinity(0))
        require(cpus==[0,2,4],"use taskset -c 0,2,4")
        modes=[0,1,2] if args.drift else [2]
        doc=dict(binary=digest(args.binary),cpus=cpus,steps=args.steps,rounds=args.rounds,
                 modes=modes,trials=[])
        for stable,reverse in schedule(modes,args.rounds):
            doc["trials"].append(launch(args.binary,args.steps,stable,reverse))
        require(doc["binary"]==digest(args.binary),"executable changed")
        doc["summary"]=analyze(doc)
        with args.out.open("x") as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write("\n")
    print(json.dumps(doc["summary"],indent=2))

if __name__=="__main__":main()
