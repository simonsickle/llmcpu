"""Three-worker raw panel preparation study with alternating within-process order."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess

D=Path(__file__).resolve().parent
MARKS=sorted(["llmcpu MXFP4 AVX-VNNI","llmcpu MXFP4 rows AVX-512 VNNI",
              *(f"llmcpu MXFP4 raw panel AVX-512 VNNI slots={i} rows=64" for i in (1,4))])
STEPS=(4,8,12,16,24,32,48,64,96,128)
ROUNDS=(2,4,6,8,12,16,24)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def measurements(item,steps,reverse):
    require(item["reverse"]==reverse and sorted(item["trace"])==MARKS,"dispatch or order")
    require(len(item["pairs"])==steps,"steps")
    base=[]
    panel=[]
    by_first=[[],[]]
    for i,row in enumerate(item["pairs"]):
        t,first,x,y,n=row
        require(all(type(v) is int for v in row) and t==i and first==(t+reverse)%2,"pair order")
        require(x>0 and y>0 and n==72*2880*4,"duration or coverage")
        base.append(x)
        panel.append(y)
        by_first[first].append(x/y)
    ratios=[*by_first[0],*by_first[1]]
    return dict(mapped_ms=median(base)*1e-6,panel_ms=median(panel)*1e-6,
                ratio=median(ratios),aggregate=sum(base)/sum(panel),
                mapped_first=median(by_first[0]),panel_first=median(by_first[1]),
                wins=sum(r>1 for r in ratios))

def analyze(doc):
    require(doc["cpus"]==[0,2,4] and doc["steps"] in STEPS and doc["rounds"] in ROUNDS
            and len(doc["trials"])==doc["rounds"] and len(doc["binary"])==64,"configuration")
    values=[measurements(item,doc["steps"],i%2) for i,item in enumerate(doc["trials"])]
    result={k:median(x[k] for x in values) for k in values[0] if k!="wins"}
    result["mad"]=median(abs(x["ratio"]-result["ratio"]) for x in values)
    result["positive_launches"]=sum(x["ratio"]>1 for x in values)
    result["positive_pairs"]=sum(x["wins"] for x in values)
    return result

def launch(exe,steps,reverse):
    env=dict(PATH=os.environ["PATH"],LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_MX_PANEL="1")
    p=subprocess.run([exe,str(steps),str(reverse)],env=env,text=True,capture_output=True,timeout=180)
    require(p.returncode==0,p.stderr[-1600:])
    item=dict(reverse=reverse,pairs=[list(map(int,row.split())) for row in p.stdout.splitlines()],
              trace=[s for s in p.stderr.splitlines() if s.startswith("llmcpu MXFP4")])
    print(reverse,measurements(item,steps,reverse),flush=True)
    return item

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--binary",type=Path,default=D/"flow")
    p.add_argument("--steps",type=int,choices=STEPS,default=12)
    p.add_argument("--rounds",type=int,choices=ROUNDS,default=8)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",type=Path)
    mode.add_argument("--audit",type=Path)
    args=p.parse_args()
    if args.audit:
        doc=json.loads(args.audit.read_bytes())
        require(doc["summary"]==analyze(doc),"summary mismatch")
    else:
        require(not args.out.exists(),"fresh output required")
        cpus=sorted(os.sched_getaffinity(0))
        require(cpus==[0,2,4],"use taskset -c 0,2,4")
        doc=dict(binary=digest(args.binary),cpus=cpus,steps=args.steps,rounds=args.rounds,trials=[])
        for i in range(args.rounds):
            doc["trials"].append(launch(args.binary,args.steps,i%2))
        require(doc["binary"]==digest(args.binary),"executable changed")
        doc["summary"]=analyze(doc)
        with args.out.open("x") as f:
            json.dump(doc,f,allow_nan=False,indent=2)
            f.write("\n")
    print(json.dumps(doc["summary"],indent=2))

if __name__=="__main__":main()
