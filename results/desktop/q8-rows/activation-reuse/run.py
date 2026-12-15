"""Paired mapped Q8_0 decode experiment. Use trace before time on each GGUF."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
QWEN = "qwen3-0.6b"
OSS = "gpt-oss-20b"
MODELS = {
    QWEN: ("Qwen3-0.6B-Q8_0.gguf",639446688,
           "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",151936),
    OSS: ("gpt-oss-20b-MXFP4.gguf",12109566624,
          "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901",201088),
}
SHAPES = {
    QWEN: ((32,151936,1),(32,2048,28),(32,1024,56),(64,1024,28),(32,3072,56),(96,1024,28)),
    OSS: ((90,201088,1),(90,4096,24),(128,2880,24),(90,512,48)),
}
NAMES = ("current","reuse","head512","both")
MARKER = "llmcpu Q8_0 singleton audited AVX-512 VNNI"
FILES = "source.sha256 q8single.hpp model.cpp guard.cpp build.sh guard.sh run.py".split()
LIBS = "libllama.a libggml-cpu.a libggml.a libggml-base.a".split()
BINS = ("guard","trace","time")
OFF = ("STOCK=1 NO_PAIRS=1 NO_GROUPS=1 NO_OFFSETS=1 NO_SGEMM=1 AVX512=0 AVX512=256 "
       "VNNI=0 STREAM_ROWS=0 Q8_ONE_GRAIN=0 Q8_ONE_GRAIN=bad").split()


def need(value,msg):
    if not value:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(f):
    h=sha256()
    for chunk in iter(lambda:f.read(1<<20),b""):
        h.update(chunk)
    return h.hexdigest()


def stamp(path):
    info=path.stat()
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


def valid(h):
    return isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h)


def unique(pairs):
    obj=dict(pairs)
    need(len(obj)==len(pairs),"Repeated key")
    return obj


def read(path):
    return json.loads(path.read_text(),object_pairs_hook=unique)


def hashes(path,root):
    result={}
    for line in path.read_text().splitlines():
        h,name=line.split("  ",1)
        p=root/name
        need(valid(h) and p.name not in result and digest(p)==h,"Build input changed "+name)
        result[p.name]=h
    return result


def expected_guards():
    lines={"normal.log":"PASS q8-single enabled=1 scores=233696 declines=180 replacements=16\n"}
    lines.update({name+".log":"PASS q8-single enabled=0 scores=0 declines=1 replacements=0\n" for name in OFF})
    return lines


def build(work):
    hashes(HERE/"source.sha256",Path.cwd())
    info=dict(sources=hashes(work/"driver.sha256",Path.cwd()),
              archives=hashes(work/"static.sha256",Path.cwd()),
              binaries=hashes(work/"binaries.sha256",work),
              guards=hashes(work/"guards.sha256",work))
    check_build(info)
    return info


def check_build(info):
    need(info["sources"]=={name:digest(HERE/name) for name in FILES},"Different probe source")
    for k,names in (("binaries",BINS),("archives",LIBS)):
        values=info[k]
        need(set(values)==set(names) and all(valid(x) for x in values.values()) and
             len(set(values.values()))==len(values),"Wrong "+k)
    need(info["guards"]=={name:sha256(line.encode()).hexdigest() for name,line in expected_guards().items()},
         "Guard count or disabled control changed")


def geometry(model,arm):
    """Expected per-step totals from the registered model's projected row dimensions."""
    tickets=packs=kernels=0
    for k,m,count in SHAPES[model]:
        grain=512 if arm&2 and m==MODELS[model][3] else 128
        shared=m>=6*grain
        jobs=3*((m+3*grain-1)//(3*grain)) if shared else 3
        tickets+=count*jobs
        packs+=count*(3 if (arm&1 and shared) else jobs)
        kernels+=count*(m//8 if shared else sum(((m//4*(j+1)//3)-(m//4*j//3))//2 for j in range(3)))
    return [tickets,packs,kernels]


def schedule(rounds):
    yield -2,0
    for arm in range(4):
        yield -1,arm
    for r in range(rounds):
        for pos in (0,1,3,2):
            yield r,(r+pos)%4


def settings(model,trace,steps,rounds):
    need(model in MODELS and type(trace) is bool and type(steps) is int and 1<=steps<=64 and
         type(rounds) is int and (rounds==0 if trace else 4<=rounds<=64 and rounds%4==0),"Trial setup")
    env={"LLMCPU_STOCK":"0","LLMCPU_AVX512":"512"}
    if trace:
        env["LLMCPU_TRACE"]="1"
    return dict(model=model,model_sha256=MODELS[model][2],width=MODELS[model][3],
                trace=trace,steps=steps,rounds=rounds,env=env,cpus=[0,2,4],threads=3,poll=0,
                context=512,batch=64,mapped=True,repack=False,gpu_layers=0,arms=list(NAMES))


def compare(rows,rounds):
    if not rounds:
        return {}
    totals={}
    for r in rows:
        if r["round"]>=0:
            totals[r["round"],r["arm"]]=[sum(r[k]) for k in ("wall_ns","cpu_ns")]
    result={}
    for name,a,b in (("reuse/current",0,1),("head512/current",0,2),("both/current",0,3),
                     ("both/reuse",1,3),("both/head512",2,3)):
        wall=[totals[r,a][0]/totals[r,b][0] for r in range(rounds)]
        a_first=[(0,1,3,2).index((a-r)%4)<(0,1,3,2).index((b-r)%4) for r in range(rounds)]
        result[name]=dict(paired=median(wall),wins=sum(x>1 for x in wall),
                          cpu=median(totals[r,a][1]/totals[r,b][1] for r in range(rounds)),
                          prior_first=median(x for x,f in zip(wall,a_first) if f),
                          candidate_first=median(x for x,f in zip(wall,a_first) if not f))
    return result


def validate(doc,proof=None):
    cfg=doc["settings"]
    model,trace,steps,rounds=(cfg[k] for k in ("model","trace","steps","rounds"))
    need(cfg==settings(model,trace,steps,rounds),"Settings")
    check_build(doc["build"])
    head=doc["input"]
    width=cfg["width"]
    need(head["trace"] is trace and head["width"]==width and len(head["prefix"])==8 and
         all(type(x) is int and 0<=x<width for x in head["prefix"]),"Model or input")
    rows=doc["records"]
    order=list(schedule(rounds))
    need(len(rows)==len(order),"Record count")
    markers=[]
    for (rnd,arm),r in zip(order,rows):
        need((r["round"],r["arm"])==(rnd,arm),"Order")
        need(sorted(r["workers"])==cfg["cpus"] and r["workers"]==rows[0]["workers"],"Placement")
        need(len(r["top"])==len(r["scores"])==steps+1 and
             all(type(x) is int and 0<=x<width for x in r["top"]) and
             all(valid(h) for h in r["scores"]) and
             all(r[k]==rows[0][k] for k in ("top","scores")),"Score change")
        for key in ("wall_ns","cpu_ns"):
            need(len(r[key])==(steps if rnd>=0 else 0) and all(type(x) is int and x>0 for x in r[key]),"Clock")
        shape=geometry(model,arm)
        need(r["trace"]==([shape]*steps if trace else []),"Physical pack or row geometry")
        if trace:
            t,p,k=shape
            markers.append(f"{MARKER} arm={arm} steps={steps} packs={p} tickets={t} kernels={k}")
    events=doc["events"]
    need([e for e in events if e.startswith(MARKER)]==markers,"Missing physical marker")
    if trace:
        need({"llmcpu Q8_0 GEMV queue grain 128","llmcpu Q8_0 GEMV AVX-512 VNNI"}<=set(events),
             "Missing production GEMV")
        need(doc["proof_sha256"] is None,"Wrong proof")
    else:
        need(not events and proof and digest(proof)==doc["proof_sha256"],"Timing needs its own trace proof")
        other=read(proof)
        need(other["settings"]["trace"] is True,"Wrong proof type")
        validate(other)
        count=other["settings"]["steps"]+1
        need(other["settings"]["model"]==model and other["build"]==doc["build"] and
             other["input"]["prefix"]==head["prefix"] and count<=steps+1 and
             all(other["records"][0][k]==rows[0][k][:count] for k in ("top","scores")),"Trace/timing mismatch")
    need(doc["summary"]==compare(rows,rounds),"Summary")
    return doc


def collect(a):
    trace=a.action=="trace"
    need(a.work and a.out and not a.out.exists() and a.out.parent.is_dir(),"Choose fresh output")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    steps=a.steps if a.steps is not None else (2 if trace else 8)
    rounds=a.rounds if a.rounds is not None else (0 if trace else 4)
    cfg=settings(a.target,trace,steps,rounds)
    info=build(a.work)
    if not trace:
        need(a.proof,"Time requires --proof TRACE.json")
        old=validate(read(a.proof))
        need(old["settings"]["trace"] and old["settings"]["model"]==a.target and
             old["settings"]["steps"]<=steps and old["build"]==info,"Wrong trace model, build or length")
    name,size,h,_=MODELS[a.target]
    model=Path("models")/a.target/name
    binary=a.work/a.action
    files=(model,binary)
    initial=[stamp(p) for p in files]
    need(model.stat().st_size==size and digest(model)==h,"Wrong GGUF")
    cmd=[binary.resolve(),model.resolve(),"oss" if a.target==OSS else "qwen",str(steps),str(rounds)]
    proc=subprocess.run(cmd,capture_output=True,env=dict(PATH=os.environ["PATH"],LC_ALL="C",**cfg["env"]))
    log=proc.stderr.decode(errors="replace")
    if proc.returncode:
        print(log[-3400:],file=sys.stderr)
        raise RuntimeError(f"Probe exited {proc.returncode}")
    need(initial==[stamp(p) for p in files] and info==build(a.work),"Files changed")
    data=[json.loads(line,object_pairs_hook=unique) for line in proc.stdout.splitlines()]
    doc=dict(settings=cfg,build=info,input=data[0],records=data[1:],
             proof_sha256=None if trace else digest(a.proof),
             events=[x for x in log.splitlines() if x.startswith("llmcpu ")],
             summary=compare(data[1:],rounds))
    validate(doc,a.proof)
    with a.out.open("x") as out:
        json.dump(doc,out,indent=2,allow_nan=False)
        out.write("\n")
    return doc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("trace","time","audit"))
    p.add_argument("target")
    p.add_argument("--steps",type=int)
    p.add_argument("--rounds",type=int)
    p.add_argument("--work",type=Path)
    p.add_argument("--proof",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    doc=validate(read(Path(a.target)),a.proof) if a.action=="audit" else collect(a)
    cfg=doc["settings"]
    if cfg["trace"]:
        for arm,name in enumerate(NAMES):
            print(name,"tickets, packs, eight-row calls",geometry(cfg["model"],arm))
    for name,result in doc["summary"].items():
        print(name,f"wall {result['paired']:.4f}x wins {result['wins']}/{cfg['rounds']} "
                   f"cpu {result['cpu']:.4f}x prior-first {result['prior_first']:.4f}x "
                   f"candidate-first {result['candidate_first']:.4f}x")
    total=(len(doc["records"])-1)*(cfg["steps"]+1)*cfg["width"]
    print("PASS",cfg["model"],"comparisons",total,"FP32 values")


if __name__=="__main__":
    main()
