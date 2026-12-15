"""Alternate resident default and grouped AVX-512 workers, only one graph at a time."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import derive

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run as r
from run import eq,need

ARMS=("plain","wide")
DRIVERS=("build.sh","derive.py","../probe.cpp","../run.py","../source.sha256","../static.sha256")
TOTAL=(r.STEPS+1)*r.ROW


def build(work):
    binary=r.hashes(work/"binary.sha256")
    for name in ("direct","direct.cpp","kvwide.cpp"):
        need(binary[name]==r.digest(work/name),"Changed program or kernel")
    return dict(binary=binary,drivers=r.hashes(work/"drivers.sha256"),controller=r.digest(HERE/"control.py"))


def validate_build(info):
    exe=info["binary"]["direct"]
    need(r.valid_hash(exe),"Missing executable identity")
    eq(info,dict(binary={"direct":exe,"direct.cpp":r.sha(derive.make()),"kvwide.cpp":r.WRAPPER},
                 drivers={n:r.digest(HERE/n) for n in DRIVERS},controller=r.digest(HERE/"control.py")),
       "Direct scheduler build changed")


def settings(name,check,prefix):
    cfg=r.settings(name,prefix,check)
    cfg["env"]={key:r.environment(key) for key in ARMS}
    if not check:
        for env in cfg["env"].values():
            del env["LLMCPU_TRACE"]
    cfg["clock"]="CLOCK_MONOTONIC_RAW"
    cfg["pair"]="default/grouped-512"
    return cfg


def compare(plan,primary):
    need(primary["settings"]["check"] is True and primary["settings"]["model"]==plan["model"],
         "Need matching full primary proof")
    need(set(plan["lengths"])<=set(primary["settings"]["lengths"]),"Length not in primary proof")
    return r.verify(primary)


def signals(cfg):
    for n in cfg["lengths"]:
        for command in ("P","W","D"):
            for a in (0,1):
                yield n,command,a,-1,a
        if not cfg["check"]:
            for pair,first in enumerate(r.FIRST):
                for place in (0,1):
                    yield n,"T",first^place,pair,place
        for a in (1,0):
            yield n,"E",a,-2,1-a


def check_header(cfg,headers,ids):
    tokens=ids[:max(cfg["lengths"])]
    for key in ARMS:
        eq(headers[key],dict(phase=key,heads=cfg["heads"],kv_heads=8,layers=cfg["layers"],tokens=tokens),
           key+" tokenization, source or geometry")
    need(len(headers)==2,"Unexpected worker process")


def check_record(cfg,reference,point,row,prior):
    n,command,mode,pair,place=point
    top,scores=reference[n]
    if command=="P":
        eq(row,dict(prefix=n,seed=top[0],score=scores[0]),"Prompt changed")
        return prior
    if command=="D":
        j=cfg["lengths"].index(n)
        base=cfg["lengths"][j-1]//256*256 if j else 0
        eq(row,dict(prefix=n,base=base,scores=scores),"FP32 scores differ from primary")
        return prior
    fields="prefix pair place mode top hits wall_ns cpu_ns usage window"
    timed=command=="T"
    need(set(row)==set((fields+(" host parked_ticks" if timed else "")).split()),"Wrong dispatch fields")
    eq([row[k] for k in ("prefix","pair","place","mode","top")],[n,pair,place,mode,top],
       "Dispatch order or selected token mismatch")
    if timed:
        expect=[]
    else:
        factor=cfg["layers"]*(cfg["heads"]//2) if mode else 0
        expect=[[0,0,(n+j+1)*factor,(n+j+1)*factor] for j in range(r.STEPS)]
    eq(row["hits"],expect,"Unverified attention coverage")
    for key in ("wall_ns","cpu_ns"):
        times=row[key]
        need(type(times) is list and len(times)==(r.STEPS if timed else 0) and
             all(type(v) is int and v>0 for v in times),"Trial clocks")
    usage=row["usage"]
    need(len(usage)==4 and all(type(v) is int and v>=0 for v in usage) and (timed or not any(usage)),
         "Usage counters")
    if not timed:
        eq(row["window"],[0,0],"Audit was timed")
        return prior
    left,right=row["host"]
    begin,end=row["window"]
    need(all(type(n) is int for n in (left,right,begin,end)) and
         prior<=left<=begin<end<=right and sum(row["wall_ns"])<=end-begin,
         "Overlapping default/candidate windows or inconsistent wall clock")
    need(type(row["parked_ticks"]) is int and 0<=row["parked_ticks"]<=1,
         "Other process did not remain idle")
    return right


def summarize(cfg,records):
    if cfg["check"]:
        return dict(fp32_per_arm=len(cfg["lengths"])*(1+r.STEPS)*r.WIDTH)
    measured=[row for row in records if "host" in row]
    result={}
    for n in cfg["lengths"]:
        rows=[row for row in measured if row["prefix"]==n]
        stats={}
        for metric in ("wall_ns","cpu_ns"):
            values=r.metrics(rows,n,metric)
            values["default_ms"]=values.pop("old_ms")
            values["default_first"]=values.pop("old_first")
            stats[metric]=values
        stats["parked_ticks"]=sum(row["parked_ticks"] for row in rows)
        result[str(n)]=stats
    return result


def verify(doc,parent_raw,proof_raw=None):
    need(set(doc)==set("settings build headers events records summary primary_sha256 proof_sha256".split()),
         "Unexpected report fields")
    cfg=doc["settings"]
    eq(cfg,settings(cfg["model"],cfg["check"],cfg["prefix"]),"Unexpected direct configuration")
    validate_build(doc["build"])
    need(doc["primary_sha256"]==r.sha(parent_raw),"Wrong primary score capture")
    ids,reference=compare(cfg,r.read(parent_raw))
    check_header(cfg,doc["headers"],ids)
    need(set(doc["events"])==set(ARMS),"Missing process logs")
    if cfg["check"]:
        need(proof_raw is None and doc["proof_sha256"] is None,"Unexpected proof input")
        for arm,events in doc["events"].items():
            need(all(isinstance(s,str) and s.startswith("llmcpu ") for s in events) and
                 events.count(r.GROUP)==int(arm=="wide") and r.MODELS[cfg["model"]][-1] in events,
                 "Missing grouped or mapped CPU evidence")
    else:
        need(proof_raw and doc["proof_sha256"]==r.sha(proof_raw),"Missing direct check")
        proof=r.read(proof_raw)
        eq(proof["settings"],settings(cfg["model"],True,cfg["prefix"]),"Direct control changed")
        eq(proof["build"],doc["build"],"Different direct build")
        verify(proof,parent_raw)
        eq(doc["events"],dict(plain=[],wide=[]),"Unexpected timed trace")
    stop=0
    for point,row in zip(signals(cfg),doc["records"],strict=True):
        stop=check_record(cfg,reference,point,row,stop)
    eq(doc["summary"],summarize(cfg,doc["records"]),"Changed ratios or measurements")


class Child:
    def __init__(self,stack,exe,model,cfg,arm,fd):
        self.log=stack.enter_context(tempfile.TemporaryFile())
        command=[exe,model,cfg["model"],arm,"check" if cfg["check"] else "time",str(fd),str(cfg["prefix"])]
        self.process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
            env=dict(PATH=os.environ["PATH"],LC_ALL="C",**cfg["env"][arm]),pass_fds=(fd,))
        stack.callback(self.close)
        data=r.text()
        self.header=self.ask(struct.pack("<I",len(data))+data)

    def close(self):
        proc=self.process
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        proc.stdin.close()
        proc.stdout.close()

    def ask(self,command):
        proc=self.process
        try:
            proc.stdin.write(command)
            proc.stdin.flush()
            if command==b"Q":
                proc.stdin.close()
                need(not proc.stdout.read() and proc.wait()==0,"Unexpected process exit")
                return [line for line in self.messages().splitlines() if line.startswith("llmcpu ")]
            data=proc.stdout.readline()
            need(data,"No worker acknowledgement")
            return r.read(data)
        except (ValueError,OSError):
            print(self.messages()[-2400:],file=sys.stderr)
            raise

    def messages(self):
        self.log.seek(0)
        return self.log.read().decode(errors="replace")

    def ticks(self):
        # Linux /proc stat fields 14 and 15 count user and system CPU time in ticks.
        data=Path("/proc",str(self.process.pid),"stat").read_text().rsplit(") ",1)[1].split()
        return int(data[11])+int(data[12])


def capture(args):
    check=args.action=="check"
    need(args.target in r.MODELS and args.work and args.out and args.out.parent.is_dir() and
         not args.out.exists() and not args.out.is_symlink(),"Use alias, --work and a new --out")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Select CPUs 0,2,4")
    need(check==(args.proof is None),"Timing requires the direct --proof")
    work=args.work.resolve(strict=True)
    parent_raw=args.primary.read_bytes()
    parent=r.read(parent_raw)
    proof_raw=args.proof.read_bytes() if args.proof else None
    proof=r.read(proof_raw) if proof_raw else None
    prefix=args.prefix or (parent if check else proof)["settings"]["prefix"]
    cfg=settings(args.target,check,prefix)
    ids,reference=compare(cfg,parent)
    linked=build(work)
    validate_build(linked)
    if proof is not None:
        eq(proof["settings"],settings(args.target,True,prefix),"Ineligible direct proof")
        eq(proof["build"],linked,"Wrong proof binary")
        verify(proof,parent_raw)
    filename,size,expected,*_=r.MODELS[args.target]
    gguf=(Path("models")/args.target/filename).resolve(strict=True)
    exe=work/"direct"
    paths=[exe,gguf,args.primary]+([args.proof] if args.proof else [])
    before=[r.identity(path) for path in paths]
    need(gguf.stat().st_size==size and r.digest(gguf)==expected,"Unexpected model file")
    records=[]
    with ExitStack() as stack:
        fd=os.memfd_create("kv-direct-reference")
        stack.callback(os.close,fd)
        children=[Child(stack,exe,gguf,cfg,arm,fd) for arm in ARMS]
        headers={arm:child.header for arm,child in zip(ARMS,children)}
        check_header(cfg,headers,ids)
        stop=0
        for point in signals(cfg):
            n,command,mode,pair,place=point
            active,parked=children[mode],children[1-mode]
            if command=="T":
                ticks=parked.ticks()
                start=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                row=active.ask(b"T")
                finish=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
                row.update(host=[start,finish],parked_ticks=parked.ticks()-ticks)
            else:
                row=active.ask(command.encode())
            stop=check_record(cfg,reference,point,row,stop)
            records.append(row)
            if command=="W" and mode==0:
                need(os.fstat(fd).st_size==TOTAL,"Missing exact default score bytes")
            if command=="D" and mode==1:
                print("Verified both resident processes at",n,"tokens",flush=True)
            if command=="T" and place==1:
                print(n,"pair",pair+1,"complete",flush=True)
        events={arm:child.ask(b"Q") for arm,child in zip(ARMS,children)}
    need(before==[r.identity(path) for path in paths] and linked==build(work),"Inputs changed")
    doc=dict(settings=cfg,build=linked,headers=headers,events=events,records=records,
             summary=summarize(cfg,records),primary_sha256=r.sha(parent_raw),
             proof_sha256=r.sha(proof_raw) if proof_raw else None)
    verify(doc,parent_raw,proof_raw)
    with args.out.open("x") as f:
        json.dump(doc,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    return doc


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit"))
    cli.add_argument("target")
    cli.add_argument("--primary",type=Path,required=True,help="Original three-process check report")
    cli.add_argument("--proof",type=Path,help="This direct driver's check report")
    cli.add_argument("--work",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--prefix",type=int,choices=r.LENGTHS)
    args=cli.parse_args()
    if args.action=="audit":
        doc=r.read(Path(args.target).read_bytes())
        verify(doc,args.primary.read_bytes(),args.proof.read_bytes() if args.proof else None)
    else:
        doc=capture(args)
    if doc["settings"]["check"]:
        print("PASS",doc["summary"]["fp32_per_arm"],"FP32 values per process vs primary")
    else:
        for n,summary in doc["summary"].items():
            for key in ("wall_ns","cpu_ns"):
                s=summary[key]
                print(f"{n} {key} default {s['default_ms']:.3f} to wide {s['wide_ms']:.3f} ms "
                      f"paired {s['paired']:.4f}x {s['wins']}/8 MAD {s['mad']:.4f} "
                      f"default first {s['default_first']:.4f}x wide first {s['wide_first']:.4f}x")
        print("PASS serial process windows with exact scores and coverage")


if __name__=="__main__":
    try:
        main()
    except (ValueError,IndexError,OSError,KeyError,TypeError,RuntimeError) as error:
        raise SystemExit("DECLINED direct comparison. "+str(error)) from error
