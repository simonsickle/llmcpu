"""Check grouped two-head attention, then time the two inner loops in a shared context."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STAFF=next(root/"results/desktop/document-alignment/staff.csv" for root in HERE.parents
           if (root/"results/desktop/document-alignment/staff.csv").is_file())
STAFF_SHA="b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
MODELS={
    "qwen3-0.6b":("Qwen3-0.6B-Q8_0.gguf",639446688,
                  "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",28,16,
                  "llmcpu Q8_0 GEMV AVX-512 VNNI"),
    "qwen3-4b":("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,
                "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597",36,32,
                "llmcpu Q4_K raw GEMV AVX-512 VNNI"),
}
PINS={"static.sha256":"bcb468e812f2b8994a621ed4712dcd577517fd317c4ad2fc7f16818e61a96b12",
      "source.sha256":"9dbd07bad161764d18b28d66ea9931db4a9f9b9984647af6416abb358f549cb2"}
WRAPPER="ddbe05c8b7794858e30ef648f4a1c3626a1d871d71085fa5b2ddba56389c59cc"
UPSTREAM="c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5"
REF_ENV=dict(LLMCPU_CHECK_ROW_MAJOR="1",LLMCPU_REPLAY_MASK="0x15",
             LLMCPU_REPLAY_BATCH_MASK="0x15",LLMCPU_REPLAY_STRICT="1")
STEPS=16
LENGTHS=(517,2048,3584)
FIRST=(0,1,1,0,1,0,0,1)
WIDTH=151936
ROW=WIDTH*4
GROUP="llmcpu grouped KV F16C"


def need(test,why):
    if not test:
        raise ValueError(why)


def sha(data):
    return sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        h=sha256()
        for chunk in iter(lambda:stream.read(1<<20),b""):
            h.update(chunk)
        return h.hexdigest()


def identity(path):
    s=path.stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def unique(entries):
    x=dict(entries)
    need(len(x)==len(entries),"Duplicate JSON field")
    return x


def read(raw):
    return json.loads(raw,object_pairs_hook=unique,parse_constant=lambda x:need(False,x))


def eq(a,b,label):
    def encode(x):
        return json.dumps(x,sort_keys=True,allow_nan=False,separators=(",",":"))
    need(encode(a)==encode(b),label)


def valid_hash(h):
    return isinstance(h,str) and bool(re.fullmatch("[a-f0-9]{64}",h))


def hashes(path):
    entries=[]
    for line in path.read_text().splitlines():
        h,name=line.split("  ",1)
        need(valid_hash(h),"Bad digest")
        entries.append((name,h))
    return unique(entries)


def text():
    need(digest(STAFF)==STAFF_SHA,"Fictional directory changed")
    table=STAFF.read_text(encoding="utf-8").splitlines()
    rows=[row.split(";") for row in table[1:]]
    lines=["Match every employee with the correct office in this directory.",table[0]]
    branches="East West Lake Harbor North South Valley River Hill Forest Market Park Airport Central".split()
    for b,branch in enumerate(branches):
        for i,row in enumerate(rows):
            values=[rows[(i+j*b)%len(rows)][j] for j in (1,2,3)]
            lines.append(";".join([row[0]+" "+branch,*values]))
    return ("\n".join(lines)+"\n").encode()


def build(work):
    drivers=hashes(work/"drivers.sha256")
    binary=hashes(work/"binary.sha256")
    for key in ("kvwide.cpp","kvbench"):
        need(digest(work/key)==binary[key],"Changed linked input "+key)
    return dict(drivers=drivers,binary=binary,launcher=digest(HERE/"run.py"),
                archives=hashes(HERE/"static.sha256"))


def validate_build(data):
    expected={name:digest(HERE/name) for name in ("probe.cpp","build.sh",*PINS)}
    need(all(expected[key]==value for key,value in PINS.items()),"Wrong static archive receipts")
    binary=data["binary"]
    need(valid_hash(binary["kvbench"]),"Bad executable")
    eq(data,dict(drivers=expected,binary=dict(**{"kvwide.cpp":WRAPPER},kvbench=binary["kvbench"]),
                 launcher=digest(HERE/"run.py"),archives=hashes(HERE/"static.sha256")),"Source or build mismatch")


def environment(phase):
    env=dict(LLMCPU_STOCK="0",LLMCPU_AVX512="512")
    if phase!="plain":
        env.update(LLMCPU_GROUPED_KV="1")
    if phase in ("wide","time"):
        env.update(LLMCPU_KV512="1")
    if phase!="time":
        env.update(LLMCPU_TRACE="1")
    return env


def settings(model,prefix,check):
    need(type(prefix) is int and prefix in (0,*LENGTHS) and type(check) is bool,"Wrong lengths or phase")
    _,_,gguf,layers,heads,_=MODELS[model]
    phases=("plain","old","wide") if check else ("time",)
    return dict(model=model,model_sha256=gguf,text_sha256=sha(text()),layers=layers,heads=heads,
                kv_heads=8,key_width=128,value_width=128,kv_type="f16",vocab=WIDTH,
                prefix=prefix,lengths=list(LENGTHS) if prefix==0 else [prefix],steps=STEPS,
                check=check,threads=3,mask="0x15",strict=True,poll=0,ctx=4096,batch=256,ubatch=256,
                gpu_layers=0,mapped=True,repack=False,first=[] if check else list(FIRST),
                env={phase:environment(phase) for phase in phases})


def schedule(phase):
    yield -1,0,0
    if phase in ("wide","time"):
        yield -1,1,1
    if phase=="time":
        for pair,first in enumerate(FIRST):
            for place in (0,1):
                yield pair,place,first^place
        yield -2,0,1
        yield -2,1,0


def validate_phase(cfg,phase,result,baseline=None):
    need(set(result)=={"header","rows","events"},"Phase fields")
    head=result["header"]
    ids=head["tokens"]
    need(type(ids) is list and len(ids)==max(cfg["lengths"]) and
         all(type(t) is int and 0<=t<WIDTH for t in ids),"Prompt IDs")
    eq(head,dict(phase=phase,heads=cfg["heads"],kv_heads=8,layers=cfg["layers"],tokens=ids),"Model metadata")
    events=result["events"]
    if phase=="time":
        need(events==[],"Unexpected instrumentation")
    else:
        need(type(events) is list and all(isinstance(s,str) and s.startswith("llmcpu ") for s in events),
             "Malformed event list")
        need(events.count(GROUP)==int(phase!="plain"),"Wrong grouped KV marker")
        need(MODELS[cfg["model"]][-1] in events,"Missing native mapped product")
    plan=list(schedule(phase))
    need(len(result["rows"])==(len(plan)+1)*len(cfg["lengths"]),"Incomplete replay")
    rows=iter(result["rows"])
    aggregate={}
    base=0
    factor=cfg["layers"]*(cfg["heads"]//2)
    for n in cfg["lengths"]:
        top=None
        for pair,place,mode in plan:
            r=next(rows)
            need(set(r)==set("prefix pair place mode top hits wall_ns cpu_ns usage".split()),"Trial fields")
            eq([r[k] for k in ("prefix","pair","place","mode")],[n,pair,place,mode],"Order or mode")
            if top is None:
                top=r["top"]
                need(type(top) is list and len(top)==STEPS+1 and all(type(v) is int and 0<=v<WIDTH for v in top),
                     "Invalid winners")
            eq(r["top"],top,"Token history changed")
            expected=[]
            if pair<0:
                for j in range(STEPS):
                    count=(n+j+1)*factor if phase!="plain" else 0
                    expected.append([0,0,count,count] if mode else [count,count,0,0])
            eq(r["hits"],expected,"Missing hits or counters enabled while timed")
            for k in ("wall_ns","cpu_ns"):
                t=r[k]
                need(type(t) is list and len(t)==(STEPS if pair>=0 else 0) and
                     all(type(v) is int and v>0 for v in t),"Invalid graph clocks")
            need(len(r["usage"])==4 and all(type(x) is int and x>=0 for x in r["usage"]) and
                 (pair>=0 or not any(r["usage"])),"Invalid process statistics")
        final=next(rows)
        eq(final,dict(prefix=n,base=base,scores=final["scores"]),"Unaligned prefill extension")
        base=n//256*256
        scores=final["scores"]
        need(len(scores)==STEPS+1 and all(valid_hash(h) for h in scores),"Missing score digests")
        aggregate[n]=(top,scores)
    if baseline is not None:
        eq((ids,aggregate),baseline,"Input, scores or selected tokens changed")
    return ids,aggregate


def metrics(rows,n,key):
    totals={(r["pair"],r["mode"]):sum(r[key]) for r in rows
            if r["prefix"]==n and r.get("pair",-1)>=0}
    a,b=([totals[i,mode] for i in range(len(FIRST))] for mode in (0,1))
    ratios=[x/y for x,y in zip(a,b)]
    mid=median(ratios)
    return dict(old_ms=median(a)/STEPS/1e6,wide_ms=median(b)/STEPS/1e6,paired=mid,
                mad=median(abs(x-mid) for x in ratios),wins=sum(x>1 for x in ratios),
                total=sum(a)/sum(b),old_first=median(r for r,f in zip(ratios,FIRST) if f==0),
                wide_first=median(r for r,f in zip(ratios,FIRST) if f==1),ratios=ratios)


def summary(doc):
    cfg=doc["settings"]
    if cfg["check"]:
        return dict(values_per_path=WIDTH*(STEPS+1)*len(cfg["lengths"]),
                    upstream_values=WIDTH*STEPS*len(cfg["lengths"]))
    return {str(n):{k:metrics(doc["phases"]["time"]["rows"],n,k) for k in ("wall_ns","cpu_ns")}
            for n in cfg["lengths"]}


def packet(ids):
    return struct.pack(f"<{len(ids)}i",*ids)


def replay_input(ids,n,top):
    return packet(ids[:n]+top[:-1])


def reference(n,ids,top,h):
    need(valid_hash(h),"Bad upstream digest")
    return dict(prefix=n,binary=UPSTREAM,env=REF_ENV,events=["llmcpu checker upstream b13171",
                "llmcpu checker repack disabled",f"llmcpu replay {n} {STEPS}"],
                input_sha256=sha(replay_input(ids,n,top)),stream_sha256=h,fp32=WIDTH*STEPS)


def verify(doc,proof=None):
    need(set(doc)==set("settings build phases proof_sha256 upstream summary".split()),"Report fields")
    cfg=doc["settings"]
    eq(cfg,settings(cfg["model"],cfg["prefix"],cfg["check"]),"Wrong settings")
    validate_build(doc["build"])
    need(list(doc["phases"])==list(cfg["env"]),"Incomplete policy controls")
    base=None
    for phase,result in doc["phases"].items():
        base=validate_phase(cfg,phase,result,base)
    ids,records=base
    if cfg["check"]:
        need(proof is None and doc["proof_sha256"] is None,"Unexpected proof input")
        expected=[reference(n,ids,records[n][0],row["stream_sha256"])
                  for n,row in zip(cfg["lengths"],doc["upstream"],strict=True)]
        eq(doc["upstream"],expected,"Missing independent upstream comparison")
    else:
        need(proof and doc["proof_sha256"]==sha(proof) and doc["upstream"]==[],"Need matching score proof")
        checked=read(proof)
        need(checked["settings"]["check"] is True,"Wrong proof phase")
        eq(checked["settings"],settings(cfg["model"],cfg["prefix"],True),"Proof settings differ")
        eq(doc["build"],checked["build"],"Different build")
        eq(base,verify(checked),"Wrong score proof")
    eq(doc["summary"],summary(doc),"Summary changed")
    return base


def invoke(cmd,env,stdin,fd=None):
    proc=subprocess.run(cmd,input=stdin,capture_output=True,pass_fds=() if fd is None else (fd,),
                        env=dict(PATH=os.environ["PATH"],LC_ALL="C",**env))
    log=proc.stderr.decode(errors="replace")
    if proc.returncode:
        print(log[-2800:],file=sys.stderr)
        raise ValueError(f"{cmd[0]} exited {proc.returncode}")
    return proc.stdout,[line for line in log.splitlines() if line.startswith("llmcpu ")]


def upstream(exe,model,fd,n,index,ids,record):
    top,scores=record
    block=(STEPS+1)*ROW
    raw=os.pread(fd,block,index*block)
    need(len(raw)==block,"Incomplete ungrouped stream")
    views=[memoryview(raw)[i*ROW:(i+1)*ROW] for i in range(STEPS+1)]
    need([sha(v) for v in views]==scores,"Ungrouped score hash mismatch")
    out,events=invoke([exe,model,"3","3","1",str(n),str(STEPS),"--replay"],
                      REF_ENV,replay_input(ids,n,top))
    info=reference(n,ids,top,sha(out))
    need(events==info["events"],"Unexpected b13171 trace")
    header=packet(ids[:n])+packet([0x4c435055,WIDTH,STEPS])
    need(out.startswith(header) and len(out)==len(header)+STEPS*(8+ROW),"Wrong upstream stream")
    for j in range(STEPS):
        pos=len(header)+j*(8+ROW)
        need(struct.unpack_from("<2i",out,pos)==tuple(top[j:j+2]),f"Upstream winner at {n}+{j}")
        need(memoryview(out)[pos+8:pos+8+ROW]==views[j+1],f"Upstream FP32 mismatch at {n}+{j}")
    return info


def capture(args):
    need(args.target in MODELS and args.work and args.out and args.out.parent.is_dir() and
         not args.out.exists() and not args.out.is_symlink(),"Need model alias, --work and fresh --out")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    check=args.action=="check"
    need(check==(args.proof is None),"Use --proof only and always for timing")
    proof=None if check else args.proof.read_bytes()
    prefix=args.prefix or (0 if check else read(proof)["settings"]["prefix"])
    cfg=settings(args.target,prefix,check)
    linked=build(args.work)
    validate_build(linked)
    if proof is not None:
        earlier=read(proof)
        verify(earlier)
        eq(earlier["settings"],settings(args.target,prefix,True),"Wrong check input")
        eq(earlier["build"],linked,"Wrong check build")
    filename,size,model_sha,*_=MODELS[args.target]
    model=(Path("models")/args.target/filename).resolve(strict=True)
    exe=(args.work/"kvbench").resolve(strict=True)
    checker=args.reference_dir/"check-desktop-logits"
    files=[model,exe,checker if check else args.proof]
    before=[identity(path) for path in files]
    need(model.stat().st_size==size and digest(model)==model_sha,"GGUF identity")
    if check:
        need(digest(checker)==UPSTREAM,"Wrong upstream checker")
    doc=dict(settings=cfg,build=linked,phases={},proof_sha256=sha(proof) if proof else None,upstream=[])
    fd=os.memfd_create("kvbench65") if check else None
    try:
        baseline=None
        for phase,env in cfg["env"].items():
            if fd is not None:
                os.lseek(fd,0,os.SEEK_SET)
            out,events=invoke([exe,model,args.target,phase,str(fd if check else -1),str(prefix)],env,text(),fd)
            lines=[read(row) for row in out.splitlines()]
            item=dict(header=lines[0],rows=lines[1:],events=events)
            baseline=validate_phase(cfg,phase,item,baseline)
            doc["phases"][phase]=item
            print(phase,"verified",cfg["lengths"],"singleton steps",STEPS,flush=True)
        if check:
            need(os.fstat(fd).st_size==len(cfg["lengths"])*(STEPS+1)*ROW,"Score buffer length")
            ids,records=baseline
            for i,n in enumerate(cfg["lengths"]):
                doc["upstream"].append(upstream(checker,model,fd,n,i,ids,records[n]))
                print("b13171 matched",n,STEPS*WIDTH,"FP32 values",flush=True)
    finally:
        if fd is not None:
            os.close(fd)
    doc["summary"]=summary(doc)
    need(before==[identity(path) for path in files] and build(args.work)==linked,"Changed inputs")
    verify(doc,proof)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(doc,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    return doc


def show(doc):
    cfg=doc["settings"]
    print(cfg["model"],cfg["lengths"],"strict workers 0,2,4")
    if cfg["check"]:
        s=doc["summary"]
        print("PASS",s["values_per_path"],"FP32 values per local path,",s["upstream_values"],"upstream")
    else:
        for n,stats in doc["summary"].items():
            for key,s in stats.items():
                print(f"{n} {key} {s['old_ms']:.3f} to {s['wide_ms']:.3f} ms, paired {s['paired']:.4f}x, "
                      f"MAD {s['mad']:.4f}, {s['wins']}/8 wins, old first {s['old_first']:.4f}x, "
                      f"wide first {s['wide_first']:.4f}x, total {s['total']:.4f}x")
        print("PASS all timed scores match proof")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit"))
    cli.add_argument("target")
    cli.add_argument("--prefix",type=int,choices=LENGTHS)
    cli.add_argument("--work",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--reference-dir",type=Path,default=Path("build/upstream/bin"))
    args=cli.parse_args()
    if args.action=="audit":
        doc=read(Path(args.target).read_bytes())
        verify(doc,args.proof.read_bytes() if args.proof else None)
    else:
        doc=capture(args)
    show(doc)


if __name__=="__main__":
    try:
        main()
    except (IndexError,TypeError,ValueError,OSError,RuntimeError,KeyError) as exc:
        raise SystemExit("DECLINED grouped KV comparison. "+str(exc)) from exc
