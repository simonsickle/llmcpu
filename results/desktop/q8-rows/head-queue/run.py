"""Isolate vocabulary queue grain 128 or 512 in one warmed process."""
import argparse
from hashlib import sha256
import json
from math import comb
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys

HERE=Path(__file__).resolve().parent
QWEN="qwen3-0.6b"
OSS="gpt-oss-20b"
FILES={QWEN:("Qwen3-0.6B-Q8_0.gguf",639446688,"qwen",151936),
       OSS:("gpt-oss-20b-MXFP4.gguf",12109566624,"oss",201088)}
DRIVERS=("replica.cpp","run.py","build.sh","source.sha256","static.sha256","prior.json")
PINS={"source.sha256":"48b1a037f85f361ee1fe53c49cdef839b76613402f3c001386dbdfa714b36323",
      "static.sha256":"bcb468e812f2b8994a621ed4712dcd577517fd317c4ad2fc7f16818e61a96b12",
      "prior.json":"1aebf1ac2c8dc8df0ab6fca104b034b5c92a99b4fdfd02bafd008b694aabdcaf"}
UPSTREAM="c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5"
REF_ENV=dict(LLMCPU_CHECK_ROW_MAJOR="1",LLMCPU_REPLAY_MASK="0x15",
             LLMCPU_REPLAY_BATCH_MASK="0x15",LLMCPU_REPLAY_STRICT="1")
REF_TRACE=["llmcpu checker upstream b13171","llmcpu checker repack disabled","llmcpu replay 8 24"]
OFF=("STOCK=1 VNNI=0 AVX512=0 AVX512=256 NO_PAIRS=1 NO_OFFSETS=1 NO_GROUPS=1 "
     "NO_SGEMM=1 STREAM_ROWS=0 Q8_ONE_GRAIN=128").split()
STEPS=24
ORDER=(0,1,1,0,1,0,0,1,0,1,1,0)
WARM=(0,1,1,0)
MARK="llmcpu Q8_0 audited vocabulary grain "


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as f:
        h=sha256()
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
        return h.hexdigest()


def identity(p):
    x=p.stat()
    return x.st_size,x.st_dev,x.st_ino,x.st_mtime_ns,x.st_ctime_ns


def unique(pairs):
    result=dict(pairs)
    need(len(result)==len(pairs),"Repeated field")
    return result


def load(path):
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def same(a,b):
    def canonical(obj):
        return json.dumps(obj,allow_nan=False,separators=(",",":"),sort_keys=True)
    return canonical(a)==canonical(b)


def hashes(path):
    result={}
    for line in path.read_text().splitlines():
        h,f=line.split("  ",1)
        need(re.fullmatch("[a-f0-9]{64}",h) and f not in result,"Digest format")
        result[f]=h
    return result


def expected_guards():
    off=b"PASS head guard enabled=0 scores=0 declines=4\n"
    on=b"PASS head guard enabled=1 scores=36912 declines=32\n"
    return {"guards/normal.log":sha256(on).hexdigest(),
            **{"guards/"+k+".log":sha256(off).hexdigest() for k in OFF}}


def build(work):
    info=dict(binary=hashes(work/"binary.sha256"),guards=hashes(work/"guards.sha256"),
              drivers=hashes(work/"drivers.sha256"),archives=hashes(HERE/"static.sha256"))
    check_build(info)
    for name,h in {**info["guards"],**info["binary"]}.items():
        need(digest(work/name)==h,"Changed executable or guard "+name)
    return info


def check_build(info):
    need(set(info)=={"binary","guards","drivers","archives"} and set(info["binary"])=={"replica"}
         and re.fullmatch("[a-f0-9]{64}",info["binary"]["replica"]),"Build")
    need(info["drivers"]=={n:digest(HERE/n) for n in DRIVERS} and
         all(info["drivers"][k]==v for k,v in PINS.items()) and
         info["archives"]==hashes(HERE/"static.sha256"),"Source or archive identity")
    need(info["guards"]==expected_guards(),"Disabled settings or signed-byte guards")


def settings(name,check):
    p=load(HERE/"prior.json")[name]
    return dict(model=name,model_sha256=p["gguf"],width=FILES[name][-1],check=check,steps=STEPS,
                pairs=0 if check else len(ORDER),first=[] if check else list(ORDER),warm=list(WARM),
                threads=3,mask="0x15",strict=True,poll=0,ctx=512,batch=64,gpu_layers=0,mapped=True,
                repack=False,grains=[128,512],prior_sha256=p["sha256"],
                env={"LLMCPU_STOCK":"0","LLMCPU_AVX512":"512",**({"LLMCPU_TRACE":"1"} if check else {})})


def order(check):
    yield -2,0,-1
    for place,arm in enumerate(WARM):
        yield -1,place,arm
    if not check:
        for pair,first in enumerate(ORDER):
            yield pair,0,first
            yield pair,1,1-first


def count_tickets(width,arm):
    limit=3*(128 if not arm else 512)
    return 3*((width+limit-1)//limit)


def contrast(records,key):
    values={(r["pair"],r["arm"]):sum(r[key]) for r in records if r["pair"]>=0}
    a=[values[i,0] for i in range(len(ORDER))]
    b=[values[i,1] for i in range(len(ORDER))]
    ratios=[x/y for x,y in zip(a,b)]
    wins=sum(x>1 for x in ratios)
    losses=sum(x<1 for x in ratios)
    nonzero=wins+losses
    tail=sum(comb(nonzero,i) for i in range(min(wins,losses)+1))
    ordered=sorted(ratios)
    return dict(a_ms=median(a)/(STEPS*1e6),b_ms=median(b)/(STEPS*1e6),ratios=ratios,
                median=median(ratios),total=sum(a)/sum(b),wins=wins,losses=losses,ties=len(ORDER)-nonzero,
                a_first=median(x for x,f in zip(ratios,ORDER) if not f),
                b_first=median(x for x,f in zip(ratios,ORDER) if f),
                ranks_3_10=[ordered[2],ordered[9]],sign_p=min(1.0,2*tail/2**nonzero))


def summarize(rows,check):
    return {} if check else {key:contrast(rows,key) for key in ("wall_ns","cpu_ns")}


def verify_run(doc):
    cfg=doc["settings"]
    check=cfg["check"]
    model=cfg["model"]
    width=cfg["width"]
    need(type(check) is bool and same(cfg,settings(model,check)),"Settings")
    check_build(doc["build"])
    prior=load(HERE/"prior.json")[model]
    need(same(doc["input"],dict(check=check,width=width,prefix=prior["prefix"])),"Input prompt changed")
    rows=doc["records"]
    planned=list(order(check))
    need(len(rows)==len(planned),"Incomplete schedule")
    base=rows[0]
    need(base["top"][:9]==prior["top"] and base["scores"][:9]==prior["scores"],"Earlier study mismatch")
    for row,(pair,place,arm) in zip(rows,planned):
        need(set(row)==set("pair place arm workers tickets top scores wall_ns cpu_ns usage".split()),"Trial fields")
        need(same([row[k] for k in ("pair","place","arm")],[pair,place,arm]),"Pair order")
        need(same(sorted(row["workers"]),[0,2,4]) and row["workers"]==base["workers"],"Worker placement")
        need(len(row["top"])==len(row["scores"])==STEPS+1 and
             all(type(i) is int and 0<=i<width for i in row["top"]) and
             all(re.fullmatch("[0-9a-f]{64}",h) for h in row["scores"]) and
             all(base[k]==row[k] for k in ("top","scores")),"Score or winner changed")
        expected=[count_tickets(width,arm)]*STEPS if pair==-1 else []
        need(same(row["tickets"],expected),"Missing warm ticket coverage or active observer")
        for k in ("wall_ns","cpu_ns"):
            need(len(row[k])==(STEPS if pair>=0 else 0) and all(type(t) is int and t>0 for t in row[k]),"Clock")
        need(len(row["usage"])==4 and all(type(v) is int and v>=0 for v in row["usage"]) and
             (pair>=0 or not any(row["usage"])),"Process resource deltas")
    events=doc["events"]
    if check:
        markers=[f"{MARK}{128 if not arm else 512} tickets {count_tickets(width,arm)} steps {STEPS}" for arm in WARM]
        need([x for x in events if x.startswith(MARK)]==markers,"Unexpected head dispatch")
        need({"llmcpu Q8_0 GEMV queue grain 128","llmcpu Q8_0 GEMV AVX-512 VNNI"}<=set(events),"Missing production path")
    else:
        need(events==[],"Trace enabled during timing")
    need(same(doc["summary"],summarize(rows,check)),"Paired clock statistics")
    return base


def packet(ids):
    return struct.pack(f"<{len(ids)}i",*ids)


def expected_replay(doc):
    row=doc["records"][0]
    return packet(doc["input"]["prefix"]+row["top"][:-1])


def upstream_info(doc,stream_hash):
    return dict(binary=UPSTREAM,env=REF_ENV,events=REF_TRACE,positions=STEPS,
                input_sha256=sha256(expected_replay(doc)).hexdigest(),stream_sha256=stream_hash,
                fp32=STEPS*doc["settings"]["width"])


def verify(doc,proof=None):
    need(set(doc)==set("settings build input records events summary upstream proof_sha256".split()),"Top-level fields")
    base=verify_run(doc)
    if doc["settings"]["check"]:
        up=doc["upstream"]
        need(doc["proof_sha256"] is None and re.fullmatch("[0-9a-f]{64}",up["stream_sha256"]) and
             same(up,upstream_info(doc,up["stream_sha256"])),"Missing b13171 replay")
    else:
        need(proof and digest(proof)==doc["proof_sha256"] and doc["upstream"] is None,"Use matching check report")
        earlier=load(proof)
        need(earlier["settings"]["check"] is True,"Expected a check report")
        verify(earlier)
        need(earlier["settings"]["model"]==doc["settings"]["model"] and doc["build"]==earlier["build"] and
             all(base[k]==earlier["records"][0][k] for k in ("top","scores")),"Unverified timing outputs")
    return doc


def parse_stream(raw,doc):
    cfg=doc["settings"]
    width=cfg["width"]
    row=doc["records"][0]
    prefix=packet(doc["input"]["prefix"])
    first=len(prefix)+12
    need(len(raw)==first+STEPS*(8+width*4) and raw[:len(prefix)]==prefix and
         struct.unpack_from("<3i",raw,len(prefix))==(0x4c435055,width,STEPS),"Bad score stream")
    for j in range(STEPS):
        pos=first+j*(8+width*4)
        token,winner=struct.unpack_from("<ii",raw,pos)
        need((token,winner)==(row["top"][j],row["top"][j+1]) and
             sha256(memoryview(raw)[pos+8:pos+8+4*width]).hexdigest()==row["scores"][j+1],
             f"Wrong vector at continuation step {j+1}")


def replay(checker,model,doc,raw):
    parse_stream(raw,doc)
    need(digest(checker)==UPSTREAM,"Wrong upstream executable")
    args=[checker,model,"3","3","1","8",str(STEPS),"--replay"]
    result=subprocess.run(args,env=dict(PATH=os.environ["PATH"],LC_ALL="C",**REF_ENV),
                          input=expected_replay(doc),capture_output=True)
    log=result.stderr.decode(errors="replace")
    if result.returncode:
        print(log[-2200:],file=sys.stderr)
        raise RuntimeError(f"Upstream exited {result.returncode}")
    need([e for e in log.splitlines() if e.startswith("llmcpu ")]==REF_TRACE,"Unexpected upstream trace")
    if raw!=result.stdout:
        parse_stream(result.stdout,doc)
        raise ValueError("Upstream stream mismatch")
    return upstream_info(doc,sha256(raw).hexdigest())

def capture(a):
    check=a.action=="check"
    need(a.target in FILES and a.work and a.out and not a.out.exists() and a.out.parent.is_dir(),
         "Supply model alias, --work and fresh --out")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    cfg=settings(a.target,check)
    linked=build(a.work)
    if check:
        need(a.proof is None,"Check does not take a proof")
    else:
        need(a.proof,"Timing requires --proof")
        proof=verify(load(a.proof))
        need(proof["settings"]["check"] and proof["settings"]["model"]==a.target and
             proof["build"]==linked,"Different proof model or build")
    name,size,alias,width=FILES[a.target]
    gguf=Path("models")/a.target/name
    exe=a.work/"replica"
    checker=a.reference_dir/"check-desktop-logits"
    files=[gguf,exe,checker if check else a.proof]
    before=[identity(p) for p in files]
    need(gguf.stat().st_size==size and digest(gguf)==cfg["model_sha256"],"Wrong GGUF")
    if check:
        need(digest(checker)==UPSTREAM,"Unexpected upstream binary")
    fd=os.memfd_create("llmcpu-head-vectors") if check else -1
    try:
        command=[exe.resolve(),gguf.resolve(),alias,a.action,str(fd)]
        result=subprocess.run(command,env=dict(PATH=os.environ["PATH"],LC_ALL="C",**cfg["env"]),
                              capture_output=True,pass_fds=(fd,) if check else ())
        log=result.stderr.decode(errors="replace")
        if result.returncode:
            print(log[-3400:],file=sys.stderr)
            raise RuntimeError(f"Probe exited {result.returncode}")
        lines=[json.loads(r,object_pairs_hook=unique) for r in result.stdout.splitlines()]
        rows=lines[1:]
        doc=dict(settings=cfg,build=linked,input=lines[0],records=rows,
                 events=[e for e in log.splitlines() if e.startswith("llmcpu ")],
                 summary=summarize(rows,check),proof_sha256=None if check else digest(a.proof),upstream=None)
        verify_run(doc)
        if check:
            os.lseek(fd,0,os.SEEK_SET)
            with os.fdopen(fd,"rb",closefd=False) as f:
                raw=f.read(8*4+12+(8+4*width)*STEPS+1)
            doc["upstream"]=replay(checker,gguf,doc,raw)
    finally:
        if fd>=0:
            os.close(fd)
    need(before==[identity(p) for p in files] and build(a.work)==linked,"Changed inputs")
    verify(doc,a.proof)
    with a.out.open("x") as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write("\n")
    return doc


def show(doc):
    cfg=doc["settings"]
    print(cfg["model"],"vocabulary",cfg["width"],"head tickets",
          count_tickets(cfg["width"],0),"to",count_tickets(cfg["width"],1))
    if cfg["check"]:
        print("Verified upstream b13171",doc["upstream"]["fp32"],"singleton FP32 values")
    else:
        print("Pair  First   Wall A/B   CPU A/B")
        for i,a in enumerate(ORDER):
            print(f"{i+1:4}  {'B' if a else 'A':>5}   {doc['summary']['wall_ns']['ratios'][i]:8.4f}   "
                  f"{doc['summary']['cpu_ns']['ratios'][i]:7.4f}")
        for name,x in doc["summary"].items():
            low,high=x["ranks_3_10"]
            print(f"{name} {x['a_ms']:.3f} to {x['b_ms']:.3f} ms, median {x['median']:.4f}x "
                  f"wins {x['wins']}/12, total {x['total']:.4f}x A-first {x['a_first']:.4f}x "
                  f"B-first {x['b_first']:.4f}x ranks 3-10 [{low:.4f},{high:.4f}] sign p={x['sign_p']:.5f}")
    print("PASS",len(doc["records"]),"trials",(len(doc["records"])-1)*(STEPS+1)*cfg["width"],
          "FP32 values checked against original dispatch")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","time","audit"))
    p.add_argument("target")
    p.add_argument("--work",type=Path)
    p.add_argument("--reference-dir",type=Path,default=Path("build/upstream/bin"))
    p.add_argument("--proof",type=Path)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    doc=verify(load(Path(a.target)),a.proof) if a.action=="audit" else capture(a)
    show(doc)


if __name__=="__main__":
    main()

