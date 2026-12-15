"""Check repacked Q4_K generation against b13171 before paired CPU timings."""
import argparse
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
import tempfile

MODELS={
    "qwen2.5-1.5b":(1117320736,"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b":(2497281120,"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
}
WIDE="llmcpu Q4_K packed x16 AVX-512 VNNI"
BASE="llmcpu Q4_K GEMV AVX-512 VNNI"
FLAG="LLMCPU_Q4_REPACK_GEMV"
LAYOUT="llmcpu checker repack disabled"
ARMS=("prior","dual")
CHUNKS=[1,3,4,7,8,17,32,128,256]
CPUS=[0,2,4]

def need(condition,msg):
    if not condition:
        raise ValueError(msg)

def sha(tag):
    return isinstance(tag,str) and re.fullmatch("[0-9a-f]{64}",tag)

def unique(items):
    obj=dict(items)
    need(len(items)==len(obj),"Duplicate JSON key")
    return obj

def digest(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def stamp(p):
    v=p.stat()
    return v.st_dev,v.st_ino,v.st_size,v.st_mtime_ns,v.st_ctime_ns

def environment(bench,mode):
    base=bench.environment("upstream" if mode=="upstream" else "avx512")
    env={k:v for k,v in base.items() if not k.startswith(("GGML_","LLAMA_ARG_"))}
    if mode=="dual":
        env[FLAG]="1"
    env["OPENBLAS_NUM_THREADS"]="1"
    return env

def marker(events,mode):
    need(BASE in events and (WIDE in events)==(mode=="dual"),"Missing or unexpected repacked AVX-512 product")
    need(not any(x.startswith("llmcpu Q4_K raw ") for x in events),"Unexpected mapped weight path")

def evidence(bench,log,mode,checking):
    records=log.decode(errors="replace").splitlines()
    need(LAYOUT not in records and b"failed to set affinity mask" not in log,"Wrong layout or CPU mask")
    labels=bench.evidence("upstream" if mode=="upstream" else "avx512",log,checking=checking)
    if mode=="upstream":
        need(labels==[bench.UPSTREAM],"Independent reference required")
    else:
        marker(labels,mode)
        need(records.count(WIDE)==int(mode=="dual"),"x16 marker count")
    return labels

def match(a,b):
    need(set(a)==set(b)-{WIDE} and WIDE not in a and WIDE in b,"Additional operator changed")

def score(bench,binary,model,mode,fixed):
    cmd=[binary,model,"3","3"]
    if not fixed:
        cmd+=["1","32","16"]
    with tempfile.TemporaryFile() as log,subprocess.Popen(cmd,env=environment(bench,mode),stdout=subprocess.PIPE,stderr=log) as p:
        try:
            if not fixed:
                prefix=p.stdout.read(32*4)
                need(len(prefix)==128 and all(0<=t<151936 for t in struct.unpack("<32i",prefix)),"Invalid prefix")
            values,_=bench.read_stream(p.stdout,expected_count=sum(CHUNKS) if fixed else 16)
            if not fixed:
                values["prefix_sha256"]=sha256(prefix).hexdigest()
            need(p.wait(timeout=60)==0,"Failed score checker")
        except BaseException:
            p.kill()
            raise
        log.seek(0)
        labels=evidence(bench,log.read(),mode,True)
    return dict(values=values,events=labels)

def audit_proof(doc,config):
    need(doc["identity"]==config and doc["kind"]=="scores" and doc["chunks"]==CHUNKS,"Stale or mismatched proof")
    for case,n in (("fixed",456),("decode",16)):
        tests=doc[case]
        need(set(tests)=={"upstream",*ARMS},"Missing controls")
        ref=tests["upstream"]["values"]
        keys={"input_sha256","top_sha256","logits_sha256"}|({"prefix_sha256"} if case=="decode" else set())
        need(set(ref)==keys|{"width","positions","logits"} and ref["positions"]==n and
             ref["width"]==151936 and ref["logits"]==151936*n and all(sha(ref[k]) for k in keys),"Bad score coverage")
        need(tests["upstream"]["events"]==["llmcpu checker upstream b13171"],"Missing independent checker")
        for arm in ARMS:
            need(tests[arm]["values"]==ref,arm+" differs from reference")
            marker(tests[arm]["events"],arm)
        match(*(tests[arm]["events"] for arm in ARMS))

def check(bench,binaries,model,config,intact):
    doc=dict(kind="scores",identity=config,chunks=CHUNKS)
    for case in ("fixed","decode"):
        tests=doc[case]={}
        for arm in ("upstream",*ARMS):
            intact()
            exe=binaries["upstream" if arm=="upstream" else "checker"]
            item=score(bench,exe,model,arm,case=="fixed")
            tests[arm]=item
            need(item["values"]==tests["upstream"]["values"],f"Changed FP32 or ID stream on {case} {arm}")
            print(case,arm,item["values"]["logits"],"scores checked",flush=True)
    audit_proof(doc,config)
    return doc

def settings(bench,steps):
    return dict(bench.CONTEXT,n_prompt=0,n_gen=steps,n_depth=0,n_gpu_layers=0,backends="CPU",n_threads=3,
                cpu_mask="0x15",cpu_strict=True,devices="auto")

def measure(bench,binary,model,arm,options,repeats):
    n=repeats+1
    cmd=[binary,"-m",model,"-t","3","-C","0x15","--cpu-strict","1","--poll","50",
         "--repack","1","-ngl","0","-o","jsonl","-p","0","-n",str(options["n_gen"]),"-r",str(n),"--progress"]
    r=subprocess.run(cmd,env=environment(bench,arm),capture_output=True,check=True)
    lines=r.stderr.decode(errors="replace").splitlines()
    tag="llama-bench: benchmark 1/1: "
    milestones=[tag+"starting",tag+"warmup generation run"]+[tag+f"generation run {i}/{n}" for i in range(1,n+1)]
    need([s for s in lines if s.startswith("llama-bench: benchmark ")]==milestones,"Unexpected generation progress")
    warm=lines[lines.index(milestones[1])+1:lines.index(milestones[2])]
    marker(warm,arm)
    labels=evidence(bench,r.stderr,arm,False)
    need(len(r.stdout.splitlines())==1,"Expected a single generation timer")
    record=json.loads(r.stdout,object_pairs_hook=unique)
    need(record["model_filename"]==str(model),"Wrong model")
    for k,v in options.items():
        need(record.get(k)==v,f"{k} expected {v}, got {record.get(k)}")
    samples=record["samples_ns"]
    need(len(samples)==n and all(type(t) is int and t>0 for t in samples),"Timing samples")
    return dict(events=labels,warmup=[s for s in warm if s in (BASE,WIDE)],discarded_ns=samples[0],ns=samples[1:])

def summarize(rounds,steps):
    rates={arm:[steps*1e9/median(row[arm]["ns"]) for row in rounds] for arm in ARMS}
    gain=[p/q for p,q in zip(rates["dual"],rates["prior"],strict=True)]
    p=median(gain)
    blocks=[]
    for i in range(0,len(rounds),2):
        a,b=rounds[i:i+2]
        x,y=[median(a[arm]["ns"])+median(b[arm]["ns"]) for arm in ARMS]
        blocks.append(x/y)
    return dict(tokens_s={k:median(v) for k,v in rates.items()},paired=p,wins=sum(t>1 for t in gain),
                mad=median(abs(t-p) for t in gain),prior_first=median(g for g,r in zip(gain,rounds) if next(iter(r))=="prior"),
                dual_first=median(g for g,r in zip(gain,rounds) if next(iter(r))=="dual"),
                blocks=blocks,block_median=median(blocks),block_wins=sum(t>1 for t in blocks))

def order(i):
    return ARMS if i%4 in (0,3) else ARMS[::-1]

def audit_times(doc,proof,proof_sha,bench):
    audit_proof(proof,doc["identity"])
    need(doc["kind"]=="timing" and doc["proof_sha256"]==proof_sha,"Mismatched proof")
    need(doc["steps"] in (32,64) and doc["settings"]==settings(bench,doc["steps"]),"Invalid benchmark options")
    rows=doc["rounds"]
    need(len(rows)>=4 and len(rows)%4==0 and 1<=doc["repeats"]<=9,"Unbalanced trials")
    for i,row in enumerate(rows):
        need(tuple(row)==order(i),"Wrong arm order")
        for arm in ARMS:
            sample=row[arm]
            marker(sample["events"],arm)
            marker(sample["warmup"],arm)
            need(len(sample["ns"])==doc["repeats"] and all(type(t) is int and t>0 for t in
                [sample["discarded_ns"],*sample["ns"]]),"Invalid benchmark times")
        match(*(row[arm]["events"] for arm in ARMS))
    need(doc["summary"]==summarize(rows,doc["steps"]),"Changed summary")

def run(a,bench):
    model=bench.resolve_model(a.alias).resolve(strict=True)
    bin_dir=a.bin_dir
    tools=dict(bench=bin_dir/"llama-bench",checker=bin_dir/"check-desktop-logits",
               probe=bin_dir/"check-kquants",upstream=a.reference_dir/"check-desktop-logits")
    files={p:stamp(p) for p in [model,*tools.values()]}
    def intact():
        need(sorted(os.sched_getaffinity(0))==CPUS and all(stamp(p)==s for p,s in files.items()),
             "Model, executable or processor placement changed")
    intact()
    size,expected=MODELS[a.alias]
    need(model.stat().st_size==size and digest(model)==expected,"Checkpoint digest or size")
    hashes={k:digest(p) for k,p in tools.items()}
    need(hashes["upstream"]!=hashes["checker"],"Use separate b13171 reference")
    features=json.loads(subprocess.check_output([tools["probe"],"--features"],env=environment(bench,"prior")))
    need(features["VNNI_512"]==1,"Full AVX-512 VNNI required")
    cfg=dict(model=a.alias,bytes=size,gguf_sha256=expected,binaries=hashes,cpus=CPUS,features=features,weights="repack")
    if a.scores:
        result=check(bench,tools,model,cfg,intact)
    else:
        proof_bytes=a.proof.read_bytes()
        proof=json.loads(proof_bytes,object_pairs_hook=unique)
        audit_proof(proof,cfg)
        steps=a.steps
        rows=[]
        opts=settings(bench,steps)
        for i in range(a.rounds):
            pair={}
            for arm in order(i):
                intact()
                pair[arm]=measure(bench,tools["bench"],model,arm,opts,a.repeats)
                print("round",i+1,arm,f"{steps*1e9/median(pair[arm]['ns']):.2f} tokens/s",flush=True)
            match(*(pair[arm]["events"] for arm in ARMS))
            rows.append(pair)
        signature=sha256(proof_bytes).hexdigest()
        result=dict(kind="timing",identity=cfg,proof_sha256=signature,steps=steps,repeats=a.repeats,
                    rounds=rows,settings=opts,summary=summarize(rows,steps))
        audit_times(result,proof,signature,bench)
        print(json.dumps(result["summary"]),flush=True)
    intact()
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=MODELS)
    p.add_argument("--bin-dir",required=True,type=Path)
    p.add_argument("--reference-dir",required=True,type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--scores",action="store_true")
    group.add_argument("--proof",type=Path)
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--steps",type=int,choices=(32,64),default=32)
    p.add_argument("--repeats",type=int,choices=range(1,10),default=3)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.rounds<4 or args.rounds%4 or args.out.exists() or not args.out.parent.is_dir():
        p.error("Use a positive multiple of 4 rounds and a fresh output file")
    sys.path.insert(0,str((Path.cwd()/"scripts").resolve()))
    import bench_avx512
    need(list(bench_avx512.CHUNKS)==CHUNKS,"Changed checker fixture")
    report=run(args,bench_avx512)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,allow_nan=False,indent=2)
        f.write("\n")
