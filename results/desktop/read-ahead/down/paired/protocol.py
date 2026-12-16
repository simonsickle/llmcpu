"""Model-free identity and replay checks for paired layer-reader timings."""
from hashlib import sha256
import gzip
import math
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
LIVE=next(p for p in (HERE.parent/"live",HERE.parent/"live76") if (p/"archive.py").is_file())
sys.path.insert(0,str(LIVE))
import archive as proof
from archive import need,eq

ORDER=("layer","split","split","layer","split","layer","layer","split")
QUESTIONS=("code","short","tiny")
CPUS=[0,2,4]
MODEL="gpt-oss-20b-MXFP4.gguf"
SIZE=12109566624
STEPS=8
MASK="0x15"
COUNTERS=("read_bytes","major_faults","minor_faults")
CLK=("setup_s","launch_ttft_s","launch_wall_s","first_ttft_s","first_wall_s",
     "first_after_s","repeat_ttft_s","repeat_wall_s","repeat_after_s")
FIXED=("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
       "-c 2048 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
       "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 "
       "--cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup").split()
POOL=dict(threads=3,mask=MASK,strict=False,min_tokens=2,expert_rows=0,matrix_rows=0,expert_strip=0)


def env(arm):
    need(arm in ORDER,"Unknown arm")
    e=dict(LLMCPU_RAW_DEMAND="1",LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_DEMAND="1",
           LLMCPU_PREFETCH="gguf",LLMCPU_INDEPENDENT="kv",LLMCPU_GREEDY="1",
           LLMCPU_BATCH_MIN="2",LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0")
    if arm=="split":e["LLMCPU_RAW_DOWN"]="split"
    return e


def schedule(i):
    return (ORDER[i],"split" if ORDER[i]=="layer" else "layer")


def diff(a,b):
    return a.splitlines()!=b.splitlines()


def prerequisite(h,key,root):
    name="demand75-"+key
    archive,transcript=proof.paths(name)
    if root is None:
        raw,log=gzip.decompress(archive.read_bytes()),transcript.read_bytes()
    else:
        raw=(root/(name+".json")).read_bytes()
        log=(root/(name+".log")).read_bytes()
    receipt=proof.inspect(h,name,raw,log)
    if archive.exists() or transcript.exists():
        need(gzip.decompress(archive.read_bytes())==raw and transcript.read_bytes()==log,
             "Different original "+name)
        eq(receipt,proof.parse(proof.MANIFEST.read_bytes())["reports"][name],"Different receipt "+name)
    need(receipt["drop"],"Cold proof required "+name)
    return proof.parse(raw),dict(json=receipt["body_sha256"],log=receipt["log_sha256"])


def gates(prompt,full,decode,comparison):
    need(prompt in QUESTIONS,"Unknown question")
    def counters(doc,phase):
        need(doc["config"]["phase"]==phase,"Mislabeled diagnostic")
        rows=doc["arms"]["split"]["summary"]["groups"]
        need(all(r["clocks"]==1 and not r["errors"] and r["finished"]==r["deferred"]==r["cold"]
                 for r in rows),"Invalid diagnostic counters")
        return rows
    f=counters(full,"full")
    n=counters(decode,"decode")
    c=counters(comparison,"compare")
    need(len(f)==9 and any(r["finished"] for r in f),"No full score split")
    need(len(n)==17 and not any(r["eligible"] for r in n),"Decode control dispatched")
    need(len(c)==2*STEPS and comparison["config"]["prompt"]==prompt,"Wrong comparison")
    if prompt=="tiny":
        need(not any(r["eligible"] for r in c),"Tiny control dispatched")
    else:
        need(c[0]["finished"]>0 and c[0]["eligible"]==c[STEPS]["eligible"],"No cold split")
    return [(r["eligible"],r["down_bytes"]) for r in c]


def config(h,prompt,root):
    d,b,repo=h
    full,f=prerequisite(h,"full",root)
    decode,n=prerequisite(h,"decode",root)
    comparison,c=prerequisite(h,"compare-"+prompt,root)
    eligible=gates(prompt,full,decode,comparison)
    base=comparison["arms"]["layer"]
    release=proof.build()
    drivers={name:proof.sha((HERE/name).read_bytes()) for name in ("protocol.py","run.py")}
    return dict(format=1,drivers=drivers,build=proof.BUILD,tree=release["tree"],
                archive=proof.sha((LIVE/"archive.py").read_bytes()),
                server_sha256=proof.BINS["llama-server"],checker_sha256=proof.BINS["check-desktop-logits"],
                model_sha256=proof.MODEL,model_bytes=SIZE,model=MODEL,ctx=b.CTX,mask=MASK,cpus=CPUS,
                steps=STEPS,threads=3,drop_gguf=True,weights="stream-gguf",question=prompt,
                prompt=b.PROMPTS[prompt],input_sha256=base["input_sha256"],
                output_sha256=base["first"]["output_sha256"],layer_bytes=base["summary"]["layer_selected_bytes"],
                eligible=[list(pair) for pair in eligible],proofs=dict(full=f,decode=n,compare=c))


def trace(h,cfg,arm,lines):
    d,b,_=h
    eq(lines,d.events(lines),"Unrecognized event")
    stats=b.proof(lines,"layer",STEPS,cold=True)
    eq(stats["layer_selected_bytes"],cfg["layer_bytes"],"Different expert selection volume")
    pairs=[s for s in lines if s.startswith(("llmcpu raw down","llmcpu raw GGUF demand"))]
    if arm=="layer":
        need(len(pairs)==2*STEPS,"Control generated a split trace")
        return stats
    need(arm=="split" and len(pairs)==4*STEPS,"Missing split trace")
    groups=[]
    for i,(eligible,logical) in enumerate(cfg["eligible"]):
        row=b.counters(pairs[2*i],"llmcpu raw down split",d.FIELDS)
        need(b.EVENT.fullmatch(pairs[2*i+1]),"Trace order")
        need(not any(row[k] for k in ("clocks","first_ns","down_ns","errors")),"Clock enabled or callback error")
        need(row["finished"]==row["deferred"]==row["cold"]<=row["eligible"],"Unfinished work")
        need(row["eligible"]==eligible and row["down_bytes"]==logical and
             row["down_hints"]<=min(logical,stats["layer_hint_bytes"][i]),"Down coverage drift")
        groups.append(row)
    if cfg["question"]=="tiny":
        need(not any(x["eligible"] for x in groups),"Tiny control dispatched")
    else:
        need(groups[0]["finished"]>0,"No change to cold scheduling")
    return stats|dict(groups=groups)


def positive(x):
    return type(x) in (int,float) and math.isfinite(x) and x>0


def count(x):
    return type(x)is int and x>=0


def check_row(h,cfg,row,index,position):
    arm=schedule(index)[position]
    need(set(row)==set("arm index position resident controls flags cpus pool events result".split()),"Row keys")
    eq((row["arm"],row["index"],row["position"],row["resident"]),(arm,index,position,0),"Launch identity")
    eq(row["controls"],env(arm),"Control settings")
    eq(row["cpus"],CPUS,"CPU set")
    eq(row["pool"],POOL,"Worker pools")
    eq(row["flags"],FIXED,"Flags")
    stats=trace(h,cfg,arm,row["events"])
    r=row["result"]
    need(set(r)==set("setup_s input_sha256 ready first launch repeat through_repeat first_minus_repeat".split()),
         "Request report")
    need(positive(r["setup_s"]) and r["input_sha256"]==cfg["input_sha256"],"Input or setup")
    for stage in ("ready","launch","first","repeat","through_repeat"):
        s=r[stage]
        expected=set(COUNTERS)
        if stage in ("launch","first","repeat"):
            expected.update(("ttft_s","wall_s"))
            need(positive(s["ttft_s"]) and positive(s["wall_s"]) and s["wall_s"]>s["ttft_s"],"Invalid times")
        if stage in ("first","repeat"):
            expected.add("output_sha256")
            need(s["output_sha256"]==cfg["output_sha256"],"Changed answer IDs")
        need(set(s)==expected and all(count(s[k]) for k in COUNTERS),"Invalid counters")
    first=r["first"]
    repeat=r["repeat"]
    launch=r["launch"]
    need(launch["ttft_s"]>=r["setup_s"]+first["ttft_s"]-1e-7 and
         abs((launch["wall_s"]-launch["ttft_s"])-(first["wall_s"]-first["ttft_s"]))<1e-7,
         "Startup or stream clock inconsistency")
    for k in COUNTERS:
        need(launch[k]==r["ready"][k]+first[k] and r["through_repeat"][k]>=launch[k]+repeat[k],
             "Counter drift "+k)
    eq(r["first_minus_repeat"],{k:first[k]-repeat[k] for k in ("ttft_s","wall_s",*COUNTERS)},"Repeat delta")
    costs=dict(setup_s=r["setup_s"],first_after_s=first["wall_s"]-first["ttft_s"],
               repeat_after_s=repeat["wall_s"]-repeat["ttft_s"])
    for stage in ("launch","first","repeat"):
        for k,v in r[stage].items():
            if k!="output_sha256":costs[stage+"_"+k]=v
    for stage in ("ready","through_repeat"):
        for k in COUNTERS:costs[stage+"_"+k]=r[stage][k]
    costs["first_advised"]=sum(stats["layer_hint_bytes"][:STEPS])
    costs["repeat_advised"]=sum(stats["layer_hint_bytes"][STEPS:])
    return costs


def metrics(pairs):
    nb=len(pairs)
    need(nb in (4,8),"Use complete order blocks")
    out={}
    for key in sorted(pairs[0]["layer"]):
        a=[item["layer"][key] for item in pairs]
        b=[item["split"][key] for item in pairs]
        m=dict(layer=median(a),split=median(b),delta=median(y-x for x,y in zip(a,b)),
               layer_total=sum(a),split_total=sum(b))
        if key in CLK:
            ratios=[x/y for x,y in zip(a,b)]
            opposite=[(a[i]+a[i+1])/(b[i]+b[i+1]) for i in range(0,nb,2)]
            m.update(ratios=ratios,paired=median(ratios),wins=sum(x>1 for x in ratios),
                     combined=sum(a)/sum(b),opposite=opposite,opposite_median=median(opposite),
                     layer_first=median(ratios[i] for i in range(nb) if ORDER[i]=="layer"),
                     split_first=median(ratios[i] for i in range(nb) if ORDER[i]=="split"))
        out[key]=m
    return out


def validate(h,cfg,doc,prior=None):
    need(set(doc)=={"config","pairs","previous","runs","summary"},"Report keys")
    eq(doc["config"],cfg,"Protocol or score proof mismatch")
    n=doc["pairs"]
    need(type(n)is int and n in (4,8) and len(doc["runs"])==n,"Incomplete run")
    if prior is not None:
        original=proof.parse(prior)
        need(n==8 and original["pairs"]==4,"Invalid extension")
        validate(h,cfg,original)
        eq(doc["runs"][:4],original["runs"],"Changed first four")
    eq(doc["previous"],proof.sha(prior) if prior is not None else None,"Prior capture")
    costs=[]
    for i,rows in enumerate(doc["runs"]):
        need(len(rows)==2,"Missing launch")
        costs.append({schedule(i)[j]:check_row(h,cfg,row,i,j) for j,row in enumerate(rows)})
    eq(doc["summary"],metrics(costs),"Summary changed")
    return costs
