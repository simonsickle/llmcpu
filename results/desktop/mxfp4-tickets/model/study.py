"""Validate mapped MXFP4 replays against an oracle of the same graph width."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
import re
from statistics import median
import sys

ROOT=Path(__file__).resolve().parent
ROUTES=ROOT.parent/"routes"
if not ROUTES.is_dir():
    ROUTES=ROOT.parent.parent/"mxroutes53"
ARMS=(0,64,160,480)
# Balanced four-treatment Williams design. Reverse the row order in block two.
SQUARE=((0,64,480,160),(64,160,0,480),(160,480,64,0),(480,0,160,64))
ORDERS=SQUARE+SQUARE[::-1]
WORK=32*24*3
METRICS=("minor","major","input_blocks","output_blocks","voluntary","involuntary")
ARCHIVES=("libllama.a","libggml.a","libggml-cpu.a","libggml-base.a")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def hexdigest(s):
    return type(s) is str and re.fullmatch("[0-9a-f]{64}",s)


def positive(v):
    return type(v) is int and v>0


def reference(routes,one,repo,two=None,ordered=None):
    sys.path.insert(0,str(routes.resolve(strict=True)))
    audit=importlib.import_module("audit")
    require(Path(audit.__file__).resolve()==(routes/"audit.py").resolve(),"Wrong route helper")
    single=audit.read(one)
    audit.validate(single,repo)
    require(single["steps"]==64 and single["verify_width"]==1,"Expected PP32 and 64 singleton inputs")
    proof=audit.read(repo/audit.SOURCE/"proof.json")
    direct,=(r for r in proof["runs"] if r["key"]=="database" and r["mode"]=="D")
    require(direct["first"][0]==single["decode_ids"][0],"Initial server output")
    ref=dict(single=single,first=direct["first"],capture_sha256=digest(one.read_bytes()),
             stable=ordered is not None,ordered_sha256=None,
             audit_sha256=digest((routes/"audit.py").read_bytes()),width=1,paired_sha256=None)
    require(two is not None or ordered is None,"Ordered mode needs a paired control")
    if two is not None:
        pair_diff=importlib.import_module("pair_diff")
        require(Path(pair_diff.__file__).resolve()==(routes/"pair_diff.py").resolve(),"Wrong pair audit")
        details=pair_diff.verify_files(one,two,repo,ordered)
        require(not any(details["upstream_vs_observed"].values()),"Width-two upstream mismatch")
        paired=audit.read(two)
        if ordered is not None:
            paired=audit.read(ordered)
            ref["ordered_sha256"]=digest(ordered.read_bytes())
        require(paired["verify_width"]==2 and paired["steps"]==64 and paired["cpus"]==single["cpus"]
                and paired["history_sha256"]==single["history_sha256"] and
                paired["single_sha256"]==ref["capture_sha256"],"Wrong grouped capture")
        ref.update(width=2,paired=paired,paired_sha256=digest(two.read_bytes()))
    return ref


def control(ref):
    if ref["stable"]:
        return ref["paired"]["observed"]
    return ref["single" if ref["width"]==1 else "paired"]["runs"]["observed"]


def packet(ref):
    h=ref["single"]
    oracle=control(ref)
    values=[*h["prefix_ids"],*h["decode_ids"],h["history_sha256"],oracle["scores_sha256"],*ref["first"]]
    for pair in oracle["rows"]:
        values.extend(pair)
    if ref["width"]==1:
        masks=h["masks"]
    else:
        p=ref["paired"]
        masks=[row for group in zip(p["occupied"],p["shared"],strict=True) for row in group]
    require(len(masks)==64 and all(len(step)==24 for step in masks),"Mask dimensions")
    for step in masks:
        values.extend(int(x,16) for x in step)
    return (" ".join(map(str,values))+"\n").encode("ascii")


def sequence(phase):
    require(phase in ("proof","time","single","single-proof"),"Unknown phase")
    if phase.startswith("single"):
        for i in range(-1,8 if phase=="single" else 0):
            yield i,(0,)
        return
    yield -1,ARMS
    if phase=="time":
        yield from enumerate(ORDERS)


def counters(items):
    require(len(items)==len(METRICS) and all(type(i) is int and i>=0 for i in items),"Counters")
    return items


def delta(after,before):
    return counters([x-y for x,y in zip(counters(after),counters(before),strict=True)])


def total(values):
    rows=list(values)
    return [sum(x) for x in zip(*rows,strict=True)] if rows else [0]*len(METRICS)


def clocked(trial):
    return total(x[2] for x in trial["samples"])


def traces(markers,stable):
    need={"llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI"}
    require(need<=set(markers) and sorted(set(markers))==markers,"Missing or duplicated dispatch")
    for v in markers:
        require(v.startswith("llmcpu ") and not any(p in v for p in
                ("requested MXFP4","raw GGUF demand","MXFP4 VBMI","MXFP4_pack",
                 "MXFP4 GEMV","MXFP4 routed","expert streaming","repack enabled")),"Unexpected operator")
    require([v for v in markers if "verification order" in v]==
            (["llmcpu verification order 15"] if stable else []),"Wrong ordered verification policy")


def check_trial(r,ref,round_,index,width):
    h=ref["single"]
    paired=ref["width"]==2
    require(r["kind"]=="trial" and [r["round"],r["index"],r["strip"]]==[round_,index,width],
            "Unbalanced order or wrong strip")
    required=[69,3,WORK,WORK if width else 0] if paired else [69,3+WORK*2,0,0]
    require(r["workers"]==[[cpu,*required] for cpu in h["cpus"]],
            "Incorrect per-worker dispatch")
    active=(sum(int(m,16).bit_count() for row in ref["paired"]["occupied"] for m in row)*3
            if paired else 64*24*4*3)
    expected=[WORK if paired else 2*WORK,active,(2880//width)*active if width else 0] if round_<0 else [0,0,0]
    require([r["events"],r["active"],r["planned_strips"]]==expected,"Warm route probe")
    require(r["first"]==ref["first"],"Prompt score drift")
    oracle=control(ref)
    require(r["rows"]==oracle["rows"] and r["scores_sha256"]==oracle["scores_sha256"],
            "FP32 scores or winners changed relative to the corresponding graph")
    require(all(positive(r[k]) for k in ("prompt_ns","wall_ns","span_ns","cpu_ns","peak_kib")),
            "Trial measurement")
    require(r["span_ns"]>=r["wall_ns"] and len(r["samples"])==64//ref["width"],"Clock coverage")
    wall=cpu=0
    for w,c,events in r["samples"]:
        require(positive(w) and positive(c),"Nonpositive call time")
        counters(events)
        wall+=w
        cpu+=c
    require(wall==r["wall_ns"] and cpu==r["cpu_ns"],"Call sums changed")
    start,pre,end,hashed=r["counters"]
    delta(pre,start)
    delta(delta(end,pre),clocked(r))
    delta(hashed,end)


def validate(run,ref):
    h=ref["single"]
    meta=run["meta"]
    require(meta["format"]==2 and meta["paired_sha256"]==ref["paired_sha256"] and
            meta["ordered_sha256"]==ref["ordered_sha256"] and
            meta["model_sha256"]==h["model_sha256"] and
            meta["capture_sha256"]==ref["capture_sha256"] and meta["audit_sha256"]==ref["audit_sha256"],
            "History or model identity")
    require(meta["history_sha256"]==h["history_sha256"] and meta["cpus"]==h["cpus"]
            and meta["layout"]=="mapped" and meta["gpu_layers"]==meta["poll"]==0 and
            meta["strict"] is True and meta["threads"]==3 and meta["swa"]=="default" and
            meta["stable"] is ref["stable"] and meta["width"]==ref["width"],"Runtime policy")
    require(set(meta["archives"])==set(ARCHIVES) and all(hexdigest(x) for x in meta["archives"].values())
            and hexdigest(meta["exe"]) and hexdigest(meta["cpp"]) and
            meta["cpp"]==digest((ROOT/"replay.cpp").read_bytes()),"Build identity")
    require(set(meta["host"])=={"cpu","cpu_max","memory_max","page_size"} and meta["host"]["cpu"] and
            positive(meta["host"]["page_size"]),"Invalid host")
    setup=run["setup"]
    phase=run["phase"]
    require(phase.startswith("single")== (ref["width"]==1),"Phase and oracle differ")
    require(setup["kind"]=="setup" and setup["history_sha256"]==h["history_sha256"] and
            setup["cpus"]==h["cpus"] and setup["width"]==ref["width"] and
            setup["rounds"]==(8 if phase in ("time","single") else 0) and
            setup["context"]==1024 and setup["batch"]==setup["ubatch"]==256 and
            setup["buffer_bytes"]==64*h["width"]*4 and positive(setup["setup_ns"]),"Context metadata")
    previous=setup["initial"]
    requests=[(i,j,width) for i,order in sequence(phase) for j,width in enumerate(order)]
    peak=0
    for record,(i,j,width) in zip(run["trials"],requests,strict=True):
        check_trial(record,ref,i,j,width)
        delta(record["counters"][0],previous)
        previous=record["counters"][-1]
        require(record["peak_kib"]>=peak,"Decreasing RSS high-water")
        peak=record["peak_kib"]
    final=run["complete"]
    require(final["kind"]=="complete" and final["peak_kib"]>=peak,"Incomplete process")
    delta(final["final"],previous)
    require(run["mapped_mib"]==11536.18,"Wrong mapped model size")
    traces(run["markers"],ref["stable"])
    return summarize(run)


def fault_table(run):
    # Counter spans are disjoint. Include setup, all gaps, output and cleanup.
    bins={k:[] for k in ("reset_and_prefill","warm_calls","timed_calls","between_calls","hashes","other")}
    previous=run["setup"]["initial"]
    for r in run["trials"]:
        start,pre,end,hashed=r["counters"]
        bins["other"].append(delta(start,previous))
        bins["reset_and_prefill"].append(delta(pre,start))
        calls=clocked(r)
        bins["warm_calls" if r["round"]<0 else "timed_calls"].append(calls)
        bins["between_calls"].append(delta(delta(end,pre),calls))
        bins["hashes"].append(delta(hashed,end))
        previous=hashed
    bins["other"].append(delta(run["complete"]["final"],previous))
    grouped={k:total(v) for k,v in bins.items()}
    expected=delta(run["complete"]["final"],run["setup"]["initial"])
    require(total(grouped.values())==expected,"Unaccounted resource counters")
    return {**grouped,"all":expected}


def summarize(run):
    result=dict(counters=fault_table(run))
    if run["phase"].endswith("proof"):
        return result
    samples={(r["round"],r["strip"]):r for r in run["trials"] if r["round"]>=0}
    result["arms"]={}
    for width in ARMS if run["phase"]=="time" else (0,):
        rows=[samples[i,width] for i in range(8)]
        ratios=[samples[i,0]["wall_ns"]/r["wall_ns"] for i,r in enumerate(rows)]
        mid=median(ratios)
        before=[v for i,v in enumerate(ratios) if samples[i,0]["index"]<samples[i,width]["index"]]
        after=[v for i,v in enumerate(ratios) if samples[i,0]["index"]>samples[i,width]["index"]]
        wall=[r["wall_ns"]/1e6 for r in rows]
        result["arms"][str(width)]=dict(median_ms=median(wall),mean_ms=sum(wall)/8,
                median_cpu_ms=median(r["cpu_ns"] for r in rows)/1e6,
                median_gap_ms=median(r["span_ns"]-r["wall_ns"] for r in rows)/1e6,
                median_prefix_ms=median(r["prompt_ns"] for r in rows)/1e6,
                median_ratio=mid,mad=median(abs(v-mid) for v in ratios),
                wins=sum(v>1 for v in ratios),ratios=ratios,
                default_first=median(before) if before else None,
                candidate_first=median(after) if after else None,
                counters=total(clocked(r) for r in rows))
    return result
