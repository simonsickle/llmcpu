"""Validate paired sparse-slot HTTP requests against a passing full score capture."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import cases as c
from cases import need
import verify as v

A,B="pool8","gaps"
GROUPS={"sparse":("even3","irregular3","edges","middle","step3","even4","odd4"),
        "contiguous":("contiguous",),"refill":("refill",)}
LAYOUT=(("sparse","contiguous","refill"),("contiguous","refill","sparse"),
        ("refill","sparse","contiguous"),("refill","contiguous","sparse"))
WORK=c.waves("full")
CLOCKS=("start","first","last","end")


def order(pairs):
    need(type(pairs) is int and pairs in (4,6,8),"Use four, six or eight complete pairs")
    for i in range(pairs):
        first=(A,B) if i in (0,3,5,6) else (B,A)
        for arm in first:
            yield i+1,arm,LAYOUT[i//2]


def waves(group,pair):
    tasks=GROUPS[group]
    offset=((pair-1)//2*2)%len(tasks)
    return tasks[offset:]+tasks[:offset]


def inputs(proof):
    raw=proof.read_bytes()
    data=v.read(raw)
    need(set(data)=={"meta","result","tokenization","launches"} and data["meta"]["profile"]=="full",
         "The full experiment is required")
    result=v.evaluate(data)
    v.equal(result,data["result"],"Unverified result")
    need(result["passed"],"Rejected full score gate")
    m=data["meta"]
    tokens=c.inputs("full",data["tokenization"],m["width"])
    rows={r["case"]:r for r in data["launches"][0]["rows"]}
    return c.sha(raw),m,tokens,rows


def metadata(h,m,pairs):
    list(order(pairs))
    return dict(format="gaptime62-1",proof_sha256=h,profile=m,pairs=pairs,clock="perf_counter",
                tools={name:c.sha((c.HERE/name).read_bytes()) for name in ("timing.py","clockcheck.py")})


def controls(arm,avx2):
    env=v.controls(arm,avx2)
    del env["LLMCPU_TEST_SLOT_LOGITS"],env["LLMCPU_TEST_IDS"]
    return env


def check_row(row,task,ref):
    key,slot,n,cap=task
    expected=ref[key]
    v.equal({k:r for k,r in row.items() if k!="clock_ns"},dict(expected,slot=slot),
            "Different input length, ownership or output IDs for "+key)
    need(n==row["prompt_n"] and cap==row["output_n"],"Different workload")


def check_phase(name,pair,arm,phase,ref):
    need(set(phase)=={"calls","prompt","tokens","rows","wave_starts_ns","wall_ns"},"Unexpected interval fields")
    expected=waves(name,pair)
    rows=phase["rows"]
    need(type(rows) is list and len(rows)==sum(len(WORK[k]) for k in expected),"Request count")
    offset=0
    previous=-1
    first_times=[]
    durations=[]
    for wave,zero in zip(expected,phase["wave_starts_ns"],strict=True):
        need(type(zero) is int and previous<zero and (offset>0 or zero==0),"Barrier clock")
        jobs=WORK[wave]
        current=rows[offset:offset+len(jobs)]
        for task,row in zip(jobs,current,strict=True):
            check_row(row,task,ref)
            marks=row["clock_ns"]
            need(type(marks) is list and len(marks)==4 and all(type(k) is int and 0<=k<10**12 for k in marks),
                 "Invalid timestamps")
            a,b,d,e=marks
            need(zero<=a<b<=d<=e,"Clock order")
            first_times.append(b-a)
            durations.append(e-a)
        if wave=="refill":
            replacement=current[-1]
            a,b,_,_=replacement["clock_ns"]
            need(current[1]["slot"]==replacement["slot"]==2 and current[1]["clock_ns"][-1]<=a,
                 "A slot overlapped itself")
            need(any(r["slot"]!=2 and r["clock_ns"][1]<a<b<r["clock_ns"][2] for r in current),
                 "No overlapping replacement")
        previous=max(r["clock_ns"][3] for r in current)
        offset+=len(current)
    need(type(phase["wall_ns"]) is int and phase["wall_ns"]==previous,"Wrong final HTTP clock")
    output=sum(r["output_n"] for r in rows)
    calls=phase["calls"]
    minimum=sum(len(WORK[k])+max(r[3] for r in WORK[k])-1 for k in expected)
    need(type(calls) is int and minimum<=calls<=output,"Impossible decode count")
    v.equal([phase["prompt"],phase["tokens"]],[sum(r["prompt_n"] for r in rows),output],"Server token accounting")
    if name!="contiguous":
        # No two active clients ever occupy neighboring IDs in these intervals.
        need(calls==output if arm==A else calls<output,"Expected separate default and grouped sparse graphs")
    else:
        need(calls<output,"No grouping with all eight clients")
    def p95(values):
        return sorted(values)[math.ceil(.95*len(values))-1]
    return dict(wall=previous,calls=calls,first=median(first_times),finish=median(durations),
                p95_first=p95(first_times),p95_finish=p95(durations),tokens=output,requests=len(rows))


def check_launch(entry,pair,arm,layout,ref,m):
    need(set(entry)=={"pair","arm","controls","flags","layout","phases","warm","reset","eight","ordered","kernels"},
         "Unexpected launch fields")
    v.equal([entry["pair"],entry["arm"],entry["layout"]],[pair,arm,list(layout)],"Launch order")
    v.equal(entry["controls"],controls(arm,m["avx2"]),"Logit, ID or gap control")
    v.equal(entry["flags"],v.flags(arm),"Server options")
    need(entry["ordered"] is True and type(entry["eight"]) is bool and type(entry["kernels"]) is list
         and entry["kernels"] and all(type(k) is str and k.startswith("llmcpu ") for k in entry["kernels"]),
         "Missing dispatch markers")
    if m["avx2"]:
        need(all("VNNI" not in k and "AVX-512" not in k for k in entry["kernels"])
             and any("AVX2" in k for k in entry["kernels"]),"Unexpected ISA")
    else:
        need("llmcpu greedy AVX2" in entry["kernels"] and
             any(k.startswith("llmcpu Q") and k.endswith("AVX-512 VNNI") for k in entry["kernels"]),
             "Missing AVX-512 VNNI or greedy sampler")
    for kind in ("warm","reset"):
        for row,task in zip(entry[kind],WORK[kind],strict=True):
            need("clock_ns" not in row,"Untimed probes")
            check_row(row,task,ref)
    need(list(entry["phases"])==list(layout),"Workload order")
    return {name:check_phase(name,pair,arm,entry["phases"][name],ref) for name in layout}


def paired(arms,key,scale):
    before=[g[A][key] for g in arms]
    after=[g[B][key] for g in arms]
    ratios=[x/y for x,y in zip(before,after,strict=True)]
    def split(arm):
        return median(r for r,g in zip(ratios,arms) if next(iter(g))==arm)
    return dict(default=median(before)/scale,gaps=median(after)/scale,paired=median(ratios),
                paired_savings=median(x-y for x,y in zip(before,after))/scale,
                ratios=ratios,wins=sum(x>y for x,y in zip(before,after)),
                default_first=split(A),gaps_first=split(B),
                four_launch_ratios=[sum(before[i:i+2])/sum(after[i:i+2]) for i in range(0,len(arms),2)])


def summary(entries,m,ref,pairs):
    groups={k:[{} for i in range(pairs)] for k in GROUPS}
    eight={A:0,B:0}
    for entry,(pair,arm,layout) in zip(entries,order(pairs),strict=True):
        facts=check_launch(entry,pair,arm,layout,ref,m)
        eight[arm]+=int(entry["eight"])
        for name,r in facts.items():
            groups[name][pair-1][arm]=r
    out={}
    for name,arms in groups.items():
        first=arms[0][A]
        out[name]=dict(requests=first["requests"],tokens=first["tokens"],
                       wall_s=paired(arms,"wall",1e9),calls=paired(arms,"calls",1),
                       first_ms=paired(arms,"first",1e6),finish_ms=paired(arms,"finish",1e6),
                       p95_first_ms=paired(arms,"p95_first",1e6),p95_finish_ms=paired(arms,"p95_finish",1e6))
    return dict(eight_row_launches=eight,workloads=out)


def verify(doc,h,m,ref):
    need(set(doc)=={"meta","launches","summary"} and type(doc["launches"]) is list,"Missing or invalid report")
    pairs=doc["meta"]["pairs"]
    v.equal(doc["meta"],metadata(h,m,pairs),"Metadata or score proof changed")
    result=summary(doc["launches"],m,ref,pairs)
    v.equal(doc["summary"],result,"Different paired arithmetic")
    return result


def brief(result):
    return {k:dict(paired=r["wall_s"]["paired"],wins=r["wall_s"]["wins"],
                   control_first=r["wall_s"]["default_first"],gaps_first=r["wall_s"]["gaps_first"],
                   calls=[r["calls"]["default"],r["calls"]["gaps"]]) for k,r in result["workloads"].items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--proof",type=Path,required=True)
    args=p.parse_args()
    h,m,_,ref=inputs(args.proof)
    result=verify(v.read(args.report.read_bytes()),h,m,ref)
    print("Verified",json.dumps(brief(result),sort_keys=True))
