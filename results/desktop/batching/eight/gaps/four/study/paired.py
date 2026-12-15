"""Paired HTTP workload checks for four-slot default and indexed controls."""
from statistics import median

import audit
import work as w
from work import need, equal

A,B="default","gaps"
GROUPS=("sparse","contiguous","natural")


def order(pairs):
    need(type(pairs) is int and pairs in (4,6),"Use four or six complete pairs")
    for i in range(pairs):
        offset=i//2
        for arm in ((A,B) if i in (0,3,5) else (B,A)):
            yield i+1,arm,list(GROUPS[offset:]+GROUPS[:offset])


def layout(ctx,pair,group):
    waves=w.waves(ctx)
    def rotated(seq):
        n=((pair-1)//2*2)%len(seq)
        return seq[n:]+seq[:n]
    if group=="natural": return {"natural":rotated(waves["natural"])}
    if group=="contiguous": return {"mask-15":waves["mask-15"]}
    need(group=="sparse","Unknown interval")
    return {k:waves[k] for k in rotated(w.SPARSE)}


def metadata(h,m,ctx,pairs):
    list(order(pairs))
    need(type(ctx) is int and ctx in w.CONTEXTS,"Expected 256 or 512 cells per slot")
    return dict(format="four64-time-1",proof_sha256=h,profile=m,ctx=ctx,pairs=pairs,clock="perf_counter")


def phase(group,data,ctx,pair,m,ids,arm,gold):
    expected=layout(ctx,pair,group)
    need(set(data)=={"waves","starts_ns","metrics","wall_ns"} and list(data["waves"])==list(expected),
         "Interval layout or workload")
    starts=data["starts_ns"]
    previous=-1
    durations={}
    refills=0
    finishes=[]
    prompts=total=minimum=0
    for (name,jobs),zero in zip(expected.items(),starts,strict=True):
        need(type(zero) is int and (zero==0 if previous<0 else previous<zero),"Barrier order")
        rows=data["waves"][name]
        audit.check_rows(name,jobs,rows,arm,m,ids,True)
        closed={}
        last=-1
        for row in rows:
            k,s=row["case"],row["slot"]
            equal(audit.fields(row),gold[k],"Answer or stop changed for "+k)
            clocks=row["clock_ns"]
            need(type(clocks) is list and len(clocks)==2,"Missing request clocks")
            a,b=clocks
            need(type(a) is type(b) is int and zero<=a<b<10**12 and a>=closed.get(s,zero),"Bad HTTP clocks")
            if name=="natural":
                need(a>=last,"Broken chat chronology")
                if s in closed and any(t["slot"]!=s and t["clock_ns"][0]<a<t["clock_ns"][1] for t in rows):
                    refills+=1
            last=a
            closed[s]=b
            total+=row["output_n"]
            prompts+=row["prompt_n"]
            durations[k]=b-a
            finishes.append(b)
        previous=max(closed.values())
        minimum+=len(rows)+max(r["output_n"] for r in rows)-1
    equal(data["wall_ns"],previous,"Wrong wall clock")
    calls=data["metrics"]["calls"]
    equal(data["metrics"],dict(calls=calls,prompt=prompts,tokens=total),"Incorrect work totals")
    need(type(calls) is int and minimum<=calls<total,"Expected grouped work")
    if group=="natural": need(refills>0,"No active chat refill")
    values=list(durations.values())
    def p95(items):
        return sorted(items)[(95*len(items)+99)//100-1]
    return dict(wall=previous,calls=calls,requests=len(durations),tokens=total,prompt=prompts,refills=refills,
                latency=median(values),p95_latency=p95(values),finish=median(finishes),by_key=durations)


def launch(entry,ctx,pair,arm,sequence,m,ids,gold):
    need(set(entry)=={"arm","ctx","flags","controls","input_digest","warm","reset","ordered","kernels","pair",
                     "intervals"},"Unexpected timed launch fields")
    audit.header(entry,m,arm,ctx,ids,True)
    equal(entry["pair"],pair,"Wrong pair")
    equal(list(entry["intervals"]),sequence,"Unexpected interval order")
    for probe in ("warm","reset"):
        audit.check_rows(probe,w.waves(ctx)[probe],entry[probe],arm,m,ids)
        for row in entry[probe]:
            equal(audit.fields(row),gold[row["case"]],"Probe response changed")
    return {key:phase(key,entry["intervals"][key],ctx,pair,m,ids,arm,gold) for key in sequence}


def paired(groups,key,scale):
    before=[g[A][key] for g in groups]
    after=[g[B][key] for g in groups]
    ratios=[x/y for x,y in zip(before,after,strict=True)]
    by_order=lambda arm:median(r for r,g in zip(ratios,groups) if next(iter(g))==arm)
    return dict(default=median(before)/scale,gaps=median(after)/scale,paired=median(ratios),
                saved=median(x-y for x,y in zip(before,after))/scale,wins=sum(r>1 for r in ratios),ratios=ratios,
                default_first=by_order(A),gaps_first=by_order(B),
                blocks=[sum(before[i:i+2])/sum(after[i:i+2]) for i in range(0,len(groups),2)])


def summary(entries,ctx,pairs,m,ids,gold):
    data={key:[{} for _ in range(pairs)] for key in GROUPS}
    for e,(pair,arm,sequence) in zip(entries,order(pairs),strict=True):
        result=launch(e,ctx,pair,arm,sequence,m,ids,gold)
        for k,r in result.items(): data[k][pair-1][arm]=r
    out={}
    for k,groups in data.items():
        ref=groups[0][A]
        by_key=[{a:z["by_key"] for a,z in g.items()} for g in groups]
        out[k]=dict(requests=ref["requests"],prompt=ref["prompt"],tokens=ref["tokens"],
                    wall_s=paired(groups,"wall",1e9),calls=paired(groups,"calls",1),
                    latency_ms=paired(groups,"latency",1e6),p95_latency_ms=paired(groups,"p95_latency",1e6),
                    finish_ms=paired(groups,"finish",1e6),
                    rates={a:dict(requests_s=median(g[a]["requests"]*1e9/g[a]["wall"] for g in groups),
                                  ids_s=median(g[a]["tokens"]*1e9/g[a]["wall"] for g in groups),
                                  refills=median(g[a]["refills"] for g in groups)) for a in (A,B)},
                    per_request_ms={key:paired(by_key,key,1e6) for key in ref["by_key"]})
    return out


def verify(body,proof):
    h,m,raw,refs,_=audit.proof(proof)
    doc=w.read(body)
    need(set(doc)=={"meta","launches","result"},"Incomplete timing")
    ctx,pairs=doc["meta"]["ctx"],doc["meta"]["pairs"]
    equal(doc["meta"],metadata(h,m,ctx,pairs),"Timing proof or context changed")
    result=summary(doc["launches"],ctx,pairs,m,w.inputs(m,raw),refs[ctx])
    equal(result,doc["result"],"Paired arithmetic or metadata mismatch")
    return result


def brief(result):
    return {k:dict(ratio=t["wall_s"]["paired"],wins=t["wall_s"]["wins"],
                   default_first=t["wall_s"]["default_first"],gaps_first=t["wall_s"]["gaps_first"],
                   calls=[t["calls"]["default"],t["calls"]["gaps"]]) for k,t in result.items()}
