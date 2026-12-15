"""Offline synthetic traces using fixed proposal positions independent of audit.plan."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import audit as a

# [prompt length, generated length, absolute prompt+generation offset -> proposal]
TESTS={
    "database": (32,10,{32:51577,34:9800,36:306,38:7862}),
    "weather": (10,64,dict(zip(range(45,73,2),
        [11122,16721,484,26751,4022,72500,306,4857,11,16721,316,1701,18587,93292],strict=True))),
    "merge": (19,96,{37:6365,50:44041,53:1309,55:1588,91:32958,93:1849,95:271,107:32958})
}


def simulate(task,arm,scored):
    key=task["key"]
    length,n,offers=TESTS[key]
    prompt,ids=task["prompt"],task["output"]
    a.need((len(prompt),len(ids))==(length,n),"Unexpected fixture")
    proposed=0
    accepted=0
    width="0" if arm=="direct" else arm
    trace=[f"llmcpu mxexact configured {width} proof {int(scored)}"]
    if scored and arm!="direct":
        trace.extend(["llmcpu mxexact input 0 0","llmcpu mxexact input 1 0","llmcpu mxexact graph 2 0 0 0 0 0 207 9"])
    if scored:
        pp=128 if length==32 else 0
        trace.append(f"llmcpu slots view 0 {length} 0 0 1 1 {length}")
        trace.extend(f"llmcpu mxexact input {i} {t}" for i,t in enumerate(prompt))
        trace.append(f"llmcpu mxexact graph {length} 0 0 0 {pp} {pp} 207 9")
        trace.append(f"llmcpu slots scores 0 {length-1} 1 201088 {task['scores'][0]}")
    trace.append(f"llmcpu delivered {ids[0]}")
    i=0
    while i<n-1:
        start=length+i
        proposal=offers.get(start) if arm!="direct" else None
        pair=proposal is not None
        hit=proposal==ids[i+1]
        size=2 if pair else 1
        if scored:
            trace.extend([f"llmcpu slots view 0 {size} 0 {start} 0 {size} 0",
                          f"llmcpu mxexact input 0 {ids[i]}"])
            if pair: trace.append(f"llmcpu mxexact input 1 {proposal}")
        if pair and not proposed: trace.append("llmcpu verification order 15")
        if scored:
            trace.append(f"llmcpu mxexact graph 2 {start} 2 15 0 {width} 216 0" if pair else
                         "llmcpu mxexact graph 1 0 0 0 0 0 216 0")
        if pair: trace.append("llmcpu verified batch 2")
        if scored:
            trace.append(f"llmcpu slots scores 0 {start} 0 201088 {task['scores'][i+1]}")
            if pair:
                digest=task["scores"][i+2] if hit else "a"*64
                trace.append(f"llmcpu slots scores 0 {start+1} 0 201088 {digest}")
        trace.append(f"llmcpu delivered {ids[i+1]}")
        if hit: trace.append(f"llmcpu delivered {ids[i+2]}")
        i+=1+hit
        proposed+=pair
        accepted+=hit
    return dict(events=trace,kernels=sorted(a.PRODUCTS),ids=list(ids),prompt_n=length,offered=proposed,
                accepted=accepted,text_sha256="c"*64,setup_s=4,wall_s=10 if arm=="64" else 11,
                ttft_s=1,predicted_ms=8,prompt_ms=2,cache_n=0)


def test(root):
    for key in a.CASES:
        n=TESTS[key][1]
        task=a.reference(root,key,n)
        meta=dict(case=key,steps=n,model_sha256=a.PIN,server_sha256=a.SERVER,source_sha256=a.BUILD,
                  control_sha256=a.PINS["control"],history_sha256=a.PINS["proof"],workers=[0,2,4],
                  context=1024,layout="mapped",minimum=3,max_draft=1,version=2)
        scored={arm:simulate(task,arm,True) for arm in ["direct","0","64","480"]}
        proof=dict(meta=meta,scores=True,baseline=None,trial=None,proof_sha256=None,rounds=[scored],summary=None)
        raw=json.dumps(proof).encode()
        lost=a.verify(a.parse(raw),task)
        a.need(len(lost)==(4 if key=="merge" else 0),"Discard count")
        order=[("0","64"),("64","0"),("64","0"),("0","64")]
        pairs=[{arm:simulate(task,arm,False) for arm in group} for group in order]
        timing=dict(meta=meta,scores=False,baseline="0",trial="64",proof_sha256=sha256(raw).hexdigest(),
                    rounds=pairs,summary=a.statistics(pairs,"0","64"))
        a.verify(timing,task,raw)
        a.need(timing["summary"]["decode_s"]["base_first"]==10/9,"Decode ratio")
        print("Fixture",key,"passed",scored["64"]["offered"],"offers",len(lost),"discarded")
        if key!="database":
            if key=="merge":
                data=scored["64"]["events"]
                i=next(i for i,line in enumerate(data) if line.endswith("a"*64))
                replace_reject(data,i,data[i][:-1]+"0",lambda:a.verify(proof,task))
            continue
        check=lambda:a.verify(proof,task)
        events=scored["64"]["events"]
        for find in ("mxexact graph 32 ","mxexact graph 1 ","mxexact graph 2 32","mxexact graph 2 0",
                     "mxexact input 1 51577","delivered 316","slots scores 0 32","slots scores 0 33",
                     "verified batch","order 15","configured 64","slots view"):
            i=next(i for i,line in enumerate(events) if find in line)
            replace_reject(events,i,events[i][:-1]+"?",check)
        replace_reject(scored["64"]["ids"],0,2,check)
        replace_reject(scored["64"],"accepted",5,check)
        replace_reject(scored["64"],"text_sha256","d"*64,check)
        replace_reject(scored["64"],"kernels",[],check)
        check_time=lambda:a.verify(timing,task,raw)
        replace_reject(timing["summary"]["wall_s"],"wins",0,check_time)
        replace_reject(timing,"proof_sha256","0"*64,check_time)
        replace_reject(pairs,0,dict(reversed(list(pairs[0].items()))),check_time)
        replace_reject(pairs[2]["64"],"wall_s",0,check_time)
        replace_reject(pairs[2]["64"],"ttft_s",12,check_time)
        replace_reject(pairs[2]["0"],"text_sha256","b"*64,check_time)
    print("Tampered trace, identities, discarded score, delivery, launch order and summary rejected")


def replace_reject(obj,key,new,check):
    old=obj[key]
    obj[key]=new
    try:
        check()
    except ValueError:
        obj[key]=old
        return
    raise RuntimeError(f"Accepted changed {key!r}")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("."))
    test(parser.parse_args().repo)
