"""Reconstruct sparse graph membership and every pre-sampling score row without model access."""
import argparse
from collections import Counter,deque
import json
from pathlib import Path
import re
import sys

import cases as c
from cases import need

BASIS={"tests/slot_replay.py":"3e4d167b9eef161c880b845c0b54e33dc70bbe849110d21806e1278529cc1c8a",
       "scripts/weight_cache.py":"7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
       "scripts/fetch_desktop.py":"92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034"}
SOURCES=(*BASIS,"scripts/local.py","scripts/bench_answers.py","scripts/bench_desktop.py",
         *("src/desktop/"+k for k in ("slots.hpp","slots.cmake","slot_server.inc","slot_order.inc",
                                      "slot_context.inc","slot_proof.hpp")))


def read(data):
    def pairs(items):
        r=dict(items)
        need(len(items)==len(r),"Repeated JSON field")
        return r
    def invalid(x):
        raise ValueError("Invalid JSON number "+x)
    return json.loads(data.decode(),object_pairs_hook=pairs,parse_constant=invalid)


def equal(found,want,label):
    need(json.dumps(found,sort_keys=True,allow_nan=False)==json.dumps(want,sort_keys=True,allow_nan=False),label)


def source(repo):
    result={name:c.sha((repo/name).read_bytes()) for name in SOURCES}
    need(all(result[k]==v for k,v in BASIS.items()),"Changed HTTP helper")
    return result


def valid(h):
    return type(h) is str and bool(re.fullmatch('[0-9a-f]{64}',h))


def metadata(variant,alias,profile,server,sources,avx2):
    need(variant in c.MODES and alias in c.MODELS and profile in c.SETS and valid(server),"Study profile")
    need(set(sources)==set(SOURCES) and all(map(valid,sources.values())) and type(avx2) is bool,"Source manifest")
    need(all(sources[k]==v for k,v in BASIS.items()),"Protocol sources")
    width,size,gguf=c.MODELS[alias]
    return dict(format="gap62-1",variant=variant,profile=profile,alias=alias,model_bytes=size,
                model_sha256=gguf,width=width,server_sha256=server,source=sources,avx2=avx2,
                cpus=c.CPUS,mask="0x15",weights="repack",threads=3,ctx=256,
                tools={k:c.sha((c.HERE/k).read_bytes()) for k in ("cases.py","verify.py","run.py")})


def controls(arm,avx2):
    expected=dict(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_TEST_IDS="1",LLMCPU_GREEDY="1",LLMCPU_TEST_SLOT_LOGITS="1")
    if arm!="solo": expected.update(LLMCPU_SLOT_POLICY="pool8")
    if arm=="gaps": expected.update(LLMCPU_SLOT_GAPS="1")
    if avx2: expected.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    return expected


def flags(arm):
    slots=1 if arm=="solo" else 8
    return f"""--offline --no-webui --no-mmproj --host 127.0.0.1 --port PORT --threads-http 8
        --metrics --slots --parallel {slots} --cont-batching --no-kv-unified -c {slots*256}
        --batch-size {slots*256} --ubatch-size 256 --fit off -t 3 -tb 3 --cpu-mask 0x15
        --cpu-mask-batch 0x15 -ngl 0 --device none --reasoning off --no-cache-prompt --no-context-shift
        --ctx-checkpoints 0 --cache-ram 0 --no-log-prefix --no-log-timestamps --no-warmup""".split()


def parse_scores(launch,m,inputs):
    profile,width,variant=m["profile"],m["width"],m["variant"]
    arm=launch["arm"]
    slots=1 if arm=="solo" else 8
    lines=launch["trace"]
    need(type(lines) is list and all(type(s) is str and s.startswith(("llmcpu slots ","llmcpu gaps ")) for s in lines),
         "Unexpected score trace entry")
    trace=deque(lines)
    pending=[deque() for _ in range(slots)]
    scores={}
    turns={}
    schedule=c.specs(profile)
    for specification,row in zip(schedule,launch["rows"],strict=True):
        phase,key,s,n,cap=specification
        slot=0 if arm=="solo" else s
        ids=row["tokens"]
        need(c.valid_ids(ids,width) and len(ids)==cap,"Token count for "+key)
        equal(row,dict(case=key,slot=slot,prompt_n=n,output_n=cap,input_sha256=c.digest(inputs[key]),
                       output_sha256=c.digest(ids),tokens=ids),"Wrong request or output hash for "+key)
        scores[key]=[]
        turns[key]=ids
        pending[slot].extend((phase,key,n,cap,i) for i in range(cap))
    phases=list(c.waves(profile))
    graphs=Counter()
    gaps=Counter()
    gap_masks=set()
    observed={}
    current=-1
    active=set()
    refill=False
    max_pos=0
    while trace:
        view=trace.popleft().split()
        need(len(view)==10 and view[:3]==["llmcpu","slots","view"],["Missing view",view])
        mode,n,first,start,prompt,outputs,prompts=map(int,view[3:])
        need(mode==(0 if arm=="solo" else 8) and 0<=first<slots and prompt in (0,1),"Policy or first slot")
        owners=[first]
        marker=False
        if prompt:
            need(0<n<=254 and n==prompts and start==0 and outputs==1,"Fragmented or batched prompt")
        else:
            need(0<start<256 and 1<=n<=slots and n==outputs and prompts==0,"Generation position or width")
            if n>1:
                need(trace,"Incomplete generation trace")
                if trace[0].startswith("llmcpu gaps "):
                    marker=True
                    gap=trace.popleft().split()
                    need(arm=="gaps" and gap[:4]==["llmcpu","gaps",variant,str(n)] and len(gap)==n+4,
                         ["Wrong gap label or width",gap])
                    owners=list(map(int,gap[4:]))
                    steps=[y-x for x,y in zip(owners,owners[1:])]
                    need(owners[0]==first and owners[-1]<slots and min(steps)>0 and max(steps)>1,
                         ["Gap must be ascending and noncontiguous",owners])
                    need(variant=="rows" or len(set(steps))==1,"Non-arithmetic stride group")
                else:
                    owners=list(range(first,first+n))
                    need(owners[-1]<slots,"Unexpected contiguous group")
                need(trace and trace.popleft()==f"llmcpu slots order {n} 3","Missing ordered projection")
        graphs[outputs]+=1
        phase=None
        for j,expected in enumerate(owners):
            words=trace.popleft().split() if trace else []
            need(len(words)==8 and words[:3]==["llmcpu","slots","scores"] and valid(words[-1]),
                 ["Missing score vector",words])
            owner,pos,is_prompt,w=map(int,words[3:7])
            need(owner==expected and w==width and pending[owner],"Unexpected owner, width or history")
            group,key,size,steps,i=pending[owner].popleft()
            need(phase is None or phase==group,"Mixed synchronization waves")
            phase=group
            rank=phases.index(phase)
            need(rank==current or (rank==current+1 and not active),"Crossed barrier while a request remained active")
            current=rank
            need(prompt==is_prompt==int(i==0) and pos==size-1+i and 0<=pos<256,
                 ["Prompt or token position",key,i,pos])
            max_pos=max(max_pos,pos)
            if prompt:
                need(n==size and owner not in active,"New prompt entered an active slot")
                if key=="replacement" and active: refill=True
                active.add(owner)
            else:
                need(owner in active and (j>0 or start==pos),"Missing prior prompt or wrong first position")
            if group in ("warm","reset"):
                need(outputs==1 and len(active)==1,"Reset mixed with pending work")
            if i+1==steps: active.remove(owner)
            scores[key].append(words[-1])
        if marker:
            gaps[n]+=1
            gap_masks.add(tuple(owners))
        if not prompt and tuple(owners)==c.SETS[profile].get(phase):
            observed[phase]=observed.get(phase,0)+1
    need(not active and not any(pending) and current==len(phases)-1,"Missing score rows")
    total=sum(map(len,scores.values()))
    calls=sum(graphs.values())
    need(sum(n*k for n,k in graphs.items())==total,"Incorrect score count")
    equal(launch["metrics"],dict(calls=calls,prompt=sum(map(len,inputs.values())),tokens=total),"Metrics disagree")
    need(type(launch["ordered"]) is int and launch["ordered"]==int(any(k>1 for k in graphs)),"Ordered marker")
    need(type(launch["eight"]) is int and launch["eight"]==int(8 in graphs),"Eight-row marker")
    expected=[i for ids in turns.values() for i in ids]
    actual=launch["delivered"]
    need(c.valid_ids(actual,width) and (actual==expected if arm=="solo" else Counter(actual)==Counter(expected)),
         "Different delivered IDs")
    result=dict(calls=calls,rows=total,fp32=total*width,max_position=max_pos,
                widths={str(k):n for k,n in sorted(graphs.items())},gap_widths={str(k):n for k,n in sorted(gaps.items())},
                masks=[list(k) for k in sorted(gap_masks)],full_wave=observed,live_replacement=refill)
    return result,{key:(turns[key],scores[key]) for key in turns}


def differences(a,b):
    result={}
    for key,(ids,fp) in a.items():
        other,rows=b[key]
        tokens=[i for i,(x,y) in enumerate(zip(ids,other,strict=True)) if x!=y]
        changed=[i for i,(x,y) in enumerate(zip(fp,rows,strict=True)) if x!=y]
        if tokens or changed:
            first=tokens[0] if tokens else len(ids)
            result[key]=dict(ids=tokens,score_rows=changed,same_history=[i for i in changed if i<=first])
    return result


def evaluate(doc):
    m=doc["meta"]
    equal(m,metadata(m["variant"],m["alias"],m["profile"],m["server_sha256"],m["source"],m["avx2"]),"Metadata")
    inputs=c.inputs(m["profile"],doc["tokenization"],m["width"])
    stats={}
    diffs={}
    controls_ok={}
    problems=[]
    for arm,entry in zip(c.ARMS,doc["launches"],strict=True):
        need(arm==entry["arm"],"Arm order")
        equal(entry["controls"],controls(arm,m["avx2"]),"Wrong environment for "+arm)
        equal(entry["flags"],flags(arm),"Wrong server options")
        need(entry["input_digest"]==c.digest(inputs),"Input tokenization mismatch")
        kernels=entry["kernels"]
        need(kernels and all(type(s) is str and s.startswith("llmcpu ") for s in kernels),"Missing CPU evidence")
        if m["avx2"]: need(not any("VNNI" in s or "AVX-512" in s for s in kernels),"Unexpected wide execution")
        stats[arm],rows=parse_scores(entry,m,inputs)
        if arm=="solo":
            gold=rows
        else:
            diffs[arm]=differences(gold,rows)
        controls_ok[arm]=all(value==rows[next(iter(rows))] for key,value in rows.items()
                             if key.startswith(("reset-","warm-")))
        if m["profile"]=="full":
            status=entry.get("overflow")
            need(type(status) is str and "HTTP 400" in status and "257" in status and "256" in status
                 and "context" in status.lower(),"Expected a 257-ID rejection")
            if arm!="solo" and not stats[arm]["live_replacement"]: problems.append(arm+" missed live refill")
        else:
            need("overflow" not in entry,"Unexpected overflow trial")
    targets={"even3"}
    if m["variant"]=="rows": targets.add("irregular3")
    if m["profile"]=="full":
        targets.update(("edges","middle","step3","even4","odd4","contiguous","boundary"))
        if m["variant"]=="rows": targets.update(("irregular4","holes5","holes6","holes7"))
    missing=sorted(targets-stats["gaps"]["full_wave"].keys())
    if missing: problems.append(["missing full occupancy",missing])
    for arm in ("pool8","gaps"):
        if not any(int(k)>1 for k in stats[arm]["widths"]):
            problems.append(arm+" no ordered graph")
    return dict(passed=not any(diffs.values()) and all(controls_ok.values()) and not problems,
                stats=stats,probe_consistency=controls_ok,differences=diffs,coverage=problems)


def check(path,server=None,repo=None):
    doc=read(path.read_bytes())
    need(set(doc)=={"meta","launches","tokenization","result"},"Unexpected top-level keys")
    if server: need(server==doc["meta"]["server_sha256"],"Expected a different build")
    if repo: equal(source(repo),doc["meta"]["source"],"Source drift")
    result=evaluate(doc)
    equal(result,doc["result"],"Reconstructed result differs")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--server-sha")
    p.add_argument("--repo",type=Path)
    p.add_argument("--review",action="store_true")
    args=p.parse_args()
    result=check(args.path,args.server_sha,args.repo)
    print("PASS" if result["passed"] else "REJECT",json.dumps(result,sort_keys=True))
    if not args.review and not result["passed"]: sys.exit(1)
