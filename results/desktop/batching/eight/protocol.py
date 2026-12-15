"""Model-free protocol checks for the private eight-slot experiment."""
from collections import Counter, deque
import math
import re
from statistics import median

ARMS=("solo","exact","pool8","cap4")
MODE={"solo":0,"exact":2,"pool8":8,"cap4":9}
SLOTS={"solo":1,"exact":4,"pool8":8,"cap4":8}
LIMIT={"solo":1,"exact":4,"pool8":8,"cap4":4}
TASKS=("prose","json","merge","utf8","trace","order","join","sort",
       "multiply","arithmetic","code","es","zh","set","timeline","hex",
       "ja","missing","suffix","yaml","sql","prefix","units","classify","python","quotes")
SHIFTS=(0,7,2,5,1,6,3,4,7,6,5,4,3,2,1,0,1,5,3,7,0,6,2,4,2,6)
WAVES=(8,7,6,5)
# Equal work in every arm. Eight repetitions test every slot after it
# has previously held another prompt, even on the smaller controls.
PROBES=8
PROBE_STEPS=4
CTX=256
MODELS={
    "qwen3-0.6b":(151936,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe":(49155,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}


def require(valid,label):
    if not valid:
        raise ValueError(label)


def sha(value):
    return type(value) is str and bool(re.fullmatch("[0-9a-f]{64}",value))


def order(round_id):
    # Four rounds balance position and each directed adjacent arm pair.
    return [ARMS[(x+round_id)%4] for x in (0,1,3,2)]


def rotation(items,index):
    start=index%len(items)
    return items[start:]+items[:start]


def parse_scores(lines,turns,arm,width):
    """Accept only contiguous generation windows and whole prompts."""
    slots=SLOTS[arm]
    pending=[deque() for _ in range(slots)]
    for t in turns:
        require(0<=t["slot"]<slots and t["output_n"]>0,"Request shape")
        t["scores_sha256"]=[]
        for i in range(t["output_n"]):
            pending[t["slot"]].append((t,i))
    trace=deque(line.split()[2:] for line in lines if line.startswith("llmcpu slots "))
    counts=Counter()
    active=set()
    finished=set()
    refills=probes=0
    while trace:
        view=trace.popleft()
        require(len(view)==8 and view[0]=="view","Missing render view")
        mode,n,slot,start,prompt,outputs,prompts=map(int,view[1:])
        require(mode==MODE[arm] and 0<=slot<slots and prompt in (0,1),"Policy or slot")
        if prompt:
            require(start==0 and 0<n<=CTX and n==prompts and outputs==1,"Segmented or joint prompt")
        else:
            require(0<start<CTX and 1<=n<=LIMIT[arm] and slot+n<=slots and
                    n==outputs and prompts==0,"Invalid generation window")
            if n>1:
                require(trace and trace.popleft()==["order",str(n),"3"],"Missing projection order")
        for j in range(outputs):
            item=trace.popleft() if trace else []
            require(len(item)==6 and item[0]=="scores" and sha(item[-1]),"Missing full score row")
            owner,pos,is_prompt,w=map(int,item[1:5])
            require(owner==slot+j and 0<=owner<slots and w==width and bool(pending[owner]),
                    "Score owner or width")
            task,index=pending[owner].popleft()
            require(is_prompt==prompt==int(index==0) and pos==task["prompt_n"]-1+index and 0<=pos<CTX,
                    "Changed history for "+task["case"])
            require((n==task["prompt_n"] if prompt else j>0 or pos==start),"Prompt length or first position")
            if task["case"]=="probe":
                require(outputs==1 and not active,"Warm or reset probe mixed into active queue")
                probes+=1
            else:
                if not j:
                    counts[outputs]+=1
                if prompt:
                    require(owner not in active,"Duplicate start")
                    refills+=int(owner in finished and bool(active))
                    active.add(owner)
                require(owner in active,"Missing start")
                if index+1==task["output_n"]:
                    active.remove(owner)
                    finished.add(owner)
            task["scores_sha256"].append(item[-1])
    require(not any(pending) and not active,"Incomplete score stream")
    return dict(widths=dict(counts),probe_views=probes,active_refills=refills)


def nearest(values,q=.95):
    return sorted(values)[math.ceil(len(values)*q)-1]


def timing(groups,arm):
    runs=[g[arm] for g in groups]
    rows=[r for run in runs for r in run["rows"]]
    result={"ids_s":median(r["ids_s"] for r in runs),
            "wall_s":median(r["wall_s"] for r in runs),
            "calls":median(r["calls"] for r in runs),
            "refills":median(r["refills"] for r in runs)}
    for metric in ("ttft_s","latency_s","completed_s"):
        samples=[r[metric] for r in rows]
        result[metric]=median(samples)
        result[metric[:-2]+"_p95_s"]=nearest(samples)
    for base in ("solo","exact","cap4"):
        ratios=[g[base]["wall_s"]/g[arm]["wall_s"] for g in groups]
        result["vs_"+base]={"paired_median":median(ratios),"wins":sum(x>1 for x in ratios),
                            "pairs":len(ratios)}
    return result


def summary(doc):
    groups=doc["rounds"]
    if not doc["logit_audit"]:
        return {arm:timing(groups,arm) for arm in ARMS}
    width=MODELS[doc["model"]][0]
    ids=sum(g["solo"]["output_ids"] for g in groups)
    seen=sorted({int(x) for g in groups for x in g["pool8"]["widths"] if int(x)>4})
    return dict(width=width,ids_per_arm=ids,fp32_per_arm=width*ids,wide_graphs=seen)


def validate(doc):
    width,digest=MODELS[doc["model"]]
    require(doc["gguf_sha256"]==[digest] and sha(doc["server_sha256"]),"Model or server identity")
    cpus=doc["cpus"]
    cap=16 if doc["model"]=="granite-moe" else 256
    require(cpus==sorted(set(cpus)) and 1<=len(cpus)<=cap and 0<=min(cpus)<=max(cpus)<512 and
            doc["mask"]==hex(sum(1<<i for i in cpus)),"CPU set")
    require(doc["weights"] in ("mapped","repack") and type(doc["forced_avx2"]) is bool,"Settings")
    scenario,n,steps=doc["scenario"],doc["requests"],doc["steps_base"]
    scores=doc["logit_audit"]
    require(type(scores) is bool and doc["slot_ctx"]==CTX and 6<=steps<=80,"Workload")
    require((scenario in ("queue","pressure") and n in (16,24)) or
            (scenario=="widths" and scores and n==sum(WAVES)),"Request count")
    expected=dict(zip(TASKS[:n],(steps+d for d in SHIFTS[:n]),strict=True))
    total=sum(expected.values())
    groups=doc["rounds"]
    require(groups and list(groups[0])==order(0),"Missing reference")
    ref=groups[0]["solo"]
    gold={r["case"]:r for r in ref["rows"]}
    require(set(gold)==set(expected) and len({r["input_sha256"] for r in gold.values()})==n,
            "Need unique prompts")
    for j,group in enumerate(groups):
        require(list(group)==order(j),"Unexpected arm order")
        for arm,run in group.items():
            slots=SLOTS[arm]
            rows=run["rows"]
            require(run["slots"]==slots and len(rows)==n and {r["case"] for r in rows}==set(expected),
                    "Queue coverage")
            require(sha(run["probe_sha256"]) and run["probe_sha256"]==ref["probe_sha256"],"Reset probe")
            require(run["output_ids"]==total and 1<=run["busy_per_call"]<=slots and
                    run["calls"]<=total<=n+LIMIT[arm]*(run["calls"]-n),"Decode counters")
            require(type(run["eight_graph"]) is bool and (not run["eight_graph"] or arm=="pool8"),
                    "Width trace")
            if arm=="solo":
                require(run["calls"]==total and not run["refills"],"Serial reference")
            else:
                require(run["calls"]<total and 0<=run["refills"]<=n-slots,"No grouping")
                if scenario!="widths":
                    require(run["refills"]>0,"No live replacement")
            require(run["kernels"] and all(re.fullmatch("[A-Za-z_0-9 -]+",op) for op in run["kernels"]),
                    "Dispatch labels")
            if doc["forced_avx2"]:
                require(any("AVX2" in op for op in run["kernels"]) and
                        not any("VNNI" in op or "AVX-512" in op for op in run["kernels"]),"AVX2 dispatch")
            require(run["changed_requests"]==run["different_ids"]==0,"Changed delivery")
            starts={}
            ended={}
            for row in rows:
                slot,key=row["slot"],row["case"]
                starts.setdefault(slot,key)
                original=gold[key]
                require(0<=slot<slots and row["output_n"]==expected[key] and
                        0<row["prompt_n"]<=CTX-expected[key]-2 and
                        row["prompt_n"]==original["prompt_n"],"Request shape")
                require(not row["different_ids"] and
                        all(sha(row[k]) and row[k]==original[k] for k in ("input_sha256","output_sha256")),
                        "Mismatched inputs or delivery")
                if scores:
                    hashes=row["scores_sha256"]
                    require(not row["different_vectors"] and len(hashes)==expected[key] and
                            hashes==original["scores_sha256"] and all(map(sha,hashes)),"FP32 mismatch")
                else:
                    require("scores_sha256" not in row and 0<row["ttft_s"]<=row["latency_s"] and
                            row["queue_s"]>=ended.get(slot,0) and
                            math.isclose(row["completed_s"],row["latency_s"]+row["queue_s"]),"HTTP timing")
                    ended[slot]=row["completed_s"]
            require(starts==dict(enumerate(rotation(TASKS[:n],j)[:slots])),"Initial client assignment")
            if scores:
                require("wall_s" not in run and run["different_vectors"]==run["different_vectors_same_input"]==0,
                        "Score isolation")
                counts={int(k):v for k,v in run["widths"].items()}
                require(all(1<=k<=LIMIT[arm] and type(v) is int and v>0 for k,v in counts.items()),
                        "Unexpected grouped width")
                require(counts.get(1,0)>=n and sum(counts.values())==run["calls"] and
                        sum(k*v for k,v in counts.items())==total and
                        run["probe_views"]==2*PROBES*PROBE_STEPS,"Graph coverage")
                require(bool(counts.get(8))==run["eight_graph"],"Missing eight-row graph trace")
                require(0<=run["active_refills"]<=n-slots,"Active reuse")
                if arm!="solo" and scenario!="widths":
                    require(run["active_refills"]>0,"No active refill in graph trace")
            else:
                wall=run["wall_s"]
                require(max(ended.values())==wall and math.isclose(total/wall,run["ids_s"]) and
                        math.isclose(n/wall,run["requests_s"]),"Makespan")
    require(doc["summary"]==summary(doc),"Incorrect summary")
    if scores:
        require(8 in doc["summary"]["wide_graphs"],"No eight-row score proof")
        if scenario=="widths":
            require(doc["summary"]["wide_graphs"]==[5,6,7,8],"Width sweep missed a size")
    return {k:(r["input_sha256"],r["output_sha256"]) for k,r in gold.items()}


def paired(proof,doc):
    require(proof["logit_audit"] and not doc["logit_audit"],"Need score and timing reports")
    for field in ("model","weights","server_sha256","gguf_sha256","forced_avx2","cpus","slot_ctx",
                  "requests","steps_base","scenario"):
        require(proof[field]==doc[field],"Incompatible "+field)
    require(validate(proof)==validate(doc),"Score and timing IDs differ")
