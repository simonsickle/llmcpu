"""Independently validate retained HTTP evidence without model access."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

MODELS={
    "qwen2.5-1.5b":(151936,"6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b":(151936,"3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "qwen3-0.6b":(151936,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe":(49155,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
TASKS=("prose","json","merge","utf8","trace","order","join","sort")
SHIFTS=(0,7,2,5,1,6,3,4)


def require(ok,label):
    if not ok:
        raise ValueError(label)


def sha(value):
    return type(value) is str and bool(re.fullmatch("[0-9a-f]{64}",value))



def validate_shape(doc):
    width,gguf=MODELS[doc["model"]]
    require(doc["gguf_sha256"]==[gguf] and sha(doc["server_sha256"]),"Files")
    cpus=doc["cpus"]
    require(cpus and cpus==sorted(set(cpus)),"CPU list")
    if "mask" in doc:
        require(doc["mask"]==hex(sum(1<<c for c in cpus)),"Worker mask")
    require(doc["slot_ctx"]==(512 if doc.get("scenario")=="boundary" else 256),"Context")
    if doc.get("forced_avx2"):
        for group in ([doc["runs"]] if doc.get("natural") else doc["rounds"]):
            for arm in group.values():
                require(any("AVX2" in k for k in arm["kernels"]) and not any(
                    "VNNI" in k or "AVX-512" in k for k in arm["kernels"]),"AVX2 dispatch")
    return width


def views(run,name,slots,extra):
    widths={int(k):v for k,v in run["group_widths"].items()}
    outputs={int(k):v for k,v in run["output_widths"].items()}
    for counts in (widths,outputs):
        require(all(1<=size<=slots and type(count) is int and count>0
                    for size,count in counts.items()),"Histogram")
    require(sum(outputs.values())==run["views"],"View count")
    require(sum(n*c for n,c in outputs.items())==run["output_ids"]+extra,"Output count")
    require((name=="exact")==bool(widths),"Ordered mode")
    if name!="native":
        require(widths=={n:c for n,c in outputs.items() if n>1} and not run["mixed_views"],"Graph shapes")
    require(0<=run["singleton_ge256"]<=run["rows_ge256"],"Late rows")
    if name!="native":
        require(run["singleton_ge256"]==run["rows_ge256"],"Attention cutoff")


def natural(doc):
    width=validate_shape(doc)
    require(doc["width"]==width and set(doc["runs"])=={"solo","exact"},"Natural references")
    reference={}
    for name in ("solo","exact"):
        run=doc["runs"][name]
        slots=run["slots"]
        require(slots==1 if name=="solo" else slots in (2,4),"Slots")
        require(len(run["rows"])==len({r["case"] for r in run["rows"]})==8,"Question coverage")
        total=sum(r["output_n"] for r in run["rows"])
        require(total==run["output_ids"] and doc["fp32_scores_per_arm"]==width*total,"Score count")
        require(run["eos"]==sum(r["stop"]=="eos" for r in run["rows"])>0,"No natural EOS")
        views(run,name,slots,0)
        require((name=="exact")==bool(run["reused_while_active"]),"Live reuse")
        for r in run["rows"]:
            require(0<=r["slot"]<slots and 1<=r["output_n"]<=r["cap"] and
                    r["prompt_n"]+r["cap"]+2<=doc["slot_ctx"],"Natural shape")
            require(r["stop"] in ("eos","limit","word") and
                    (r["stop"]!="limit" or r["output_n"]==r["cap"]),"Stop")
            require(not r["different_ids"] and not r["different_vectors"],"Mismatch")
            require(len(r["scores_sha256"])==r["output_n"] and
                    all(map(sha,[*r["scores_sha256"],r["text_sha256"],r["input_sha256"],r["output_sha256"]])),"Digests")
            summary={k:v for k,v in r.items() if k!="slot"}
            if name=="solo":
                reference[r["case"]]=summary
            else:
                require(reference[r["case"]]==summary,"Changed natural response")
    return {key:row["output_sha256"] for key,row in reference.items()}


def audit(doc):
    scores=doc["logit_audit"]
    width=validate_shape(doc)
    require(type(scores) is bool and doc["rounds"] and "solo" in doc["rounds"][0],"Missing reference")
    order=set(doc["rounds"][0])
    require(order<={"solo","native","exact","serial"} and len(order)>1,"Arms")
    expected=dict(zip(TASKS,(doc["steps_base"]+k for k in SHIFTS),strict=True))
    total=sum(expected.values())
    entries,slot_counts={},set()
    ref=doc["rounds"][0]["solo"]
    workers=max(r["slots"] for r in doc["rounds"][0].values())
    gold={r["case"]:r for r in ref["rows"]}
    require(workers in (2,4),"Slot count")
    for group in doc["rounds"]:
        require(set(group)==order,"Unmatched arms")
        for arm,run in group.items():
            slots=run["slots"]
            require(slots==(1 if arm=="solo" else workers),"Worker slots")
            require(sha(run["probe_sha256"]) and run["probe_sha256"]==ref["probe_sha256"],"Probe")
            require(len(run["rows"])==8 and {r["case"] for r in run["rows"]}==set(TASKS),"Queue")
            require(run["output_ids"]==total and run["calls"]*slots>=total,"Work")
            require(1<=run["busy_per_call"]<=slots,"Busy slots")
            if arm in ("exact","native"):
                require(run["refills"]>=1 and run["calls"]<total,"No batching or dynamic refill")
            else:
                require(run["calls"]==total,"Serial calls")
            late=changed=changed_ids=vectors=same=0
            for row in run["rows"]:
                case=row["case"]
                base=gold[case]
                n,k=row["prompt_n"],row["output_n"]
                require(0<=row["slot"]<slots and k==expected[case] and 0<n<=doc["slot_ctx"]-k-2,"Shape")
                require(sha(row["input_sha256"]) and sha(row["output_sha256"]),"Token hashes")
                require((n,row["input_sha256"])==(base["prompt_n"],base["input_sha256"]),"Input changed")
                ids=row["different_ids"]
                require(ids==sorted(set(ids)) and all(0<=i<k for i in ids),"ID indices")
                require(bool(ids)==(base["output_sha256"]!=row["output_sha256"]),"Delivery changes")
                changed+=int(bool(ids))
                changed_ids+=len(ids)
                if scores:
                    hashes=row["scores_sha256"]
                    require(len(hashes)==k and all(map(sha,hashes)),"Full rows")
                    changes=[i for i,(x,y) in enumerate(zip(hashes,base["scores_sha256"],strict=True)) if x!=y]
                    require(changes==row["different_vectors"] and (not ids or ids[0] in changes),"Changed rows")
                    vectors+=len(changes)
                    same+=sum(not ids or i<=ids[0] for i in changes)
                    late+=max(0,n+k-1-max(n,256))
                else:
                    require("scores_sha256" not in row and 0<row["ttft_s"]<=row["latency_s"],"Timing isolation")
                    require(math.isclose(row["queue_s"]+row["latency_s"],row["completed_s"]),"Time accounting")
                if arm=="solo":
                    key=[n,k,row["input_sha256"],row["output_sha256"]]
                    require(entries.setdefault(case,key)==key,"Serial parity for "+case)
            require(changed==run["changed_requests"] and changed_ids==run["different_ids"],"Changed outputs")
            require(arm=="native" or (not changed and not vectors),"Unexpected ordered drift")
            if scores:
                require("wall_s" not in run and run["rows_ge256"]==late,"Attention fallback")
                require(vectors==run["different_vectors"] and same==run["different_vectors_same_input"],"Prefix diffs")
                views(run,arm,slots,8*workers)
                require(run["views"]==run["calls"]+8*workers,"Warm and reset calls")
            else:
                require(math.isclose(max(r["completed_s"] for r in run["rows"]),run["wall_s"]),"Makespan")
                require(math.isclose(total/run["wall_s"],run["ids_s"]),"Token rate")
    summary=doc["summary"]
    exact={name:all(not g[name]["different_ids"] for g in doc["rounds"]) for name in order}
    require(exact==doc["exact_answer_ids"],"Answer parity summary")
    if scores:
        expected={name:all(not g[name]["different_vectors"] for g in doc["rounds"]) for name in order}
        require(summary["width"]==width and summary["exact_fp32"]==expected and
                summary["fp32_scores_per_arm"]==width*total,"Reference scores")
    else:
        for name in order:
            ratio=median(g["solo"]["wall_s"]/g[name]["wall_s"] for g in doc["rounds"])
            observed=summary[name]["paired_speedup_if_same_ids"]
            require(math.isclose(observed,ratio) if exact[name] else observed is None,"Paired gain")
    return workers,entries


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",nargs="+",type=Path)
    a=p.parse_args()
    reference={}
    for path in a.paths:
        doc=json.loads(path.read_text())
        if doc.get("natural"):
            entries=natural(doc)
            key=(doc["server_sha256"],doc["gguf_sha256"][0],doc["weights"],"natural",
                 tuple(doc["cpus"]),doc.get("forced_avx2",False),tuple(sorted((r["case"],r["cap"]) for r in doc["runs"]["solo"]["rows"])))
            require(reference.setdefault(key,entries)==entries,"Natural across arms")
            print(path.name,doc["model"],doc["runs"]["solo"]["eos"],"EOS",doc["fp32_scores_per_arm"],"scores")
        else:
            slots,entries=audit(doc)
            key=(slots,doc["server_sha256"],doc["gguf_sha256"][0],doc["weights"],doc["scenario"],
                 doc["mask"],doc.get("forced_avx2",False),doc["steps_base"])
            require(reference.setdefault(key,entries)==entries,"Cross-report prompt or answer mismatch")
            print(path.name,doc["model"],slots,"slots",len(doc["rounds"]),"rounds",doc["summary"])
