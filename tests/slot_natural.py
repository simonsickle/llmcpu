"""Verify the CPU batch client's template and naturally stopping requests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import slot_replay as replay

# A mixture of short final answers and generations with small output caps.
QUESTIONS=(
    ("city","Reply with one word. What is the capital of France?",0),
    ("count","Count from 1 to 100 in English words, separated by commas.",11),
    ("word","Answer with only the word OK.",0),
    ("plan","Give seven steps for planting a tomato seed.",13),
    ("math","Only return the number. What is 2 + 2?",0),
    ("names","List all months of the year in alphabetical order.",8),
    ("bool","Is water wet? Reply with yes or no.",0),
    ("days","Name the seven days of the week, then explain each name.",7),
)


def complete(client,task,slot):
    key,ids,steps=task
    start=time.perf_counter()
    response=client.json("/completion",dict(id_slot=slot,prompt=ids,n_predict=steps,
        seed=1,temperature=0,cache_prompt=False,ignore_eos=False,return_tokens=True))
    tokens=response["tokens"]
    stop=response["stop_type"]
    n=response["tokens_predicted"]
    timing,cfg=response["timings"],response["generation_settings"]
    if (response["id_slot"]!=slot or response["index"] or not response["stop"] or response["truncated"] or
            stop not in ("eos","limit","word") or not 1<=n<=steps or (stop=="limit" and n!=steps) or
            len(tokens)!=n or any(type(t) is not int or t<0 or t>=1048576 for t in tokens) or
            timing.get("cache_n",0) or timing.get("draft_n",0) or timing["prompt_n"]!=len(ids) or
            timing["predicted_n"]!=n or cfg["temperature"]!=0 or cfg["n_predict"]!=steps or
            cfg["ignore_eos"] or cfg["backend_sampling"]):
        raise ValueError(f"Unexpected response for {key}")
    return dict(case=key,slot=slot,prompt_n=len(ids),output_n=n,cap=steps,
                input_sha256=replay.digest(ids),output_sha256=replay.digest(tokens),
                text_sha256=hashlib.sha256(response["content"].encode()).hexdigest(),
                tokens=tokens,stop=stop,start=start)


def launch(args,binary,arm,reference):
    slots=1 if arm=="solo" else args.slots
    with replay.server(args,slots,binary,arm) as client:
        tasks=[]
        for key,text,limit in QUESTIONS:
            body=replay.local.chat_template(client,replay.local.user_turn([],text),False)
            prompt=client.json("/apply-template",body)["prompt"]
            ids=client.json("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"]
            cap=limit or args.max_steps
            if not ids or len(ids)+cap+2>replay.CTX:
                raise ValueError("Template does not fit context")
            tasks.append((key,ids,cap))
        before=replay.counters(client)
        rows,_=replay.schedule(client,tasks,slots,complete)
        after=replay.counters(client)
    total=sum(r["output_n"] for r in rows)
    eos=sum(r["stop"]=="eos" for r in rows)
    if not eos:
        raise ValueError("No natural EOS exercised")
    kernels=replay.check_trace(client.evidence,rows,slots,arm,args.avx2)
    proof=replay.parse_scores(client.evidence,rows,slots,arm,replay.WIDTH[args.alias],replay.CTX)
    replay.compare(rows,reference,arm,True)
    if (after["tokens_predicted_total"]-before["tokens_predicted_total"]!=total or
        after["prompt_tokens_total"]-before["prompt_tokens_total"]!=sum(r["prompt_n"] for r in rows) or
        after["n_decode_total"]-before["n_decode_total"]!=proof["views"] or
        (arm=="exact" and not proof["reused_while_active"])):
        raise ValueError("Incomplete HTTP work or no dynamic slot reuse")
    for row in rows:
        del row["tokens"],row["start"]
    print(arm,total,"tokens,",eos,"EOS,",proof["views"],"calls,",proof["reused_while_active"],
          "refills,",proof["group_widths"],"group widths",flush=True)
    return dict(rows=rows,slots=slots,output_ids=total,eos=eos,kernels=kernels,**proof)


def run(args):
    binary=args.binary.resolve() if args.binary else replay.local.runtime("cpu",None,{})
    files=[binary,*replay.weight_cache.shards(args.model)]
    snapshot=lambda:[replay.weight_cache.identity(p) for p in files]
    stamp=snapshot()
    hashes=[replay.weight_cache.sha256(p) for p in files]
    if hashes[1:]!=list(replay.fetch_desktop.PACKAGES[args.alias][2].values()):
        raise ValueError("Unrecognized GGUF")
    reference={}
    runs={arm:launch(args,binary,arm,reference) for arm in ("solo","exact")}
    def responses(arm):
        return {r["case"]:(r["text_sha256"],r["stop"],r["output_n"],r["cap"]) for r in runs[arm]["rows"]}
    if responses("solo")!=responses("exact"):
        raise ValueError("Visible text or stop changed")
    if snapshot()!=stamp or sorted(os.sched_getaffinity(0))!=args.cpus:
        raise ValueError("Server, model or workers changed")
    return dict(model=args.alias,gguf_sha256=hashes[1:],server_sha256=hashes[0],weights=args.weights,
                cpus=args.cpus,forced_avx2=args.avx2,slot_ctx=replay.CTX,width=replay.WIDTH[args.alias],natural=True,
                fp32_scores_per_arm=runs["solo"]["output_ids"]*replay.WIDTH[args.alias],runs=runs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=list(replay.WIDTH))
    p.add_argument("--slots",type=int,choices=(2,4),default=4)
    p.add_argument("--max-steps",type=int,default=32)
    p.add_argument("--weights",choices=("mapped","repack"),default="repack")
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--binary",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if sys.platform!="linux" or args.out.exists() or not 16<=args.max_steps<=128:
        p.error("Use Linux, a fresh output path and 16–128 max steps")
    args.model=replay.local.resolve_model(args.alias)
    args.cpus=sorted(os.sched_getaffinity(0))
    if not 1<=len(args.cpus)<=256 or max(args.cpus)>=512:
        p.error("Pin 1–256 logical CPUs below 512 with taskset")
    args.threads,args.mask=len(args.cpus),hex(sum(1<<cpu for cpu in args.cpus))
    args.scores=True
    result=run(args)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result["fp32_scores_per_arm"],"FP32 scores per arm matched, including natural EOS")


if __name__=="__main__":
    main()
