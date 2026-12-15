"""Match four CPU server policies on a private, fixed-work HTTP queue."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from protocol import (CTX, MODE, MODELS, PROBES, PROBE_STEPS, SHIFTS, SLOTS, TASKS, WAVES,
                      order, paired, parse_scores, require, rotation, summary, validate)


def helpers():
    # Reuse the same client, server flags, reset counters, and sampler
    # validation as the four-slot experiment. No live checkout changes.
    here=Path(__file__).resolve().parent
    roots=(here.parent/"index-check"/"batch44",*here.parents)
    root=next(p for p in roots if (p/"tests"/"slot_replay.py").is_file())
    sys.path.insert(0,str(root/"tests"))
    import slot_replay as http
    http.MODE.update(MODE)
    require(http.CTX==CTX and all(http.WIDTH[k]==v[0] for k,v in MODELS.items()),"Helper versions")
    return http


def prompts(http,client,args):
    text={k:v for k,v,_ in http.examples(True)}
    text.update(prose=http.ENDING, merge=http.CODE, probe=http.QUESTION,
        suffix="Write the last three letters of 'strawberry' in uppercase.",
        yaml="Give an example YAML list with three kinds of fruit.",
        sql="Write SQL to list active users from a table named accounts.",
        prefix="What prefix do contract and control have in common?",
        units="How many minutes are in two and a half hours?",
        classify="Classify 'quickly' as a verb, adjective, or adverb.",
        python="Explain the difference between a tuple and a list.",
        quotes="Return a valid JSON string containing a double quote.")
    def tokens(key):
        return client.json("/tokenize",dict(content=text[key],add_special=True,parse_special=True))["tokens"]
    tasks=[]
    for j,key in enumerate(TASKS[:args.requests]):
        ids=tokens(key)
        if args.scenario=="pressure":
            require(len(ids)>1,"Prompt too short")
            target=48+(37*j)%89
            ids=ids[:1]+(ids[1:]*target)[:target-1]
        count=args.steps+SHIFTS[j]
        require(ids and len(ids)+count+2<=CTX,"Input exceeds slot budget for "+key)
        tasks.append((key,ids,count))
    require(len({http.digest(t[1]) for t in tasks})==len(tasks),"Duplicate prompts")
    return tasks,("probe",tokens("probe"),PROBE_STEPS)


def schedule(http,client,tasks,slots,scenario):
    if scenario!="widths":
        return http.schedule(client,tasks,slots)
    # Supplemental score-only sweeps use 26 other fixed-work completions.
    # No timing claim is made for this intentionally nonsteady diagnostic.
    offset=0
    rows=[]
    origin=None
    for count in WAVES:
        wave,start=http.schedule(client,tasks[offset:offset+count],min(count,slots))
        rows.extend(wave)
        if origin is None:
            origin=start
        offset+=count
    require(len(rows)==len(tasks)==offset,"Incomplete shape sweep")
    return rows,origin


def launch(http,args,arm,round_id,reference):
    slots=SLOTS[arm]
    with http.server(args,slots,args.binary,arm) as client:
        tasks,probe=prompts(http,client,args)
        tasks=rotation(tasks,round_id)
        sequence=[i%slots for i in range(PROBES)]
        warm=[http.turn(client,probe,i) for i in sequence]
        before=http.counters(client)
        rows,origin=schedule(http,client,tasks,slots,args.scenario)
        after=http.counters(client)
        reset=[http.turn(client,probe,i) for i in reversed(sequence)]
    turns=warm+rows+reset
    lines=client.evidence
    # Reuse the original ticket and sampler trace checks. The exact arm
    # requires projection order 3, common to both eight-slot variants.
    kernels=http.check_trace(lines,turns,slots,"solo" if arm=="solo" else "exact",args.avx2)
    wide=lines.count("llmcpu independent eight rows")
    require(wide in (0,1) and (not wide or arm=="pool8"),"Unexpected wide graph")
    evidence={}
    if args.scores:
        evidence=parse_scores(lines,turns,arm,MODELS[args.alias][0])
    else:
        require(not any(s.startswith("llmcpu slots ") for s in lines),"Scores in timing mode")
    delivery=http.compare(turns,reference,arm,args.scores)
    result=http.account(rows,before,after,origin,slots,arm)
    if arm!="solo":
        require(result["calls"]<result["output_ids"] and result["busy_per_call"]>1,
                "No batched generation")
        if args.scenario!="widths":
            require(result["refills"]>0,"No replacement completed its first token while a prior user generated")
    if args.scores:
        require(sum(evidence["widths"].values())==result["calls"],"Server and graph counts disagree")
        result={k:v for k,v in result.items() if not k.endswith("_s")}
    for row in rows:
        del row["tokens"]
        if args.scores:
            for key in list(row):
                if key.endswith("_s"):
                    del row[key]
    return dict(slots=slots,kernels=kernels,probe_sha256=warm[0]["output_sha256"],eight_graph=bool(wide),
                **result,**delivery,**evidence)


def run(args):
    proof=None
    proof_hash=None
    if args.proof:
        raw=args.proof.read_bytes()
        proof_hash=sha256(raw).hexdigest()
        proof=json.loads(raw)
        validate(proof)
        require(proof["logit_audit"],"A timing run cannot serve as a score proof")
    http=helpers()
    args.model=http.local.resolve_model(args.alias)
    cache=http.weight_cache
    files=[args.binary,*cache.shards(args.model)]
    snapshot=lambda:[cache.identity(p) for p in files]
    stamp=snapshot()
    hashes=[cache.sha256(p) for p in files]
    require(hashes[1:]==[MODELS[args.alias][1]]==list(http.fetch_desktop.PACKAGES[args.alias][2].values()),
            "Unrecognized checkpoint")
    doc=dict(model=args.alias,weights=args.weights,forced_avx2=args.avx2,server_sha256=hashes[0],
             gguf_sha256=hashes[1:],cpus=args.cpus,mask=args.mask,slot_ctx=CTX,scenario=args.scenario,
             requests=args.requests,steps_base=args.steps,logit_audit=args.scores,rounds=[])
    if proof:
        for field in doc.keys()-{"logit_audit","rounds"}:
            require(doc[field]==proof[field],"Score proof differs in "+field)
        doc["proof_sha256"]=proof_hash
    reference={}
    for j in range(args.rounds):
        group={}
        for arm in order(j):
            result=launch(http,args,arm,j,reference)
            require(snapshot()==stamp and sorted(os.sched_getaffinity(0))==args.cpus,
                    "Binary, model or workers changed")
            group[arm]=result
            detail=(f"calls by width {result['widths']}" if args.scores else
                    f"IDs/s {result['ids_s']:.2f}, seconds {result['wall_s']:.3f}")
            print("round",j+1,arm,"IDs",result["output_ids"],"calls",result["calls"],
                  "refills",result["refills"],"eight",result["eight_graph"],detail,flush=True)
        doc["rounds"].append(group)
    doc["summary"]=summary(doc)
    if proof is not None:
        paired(proof,doc)
    else:
        validate(doc)
    return doc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=MODELS)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",choices=("repack","mapped"),default="repack")
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--scenario",choices=("queue","pressure","widths"),default="queue")
    p.add_argument("--requests",choices=(16,24),type=int)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--rounds",type=int)
    proof=p.add_mutually_exclusive_group()
    proof.add_argument("--scores",action="store_true",help="Hash every FP32 output row before sampling")
    proof.add_argument("--proof",type=Path,help="Match all timing IDs and settings to this score report")
    args=p.parse_args()
    if args.scenario=="widths":
        if args.requests is not None or not args.scores:
            p.error("Use --scenario widths --scores by itself for the 26-request shape check")
        args.requests=sum(WAVES)
    elif args.requests is None:
        args.requests=16
    if args.rounds is None:
        args.rounds=1 if args.scores else 4
    if (sys.platform!="linux" or not 6<=args.steps<=80 or args.rounds<1 or
            args.out.exists() or not args.out.parent.is_dir()):
        p.error("Use Linux, 6–80 steps, positive rounds and a fresh output in an existing directory")
    args.cpus=sorted(os.sched_getaffinity(0))
    if not 1<=len(args.cpus)<=(16 if args.alias=="granite-moe" else 256) or max(args.cpus)>=512:
        p.error("Select 1–16 logical CPUs for Granite or 1–256 for Qwen, all below 512")
    args.threads=len(args.cpus)
    args.mask=hex(sum(1<<i for i in args.cpus))
    args.binary=args.binary.resolve(strict=True)
    doc=run(args)
    data=json.dumps(doc,allow_nan=False,indent=2)+"\n"
    validate(json.loads(data))
    with args.out.open("x",encoding="utf-8") as f:
        f.write(data)
    print(json.dumps(doc["summary"],indent=2))


if __name__=="__main__":
    main()
