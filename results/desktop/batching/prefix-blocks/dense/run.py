"""Compare identical one-slot greedy requests with fresh, automatic and block-aligned prefill."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import os
import sys

from scenarios import GOLD, WIDTH, STEP, common, cut, digest, documents, need, prompts

DENSE = ("qwen2.5-1.5b", "qwen3-4b")


def request(client,name,ids,steps,use):
    payload = dict(id_slot=0,prompt=ids,cache_prompt=use,n_predict=steps,ignore_eos=True,
                   return_tokens=True,seed=1,temperature=0)
    tokens,text=[],[]
    first=last=final=None
    start=perf_counter()
    for now,part in local.events(client,"/completion",payload):
        need(not final and part["index"]==0 and part["id_slot"] in (-1,0),"Unexpected stream")
        chunk=part["tokens"]
        need(len(chunk)<=1 and all(type(t) is int and 0<=t<1048576 for t in chunk),"Token types")
        if chunk:
            first=first or now
            last=now
            tokens.extend(chunk)
        text.append(part["content"])
        if part["stop"]:
            final=part
    end=perf_counter()
    need(final and final["id_slot"]==0 and len(tokens)==steps and start<first<=last<=end,"Incomplete generation")
    t,cfg=final["timings"],final["generation_settings"]
    cache=t.get("cache_n",0)
    need(not final["truncated"] and final["stop_type"]=="limit" and not t.get("draft_n",0) and
         cache+t["prompt_n"]==len(ids) and t["predicted_n"]==steps and cfg["n_predict"]==steps and
         cfg["temperature"]==0 and cfg["ignore_eos"] and not cfg["backend_sampling"],
         (name,cache,len(ids),t))
    return dict(name=name,ids=ids,tokens=tokens,text_sha256=sha256("".join(text).encode()).hexdigest(),
                prompt_n=t["prompt_n"],cache_n=cache,prompt_ms=t["prompt_ms"],predicted_ms=t["predicted_ms"],
                wall_s=end-start,ttft_s=first-start)


def check_trace(args,arm,rows,lines):
    need([int(s.split()[2]) for s in lines if s.startswith("llmcpu delivered ")]==
         [t for row in rows for t in row["tokens"]],"Server delivery mismatch")
    markers=[s for s in lines if s.startswith("llmcpu prefix blocks ")]
    scores=[s.split()[3:] for s in lines if s.startswith("llmcpu slots scores ")]
    need(len(markers)==(len(rows)-1 if arm=="blocks" else 0),"Prefix guards")
    need(len(scores)==(args.steps*len(rows) if args.scores else 0),"Score evidence")
    order=[s for s in lines if s.startswith(("llmcpu slots ","llmcpu delivered "))]
    expected=[]
    for i,row in enumerate(rows):
        n=len(row["ids"])
        if i and arm=="blocks":
            prev=rows[i-1]
            p=len(prev["ids"])
            shared=common(prev["ids"]+prev["tokens"][:-1],row["ids"])
            goal=cut(common(prev["ids"],row["ids"]),p,n)
            marker=list(map(int,markers[i-1].split()[3:]))
            need(marker==[shared,p,n,goal] and row["cache_n"]==goal,(i,marker,shared,p,n,goal,row["cache_n"]))
        if i==0 or arm=="fresh":
            need(row["cache_n"]==0,"Unexpected reuse")
        if args.scores:
            hashes=[]
            for j in range(args.steps):
                slot,pos,is_prompt,width,h=scores[i*args.steps+j]
                need(list(map(int,(slot,pos,is_prompt,width)))==[0,n-1+j,int(j==0),WIDTH[args.alias]],"Score order")
                need(len(h)==64 and len(bytes.fromhex(h))==32,"Score hash")
                hashes.append(h)
                processed=1 if j else row["prompt_n"]
                offset=n-1+j if j else row["cache_n"]
                expected.extend((f"llmcpu slots view 0 {processed} 0 {offset} {int(j==0)} 1 {0 if j else processed}",
                                 f"llmcpu slots scores 0 {n-1+j} {int(j==0)} {WIDTH[args.alias]} {h}",
                                 f"llmcpu delivered {row['tokens'][j]}"))
            row["scores"]=hashes
    if args.scores and expected!=order:
        mismatch=next((i for i,(x,y) in enumerate(zip(order,expected)) if x!=y),min(len(order),len(expected)))
        raise ValueError(("Trace order",arm,len(order),len(expected),order[mismatch:mismatch+3],expected[mismatch:mismatch+3]))
    return markers


def launch(args,arm,binary,model):
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    dense=args.alias if arm=="blocks" and args.alias in DENSE else None
    if arm=="blocks":
        env["LLMCPU_PREFIX_BLOCKS"]="1"
        if dense:
            env["LLMCPU_PREFIX_DENSE"]=dense
    if args.scores:
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if args.avx2:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    with (patch.dict(os.environ,env,clear=True), patch.object(local,"runtime",return_value=binary),
          local.running(model,"cpu",3,2048,mask="0x15",batch_mask="0x15",batch_threads=3,
                        bench=True,weights=args.weights,record_ids=True,ubatch_size=STEP,
                        extra=("--slots","--no-kv-unified","--no-log-prefix","--no-log-timestamps")) as client):
        slots=client.json("/slots")
        need(client.binary==binary and client.weights==args.weights and client.checkpoints_disabled and
             client.ubatch_size==STEP and len(slots)==1 and slots[0]["n_ctx"]==2048 and
             not slots[0]["is_processing"] and not slots[0]["speculative"] and
             slots[0].get("llmcpu_prefix_block")== (STEP if arm=="blocks" else None) and
             slots[0].get("llmcpu_prefix_dense")==dense and "llmcpu_slot_policy" not in slots[0],
             ("Server configuration",arm,dense,slots[0].get("llmcpu_prefix_block"),
              slots[0].get("llmcpu_prefix_dense")))
        inputs=prompts(client,args.scenario)
        need(all(2<=len(ids)<=2048-args.steps-2 for _,ids in inputs),"Context size")
        start=perf_counter()
        rows=[]
        for i,(name,ids) in enumerate(inputs):
            row=request(client,name,ids,args.steps,arm!="fresh" and i>0)
            rows.append(row)
            if args.scores:
                print(arm,name,len(ids),row["cache_n"],row["prompt_n"],digest(row["tokens"])[:10],flush=True)
        wall=perf_counter()-start
    lines=client.evidence
    trace=check_trace(args,arm,rows,lines)
    events=sorted(set(s for s in lines if s.startswith("llmcpu ") and not s.startswith(
        ("llmcpu slots ","llmcpu delivered ","llmcpu prefix blocks "))))
    isa="AVX2" if args.avx2 else "AVX-512 VNNI"
    if args.alias=="qwen3-0.6b":
        product="llmcpu Q8_0 GEMV "+("AVX2-FMA" if args.avx2 else isa)
    elif args.weights=="mapped":
        product="llmcpu Q4_K raw GEMV "+isa
    else:
        product="llmcpu Q4_K AVX2-FMA" if args.avx2 else "llmcpu Q4_K GEMV "+isa
    need("llmcpu greedy AVX2" in events and product in events,events)
    if args.avx2:
        need(not any("AVX-512" in s or "VNNI" in s for s in events),"Wider ISA in AVX2 run")
    return dict(rows=rows,setup_s=client.setup,wall_s=wall,trace=trace,events=events)


def fingerprint(run,scores):
    return [(r["name"],r["ids"],r["tokens"],r["text_sha256"],r.get("scores") if scores else None)
            for r in run["rows"]]


def run(args):
    binary=args.binary.resolve(strict=True)
    model=local.resolve_model(args.alias)
    if args.alias in DENSE:
        import fetch_desktop
        need(model.name==local.MODEL_FILES[args.alias] and
             model.stat().st_size==fetch_desktop.SINGLE_FILE_BYTES[args.alias],"Dense file metadata")
    snap=lambda:[weight_cache.identity(p) for p in (binary,model)]
    stamp=snap()
    cpus=sorted(os.sched_getaffinity(0))
    need(cpus==[0,2,4] and weight_cache.sha256(model)==GOLD[args.alias],"Check model and workers")
    meta=dict(model=args.alias,model_sha256=GOLD[args.alias],server_sha256=weight_cache.sha256(binary),
              workers=cpus,weights=args.weights,ubatch=STEP,context=2048,scenario=args.scenario,
              steps=args.steps,documents_sha256=digest(documents()),avx2=args.avx2)
    proof_hash=None
    baseline=None
    if args.proof:
        proof=args.proof.read_bytes()
        proof_hash=sha256(proof).hexdigest()
        control=json.loads(proof)
        need(control["meta"]==meta and control["scores"] and len(control["rounds"])==1,"Wrong proof")
        g=control["rounds"][0]
        need(fingerprint(g["fresh"],True)==fingerprint(g["blocks"],True),"Failed proof")
        need(all(len(r["scores"])==args.steps for r in g["blocks"]["rows"]),"Missing proof scores")
        need(all(len(h)==64 and len(bytes.fromhex(h))==32 for r in g["blocks"]["rows"] for h in r["scores"]),
             "Invalid proof digests")
        baseline=fingerprint(g["fresh"],False)
    doc=dict(meta=meta,scores=args.scores,proof_sha256=proof_hash,rounds=[])
    order=["fresh","blocks"]+(["automatic"] if args.scores else [])
    for i in range(args.rounds):
        g={}
        seq=order if i%4 in (0,3) else order[::-1]
        for arm in seq:
            data=launch(args,arm,binary,model)
            need(stamp==snap() and cpus==sorted(os.sched_getaffinity(0)),"Changed files or affinity")
            key=fingerprint(data,args.scores)
            baseline=baseline or key
            if arm!="automatic":
                need(baseline==key,"Different output, input or scores on "+arm)
            else:
                need([k[:2] for k in baseline]==[k[:2] for k in key],"Changed control prompts")
            print(i+1,arm,f"{data['wall_s']:.3f}s",sum(r["cache_n"] for r in data["rows"]),"cached",
                  sum(x!=y for x,y in zip(key,baseline,strict=True)),"changed rows",flush=True)
            g[arm]=data
        doc["rounds"].append(g)
    return doc


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=WIDTH)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--scenario",choices=("edges","directory"),default="directory")
    p.add_argument("--weights",choices=("mapped",),default="mapped")
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--steps",type=int,choices=(3,8,16),default=8)
    p.add_argument("--rounds",type=int,choices=(1,4,8))
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scores",action="store_true")
    mode.add_argument("--proof",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.rounds=a.rounds or (1 if a.scores else 4)
    need((a.rounds==1)==a.scores and a.out.parent.is_dir() and not a.out.exists(),"Fresh output and balanced rounds")
    sys.path.insert(0,str(a.repo.resolve()/"scripts"))
    import local,weight_cache
    doc=run(a)
    with a.out.open("x") as f:
        json.dump(doc,f,indent=2,allow_nan=False)
        f.write("\n")
