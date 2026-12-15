"""One live mapped GPT-OSS HTTP request per server, ordered lookup with a one-token cap."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import fcntl
import hashlib
import json
import os
import sys
import audit as a

D=Path(__file__).resolve().parent


def canonical(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def check_sources(repo):
    b=a.parse((D/"build.json").read_bytes())
    a.need(canonical(b)==a.BUILD,"Build manifest changed")
    for path,h in b["inputs"].items():
        if path.startswith("build/"): continue
        f=(D if "/" not in path else repo)/path
        a.need(sha256(f.read_bytes()).hexdigest()==h,"Source mismatch "+path)
    return b


def launch(server,model,task,arm,scores):
    direct=arm=="direct"
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_STOCK="0",LLMCPU_AVX512="1",LLMCPU_STABLE="15",LLMCPU_STARTUP_PROBE="0",
               LLMCPU_MX_EXACT_WIDTH="0" if direct else arm)
    if scores: env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    draft={} if direct else dict(draft="suffix",draft_tokens=1,draft_min=3)
    with (patch.dict(os.environ,env,clear=True),patch.object(local,"runtime",return_value=server),
          local.running(model,"cpu",3,1024,mask="0x15",batch_threads=3,batch_mask="0x15",bench=True,
                        weights="mapped",ubatch_size=256,record_ids=True,
                        extra=("-lv","4","--no-log-prefix","--no-log-timestamps"),**draft) as client):
        a.need(client.binary==server and client.checkpoints_disabled and client.weights=="mapped" and
               client.ubatch_size==256 and client.batch["threads"]==3 and client.batch["mask"]=="0x15",
               "Unexpected backend")
        prompt=client.json("/tokenize",dict(content=task["text"],add_special=True))["tokens"]
        a.exact(prompt,task["prompt"],"Changed tokenizer or prompt")
        r=local.measure(client,task["text"],len(task["output"]),expected=len(prompt))
        setup=client.setup
    lines=client.evidence
    rejected=("CPU_REPACK","llmcpu MXFP4 x8","llmcpu requested MXFP4 strip","llmcpu mxexact failed",
              "llmcpu verification pool","using device CUDA","llmcpu prefix blocks","llmcpu slots policy")
    a.need(not any(word in line for line in lines for word in rejected),"Unexpected backend or competing override")
    t=r["timings"]
    return dict(events=[s for s in lines if s.startswith(a.TRACE)],kernels=sorted(set(lines)&a.PRODUCTS),
                ids=r["tokens"],prompt_n=t["prompt_n"],offered=t.get("draft_n",0),accepted=t.get("draft_n_accepted",0),
                text_sha256=sha256(r["text"].encode()).hexdigest(),setup_s=setup,
                wall_s=r["wall_s"],ttft_s=r["ttft_s"],predicted_ms=t["predicted_ms"],prompt_ms=t["prompt_ms"],
                cache_n=t.get("cache_n",0))


def run(args):
    global local
    repo=args.repo.resolve(strict=True)
    check_sources(repo)
    sys.path.insert(0,str(repo/"scripts"))
    import local,weight_cache
    a.need(Path(local.__file__).resolve()==repo/"scripts/local.py","Wrong runtime helpers")
    task=a.reference(repo,args.case,args.steps)
    sent,hits=a.counts(a.plan(task,False))
    a.need(sent>0,"Choose more steps to exercise a width-two graph")
    print("Expected",args.case,args.steps,sent,"offers",hits,"accepts",flush=True)
    server=(args.bin_dir/"llama-server").resolve(strict=True)
    model=local.resolve_model("gpt-oss-20b")
    def stamp(): return [weight_cache.identity(p) for p in (server,model)]
    initial=stamp()
    def unchanged():
        a.need(sorted(os.sched_getaffinity(0))==[0,2,4] and stamp()==initial,"CPU affinity or files changed")
    unchanged()
    a.need(initial[1]["bytes"]==12109566624 and weight_cache.sha256(server)==a.SERVER,"Wrong binary or model size")
    meta=dict(case=args.case,steps=args.steps,model_sha256=a.PIN,server_sha256=a.SERVER,source_sha256=a.BUILD,
              control_sha256=a.PINS["control"],history_sha256=a.PINS["proof"],workers=[0,2,4],context=1024,
              layout="mapped",minimum=3,max_draft=1,version=2)
    proof=None
    text_hash=None
    if args.scores:
        seq=[["direct","0",*map(str,args.widths)]]
        a.need(len(set(seq[0]))==len(seq[0]),"Repeated width")
    else:
        proof=args.proof.read_bytes()
        control=a.parse(proof)
        a.need(control["scores"] and control["meta"]==meta,"Proof belongs to another workload")
        a.verify(control,task)
        seq=a.order(args.baseline,args.trial,args.pairs)
        a.need(all(k in control["rounds"][0] for k in seq[0]),"Unproved timing arm")
        text_hash=control["rounds"][0]["direct"]["text_sha256"]
    data=dict(meta=meta,scores=args.scores,baseline=args.baseline,trial=args.trial,
              proof_sha256=sha256(proof).hexdigest() if proof else None,rounds=[],summary=None)
    rejected=None
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        a.need(hashlib.file_digest(f,"sha256").hexdigest()==a.PIN,"Expected the pinned GPT-OSS GGUF")
        unchanged()
        for order in seq:
            group={}
            data["rounds"].append(group)
            for arm in order:
                print("Launch",len(data["rounds"]),arm,flush=True)
                unchanged()
                row=launch(server,model,task,arm,args.scores)
                group[arm]=row
                unchanged()
                try:
                    dropped=a.inspect_row(row,task,arm,args.scores)
                    text_hash=text_hash or row["text_sha256"]
                    a.need(row["text_sha256"]==text_hash,"Response text changed")
                    if args.scores and arm!="direct":
                        if rejected is None: rejected=dropped
                        a.need(rejected==dropped,"Changed discarded history or score")
                except Exception as exc:
                    print("Failed validation",arm,exc,flush=True)
                    print("First and final events",row["events"][:12],row["events"][-6:],flush=True)
                    partial=args.out.with_suffix(args.out.suffix+".failed")
                    try:
                        with partial.open("x") as f:
                            json.dump(dict(status="failed",partial=data),f,allow_nan=False,indent=2)
                        print("Partial evidence",partial.name,flush=True)
                    except OSError as error:
                        print("Cannot save partial evidence",error,flush=True)
                    raise
                print(arm,row["offered"],row["accepted"],"discarded",len(dropped),
                      "scores verified" if args.scores else ("%.4fs"%(row["wall_s"]-row["ttft_s"])),flush=True)
    if not args.scores:
        data["summary"]=a.statistics(data["rounds"],args.baseline,args.trial)
    a.verify(data,task,proof)
    raw=(json.dumps(data,allow_nan=False,indent=2)+"\n").encode()
    with args.out.open("xb") as file: file.write(raw)
    print("Verified",args.out.name,sha256(raw).hexdigest(),data["summary"] or "all score rows",flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("case",choices=a.CASES)
    p.add_argument("--steps",type=int)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--bin-dir",type=Path,default=Path("build/mxexact54"))
    p.add_argument("--out",type=Path,required=True)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scores",action="store_true")
    mode.add_argument("--proof",type=Path)
    p.add_argument("--widths",type=int,nargs="+",choices=a.WIDTHS[1:],help="Score candidates, default 64 and 480")
    p.add_argument("--baseline",choices=("direct","0","64"))
    p.add_argument("--trial",choices=tuple(map(str,a.WIDTHS)))
    p.add_argument("--pairs",type=int,choices=(2,4,8))
    args=p.parse_args()
    if args.steps is None:args.steps=a.MAX[args.case]
    if not args.out.parent.is_dir() or args.out.exists() or args.out.is_symlink():p.error("Fresh output required")
    if args.scores:
        if args.baseline or args.trial or args.pairs:p.error("Use --widths to select score arms")
        args.widths=args.widths or [64,480]
    else:
        if args.widths:p.error("Use --baseline and --trial to select a timing pair")
        args.baseline=args.baseline or "0"
        args.trial=args.trial or "64"
        args.pairs=args.pairs or 4
    run(args)
