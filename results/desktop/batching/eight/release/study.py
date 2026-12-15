"""Replay the production 1/4/8-slot policies on matching queues and one CPU mask."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from guard import (EXTRA,MODELS,ORDERS,SETS,SLOTS,digest,payload,previous,require,
                   source_files,summary,validate,validate_run)


def runtime(args):
    sys.path.insert(0,str(args.repo/"tests"))
    import slot_replay as http
    import slot_natural as chat
    import replay as pilot
    require(http.ROOT==args.repo and http.CTX==256 and http.WIDTH[args.alias]==MODELS[args.alias][0],
            "Wrong helper root or context")
    http.MODE.update(pool8=8)
    return http,chat,pilot


def natural(http,chat,client):
    jobs=[]
    for key,text,limit in (*chat.QUESTIONS,*EXTRA):
        cfg=http.local.chat_template(client,http.local.user_turn([],text),False)
        rendered=client.json("/apply-template",cfg)["prompt"]
        ids=client.json("/tokenize",dict(content=rendered,add_special=True,parse_special=True))["tokens"]
        cap=limit or 32
        require(0<len(ids)<=254-cap and SETS["natural"][key]==cap,"Natural prompt length or cap")
        jobs.append((key,ids,cap))
    return jobs


def clean_turn(r,clock=None):
    row={k:r[k] for k in ("case","slot","prompt_n","output_n","tokens","input_sha256","output_sha256")}
    for name in ("text_sha256","cap","scores_sha256"):
        if name in r:
            row[name]=r[name]
    row["stop"]=r.get("stop","limit")
    if clock is not None:
        for label in ("start","first","last","end"):
            row[label]=r[label]-clock
    return row


def launch(helpers,args,arm,j,ref):
    http,chat,pilot=helpers
    slots=SLOTS[arm]
    with http.server(args,slots,args.binary,arm) as client:
        tasks,probe=pilot.prompts(http,client,args)
        if args.scenario=="natural":
            tasks=natural(http,chat,client)
        tasks=previous.rotation(tasks,j)
        seq=[i%slots for i in range(8)]
        warm=[http.turn(client,probe,i) for i in seq]
        before=http.counters(client)
        if args.scenario=="natural":
            rows,zero=http.schedule(client,tasks,slots,chat.complete)
        else:
            rows,zero=pilot.schedule(http,client,tasks,slots,args.scenario)
        after=http.counters(client)
        reset=[http.turn(client,probe,i) for i in reversed(seq)]
    lines=client.evidence
    turns=warm+rows+reset
    kernels=http.check_trace(lines,turns,slots,"solo" if arm=="solo" else "exact",args.avx2)
    wide=lines.count("llmcpu independent eight rows")
    require(wide<=int(arm=="pool8"),"Unexpected eight-row marker")
    trace=[s for s in lines if s.startswith("llmcpu slots ")]
    calls=after["n_decode_total"]-before["n_decode_total"]
    output=sum(r["output_n"] for r in rows)
    inputs=sum(r["prompt_n"] for r in rows)
    require(calls.is_integer() and after["tokens_predicted_total"]-before["tokens_predicted_total"]==output and
            after["prompt_tokens_total"]-before["prompt_tokens_total"]==inputs,"Unexpected server work")
    if args.scores:
        stats=previous.parse_scores(trace,turns,arm,MODELS[args.alias][0])
        require(stats["probe_views"]==64 and sum(stats["widths"].values())==calls,"Graph count")
        mode=dict(trace=trace,widths={str(k):v for k,v in stats["widths"].items()},
                  active_refills=stats["active_refills"])
    else:
        require(not trace,"Scores present in timed queue")
        # account() normalizes timestamps in-place, so use detached copies.
        measured=http.account([dict(r) for r in rows],before,after,zero,slots,arm)
        mode=dict(wall_s=measured["wall_s"],refills=measured["refills"])
    http.compare(turns,ref,arm,args.scores)
    return dict(slots=slots,policy=arm if slots>1 else None,ordered=bool(lines.count("llmcpu independent rows 3")),
                eight_graph=bool(wide),calls=int(calls),kernels=kernels,output_ids=output,prompt_ids=inputs,
                delivered=[int(s.split()[-1]) for s in lines if s.startswith("llmcpu delivered ")],
                submitted=[key for key,_,_ in tasks],warm=list(map(clean_turn,warm)),reset=list(map(clean_turn,reset)),
                rows=[clean_turn(r,None if args.scores else zero) for r in rows],**mode)


def commands(args,http,doc,check):
    require(http.local.runtime("cpu",None,{}).samefile(args.binary),"CLI would run a different executable")
    cmd=[sys.executable,"-BS",str(args.repo/"scripts/batch_prompts.py"),args.alias,
         "--ctx","256","--threads","3","--mask",args.mask,"--weights","repack","--steps","12"]
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["PYTHONUTF8"]="1"
    raw=payload()
    doc.update(input_sha256=digest(raw),commands=[])
    for arm,n in SLOTS.items():
        proc=subprocess.run([*cmd,"--slots",str(n)],env=env,cwd=args.repo,input=raw,capture_output=True,timeout=600)
        require(proc.returncode==0,proc.stderr.decode(errors="replace")[-2000:])
        check()
        out=digest(proc.stdout)
        doc["commands"].append(dict(arm=arm,slots=n,output_sha256=out,
                                    responses=[json.loads(line) for line in proc.stdout.splitlines()]))
        print("CLI",arm,out,flush=True)


def run(args):
    source=source_files(args.repo)
    helpers=runtime(args)
    http=helpers[0]
    args.model=http.local.resolve_model(args.alias)
    cache=http.weight_cache
    files=[args.binary,*cache.shards(args.model)]
    snapshot=lambda:[cache.identity(p) for p in files]
    stamp=snapshot()
    hashes=[cache.sha256(p) for p in files]
    require(hashes[1:]==[MODELS[args.alias][1]]==list(http.fetch_desktop.PACKAGES[args.alias][2].values()),
            "Unexpected model hash")
    def check():
        require(snapshot()==stamp and sorted(os.sched_getaffinity(0))==args.cpus,"Changed input or affinity")
    check()
    kind="cli" if args.scenario=="cli" else "scores" if args.scores else "time"
    doc=dict(format="eight60-1",source=source,model=args.alias,server_sha256=hashes[0],gguf_sha256=hashes[1],
             cpus=args.cpus,mask=args.mask,weights=args.weights,avx2=args.avx2,ctx=256,scenario=args.scenario,kind=kind)
    proof=None
    if kind=="cli":
        commands(args,http,doc,check)
    else:
        if kind=="time":
            proof=args.proof.read_bytes()
            golden=json.loads(proof)
            validate(golden)
            require(golden["kind"]=="scores" and all(golden[k]==v for k,v in doc.items() if k!="kind"),
                    "Proof must be from this exact model, server, settings and queue")
            doc["proof_sha256"]=digest(proof)
        doc["rounds"]=[]
        ref,verified={},{}
        for j in range(args.rounds):
            group={}
            for arm in ORDERS[j]:
                record=launch(helpers,args,arm,j,ref)
                check()
                validate_run(doc,arm,record,j,verified)
                group[arm]=record
                detail=(f"trace widths {record['widths']} live {record['active_refills']}" if args.scores else
                        f"wall {record['wall_s']:.6f} s live {record['refills']}")
                print("round",j+1,arm,"outputs",record["output_ids"],"calls",record["calls"],
                      "eight",int(record["eight_graph"]),detail,flush=True)
            doc["rounds"].append(group)
    require(source_files(args.repo)==source,"Changed source files")
    doc["summary"]=summary(doc)
    validate(doc,proof)
    raw=json.dumps(doc,ensure_ascii=True,allow_nan=False,separators=(",",":"))+"\n"
    validate(json.loads(raw),proof)
    with args.out.open("x",encoding="utf-8") as f:
        f.write(raw)
    print(json.dumps(doc["summary"],allow_nan=False,sort_keys=True),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="command",required=True)
    c=modes.add_parser("check")
    c.add_argument("report",type=Path)
    c.add_argument("--proof",type=Path)
    c.add_argument("--repo",type=Path)
    r=modes.add_parser("run")
    r.add_argument("alias",choices=MODELS)
    r.add_argument("--repo",type=Path,required=True)
    r.add_argument("--binary",type=Path,required=True)
    r.add_argument("--weights",choices=("repack",),default="repack")
    r.add_argument("--out",type=Path,required=True)
    r.add_argument("--scenario",choices=(*SETS,"cli"),default="queue")
    r.add_argument("--rounds",choices=(1,3,6),type=int)
    r.add_argument("--avx2",action="store_true")
    opts=r.add_mutually_exclusive_group()
    opts.add_argument("--scores",action="store_true")
    opts.add_argument("--proof",type=Path)
    a=p.parse_args()
    if a.command=="check":
        data=json.loads(a.report.read_bytes())
        if a.repo:
            require(source_files(a.repo)==data["source"],"Unexpected exported sources")
        print(json.dumps(validate(data,a.proof.read_bytes() if a.proof else None),allow_nan=False,sort_keys=True))
        return
    a.repo=a.repo.resolve(strict=True)
    a.binary=a.binary.resolve(strict=True)
    if a.scenario=="cli":
        if a.avx2 or a.proof or a.scores or a.rounds:
            p.error("CLI checks use their own natural JSONL workloads")
    elif a.proof:
        if a.scenario!="queue" or a.rounds==1:
            p.error("Only queue timings with 3 or 6 rotations use --proof")
        a.rounds=a.rounds or 3
    else:
        if not a.scores or a.rounds not in (None,1):
            p.error("Use --scores for one diagnostic or --proof for matched timings")
        a.rounds=1
    if sys.platform!="linux" or a.out.exists() or not a.out.parent.is_dir():
        p.error("Use Linux with a new output file under an existing directory")
    a.cpus=sorted(os.sched_getaffinity(0))
    if a.cpus!=[0,2,4]:
        p.error("Reproduce the three-worker placement with taskset -c 0,2,4")
    a.threads,a.mask=3,"0x15"
    a.steps=8
    a.requests=len(SETS.get(a.scenario,()))
    run(a)


if __name__=="__main__":
    main()
