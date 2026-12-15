"""Exercise the released prefix-window candidate on eight independently scored requests."""
import argparse
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import gate as g
from gate import need


def launch(args,arm,model,driver,batch,local):
    blocks = arm!="fresh"
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if blocks:
        env["LLMCPU_PREFIX_BLOCKS"] = "1"
    if args.avx2:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    popen = subprocess.Popen
    launch_info = {}

    def observed(command,*a,**kw):
        need(command[:3]==[str(args.binary),"-m",str(model)] and not launch_info,"Wrong server or weights")
        flags = command[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        launch_info.update(flags=flags,controls={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")})
        g.same(flags,g.FLAGS,"Unexpected server command "+repr(flags))
        g.same(launch_info["controls"],g.controls(arm,args.avx2),
               "Unexpected CPU controls "+repr(launch_info["controls"]))
        return popen(command,*a,**kw)

    with (patch.dict(os.environ, env, clear=True), patch.object(local,"runtime",return_value=args.binary),
          patch.object(subprocess,"Popen",observed),
          local.running(model,"cpu",3,2048,mask="0x15",batch_mask="0x15",batch_threads=3,
                        bench=True,weights="mapped",record_ids=True,ubatch_size=256,
                        extra=("--slots","--no-kv-unified","--no-log-prefix","--no-log-timestamps")) as client):
        batch.verify_pool(client,1,2048,model,prefix=blocks)
        need(client.binary==args.binary and os.path.samefile(args.binary,f"/proc/{client.pid}/exe") and
             client.weights=="mapped" and client.checkpoints_disabled and client.ubatch_size==256,
             "Wrong server configuration")
        launch_info["affinity"]=sorted(os.sched_getaffinity(client.pid))
        row, = client.json("/slots")
        fields=("id","n_ctx","is_processing","speculative","llmcpu_prefix_block","llmcpu_slot_policy",
                "llmcpu_prefix_oss","llmcpu_prefix_dense")
        launch_info["slot"]={k:row[k] for k in fields if k in row}
        expected=g.launch_contract(arm,args.avx2)
        g.same(launch_info["slot"],expected["slot"],"Slot marker mismatch")
        g.same(launch_info["affinity"],expected["affinity"],"Server affinity changed")
        docs = g.proof.documents()
        items = [batch.Request(i+1,name,text,8) for i,(name,text) in enumerate(docs)]
        rows=[]
        events=local.events

        def scored(current,item,slot,ids,previous=None):
            i = item.line-1
            need(current is client and slot==0 and item==items[i], "Request owner or output length")
            prior = rows[-1]["ids"] if rows and blocks else []
            need(previous==prior,"Wrong prompt predecessor")
            parts=[]
            def capture(*a,**kw):
                for at,part in events(*a,**kw):
                    parts.append(part["content"])
                    yield at,part
            with patch.object(local,"events",capture):
                r=driver.request(client,item.key,ids,item.steps,bool(previous))
            r.update(original=i,text="".join(parts))
            for k in ("wall_s","ttft_s","prompt_ms","predicted_ms"):
                del r[k]
            rows.append(r)
            return dict(id=item.key,response=r["text"],stop="limit",prompt_tokens=len(ids),generated_tokens=8)

        def connected(path,backend,threads,ctx,**kw):
            need(path==model and backend=="cpu" and threads==3 and ctx==2048 and kw["mask"]=="0x15" and
                 kw["weights"]=="mapped" and kw["independent_slots"]==1 and kw["one_shot"] is True and
                 kw["independent_alias"] is None and kw["independent_prefix"]==args.alias,"Wrong CLI settings")
            return nullcontext(client)

        with patch.object(batch,"complete_ids",scored):
            if not blocks:
                emitted = list(batch.prefix_queue(client,items,2048,True,False))
            else:
                cmd=["batch_prompts.py",args.alias,"--raw","--threads","3","--mask","0x15","--steps","8","--reuse-prefix"]
                if arm=="window":
                    cmd.extend(["--prefix-window","8"])
                text="".join(json.dumps(dict(id=name,prompt=prompt))+"\n" for name,prompt in docs)
                output=StringIO()
                with (patch.object(sys,"argv",cmd), patch.object(sys,"stdin",StringIO(text)),
                      patch.object(local,"running",connected),redirect_stdout(output)):
                    batch.main()
                emitted=[json.loads(line) for line in output.getvalue().splitlines()]
        launch_info["emitted"]=[next(i for i,(name,_) in enumerate(docs) if name==row["id"]) for row in emitted]
        for i,r in enumerate(sorted(rows,key=lambda r:r["original"])):
            g.same(emitted[i],dict(id=r["name"],response=r["text"],stop="limit",
                                   prompt_tokens=len(r["ids"]),generated_tokens=8),"Wrong returned row")
    lines=client.evidence
    driver.check_trace(args,"blocks" if blocks else "fresh",rows,lines)
    tags=("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")
    trace=[s for s in lines if s.startswith(tags)]
    markers=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(tags)})
    return dict(order=[r["original"] for r in rows],rows=rows,trace=trace,events=markers,launch=launch_info)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=g.MODELS)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--binary-sha",help="Explicit digest for a new local build")
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--steps",type=int,choices=[8],default=8)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.scores=True
    args.repo=args.repo.resolve(strict=True)
    args.binary=args.binary.resolve(strict=True)
    args.binary_sha=args.binary_sha or g.SERVER[args.avx2]
    g.audit.sha(args.binary_sha,"Server")
    need(args.out.parent.is_dir() and not args.out.exists() and not args.out.is_symlink(),"Expected a new output file")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Select CPU IDs 0, 2 and 4")
    driver,batch,local,weights=g.load_driver(args.repo)
    model=local.resolve_model(args.alias)
    source=args.repo/"scripts/batch_prompts.py"
    inputs=[args.binary,model,source,*[args.repo/k for k in g.proof.CONFIG["helper_sha256"]]]
    snapshot=lambda: [weights.identity(f) for f in inputs]
    before=snapshot()
    target=g.MODELS[args.alias]
    need(model.name==target["file"] and model.stat().st_size==target["bytes"] and weights.sha256(model)==target["sha256"],
         "GGUF filename, size or hash mismatch")
    need(weights.sha256(args.binary)==args.binary_sha,"Server hash mismatch")
    g.reference(args.alias)
    doc=dict(meta=g.metadata(args.alias,args.avx2,args.binary_sha),runs={})
    for arm in g.ARMS:
        run=launch(args,arm,model,driver,batch,local)
        need(snapshot()==before and sorted(os.sched_getaffinity(0))==[0,2,4],"Changed inputs or affinity")
        g.validate_arm(doc["meta"],arm,run)
        doc["runs"][arm]=run
        print(g.status(doc["meta"],arm,run),flush=True)
    summary=g.validate(doc,args.binary_sha)
    need(weights.sha256(args.binary)==args.binary_sha and snapshot()==before,"Changed server or input")
    with args.out.open("x") as f:
        json.dump(doc,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print(g.result(summary),flush=True)


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ValueError,OSError,KeyError,StopIteration) as error:
        raise SystemExit("DECLINED window verification. "+str(error)) from error
