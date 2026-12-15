"""Replay all score controls or time four paired commands only after a valid proof."""
import argparse
import fcntl
from hashlib import file_digest
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys

import protocol as p
from protocol import need, eq


def take(obj, fields):
    return {k:obj[k] for k in fields.split() if k in obj}


def scored(alias,bp,local,server,model,fixed,width):
    from unittest.mock import patch
    docs,data=p.inputs()
    ids=p.reference(alias)[3]
    index={tuple(prompt):i for i,prompt in enumerate(ids)}
    launch=dict(window=width,fixed=fixed,argv=p.argv(alias,width),reads=[],tokenized=[],rows=[])
    rows,prints=launch["rows"],launch["reads"]
    consumed=eof=0
    def input_lines():
        nonlocal consumed,eof
        for line in data.decode().splitlines(keepends=True):
            if consumed:
                need(prints,"Blocked first result behind input")
            consumed+=1
            yield line
        need(width>8 or len(prints)==8,"Looked beyond a full window")
        eof+=1
    class Output(StringIO):
        def write(self,value):
            if value.endswith("\n"):
                prints.append([consumed,eof,len(rows)])
            return super().write(value)
    out=Output()

    popen,original,extract=subprocess.Popen,local.Client.json,local.trace_evidence
    def observe(cmd,*a,**kw):
        need(os.path.samefile(cmd[0],server) and cmd[1]=="-m" and os.path.samefile(cmd[2],model) and
             "flags" not in launch,"Unexpected process, server or model")
        cmd=[*cmd,"-lv","4","--no-log-prefix","--no-log-timestamps"]
        flags=cmd[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        kw["env"].update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
        controls={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")}
        launch.update(flags=flags,controls=controls)
        eq(flags,p.FLAGS,"Process options")
        eq(controls,p.ENV,"Unexpected runtime override")
        return popen(cmd,*a,**kw)

    def trace(raw):
        lines=extract(raw)
        need(any("CPU_Mapped model buffer size" in line for line in lines) and
             not any(x in line for line in lines for x in ("CPU_REPACK","using device CUDA","llmcpu slots policy")),
             "Unexpected device or layout")
        launch["trace"]=[s for s in lines if s.startswith(p.TRACE)]
        launch["events"]=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(p.TRACE)})
        return lines

    def observe_http(client,route,data=None):
        if route=="/completion":
            i=index[tuple(data["prompt"])]
            wanted=p.payload(ids[i],rows,fixed)
            sent=wanted.copy()
            if not fixed:
                sent.pop("return_tokens")
            eq(data,sent,"Unexpected completion request")
            result=original(client,route,dict(data,return_tokens=True))
            rows.append(dict(original=i,payload_sha256=p.digest(wanted),samples=result["tokens"],
                             answer=take(result,"id_slot index stop stop_type truncated content stopping_word "
                                                 "tokens_cached tokens_evaluated tokens_predicted"),
                             counts=take(result["timings"],"cache_n prompt_n predicted_n draft_n draft_n_accepted"),
                             settings=take(result["generation_settings"],"seed temperature n_predict ignore_eos "
                                           "backend_sampling stream n_probs")))
            return result
        result=original(client,route,data)
        if route=="/slots":
            need(os.path.samefile(server,f"/proc/{client.pid}/exe"),"Resolved binary mismatch")
            masks=set()
            for task in Path(f"/proc/{client.pid}/task").iterdir():
                try:
                    masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
                except ProcessLookupError:
                    continue
            launch["affinity"]=[list(m) for m in sorted(masks)]
            launch["slots"]=[take(s,"id n_ctx is_processing speculative llmcpu_prefix_block "
                                  "llmcpu_prefix_oss llmcpu_prefix_dense llmcpu_slot_policy") for s in result]
            eq(launch["slots"],[p.SLOT],"Unexpected slot")
            eq(launch["affinity"],[[0,2,4]],"Server worker mask")
        elif route=="/tokenize":
            i=len(launch["tokenized"])
            eq(data,dict(content=docs[i][1],add_special=True,parse_special=True),"Tokenizer input")
            eq(result["tokens"],ids[i],"Prompt IDs")
            launch["tokenized"].append(p.digest(result["tokens"]))
        else:
            need(route=="/props","Unexpected API route")
        return result

    def fixed_completion(client,item,slot,tokens,previous=None):
        i=item.line-1
        need(slot==0 and item.steps==8 and item.key==docs[i][0] and tokens==ids[i],"Fixed request assignment")
        eq(previous,ids[rows[-1]["original"]] if rows else [],"Prior request")
        res=client.json("/completion",p.payload(tokens,previous,True))
        return dict(id=item.key,response=res["content"],stop=res["stop_type"],prompt_tokens=len(tokens),
                    generated_tokens=res["tokens_predicted"])

    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    with (patch.dict(os.environ,env,clear=True),patch.object(subprocess,"Popen",observe),
          patch.object(local,"trace_evidence",trace),patch.object(local.Client,"json",observe_http),
          patch.object(bp,"complete_ids",fixed_completion if fixed else bp.complete_ids),
          patch.object(sys,"stdin",input_lines()),patch.object(sys,"stdout",out),
          patch.object(sys,"argv",[str(p.QUEUE),*launch["argv"]])):
        bp.main()
    need((consumed,eof)==(8,1),"Incomplete request stream")
    launch["stdout"]=out.getvalue()
    p.inspect(launch,alias,fixed,width)
    print(alias,"fixed" if fixed else "natural",width,[r["original"] for r in rows],
          sum(r["counts"]["cache_n"] for r in rows),"reused",[r[2] for r in prints],
          p.sha(launch["stdout"].encode()),flush=True)
    return launch


def timed(args,repo,doc,before,unchanged):
    # Use the original paired command study's concurrent nonblocking pipes.
    import run as transport
    need(Path(transport.__file__).resolve()==p.COMMANDS/"run.py","Unexpected timer helper")
    env=transport.environment()
    env["PYTHONPATH"]=str(repo/"scripts")
    doc.update(launches=[])
    for i,pair in enumerate(p.PAIRS,1):
        for width in pair:
            cmd=[sys.executable,"-BS","-X","utf8",str(p.QUEUE),*p.argv(args.alias,width)]
            before()
            raw,elapsed,arrivals=transport.execute(cmd,repo,env,p.inputs()[1],False)
            unchanged()
            result=p.time_record(args.alias,raw,i,width,elapsed,arrivals)
            if not doc["launches"]:
                doc["answers"]=p.cli.answers(raw)
            doc["launches"].append(result)
            print(args.alias,i,width,"whole",round(elapsed/1e9,3),"second",round(arrivals[1]/1e9,3),
                  result["stdout_sha256"],flush=True)


def collect(args,doc,proof):
    repo=args.repo.resolve(strict=True)
    alias=args.alias
    sys.path[:0]=[str(p.QUEUE.parent),str(repo/"scripts")]
    import batch_prompts as bp
    import local
    need(Path(bp.__file__).resolve()==p.QUEUE and Path(local.__file__).resolve()==repo/"scripts/local.py",
         "Wrong launcher source")
    server=(repo/"build/desktop/bin/llama-server")
    if not server.is_file():
        server=repo/"build/linux/bin/llama-server"
    model=local.resolve_model(alias)
    target=p.MODELS[alias]
    need(model.name==target["file"] and model.stat().st_size==target["bytes"],"GGUF name or size")
    files={repo/k:h for k,h in p.CONFIG["helper_sha256"].items()}
    files.update({p.HERE/k:h for k,h in p.scripts().items()})
    files.update({p.WINDOW/k:h for k,h in p.PINS.items()})
    files.update({server:args.server_sha,model:target["sha256"]})
    def stamp():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns) for path in files for s in [path.stat()]]
    first=stamp()
    def unchanged():
        need(first==stamp() and sorted(os.sched_getaffinity(0))==[0,2,4],"Changed files or affinity")
    def before():
        unchanged()
        for path,h in files.items():
            with path.open("rb") as stream:
                need(file_digest(stream,"sha256").hexdigest()==h,"File digest mismatch "+path.name)
        unchanged()
    doc["meta"]=p.meta(alias,args.server_sha,proof[1] if proof else None)
    p.reference(alias)
    with model.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(model.stat(),os.fstat(lock.fileno())),"Model lock")
        if proof:
            timed(args,repo,doc,before,unchanged)
            doc["result"]=p.time_result(doc,args.server_sha,proof)
        else:
            doc["runs"]=[]
            before()
            for fixed,width in p.SCHEDULE:
                doc["runs"].append(scored(alias,bp,local,server,model,fixed,width))
                unchanged()
            doc["result"]=p.proof_result(doc,args.server_sha)
        before()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("proof","time","check"))
    parser.add_argument("alias",nargs="?",choices=p.MODELS)
    parser.add_argument("--repo",type=Path,default=Path("local-runs/index-check/window62"))
    parser.add_argument("--server-sha",default=p.SERVER)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--proof",type=Path,help="Passing score proof, required for timing or checking a time run")
    args=parser.parse_args()
    gate=p.proof(args.proof,args.server_sha) if args.proof else None
    if args.command!="check":
        need(args.alias and (args.command=="time")==bool(gate),"Specify model and give --proof only with time")
        need(not gate or gate[0]["meta"]["model"]==args.alias,"Proof model differs")
        record={}
        with args.out.open("xb") as output:
            try:
                collect(args,record,gate)
            except (Exception,SystemExit) as exc:
                record["invalid"]=type(exc).__name__+" "+str(exc)[:240]
                raise
            finally:
                output.write(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    if gate:
        data=args.out.read_bytes()
        doc=p.parse(data)
        result=p.time_result(doc,args.server_sha,gate)
        eq(result,doc["result"],"Different time summary")
        h=p.sha(data)
    else:
        doc,h=p.proof(args.out,args.server_sha)
    need(not args.alias or doc["meta"]["model"]==args.alias,"Unexpected model")
    print("PASS",args.out,h,json.dumps(doc["result"],sort_keys=True))


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        print("INVALID",type(error).__name__,str(error)[:240],file=sys.stderr)
        sys.exit(2)
