"""Verify exact command output, scores and cache counts. Optionally time the plain CLI after resident wins."""
from argparse import ArgumentParser
import fcntl
from hashlib import file_digest
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys

import evidence as e
from evidence import p,eq,need,sha,digest,read
from collect import take


def clean(avx2):
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_","PYTHON"))}
    if avx2:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return env


def scored(run,scores,window,role,bp,local,server,model):
    from unittest.mock import patch
    m=scores["meta"]
    order,docs,stdin,_=e.data(scores,window)
    index={tuple(item["ids"]):i for i,item in enumerate(scores["inputs"])}
    run.update(role=role,argv=e.argv(scores,window,role),tokenized=[],templates=[],rows=[],emitted=[])
    read_count=eof=0
    def stream():
        nonlocal read_count,eof
        for line in stdin.decode().splitlines(keepends=True):
            need(not read_count or run["emitted"],"Read beyond first line before first output")
            read_count+=1
            yield line
        need(len(run["emitted"])==8,"Read past a full window")
        eof+=1
    class Output(StringIO):
        def write(self,text):
            if text.endswith("\n"):
                run["emitted"].append([read_count,eof,len(run["rows"])])
            return super().write(text)
    output=Output()
    start,request,logs=subprocess.Popen,local.Client.json,local.trace_evidence
    def child(cmd,*args,**kw):
        need(os.path.samefile(cmd[0],server) and cmd[1]=="-m" and os.path.samefile(cmd[2],model) and
             "flags" not in run,"Unexpected process or model")
        args2=[*cmd,"-lv","4","--no-log-prefix","--no-log-timestamps"]
        flags=args2[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        kw["env"].update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
        controls={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")}
        run.update(flags=flags,controls=controls)
        eq(flags,e.FLAGS,"Command options")
        eq(controls,p.controls(role,m["avx2"]),"Runtime environment")
        return start(args2,*args,**kw)

    def observe(client,route,data=None):
        if route=="/completion":
            case=scores["inputs"][index[tuple(data["prompt"])]]
            sent=p.payload(m,role,dict(case,reset=not run["rows"]))
            eq(data,{k:v for k,v in sent.items() if k!="return_tokens"},"Unexpected request")
            response=request(client,route,sent)
            run["rows"].append(dict(name=case["name"],payload_sha256=digest(sent),
                    counts=take(response["timings"],"cache_n prompt_n predicted_n draft_n draft_n_accepted"),
                    answer=take(response,"tokens index id_slot content stop stop_type stopping_word truncated "
                                         "tokens_evaluated tokens_predicted tokens_cached"),
                    settings=take(response["generation_settings"],"temperature seed n_predict ignore_eos "
                                         "n_probs stream backend_sampling")))
            return response
        result=request(client,route,data)
        if route=="/props":
            need(os.path.samefile(model,result["model_path"]),"Model path")
        elif route=="/slots":
            need(os.path.samefile(server,f"/proc/{client.pid}/exe"),"Binary path")
            masks=set()
            for task in Path(f"/proc/{client.pid}/task").iterdir():
                try:
                    masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
                except ProcessLookupError:
                    continue
            run["masks"]=[list(a) for a in sorted(masks)]
            run["slots"]=[take(s,"id n_ctx is_processing speculative llmcpu_prefix_block llmcpu_prefix_partial "
                                  "llmcpu_slot_policy llmcpu_prefix_dense llmcpu_prefix_oss") for s in result]
        elif route=="/apply-template":
            j=len(run["templates"])
            eq(data,dict(messages=[dict(role="user",content=docs[j]["prompt"])],reasoning_effort="none"),
               "Different user question")
            run["templates"].append(sha(result["prompt"].encode()))
        elif route=="/tokenize":
            i=order[len(run["tokenized"])]
            eq(data,dict(content=scores["inputs"][i]["rendered"],add_special=True,parse_special=True),
               "Different rendered prompt")
            eq(result["tokens"],scores["inputs"][i]["ids"],"Different input IDs")
            run["tokenized"].append(digest(result["tokens"]))
        else:
            raise ValueError("Unexpected route "+route)
        return result

    def trace(raw):
        lines=logs(raw)
        run["trace"]=[s for s in lines if s.startswith(e.TRACE)]
        run["events"]=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(e.TRACE)})
        run["mapped"]=[s for s in lines if "model buffer size" in s or "using device CUDA" in s or "CPU_REPACK" in s]
        return lines

    with (patch.dict(os.environ,clean(m["avx2"]),clear=True),patch.object(local.Client,"json",observe),
          patch.object(subprocess,"Popen",child),patch.object(local,"trace_evidence",trace),
          patch.object(sys,"stdin",stream()),patch.object(sys,"stdout",output),
          patch.object(sys,"argv",[str(bp.__file__),*run["argv"]])):
        bp.main()
    need((read_count,eof)==(8,1),"Incomplete command input")
    run["stdout"]=output.getvalue()
    hashes=iter(s.split()[-1] for s in run["trace"] if s.startswith("llmcpu slots scores "))
    for row in run["rows"]:
        row["scores"]=[next(hashes) for _ in row["answer"]["tokens"]]
    need(next(hashes,None) is None,"Unexpected scores")
    print(role,sha(run["stdout"].encode()),[r["counts"]["cache_n"] for r in run["rows"]],flush=True)


def timed(doc,repo,scores,role):
    sys.path.insert(0,str(e.COMMANDS))
    import run as transport
    need(Path(transport.__file__).resolve()==e.COMMANDS/"run.py","Wrong pipe helper")
    window=doc["protocol"]["meta"]["window"]
    _,_,stdin,expected=e.data(scores,window)
    argv=e.argv(scores,window,role)
    cmd=[sys.executable,"-BS","-X","utf8",str(repo/"scripts/batch_prompts.py"),*argv]
    raw,elapsed,arrivals=transport.execute(cmd,repo,clean(scores["meta"]["avx2"]),stdin,False)
    doc["launches"].append(dict(role=role,argv=argv,elapsed_ns=elapsed,arrivals_ns=arrivals,
                                stderr_bytes=0,status=0,stdout_sha256=sha(raw)))
    need(raw==expected,"Different timed answer bytes")
    doc["stdout"]=raw.decode()
    print(role,elapsed,arrivals,sha(raw),flush=True)


def run(args,doc,scores,pin,identity):
    repo=args.repo.resolve(strict=True)
    files={repo/k:v for k,v in e.FILES.items()}
    for path,h in files.items():
        read(path,h)
    sys.path.insert(0,str(repo/"scripts"))
    import batch_prompts as bp
    import local
    need(Path(local.__file__).resolve()==repo/"scripts/local.py" and
         Path(bp.__file__).resolve()==repo/"scripts/batch_prompts.py","Wrong launcher")
    server=repo/"build/desktop/bin/llama-server"
    if not server.is_file():
        server=repo/"build/linux/bin/llama-server"
    model=local.resolve_model(p.ALIAS)
    need(model.name==p.MODEL["file"] and model.stat().st_size==p.MODEL["bytes"],"GGUF name or size")
    files.update({server:args.server_sha,model:p.MODEL["sha256"],args.scores:pin})
    if identity:
        files.update({args.proof:identity["proof_sha256"],args.resident_time:identity["resident_time_sha256"]})
    def stamp():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for path in files for s in [path.stat()]]
    initial=stamp()
    def verify(hashes=False):
        if hashes:
            for path,h in files.items():
                with path.open("rb") as stream:
                    need(file_digest(stream,"sha256").hexdigest()==h,"Identity changed "+path.name)
        need(sorted(os.sched_getaffinity(0))==[0,2,4] and stamp()==initial,"Placement or input changed")
    with model.open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(lock.fileno()),model.stat()),"Lock")
        verify(True)
        if identity:
            doc.update(protocol=identity,launches=[])
            for role in e.timing.ORDER:
                timed(doc,repo,scores,role)
                verify()
            doc["result"]=e.timed(doc,scores,identity)
        else:
            doc.update(meta=e.metadata(scores,pin,args.window),runs=[])
            for role in e.ROLES:
                item={}
                doc["runs"].append(item)
                scored(item,scores,args.window,role,bp,local,server,model)
                verify()
            doc["result"]=e.evaluate(doc,scores,pin)
        verify(True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("proof","time","check"))
    parser.add_argument("--repo",type=Path,default=Path("local-runs/index-check/partialcli70"))
    parser.add_argument("--server-sha",default=e.SERVER)
    parser.add_argument("--scores",required=True,type=Path)
    parser.add_argument("--window",action="store_true",help="Interleave the two directories and set --prefix-window 8")
    parser.add_argument("--proof",type=Path,help="Matched CLI proof for timing")
    parser.add_argument("--resident-time",type=Path,help="Positive resident timing for this score report")
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    scores,meta=e.timing.protocol(args.scores,args.server_sha)
    pin=meta["scores_sha256"]
    need(bool(args.proof)==bool(args.resident_time),"Supply both timing prerequisites or neither")
    identity=e.time_protocol(args,scores,pin) if args.proof else None
    if identity:
        need(args.window==identity["meta"]["window"],"Wrong command schedule")
    if args.command!="check":
        need((args.command=="time")==bool(identity),"Timing requires --proof and --resident-time")
        doc={}
        with args.out.open("xb") as output:
            try:
                run(args,doc,scores,pin,identity)
            except (Exception,SystemExit) as exc:
                doc["invalid"]=type(exc).__name__+" "+str(exc)[:240]
            finally:
                output.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    if identity:
        doc,h=e.clocks(args.out,scores,identity)
    else:
        doc,h=e.proof(args.out,scores,pin)
        need(doc["meta"]["window"]==args.window,"Wrong command schedule")
    print("PASS",args.out,h,json.dumps(doc["result"],sort_keys=True))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("INVALID",str(exc)[:240],file=sys.stderr)
        sys.exit(2)
