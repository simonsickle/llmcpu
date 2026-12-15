"""Live guarded Qwen native proof or offline audit. No time claims from these launches."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys

import spec as p
from spec import need,eq,original as g


def take(d,names):
    return {key:d[key] for key in names.split() if key in d}


def render(local,client,profile):
    if profile not in p.NATURAL:
        return p.static_cases(profile)
    rows=[]
    for i,(name,text,expected) in enumerate(p.questions()):
        body=text
        if profile=="chat":
            request=local.chat_template(client,local.user_turn([],text),False)
            eq(request,dict(messages=[dict(role="user",content=text)],reasoning_effort="none"),"Chat controls")
            body=client.json("/apply-template",request)["prompt"]
        pieces=client.json("/tokenize",dict(content=body,add_special=True,parse_special=True,with_pieces=True))["tokens"]
        ids=[r["id"] for r in pieces]
        if profile=="raw":
            eq(ids,expected,"Raw prompt changed")
        rows.append(dict(name=name,reset=i==0,rendered=body,ids=ids,pieces=pieces))
    p.validate_inputs(rows,profile)
    return rows


def launch(doc,local,server,model,role):
    from unittest.mock import patch
    m=doc["meta"]
    run=dict(role=role,rows=[])
    doc["runs"].append(run)
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if role!="fresh":
        env["LLMCPU_PREFIX_BLOCKS"]="1"
    if role=="partial":
        env["LLMCPU_PREFIX_PARTIAL"]=p.ALIAS
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    start=subprocess.Popen
    def command(cmd,*a,**kw):
        need(cmd[:3]==[str(server),"-m",str(model)] and "flags" not in run,"Wrong binary or weights")
        flags=cmd[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        run.update(flags=flags,controls={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")})
        eq(flags,g.FLAGS,"Launch command")
        eq(run["controls"],p.controls(role,m["avx2"]),"Launch controls")
        return start(cmd,*a,**kw)

    with (patch.dict(os.environ,env,clear=True),patch.object(local,"runtime",return_value=server),
          patch.object(subprocess,"Popen",command),
          local.running(model,"cpu",3,2048,mask="0x15",batch_threads=3,batch_mask="0x15",bench=True,
                        weights="mapped",record_ids=True,ubatch_size=256,
                        extra=("--slots","--no-kv-unified","-lv","4","--no-log-prefix","--no-log-timestamps")) as client):
        need(os.path.samefile(server,f"/proc/{client.pid}/exe") and
             os.path.samefile(model,client.json("/props")["model_path"]),"Model or server mismatch")
        run["slots"]=[take(s,"id n_ctx is_processing speculative llmcpu_prefix_block llmcpu_prefix_partial "
                          "llmcpu_slot_policy llmcpu_prefix_dense llmcpu_prefix_oss") for s in client.json("/slots")]
        eq(run["slots"],[p.slot(role)],"Wrong slot marker "+str(run["slots"]))
        inputs=render(local,client,m["profile"])
        eq(inputs,doc.setdefault("inputs",inputs),"Prompt tokenization changed")
        run["input_sha256"]=p.digest(inputs)
        for item in inputs:
            request=p.payload(m,role,item)
            response=client.json("/completion",request)
            counts=take(response["timings"],"cache_n prompt_n predicted_n draft_n draft_n_accepted")
            answer=take(response,"tokens index id_slot content stop stop_type stopping_word truncated "
                                 "tokens_evaluated tokens_predicted tokens_cached")
            row=dict(name=item["name"],payload_sha256=p.digest(request),counts=counts,answer=answer,
                     settings=take(response["generation_settings"],"temperature seed n_predict ignore_eos "
                                   "n_probs stream backend_sampling"))
            run["rows"].append(row)
            print(role,item["name"],len(item["ids"]),counts["cache_n"],counts["prompt_n"],counts["predicted_n"],
                  answer["stop_type"],p.digest(answer["tokens"])[:12],flush=True)
        masks=set()
        for task in Path(f"/proc/{client.pid}/task").iterdir():
            try:
                masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
            except ProcessLookupError:
                continue
        run["masks"]=[list(mask) for mask in sorted(masks)]
    events=client.evidence
    tags=("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")
    run["trace"]=[s for s in events if s.startswith(tags)]
    run["events"]=sorted({s for s in events if s.startswith("llmcpu ") and not s.startswith(tags)})
    run["mapped"]=[s for s in events if "model buffer size" in s or "using device CUDA" in s or "CPU_REPACK" in s]
    hashes=iter(line.split()[-1] for line in run["trace"] if line.startswith("llmcpu slots scores "))
    for r in run["rows"]:
        r["scores"]=[next(hashes) for _ in r["answer"]["tokens"]]
    need(next(hashes,None) is None,"Spurious logits")
    p.launch(run,m,inputs,role)


def collect(doc,args):
    import fcntl
    repo=args.repo.resolve(strict=True)
    server=args.server.resolve(strict=True)
    files={repo/k:v for k,v in {**p.MANIFEST["after"],**g.SOURCE["helper_sha256"]}.items()}
    for path,h in files.items():
        g.read(path,h)
    sys.path.insert(0,str(repo/"scripts"))
    import local
    need(Path(local.__file__).resolve()==repo/"scripts/local.py","Wrong launcher")
    model=local.resolve_model(p.ALIAS) if args.model is None else args.model.resolve(strict=True)
    need(model.name==p.MODEL["file"] and model.stat().st_size==p.MODEL["bytes"],"GGUF size or filename")
    meta=p.metadata(args.profile,args.server_sha,args.avx2)
    doc.update(meta=meta,runs=[])
    def stamp():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for path in (server,model,*files) for s in [path.stat()]]
    initial=stamp()
    def check():
        need(sorted(os.sched_getaffinity(0))==[0,2,4] and stamp()==initial and
             p.tools()==meta["tools"],"Files or CPU mask changed")
    check()
    with model.open("rb") as weights,server.open("rb") as binary:
        fcntl.flock(weights,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(weights.fileno()),model.stat()) and
             file_digest(binary,"sha256").hexdigest()==args.server_sha and
             file_digest(weights,"sha256").hexdigest()==p.MODEL["sha256"],"Server or GGUF digest")
        check()
        for role in p.ROLES:
            launch(doc,local,server,model,role)
            check()
        binary.seek(0)
        need(file_digest(binary,"sha256").hexdigest()==args.server_sha,"Executable changed")
        check()
    doc["result"]=p.evaluate(doc,args.server_sha)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","check"))
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--server",type=Path)
    parser.add_argument("--server-sha",required=True)
    parser.add_argument("--profile",choices=p.PROFILES)
    parser.add_argument("--avx2",action="store_true")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="run":
        need(args.repo and args.server and args.profile,"Supply --repo, --server and --profile")
        doc={}
        with args.out.open("xb") as stream:
            try:
                collect(doc,args)
            except (Exception,SystemExit) as exc:
                doc["invalid"]=type(exc).__name__+" "+str(exc)[:240]
            finally:
                stream.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    doc,h=p.proof(args.out,args.server_sha)
    result=doc["result"]
    need(not args.profile or result["profile"]==args.profile,"Profile mismatch")
    need(not args.avx2 or result["avx2"],"Expected AVX2 record")
    print("PASS" if result["passed"] else "REJECT",args.out,h,json.dumps(result,sort_keys=True))
    return 0 if result["passed"] else 1


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("INVALID",str(exc)[:240],file=sys.stderr)
        sys.exit(2)
