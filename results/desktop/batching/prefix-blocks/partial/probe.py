"""No-build, correctness-only pilot of deliberately aligned final-chunk cache cuts."""
import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys

import gate as g
from gate import need,eq

AVX2="a8a210ad254e42c4d945c83c65973b5b56b8f748405d01573474ff860fd2728a"


def take(d,fields):
    return {key:d[key] for key in fields.split() if key in d}


def launch(doc,role,local,model,server):
    from unittest.mock import patch
    result=dict(arm=role,rows=[])
    doc["runs"].append(result)
    meta=doc["meta"]
    original=subprocess.Popen
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if meta["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    def command(cmd,*a,**kw):
        need(cmd[:3]==[str(server),"-m",str(model)] and "flags" not in result,"Unexpected process")
        flags=cmd[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        result.update(flags=flags,controls={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")})
        eq(flags,g.FLAGS,"Server arguments")
        eq(result["controls"],g.controls(meta["avx2"]),"Server controls")
        return original(cmd,*a,**kw)

    with (patch.dict(os.environ,env,clear=True),patch.object(local,"runtime",return_value=server),
          patch.object(subprocess,"Popen",command),
          local.running(model,"cpu",3,2048,mask="0x15",batch_threads=3,batch_mask="0x15",bench=True,
                        weights="mapped",record_ids=True,ubatch_size=256,
                        extra=("--slots","--no-kv-unified","-lv","4","--no-log-prefix","--no-log-timestamps")) as client):
        need(os.path.samefile(server,f"/proc/{client.pid}/exe") and
             os.path.samefile(model,client.json("/props")["model_path"]),"Mapped model or process")
        result["slots"]=[take(s,"id n_ctx is_processing speculative llmcpu_prefix_block llmcpu_slot_policy "
                              "llmcpu_prefix_oss llmcpu_prefix_dense") for s in client.json("/slots")]
        eq(result["slots"],[g.SLOT],"Unexpected slot policy")
        for case in doc["cases"]:
            payload=g.request(case,role,meta["steps"])
            response=client.json("/completion",payload)
            answer=take(response,"tokens content id_slot index stop stop_type stopping_word truncated "
                                 "tokens_evaluated tokens_predicted tokens_cached")
            counts=take(response["timings"],"prompt_n cache_n predicted_n draft_n draft_n_accepted")
            row=dict(name=case["name"],payload_sha256=g.digest(payload),answer=answer,counts=counts,
                     settings=take(response["generation_settings"],"temperature seed n_predict ignore_eos "
                                   "n_probs stream backend_sampling"))
            result["rows"].append(row)
            print(role,case["name"],len(case["ids"]),counts["cache_n"],counts["prompt_n"],
                  g.digest(answer["tokens"])[:12],flush=True)
            need(counts["cache_n"]==(case["cut"] if role=="ordinary" else 0),"Unexpected observed cutoff")
        masks=set()
        for task in Path(f"/proc/{client.pid}/task").iterdir():
            try:
                masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
            except ProcessLookupError:
                continue
        result["masks"]=[list(m) for m in sorted(masks)]
    events=client.evidence
    special=("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")
    result["trace"]=[s for s in events if s.startswith(special)]
    result["events"]=sorted({s for s in events if s.startswith("llmcpu ") and not s.startswith(special)})
    result["buffered"]=[s for s in events if "model buffer size" in s or "using device CUDA" in s or "CPU_REPACK" in s]
    scores=iter(s.split()[-1] for s in result["trace"] if s.startswith("llmcpu slots scores "))
    for row in result["rows"]:
        row["scores"]=[next(scores) for _ in range(meta["steps"])]
    need(next(scores,None) is None,"Extra logits")
    g.inspect(result,role,meta,doc["cases"])


def collect(doc,args):
    import fcntl
    repo=args.repo.resolve(strict=True)
    server=(args.server or (repo/"build/linux/bin/llama-server")).resolve(strict=True)
    helpers={repo/k:h for k,h in g.SOURCE["helper_sha256"].items()}
    for path,pin in helpers.items():
        g.read(path,pin)
    sys.path.insert(0,str(repo/"scripts"))
    import local
    need(Path(local.__file__).resolve()==repo/"scripts/local.py","Wrong launcher")
    model=local.resolve_model(args.alias)
    gguf=g.MODELS[args.alias]
    need(model.name==gguf["file"] and model.stat().st_size==gguf["bytes"],"Wrong model")
    meta=g.metadata(args.alias,args.profile,args.server_sha,args.avx2)
    doc.update(meta=meta,cases=g.fixtures(args.alias,args.profile),runs=[])
    def stamp():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns)
                for f in (model,server,*helpers) for s in [f.stat()]]
    initial=stamp()
    def check():
        need(initial==stamp() and sorted(os.sched_getaffinity(0))==[0,2,4],"Inputs or affinity changed")
        for key,h in meta["tools"].items():
            g.read(g.HERE/key,h)
    check()
    with model.open("rb") as weights,server.open("rb") as program:
        fcntl.flock(weights,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(weights.fileno()),model.stat()) and
             file_digest(program,"sha256").hexdigest()==args.server_sha and
             file_digest(weights,"sha256").hexdigest()==gguf["sha256"],"Model or server identity")
        check()
        for role in g.ARMS:
            launch(doc,role,local,model,server)
            check()
        program.seek(0)
        need(file_digest(program,"sha256").hexdigest()==args.server_sha,"Executable changed")
        check()
    doc["result"]=g.compare(doc,args.server_sha)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","check"))
    parser.add_argument("alias",nargs="?",choices=g.REFERENCE)
    parser.add_argument("--repo",type=Path,default=Path("local-runs/index-check/window62"))
    parser.add_argument("--server",type=Path)
    parser.add_argument("--server-sha")
    parser.add_argument("--profile",choices=g.PROFILES,default="quick")
    parser.add_argument("--avx2",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.server_sha=args.server_sha or (AVX2 if args.avx2 else g.SERVER)
    if args.command=="run":
        need(args.alias,"Choose a model")
        need(not args.avx2 or args.server,"Give explicit AVX2 executable")
        doc={}
        with args.out.open("xb") as f:
            try:
                collect(doc,args)
            except (Exception,SystemExit) as exc:
                doc["invalid"]=type(exc).__name__+" "+str(exc)[:180]
            finally:
                f.write(json.dumps(doc,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()+b"\n")
    return g.verify(args.out,args.server_sha)


if __name__=="__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("INVALID",str(exc)[:240],file=sys.stderr)
        sys.exit(2)
