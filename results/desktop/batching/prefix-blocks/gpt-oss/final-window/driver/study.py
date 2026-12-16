"""GPT-OSS final-answer score controls, independent CLI replay, and model-free verification."""
import argparse
from contextlib import redirect_stderr
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import protocol as p
from protocol import need,eq


def evidence(data, rows, deliveries, log):
    lines=log(data)
    need(any("CPU_Mapped model buffer size" in line for line in lines) and
         not any("CPU_REPACK" in line or "using device CUDA" in line for line in lines),"mapping")
    actual=[s for s in lines if s.startswith(("llmcpu slots ","llmcpu delivered ","llmcpu prefix blocks "))]
    cursor=0
    def read(prefix):
        nonlocal cursor
        need(cursor<len(actual) and actual[cursor].startswith(prefix),"slot trace order")
        cursor+=1
        return actual[cursor-1][len(prefix):]
    prior=[]
    for row,ids in zip(rows,deliveries,strict=True):
        count=row["counts"]["cache_n"]
        prompts=row["input"]
        size=len(prompts)
        if cursor<len(actual) and actual[cursor].startswith("llmcpu prefix blocks "):
            row["marker"]=list(map(int,read("llmcpu prefix blocks ").split()))
            common=next((i for i,(x,y) in enumerate(zip(prior,prompts)) if x!=y),min(len(prior),size))
            need(row["marker"][0]==common,"stored causal history")
        for i,t in enumerate(ids):
            pp=int(i==0)
            pos=size-1+i
            start=count if pp else pos
            n=pos+1-start
            need(read(f"llmcpu slots view 0 {n} 0 {start} {pp} 1 {n*pp}")=="","graph view")
            h=read(f"llmcpu slots scores 0 {pos} {pp} 201088 ")
            need(p.hash_ok(h),"score digest")
            row["scores"].append(h)
            need(read("llmcpu delivered ")==str(t),"delivery mismatch")
        row["delivery_verified"]=True
        prior=prompts+ids[:-1]
    need(cursor==len(actual),"extra slot evidence")
    kv=[int(x) for x in re.findall(rb"creating\s+(?:non-)?SWA KV cache, size = ([0-9]+) cells",data)]
    return sorted(set(lines)&p.OPS),kv


def launch(bp, local, model, server, mode, inputs):
    from unittest.mock import patch
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(LLMCPU_VNNI="1",LLMCPU_AVX512="1")
    capture=dict(arm=mode,rows=[])
    deliveries=[]
    popen,request,logs=subprocess.Popen,local.Client.json,local.trace_evidence
    # Keep native diagnostic bytes off disk. Only validated final text and
    # score hashes can reach the report. Never forward a server error body.
    def scratch():
        return os.fdopen(os.memfd_create("answer-channel",os.MFD_CLOEXEC),"w+b")

    def command(argv,*a,**kw):
        need("flags" not in capture and os.path.samefile(server,argv[0]) and
             os.path.samefile(model,argv[2]),"unexpected executable or model")
        argv=[*argv,"-lv","4","--no-log-prefix","--no-log-timestamps"]
        flags=argv[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        kw["env"].update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
        controls={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")}
        eq(controls,p.ENV,"server controls")
        eq(flags,p.FLAGS,"server flags")
        capture.update(controls=controls,flags=flags)
        return popen(argv,*a,**kw)

    def trace(raw):
        if sys.exc_info()[0] is not None:
            return []
        capture["operations"],capture["kv"]=evidence(raw,capture["rows"],deliveries,logs)
        return []

    def api(client,route,data=None):
        result=request(client,route,data)
        if route=="/slots":
            need(os.path.samefile(server,f"/proc/{client.pid}/exe"),"server identity")
            masks=set()
            for path in Path(f"/proc/{client.pid}/task").iterdir():
                try:
                    masks.add(tuple(sorted(os.sched_getaffinity(int(path.name)))))
                except ProcessLookupError:
                    pass
            capture["masks"]=[list(m) for m in sorted(masks)]
            capture["slots"]=[{k:slot[k] for k in p.SLOT} for slot in result]
        elif route=="/tokenize":
            if "marker_ids" not in capture:
                eq(data,dict(content="".join(p.MARKERS),add_special=False,parse_special=True,with_pieces=True),
                   "Harmony token probe")
                eq([t["piece"] for t in result["tokens"]],p.MARKERS,"Harmony markers")
                capture["marker_ids"]=[t["id"] for t in result["tokens"]]
            elif "suffix" not in capture:
                eq(data,dict(content=p.TAIL,add_special=False,parse_special=True),"continuation suffix")
                capture["suffix"]=result["tokens"]
            else:
                row=capture["rows"][-1]
                need(data["add_special"] is True and data["parse_special"] is True and
                     row["rendered_sha256"]==p.sha(data["content"].encode()),"rendered prompt changed")
                row["input"]=result["tokens"]
        elif route=="/apply-template":
            q=inputs[len(capture["rows"])]
            eq(data,dict(messages=[dict(role="user",content=q["prompt"]),dict(role="assistant",content=" ")],
                         continue_final_message="content",add_generation_prompt=False,reasoning_effort="none"),
               "assistant-final request")
            text=result["prompt"]
            need(text.endswith(p.TAIL) and q["prompt"] in text,"assistant-final rendering")
            capture["rows"].append(dict(rendered_sha256=p.sha(text.encode()),marker=None,scores=[]))
        elif route=="/completion":
            i=len(deliveries)
            row=capture["rows"][i]
            limit=inputs[i]["steps"]
            eq(data,dict(id_slot=0,prompt=row["input"],n_predict=limit,seed=1,temperature=0,
                         cache_prompt=mode=="reuse" and i>0,ignore_eos=False,return_tokens=True),"completion parameters")
            c=result["timings"]
            settings=result["generation_settings"]
            need(not settings["ignore_eos"] and not settings["backend_sampling"] and not settings["stream"] and
                 settings["temperature"]==0 and settings["seed"]==1 and settings["n_predict"]==limit and
                 not c.get("draft_n",0) and result["tokens_evaluated"]==len(row["input"]),"sampling")
            ids=result["tokens"]
            need(type(ids) is list and len(ids)==result["tokens_predicted"]==c["predicted_n"] and
                 all(map(p.token,ids)) and ids,"returned token count")
            deliveries.append(ids)
            row.update(counts=dict(prompt_n=c["prompt_n"],cache_n=c["cache_n"],predicted_n=c["predicted_n"],
                                   tokens_cached=result["tokens_cached"]),
                       terminal=ids[-1]==capture["marker_ids"][0],embedded=any(t in capture["marker_ids"] for t in ids[:-1]),
                       body_sha256=None,output_sha256=None)
        elif route=="/detokenize":
            eq(data,dict(tokens=deliveries[-1][:-1]),"answer body positions")
            # Never retain a body from an unvalidated channel.
            text=result["content"]
            if "<|" not in text and "|>" not in text and text.strip():
                capture["rows"][-1]["body_sha256"]=p.sha(text.encode())
        else:
            need(route=="/props","unexpected endpoint")
        return result

    opts=argparse.Namespace(model="gpt-oss-20b",slots=1,ctx=2048,weights="mapped",threads=3,
                            mask="0x15",raw=False,answer_only=True,steps=8)
    source=p.jsonl(inputs).decode().splitlines()
    with (open(os.devnull,"w") as sink,redirect_stderr(sink),patch.dict(os.environ,env,clear=True),
          patch.object(local.tempfile,"TemporaryFile",scratch),patch.object(subprocess,"Popen",command),
          patch.object(local.Client,"json",api),patch.object(local,"trace_evidence",trace)):
        for i,reply in enumerate(bp.run(opts,source,prefix_mode=mode)):
            p.output(reply,inputs[i])
            row=capture["rows"][i]
            if reply["answer_status"]=="complete":
                need(row["terminal"] and not row["embedded"] and row["body_sha256"]==p.sha(reply["response"].encode()),
                     "unverified answer")
                row["output_sha256"]=p.digest(deliveries[i])
            else:
                row["body_sha256"]=None
            row["reply"]=reply
            print(mode,i,reply["answer_status"],reply["stop"],reply["generated_tokens"],row["counts"]["cache_n"],flush=True)
    need(len(deliveries)==len(inputs),"incomplete queue")
    return capture,p.digest(deliveries)


def replay(args,fixture,repo):
    expected=p.replay_record(args.proof,fixture)
    records=[]
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_","PYTHON"))}
    env.update(PYTHONPATH=str(repo/"scripts"),PYTHONDONTWRITEBYTECODE="1",TMPDIR="/dev/shm",
               LLMCPU_AVX512="1",LLMCPU_VNNI="1")
    stdin=p.jsonl(p.questions("complete",fixture))
    for role in expected["policies"]:
        cmd=[sys.executable,"-BS",str(p.SCRIPTS/"batch_prompts.py"),"gpt-oss-20b","--answer-only",
             "--"+role+"-prefix","--threads","3","--mask","0x15","--steps","8"]
        proc=subprocess.run(cmd,input=stdin,capture_output=True,env=env)
        need(proc.returncode==0 and not proc.stderr,"ordinary CLI exit status or stderr")
        # Compare before recording anything. Replay stores no output strings.
        need(p.sha(proc.stdout)==expected["stdout_sha256"],"ordinary CLI bytes differ")
        lines=[p.sha(line) for line in proc.stdout.splitlines(keepends=True)]
        eq(lines,expected["ordinal_sha256"],"ordinary CLI ordinal mismatch")
        records.append(dict(role=role,ordinal_sha256=lines))
        print(role,len(lines),"verified rows",flush=True)
    return dict(replay=expected,commands=records)


def collect(args,doc):
    repo=args.repo.resolve(strict=True)
    fixture=repo/p.FIXTURE
    server=repo/"build/linux/bin/llama-server"
    manifest=p.parse((p.HERE/"source.json").read_bytes())
    scripts={repo/k:h for k,h in manifest["files"].items() if k.startswith("scripts/")}
    pins=p.scripts()
    need(all(p.sha(path.read_bytes())==h for path,h in scripts.items()),"launcher helpers")
    sys.path[:0]=[str(p.SCRIPTS),str(repo/"scripts")]
    import batch_prompts as bp
    import local
    need(Path(bp.__file__).resolve()==p.SCRIPTS/"batch_prompts.py" and
         Path(local.__file__).resolve()==repo/"scripts/local.py","unexpected Python source")
    model=local.resolve_model("gpt-oss-20b")
    def stamp():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns)
                for path in (server,model,*scripts) for s in [path.stat()]]
    initial=stamp()
    def guard():
        need(sorted(os.sched_getaffinity(0))==[0,2,4] and stamp()==initial and pins==p.scripts(),"identity or affinity")
    guard()
    with model.open("rb") as f,server.open("rb") as exe:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(f.fileno()),model.stat()) and model.stat().st_size==12109566624 and
             file_digest(exe,"sha256").hexdigest()==p.SERVER and file_digest(f,"sha256").hexdigest()==p.MODEL,
             "model or server identity")
        guard()
        if args.mode=="replay":
            doc.update(replay(args,fixture,repo))
            guard()
            return
        inputs=p.questions(args.mode,fixture)
        doc.update(meta=p.meta(args.mode,inputs),arms=[])
        digests=[]
        for role in p.ALIASES:
            arm,digest=launch(bp,local,model,server,role,inputs)
            doc["arms"].append(arm)
            digests.append(digest)
            guard()
        doc["all_ids_equal"]=digests[0]==digests[1]
        doc["result"]=p.evaluate(doc,fixture)


def verify(path,fixture,proof):
    if proof:
        doc=p.parse(path.read_bytes())
        expected=p.replay_record(proof,fixture)
        eq(doc,dict(replay=expected,commands=[dict(role=k,ordinal_sha256=expected["ordinal_sha256"])
                                              for k in expected["policies"]]),"CLI replay")
        print("VERIFIED",path,p.sha(path.read_bytes()),len(expected["ordinal_sha256"]),"ordinals per command")
        return 0
    doc,h=p.validate(path,fixture)
    result=doc["result"]
    print("PASS" if result["passed"] else "REJECT",path,h,json.dumps(result,sort_keys=True))
    return 0 if result["passed"] else 1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("smoke","complete","replay","check"))
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--proof",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.repo=args.repo or (Path(".") if args.mode=="check" else Path("local-runs/index-check/ossblocks58"))
    fixture=args.repo/p.FIXTURE
    if args.mode=="replay":
        need(args.proof is not None,"supply --proof")
        p.replay_record(args.proof,fixture)
    if args.mode!="check":
        need(args.mode=="replay" or not args.proof,"--proof only applies to replay")
        doc={}
        with args.out.open("xb") as out:
            try:
                collect(args,doc)
            except (Exception,SystemExit) as exc:
                safe=getattr(sys.modules.get("oss_answer"),"FinalAnswerError",p.Invalid)
                label=str(exc) if isinstance(exc,(p.Invalid,safe)) else type(exc).__name__
                doc={"invalid":label}
            out.write(json.dumps(doc,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()+b"\n")
        need("invalid" not in doc,doc.get("invalid"))
    return verify(args.out,fixture,args.proof)


if __name__=="__main__":
    try:
        sys.exit(main())
    except (Exception,SystemExit) as exc:
        if isinstance(exc,SystemExit) and exc.code in (0,1,2):
            raise
        print("INVALID",str(exc) if isinstance(exc,p.Invalid) else type(exc).__name__,file=sys.stderr)
        sys.exit(2)
