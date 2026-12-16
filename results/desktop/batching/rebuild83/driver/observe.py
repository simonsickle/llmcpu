"""Score observer for one real batch_prompts.main() or one direct prior-server replay."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import traceback
from unittest.mock import patch

import contract as c
from contract import need, eq, digest, sha


def collect(spec):
    # Each observer is a new process. Only the byte-checked private copy
    # of this arm's launcher can resolve local.py and its helper imports.
    root=Path.cwd()
    sys.path.insert(0,str(root/"scripts"))
    import batch_prompts as bp
    import local
    cfg,arm=spec["cfg"],spec["arm"]
    direct=c.direct(cfg,arm)
    model=local.resolve_model(cfg["model"])
    server=local.runtime("cpu",None,{})
    need(model.samefile(spec["model"]) and server.samefile(spec["server"]),arm+" launcher lookup")
    need(Path(local.__file__)==root/"scripts/local.py" and Path(bp.__file__)==root/"scripts/batch_prompts.py",
         arm+" wrong command module")
    requests=[c.read(line) for line in spec["stdin"].splitlines()]
    sequence=spec.get("ids") or [None]*len(requests)
    controls=c.argv(cfg,arm)
    rows=[]
    samples={}
    context=threading.local()
    lines=[]
    diag=dict(arm=arm,argv=controls,rows=rows,emitted=[])
    old_exec,old_log,old_http,old_complete=subprocess.Popen,local.trace_evidence,local.Client.json,bp.complete_ids
    reads=eof=0

    def process(command,*args,**options):
        need("flags" not in diag and os.path.samefile(command[0],server) and command[1]=="-m" and
             os.path.samefile(command[2],model),arm+" wrong executable or GGUF")
        command=[*command,"-lv","4","--no-log-prefix","--no-log-timestamps"]
        if direct:
            command[command.index("--batch-size")+1]=str(cfg["ctx"])
        env=options["env"]
        env.update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
        diag["controls"]={k:v for k,v in env.items() if k.startswith("LLMCPU_")}
        flags=command[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        diag["flags"]=flags
        need(os.fstat(options["stdout"].fileno()).st_nlink==0 and options["stderr"] is options["stdout"],
             arm+" expected an anonymous server log")
        return old_exec(command,*args,**options)

    def log(data):
        result=old_log(data)
        lines.extend(result)
        return result

    def complete(client,item,slot,ids,previous=None,**kw):
        i=item.line-1
        source=requests[i]
        need(item.prompt==source["prompt"] and item.steps==source.get("steps",cfg["steps"]) and
             item.key==source.get("id",i+1),f"{arm} input {i} different request")
        need(bool(kw.get("final"))==(cfg["case"]=="final"),arm+" final selector")
        context.request=(i,slot,ids)
        result=old_complete(client,item,slot,ids,previous,**kw)
        return result

    def http(client,route,data=None):
        if route=="/completion":
            i,slot,ids=context.request
            cap=requests[i].get("steps",cfg["steps"])
            full=dict(prompt=ids,id_slot=slot,n_predict=cap,temperature=0,seed=1,
                      ignore_eos=False,cache_prompt=data["cache_prompt"])
            if cfg["case"]=="final" and not direct:
                full["return_tokens"]=True
            eq(data,full,f"{arm} input {i} changed payload")
            need(type(full["cache_prompt"]) is bool,arm+" cache flag")
            answer=old_http(client,route,dict(data,return_tokens=True))
            t,s=answer["timings"],answer["generation_settings"]
            tokens=answer["tokens"]
            n=len(tokens)
            label=f"{arm} input {i}"
            need(1<=n<=cap and all(type(t) is int and 0<=t<c.MODELS[cfg["model"]][2] for t in tokens),
                 label+" invalid sampled IDs")
            need(answer["id_slot"]==slot and answer["index"]==0 and not answer["truncated"] and
                 answer["stop"] and answer["stop_type"] in ("limit","eos","word") and
                 (answer["stop_type"]!="limit" or n==cap),label+" completion status")
            need(s["temperature"]==0 and s["seed"]==1 and s["n_predict"]==cap and
                 not s["backend_sampling"] and not s["ignore_eos"] and not s["stream"] and s["n_probs"]==0,
                 label+" sampler")
            need(answer["tokens_evaluated"]==len(ids) and answer["tokens_cached"]==len(ids)+n-1 and
                 answer["tokens_predicted"]==n==t["predicted_n"] and
                 not t.get("draft_n") and not t.get("draft_n_accepted"),label+" response counts")
            hit=t.get("cache_n",0)
            need(type(hit) is int and 0<=hit<len(ids) and t["prompt_n"]==len(ids)-hit,label+" prompt count")
            need(i not in samples,label+" duplicate observation")
            if sequence[i] is not None:
                eq(sequence[i],ids,label+" tokenized prompt")
            sequence[i]=ids
            samples[i]=tokens
            # Never retain generated text, sampled IDs or a complete server trace.
            rows.append(dict(i=i,slot=slot,tokens=len(ids),cache=hit,reuse=full["cache_prompt"],count=n,
                             samples=digest(tokens),response=sha(answer["content"].encode()),stop=answer["stop_type"]))
            return answer
        result=old_http(client,route,data)
        if route=="/slots":
            need("slots" not in diag and server.samefile(f"/proc/{client.pid}/exe"),arm+" server identity")
            masks=set()
            for task in Path(f"/proc/{client.pid}/task").iterdir():
                try:
                    masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
                except ProcessLookupError:
                    continue
            diag["masks"]=[list(x) for x in sorted(masks)]
            diag["slots"]=[{k:v for k,v in row.items() if k.startswith("llmcpu_") or
                            k in ("id","is_processing","speculative","n_ctx")} for row in result]
        if route=="/props":
            need(os.path.samefile(result["model_path"],model),arm+" actual model")
        return result

    def feed():
        nonlocal reads,eof
        for item in spec["stdin"].splitlines(keepends=True):
            reads+=1
            yield item
        eof+=1

    class Output(StringIO):
        def write(self,s):
            if s.endswith("\n"):
                diag["emitted"].append([reads,eof,len(rows)])
            return super().write(s)

    output=Output()
    with (patch.object(subprocess,"Popen",process),patch.object(local,"trace_evidence",log),
          patch.object(local.Client,"json",http),patch.object(bp,"complete_ids",complete),
          patch.object(sys,"stdin",feed()),patch.object(sys,"argv",[str(bp.__file__),*controls]),
          redirect_stdout(output)):
        if direct:
            # long contexts and GPT-OSS are absent from the previous parser.
            # Use the original, single-slot bundled runtime at identical batch
            # size, with the exact candidate token arrays, starting from zero.
            with local.running(model,"cpu",3,cfg["ctx"],bench=True,mask="0x15",batch_mask="0x15",
                               batch_threads=3,ubatch_size=256,weights="mapped",
                               extra=("--slots","--no-kv-unified","--cont-batching","--threads-http","2")) as client:
                bp.verify_pool(client,1,cfg["ctx"],model)
                for i,(row,ids) in enumerate(zip(requests,sequence,strict=True)):
                    context.request=(i,0,ids)
                    client.json("/completion",dict(prompt=ids,id_slot=0,n_predict=row.get("steps",cfg["steps"]),
                                                    temperature=0,seed=1,ignore_eos=False,cache_prompt=False))
        else:
            bp.main()
    need(len(rows)==len(sequence)==len(requests) and set(samples)==set(range(len(rows))),arm+" missing row")
    observed=output.getvalue().encode()
    if not direct:
        need(reads==len(rows) and eof==1,arm+" incomplete JSONL stream")
        emitted=[c.read(s) for s in observed.splitlines()]
        need(len(emitted)==len(requests),arm+" response count")
        index={r["i"]:r for r in rows}
        status=[]
        for i,(r,item) in enumerate(zip(emitted,requests,strict=True)):
            row=index[i]
            eq(r["id"],item.get("id",i+1),f"{arm} input {i} output order")
            need((r["stop"],r["prompt_tokens"],r["generated_tokens"])==(row["stop"],row["tokens"],row["count"]),
                 f"{arm} input {i} output accounting")
            if cfg["case"]=="final":
                status.append(r["answer_status"])
                need((i==0 and r["response"]=="482" and r["answer_status"]=="complete" and r["stop"]=="eos") or
                     (i==1 and r["response"] is None and r["answer_status"]=="limit" and r["stop"]=="limit"),
                     f"{arm} final answer {i} status")
            if r["response"] is not None:
                need(sha(r["response"].encode())==row["response"],f"{arm} input {i} visible text")
        if status:
            diag["status"]=status
        diag["stdout"]=sha(observed)
    diag["views"]=c.trace_events(lines,rows,cfg,arm)
    diag["prefix"]=c.cleaned_credits(lines)
    delivered=[int(s.split()[-1]) for s in lines if s.startswith("llmcpu delivered ")]
    tokens=[t for row in rows for t in samples[row["i"]]]
    if c.slots(arm)>1:
        need(Counter(delivered)==Counter(tokens),arm+" delivered ID multiset")
    else:
        eq(delivered,tokens,arm+" sequential delivered IDs")
    diag["delivery_count"]=len(delivered)
    diag["mapped"]=any("CPU_Mapped model buffer size" in s for s in lines)
    diag["repacked"]=any("CPU_REPACK" in s and "model buffer size" in s for s in lines)
    need(not any("using device CUDA" in s or s.startswith("llmcpu paired KV") for s in lines),
         arm+" unexpected CUDA or paired KV activation")
    diag["operators"]=sorted({s for s in lines if s.startswith("llmcpu ") and
                              not s.startswith(("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")) and
                              any(t in s for t in ("AVX","rollback","independent","VNNI"))})
    return dict(result=diag,ids=sequence)


def main():
    try:
        request=c.read(sys.stdin.buffer.read())
        with redirect_stderr(StringIO()):
            response=collect(request)
    except BaseException as e:
        stack=traceback.extract_tb(e.__traceback__)
        loc=[Path(f.filename).name+"@"+str(f.lineno) for f in stack[-5:]]
        response=dict(failed=str(e) if isinstance(e,c.Invalid) else type(e).__name__,location=loc)
    sys.stdout.buffer.write(c.encode(response))


if __name__=="__main__":
    main()
