"""Paired CPU-only Qwen2.5 Q4_0 completions on an explicitly selected build."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import audit
from audit import need

HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/"scripts/local.py").is_file()),None)
SOURCES="efb7b72eabe7e10f9d81a7fbdd93a56bf38066cf645878428f14bf3584c86b63"
sys.dont_write_bytecode=True


def checked_scripts(repo):
    with (HERE/"sources.sha256").open("rb") as f:
        raw=f.read()
    need(hashlib.sha256(raw).hexdigest()==SOURCES,"Different source manifest")
    for line in raw.decode("ascii").splitlines():
        expected,name=line.split()
        path=repo/name
        need(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==expected,"Different source "+name)
    return repo/"scripts"


def load_api(repo):
    scripts=checked_scripts(repo)
    sys.path.insert(0,str(scripts))
    import bench_kernel_requests as api
    import local
    import weight_cache
    for module in api,local,weight_cache:
        need(Path(module.__file__).resolve().parent==scripts and local.ROOT==repo,"Unexpected Python launcher")
    return api,local,weight_cache


def environment(arm):
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
    env["LLMCPU_AVX512"]="1"
    if arm=="off":
        env["LLMCPU_Q40_LARGE"]="0"
    return env


def products(lines,n,arm):
    ids=[]
    hits=[]
    for line in lines:
        if line.startswith("llmcpu delivered "):
            match=re.fullmatch(r"llmcpu delivered (\d+)",line)
            need(match,"Malformed delivery")
            ids.append(int(match[1]))
        if line.startswith(("llmcpu Q4_0 raw ","llmcpu Q4_0 split","llmcpu Q4_0 large",
                            "llmcpu Q6_K dot ","llmcpu Q8_K quantize ")):
            hits.append(line)
            if line in (audit.PROMPT,audit.SPLIT):
                need(len(ids)==4,"Prompt kernel outside measured prompt")
    need(len(ids)==20 and all(0<=i<151936 for i in ids),"Missing, invalid or extra deliveries")
    need(sorted(hits)==audit.events(n,arm),f"Wrong products pp{n} {arm}: {hits}")
    return ids[4],sorted(hits)


def launch(api,local,model,server,answers,n,arm):
    from unittest.mock import patch

    trace=[]
    with (patch.dict(os.environ,environment(arm),clear=True),
          patch.object(local,"runtime",return_value=server),
          local.running(model,"cpu",3,4096,mask="0x15",batch_threads=3,batch_mask="0x15",
                        weights="mapped",bench=True,record_ids=True) as client):
        need(client.binary==server and client.weights=="mapped" and client.checkpoints_disabled and
             client.batch==audit.BATCH and not client.screen_vocab and not client.fast_prefill,
             "Unexpected launcher settings")
        api.request(client,"4",4,answers,trace)
        result=api.request(client,str(n),16,answers,trace)
    for i,k in enumerate(("4",str(n))):
        audit.check_answer(k,answers[k])
        need(trace[i]["case"]==k,"Warmup order")
    # Validate the returned stream against the independent server-side delivery trace,
    # including the short warmup. Require a split marker between the 4th and 5th IDs.
    api.delivered(dict(trials=trace),client.evidence,0)
    for item in trace:
        need(item["output_sha256"]==answers[item["case"]]["output_sha256"],"Delivery mismatch")
    token,evidence=products(client.evidence,n,arm)
    t=trace[1]["timings"]
    row=dict(input=n,arm=arm,first_id=token,delivered_sha256=trace[1]["output_sha256"],evidence=evidence,
             setup_ms=client.setup*1000,ttft_ms=result["ttft_s"]*1000,wall_ms=result["wall_s"]*1000,
             cache_n=t["cache_n"],prompt_n=t["prompt_n"],predicted_n=t["predicted_n"],
             draft_n=t.get("draft_n",0),draft_n_accepted=t.get("draft_n_accepted",0),
             prompt_ms=t["prompt_ms"],predicted_ms=t["predicted_ms"],predicted_tps=t["predicted_per_second"])
    row["tail_ms"]=row["wall_ms"]-row["ttft_ms"]
    audit.check_sample(n,arm,row,answers)
    return row


def run(a):
    need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==[0,2,4],"Run on Linux with taskset -c 0,2,4")
    need(not a.out.exists(),"Choose a new report path")
    repo=a.repo.resolve(strict=True)
    meta=audit.metadata(a.server_sha)
    api,local,weight_cache=load_api(repo)
    model=local.resolve_model(a.model)
    server=((a.bin_dir or repo/"build/linux/bin")/local.EXE).resolve(strict=True)
    files=dict(server=server,model=model)
    before={k:weight_cache.identity(p) for k,p in files.items()}
    need(len(weight_cache.shards(model))==1,"Expected a single pinned GGUF")
    need({k:weight_cache.sha256(p) for k,p in files.items()}==meta["sha256"],"Unexpected server or mapped GGUF")
    answers,rows={},[]
    for i,(n,arm) in enumerate(audit.schedule(a.pairs),1):
        need(sorted(os.sched_getaffinity(0))==[0,2,4] and
             before=={k:weight_cache.identity(p) for k,p in files.items()},"Inputs, executable or affinity changed")
        row=launch(api,local,model,server,answers,n,arm)
        rows.append(row)
        print(f"{i}/{6*a.pairs} pp{n} {arm} verified",flush=True)
    need(before=={k:weight_cache.identity(p) for k,p in files.items()},"Executable or model changed")
    report=dict(**meta,pairs=a.pairs,smoke=a.pairs==1,answers=answers,trials=rows,
                summary={} if a.pairs==1 else audit.summary(rows))
    audit.verify(report,a.pairs,a.server_sha)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    audit.show(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default=audit.ALIAS)
    p.add_argument("--repo",type=Path,default=ROOT,required=ROOT is None,
                   help="Patched llmcpu source checkout with the matching Python helpers")
    p.add_argument("--bin-dir",type=Path,help="Directory containing llama-server. Defaults to build/linux/bin in --repo.")
    audit.options(p)
    run(p.parse_args())
