"""Serve paired, uncached CPU text requests. Timed runs require a matching server score report."""
import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import study as s
from study import need, req


def module(name,path):
    spec = importlib.util.spec_from_file_location(name,path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def env(cfg,arm,scores):
    settings = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_","OMP_"))}
    settings.update(LLMCPU_STOCK="0",LLMCPU_AVX512="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    settings[cfg["flag"]] = str(cfg["mode"]) if arm=="on" else "0"
    if scores:
        settings["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    return settings


def fixtures(api,client):
    need(api.QUESTION==s.QUESTION,"Question fixture changed")
    inputs = {k:api.workload(client,k) for k in s.SIX}
    inputs["warm"] = api.workload(client,"4")
    lengths = []
    for text in s.TEXTS:
        ids = client.json("/tokenize",dict(content=text,add_special=True))["tokens"]
        lengths.append(len(ids))
        if 28<=len(ids)<=31:
            break
    inputs["natural"] = text,ids
    return inputs,lengths


def launch(api,local,tune,rr,slots,model,server,cfg,plan,scores):
    i,arm,cases = plan
    collect,measure = local.trace_evidence,local.measure
    texts,rows = [],[]

    def trace(raw):
        need(not any(k in raw.lower() for k in (b"failed to set affinity",b"threadpool create failed",
                  b"not enough set bits",b"using device cuda")),"Unexpected CPU placement or accelerator")
        return collect(raw)

    def capture(*args,**kwargs):
        result = measure(*args,**kwargs)
        texts.append(result["text"])
        return result

    with (patch.dict(os.environ,env(cfg,arm,scores),clear=True),
          patch.object(local,"runtime",return_value=server),
          patch.object(local,"measure",capture),patch.object(local,"trace_evidence",trace),
          local.running(model,"cpu",cfg["threads"],cfg["ctx"],mask=cfg["mask"],
                        batch_threads=cfg["threads"],batch_mask=cfg["mask"],weights="mapped",
                        bench=True,record_ids=True,ubatch_size=cfg["ubatch"],
                        extra=("--no-log-prefix","--no-log-timestamps")) as client):
        need(client.binary==server and client.weights=="mapped" and client.checkpoints_disabled and
             client.batch==cfg["batch"] and client.ubatch_size==cfg["ubatch"] and not client.fast_prefill
             and not client.screen_vocab and not client.operators and not client.think,"Unexpected server settings")
        inputs,lengths = fixtures(api,client)
        with s.workload(lengths[-1]):
            for case in cases:
                rows.append(rr.measure(local,client,case,*inputs[case],cfg["request"]))
        tune.check_masks(client.pid,dict(threads=cfg["threads"],mask=cfg["mask"],
                                         batch_threads=cfg["threads"],batch_mask=cfg["mask"]))
    lines = client.evidence
    with s.workload(lengths[-1]):
        products = rr.deliveries(api,lines,rows)
    first,delivered = [],0
    for line in lines:
        if line.startswith("llmcpu delivered "):
            delivered += 1
        if line.startswith(s.TAIL):
            first.append([delivered,line])
    trial = dict(round=i,arm=arm,requests=rows,kernels=products,first_use=sorted(first),
                 setup_ms=client.setup*1000,natural=dict(lengths=lengths,text=texts[-1]))
    packet = [dict(name=r["case"],ids=r["prompt_ids"],tokens=r["stream_ids"],
                   prompt_n=r["prompt_n"],cache_n=r["cache_n"]) for r in rows]
    args = SimpleNamespace(alias=cfg["model"],scores=scores,steps=s.STEPS)
    with patch.dict(slots.WIDTH,{s.Q4:s.WIDTH}):
        need(slots.WIDTH[s.Q8]==s.WIDTH,"Qwen vocabulary")
        slots.check_trace(args,"fresh",packet,lines)
    if scores:
        trial["scores"] = {r["name"]:r["scores"] for r in packet}
    else:
        need(not any(l.startswith("llmcpu slots ") for l in lines),"Score tracing during timing")
    return trial


def link(cfg,path,checker):
    if path is None:
        return None
    check = module("padding_scores",checker)
    report = check.audit(path)
    src = report["source"]
    need(report["model"]==cfg["model"] and report["mode"]==cfg["mode"] and
         report["model_sha256"]==cfg["model_sha256"] and
         (src["base"],src["tree"],src["patch_sha256"])==(s.BASE,s.TREE,s.PATCH),"Other unwrapped proof")
    return dict(suite=report["suite"],checker_sha256=sha256(checker.read_bytes()).hexdigest(),
                report_sha256=sha256(path.read_bytes()).hexdigest())


def run(a):
    cfg = s.settings(a.model,a.mode or (1 if a.model==s.Q8 else 3))
    root = a.repo.resolve(strict=True)
    sources = {k:(s.ROOT if k.startswith("results/") else root)/k for k in s.SOURCES}
    for k,path in sources.items():
        need(sha256(path.read_bytes()).hexdigest()==s.SOURCES[k],"Changed source "+k)
    sys.path.insert(0,str(root/"scripts"))
    import bench_desktop as api
    import local
    import tune_workers
    import weight_cache
    rr = module("paired_requests",s.REQUESTS/"run.py")
    sys.path.insert(0,str(s.PREFIX))
    slots = module("slot_checks",s.PREFIX/"run.py")
    need(rr.audit is req and local.ROOT==root and all(Path(m.__file__).parent==root/"scripts"
         for m in (api,local,tune_workers,weight_cache)),"Unexpected loaded scripts")
    model = local.resolve_model(a.model)
    server = (a.bin_dir/"llama-server").resolve(strict=True)
    files = {k:s.HERE/k for k in ("run.py","study.py","sources.sha256")}
    files["server"] = server
    paths = [model,*files.values(),*sources.values()]
    if a.logits:
        paths.extend((a.logits,a.checker))
    if a.proof:
        paths.append(a.proof)
    before = [weight_cache.identity(p) for p in paths]

    def intact():
        need(sorted(os.sched_getaffinity(0))==cfg["cpus"] and
             before==[weight_cache.identity(p) for p in paths],"Files or CPU allowance changed")

    intact()
    need(weight_cache.shards(model)==[model] and before[0]["bytes"]==cfg["model_bytes"] and
         weight_cache.sha256(model)==cfg["model_sha256"],"Unexpected model")
    hashes = {k:weight_cache.sha256(p) for k,p in files.items()}
    need(not a.server_sha or a.server_sha==hashes["server"],"Unexpected server digest")
    doc = dict(kind=a.kind,settings=cfg,files=hashes,trials=[],summary={})
    scores = a.kind=="scores"
    proof,answers,values = (),{},{}
    if scores:
        doc["logits"] = link(cfg,a.logits,a.checker)
    else:
        proof = s.read(a.proof)
        old,doc["proof_sha256"] = proof
        need(old["kind"]=="scores" and old["settings"]==cfg and old["files"]==hashes,
             "Server proof build, mode or settings differ")
        s.verify(old)
        for trial,plan in zip(old["trials"],s.schedule("scores"),strict=True):
            s.check_trial(cfg,trial,plan,True,answers,values)
    for plan in s.schedule(a.kind):
        intact()
        trial = launch(api,local,tune_workers,rr,slots,model,server,cfg,plan,scores)
        try:
            s.check_trial(cfg,trial,plan,scores,answers,values)
        except ValueError:
            print("Rejected",plan,trial["kernels"],trial["first_use"],file=sys.stderr)
            raise
        doc["trials"].append(trial)
        print(plan[0],plan[1],"verified",*plan[2],flush=True)
    intact()
    if a.kind=="complete":
        doc["summary"] = s.summary(doc["trials"])
    s.verify(doc,*proof)
    return doc


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=tuple(s.MODELS))
    p.add_argument("--mode",type=int,choices=(1,2,3),help="Q8 mode 1 or Q4 modes 1, 2, 3 (default 3)")
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--bin-dir",type=Path,default=Path("build/paired59"))
    p.add_argument("--server-sha",help="Require an exact executable SHA-256")
    kind = p.add_mutually_exclusive_group(required=True)
    for key in s.PAIRS:
        kind.add_argument("--"+key,dest="kind",action="store_const",const=key)
    p.add_argument("--logits",type=Path,help="Link matching independent checker report during --scores")
    p.add_argument("--checker",type=Path,default=Path("local-runs/padding-score59/scores.py"))
    p.add_argument("--proof",type=Path,help="Matching server --scores report")
    p.add_argument("--out",type=Path,required=True)
    opts = p.parse_args()
    if (opts.kind=="scores")!=(opts.proof is None) or (opts.logits and opts.kind!="scores"):
        p.error("Run --scores first, then --pilot or --complete with --proof")
    if opts.out.exists() or not opts.out.parent.is_dir():
        p.error("Supply a fresh path in an existing directory")
    result = run(opts)
    with opts.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    s.show(result)
