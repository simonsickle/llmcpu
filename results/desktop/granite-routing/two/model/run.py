"""Check two-worker Granite layouts on b13171 and two server arms, then time the proven requests."""
import argparse
from functools import partial
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import study as s
from study import req, need, equal


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def env(arm, scores=False):
    settings = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_","OMP_"))}
    settings.update(OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",LLMCPU_TRACE="1")
    if arm!="upstream":
        settings.update(LLMCPU_STOCK="0",LLMCPU_AVX512="1")
    if arm=="rows":
        settings[s.FLAG] = "1"
    if scores:
        settings["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    return settings


def check_log(log):
    lower=log.lower()
    need(not any(tag in lower for tag in (b"failed to set affinity",b"not enough set bits",
         b"threadpool create failed",b"using device cuda",b"llmcpu additional granite workers")),
         "Unexpected worker placement, GPU or alternate implementation")


def check_args(cmd):
    flags = {}
    for option in s.POOL_ARGS:
        need(cmd.count(option)==1,"Expected one argument for "+option)
        flags[option]=str(cmd[cmd.index(option)+1])
    equal(flags,s.POOL_ARGS,"Server CPU arguments")
    return flags


def placement(pid,flags):
    # GGML assigns the secondary worker first, then the coordinator.
    # Identical prompt/decode configurations can share a threadpool.
    seen=set()
    for path in (Path("/proc")/str(pid)/"task").iterdir():
        try:
            mask=os.sched_getaffinity(int(path.name))
        except ProcessLookupError:
            continue
        if len(mask)==1:
            seen.update(mask)
    evidence=dict(args=flags,leader=sorted(os.sched_getaffinity(pid)),singletons=sorted(seen))
    equal(evidence,dict(args=s.POOL_ARGS,leader=[2],singletons=s.CPUS),"Strict worker placement")
    return evidence


def fixed(bench, model, tools, mapped, intact):
    tested = {}
    for arm in ("upstream", *s.ARMS):
        intact()
        binary = tools["upstream" if arm=="upstream" else "checker"]
        mode = "upstream" if arm=="upstream" else "avx512"
        evidence=bench.evidence
        def traced(mode,stderr,**kw):
            check_log(stderr)
            events=evidence(mode,stderr,**kw)
            raw=[x for x in stderr.decode(errors="replace").splitlines() if x.startswith(s.PREFIX)]
            equal(sorted(raw),sorted(s.markers("mapped" if mapped else "repack",arm)),
                  "Unexpected checker markers")
            return events
        with (patch.object(bench,"run_environment",return_value=env(arm)),
              patch.object(bench,"evidence",side_effect=traced)):
            values, events = bench.check_logits(binary, mode, model, s.THREADS, no_repack=mapped)
        tested[arm] = dict(values=values,events=events)
        equal(values, tested["upstream"]["values"], "Fixed score mismatch " + arm)
        print("fixed",arm,values["logits"],events,flush=True)
    s.fixed(tested, "mapped" if mapped else "repack")
    return tested


def upstream(bench, binary, model, mapped, row):
    ids, tokens = row["prompt_ids"], row["stream_ids"]
    n, count = len(ids), len(tokens)-1
    data = s.sequence_ids(ids+tokens[:-1])
    options = env("upstream")
    options.update(LLMCPU_REPLAY_BATCH_MASK=s.MASK, LLMCPU_REPLAY_MASK=s.MASK, LLMCPU_REPLAY_STRICT="1")
    if mapped:
        options["LLMCPU_CHECK_ROW_MAJOR"]="1"
    cmd = [binary,model,str(s.THREADS),str(s.THREADS),"1",str(n),str(count),"--replay"]
    with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as packet:
        packet.write(data)
        packet.seek(0)
        with subprocess.Popen(cmd,stdin=packet,env=options,stdout=subprocess.PIPE,stderr=log) as child:
            try:
                prefix = child.stdout.read(n*4)
                need(prefix==data[:n*4],"Replay prefix")
                values, rows = bench.read_stream(child.stdout,expected_count=count)
                need(child.wait(timeout=60)==0,"Upstream replay failed")
            except BaseException:
                child.kill()
                raise
        log.seek(0)
        raw=log.read()
        check_log(raw)
        labels = [x for x in raw.decode(errors="replace").splitlines() if x.startswith("llmcpu ")]
    expected = [s.REFERENCE] + (["llmcpu checker repack disabled"] if mapped else []) + [f"llmcpu replay {n} {count}"]
    equal(labels,expected,"Upstream replay layout or checker")
    top = [winner for winner,_ in rows]
    return dict(prefix_sha256=sha256(prefix).hexdigest(), values=values,
                events=[labels[0],labels[-1]], top=top, scores=[h.hex() for _,h in rows],
                sampler_differences=[i+1 for i,(a,b) in enumerate(zip(tokens[1:],top,strict=True)) if a!=b])


def server_launch(rr, slots, api, local, model, binary, settings, planned, scores):
    lines = []
    delivered = api.delivered

    def trace(record, events, warm):
        lines.extend(events)
        return delivered(record, events, warm)

    launch_server = local.running
    batch_options = local.batch_options
    popen = subprocess.Popen
    trace_evidence = local.trace_evidence
    pool_args, observed = [], []

    def strict_batch(*args,**kw):
        options=batch_options(*args,**kw)
        equal(options,dict(s.BATCH,strict=False),"Unexpected initial prompt configuration")
        return dict(options,strict=True)

    def checked_launch(cmd,*args,**kw):
        if isinstance(cmd,(list,tuple)) and str(cmd[0])==str(binary):
            pool_args.append(check_args(cmd))
        return popen(cmd,*args,**kw)

    def checked_log(log):
        check_log(log)
        return trace_evidence(log)

    @contextmanager
    def checked(*args, **kw):
        with launch_server(*args,ubatch_size=settings["ubatch"],**kw) as client:
            need(client.ubatch_size==settings["ubatch"] and client.batch==s.BATCH,
                 "Microbatch or prompt pool changed")
            equal(pool_args,[s.POOL_ARGS],"Server argument capture")
            yield client
            observed.append(placement(client.pid,pool_args[0]))

    # Preserve the established HTTP requests, startup clocks, SSE checks and worker checks.
    with (patch.object(rr,"environment",side_effect=lambda arm:env(arm,scores)),
          patch.object(req,"PREFIXES",req.PREFIXES+(s.PREFIX,)),
          patch.object(api,"delivered",side_effect=trace),
          patch.object(local,"batch_options",side_effect=strict_batch),
          patch.object(local,"trace_evidence",side_effect=checked_log),
          patch.object(subprocess,"Popen",side_effect=checked_launch),
          patch.object(local,"running",partial(checked,extra=("--cpu-strict","1","--no-log-prefix","--no-log-timestamps")))):
        launch = rr.launch(api, local, model, binary, settings, planned)
    need(len(observed)==1,"Missing Linux placement")
    launch["placement"]=observed[0]
    used = [x for x in lines if x.startswith(s.PREFIX)]
    equal(sorted(used),sorted(s.markers(settings["weights"],planned[1])), "Granite gate "+str(used))
    if scores:
        output = launch["scores"] = {}
        events = [x for x in lines if x.startswith(("llmcpu slots ","llmcpu delivered "))]
        for row in launch["requests"]:
            count = row["predicted_n"]
            args = SimpleNamespace(steps=count,alias=s.MODEL,scores=True)
            r = dict(name=row["case"],ids=row["prompt_ids"],tokens=row["stream_ids"],
                     prompt_n=row["prompt_n"],cache_n=row["cache_n"])
            slots.check_trace(args, "fresh", [r], events[:count*3])
            output[row["case"]] = r["scores"]
            del events[:count*3]
        need(not events, "Extra slot events")
    else:
        need(not any(x.startswith("llmcpu slots ") for x in lines), "Score tracing during timings")
    return launch


def run(a):
    root = a.repo.resolve(strict=True)
    sys.path.insert(0,str(root/"scripts"))
    import bench_avx512 as bench
    import bench_desktop as api
    import local
    import weight_cache
    need(list(bench.CHUNKS)==s.CHUNKS,"Unexpected fixed inputs")
    rr = module("paired_requests",s.REQUESTS/"run.py")
    prefix = s.DESKTOP/"batching/prefix-blocks"
    sys.path.insert(0,str(prefix))
    slots = module("scores",prefix/"run.py")
    need(rr.audit is req and slots.WIDTH[s.MODEL]==s.WIDTH,"Changed helpers")
    model = local.resolve_model(s.MODEL).resolve(strict=True)
    tools = {"upstream":a.reference_dir/"check-desktop-logits","server":a.bin_dir/"llama-server",
             "checker":a.bin_dir/"check-desktop-logits"}
    files = {**tools, **{k:root/k for k in (*s.HELPERS,*s.SOURCE)},
             **{k:s.DESKTOP/k for k in s.PUBLIC}, "run.py":s.HERE/"run.py","study.py":s.HERE/"study.py"}
    need(weight_cache.shards(model)==[model] and model.stat().st_size==s.SIZE, "Wrong Granite file")
    before = {p:weight_cache.identity(p) for p in (model,*files.values())}
    def intact():
        need(sorted(os.sched_getaffinity(0))==s.CPUS and
             all(weight_cache.identity(p)==i for p,i in before.items()),"Files or CPU mask changed")
    intact()
    settings = s.settings(a.weights,a.short)
    hashes = {k:weight_cache.sha256(p) for k,p in files.items()}
    need(all(hashes[k]==v for k,v in s.SOURCE.items()),"Unexpected candidate source")
    need(hashes["upstream"]!=hashes["checker"] and weight_cache.sha256(model)==s.GGUF,
         "Need pinned GGUF and independent upstream")
    identity = dict(files=hashes, settings=settings)
    doc = dict(kind="scores" if a.scores else "time", identity=identity, rounds=1 if a.scores else a.rounds, trials=[])
    proof = ()
    mapped = a.weights=="mapped"
    if a.scores:
        doc["fixed"] = fixed(bench,model,tools,mapped,intact)
    else:
        proof = s.read(a.proof)
        need(proof[0]["kind"]=="scores" and proof[0]["identity"]==identity,"Mismatched proof")
        s.verify(proof[0])
        doc["proof_sha256"] = proof[1]
    answers, kernels, scores = {}, {}, {}
    if proof:
        for row, plan in zip(proof[0]["trials"],s.schedule(True,1),strict=True):
            s.check_launch(row,plan,a.weights,True,answers,kernels,scores)
    for plan in s.schedule(a.scores,doc["rounds"]):
        intact()
        trial = server_launch(rr,slots,api,local,model,tools["server"].resolve(),settings,plan,a.scores)
        doc["trials"].append(trial)
        s.check_launch(trial, plan, a.weights, a.scores, answers, kernels, scores)
        print(plan[0],plan[1],"verified",*[r["case"] for r in trial["requests"]],flush=True)
    if a.scores:
        doc["replay"] = {}
        for row in doc["trials"][0]["requests"]:
            if row["case"] not in (req.COLD, req.A):
                intact()
                item = upstream(bench,tools["upstream"],model,mapped,row)
                doc["replay"][row["case"]] = item
                print("replay",row["case"],item["values"]["logits"],"scores",flush=True)
    else:
        doc["summary"] = s.summary(doc["trials"])
        doc["positions"] = s.positions(doc["trials"])
    intact()
    s.verify(doc,*proof)
    return doc


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short",action="store_true",help="Only 15 and 128 input tokens, microbatch 512")
    parser.add_argument("--repo",type=Path,default=Path("."))
    parser.add_argument("--bin-dir",type=Path,default=Path("build/rows257"))
    parser.add_argument("--reference-dir",type=Path,default=Path("build/upstream/bin"))
    parser.add_argument("--weights",choices=("repack","mapped"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--scores",action="store_true")
    modes.add_argument("--proof",type=Path)
    parser.add_argument("--rounds",type=int,choices=(4,8),default=8)
    args=parser.parse_args()
    need(not args.out.exists() and args.out.parent.is_dir(), "Use a fresh output filename")
    with s.workload(args.short):
        result=run(args)
        with args.out.open("x") as f:
            json.dump(result,f,allow_nan=False,indent=2)
            f.write("\n")
        s.show(result)
