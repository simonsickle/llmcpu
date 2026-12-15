"""Compare independent short generations from the original GPT-OSS 20B GGUF.
The launcher and request accounting follow tests/slot_replay.py.
"""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import secrets
import socket
from statistics import median
import subprocess
import sys
import tempfile
import time

from proof import GGUF, MODEL, MODE, ROOT, SIZE, SWA, WIDTH, announce, describe, match, need, telemetry, validate
from inputs import helper_files
helper_files(ROOT)
from slot_replay import (CLOCK, CTX, TASKS, account, check_trace, compare, counters, fetch_desktop, local,
                         parse_scores, prompts, schedule, turn, weight_cache)


@contextmanager
def server(args, slots, binary, arm):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "LLAMA_", "GGML_"))}
    _, load = weight_cache.options(args.model, "cpu", args.weights, env)
    need(load==["--load-mode","mmap","--no-repack","--no-warmup"] and env.get("LLMCPU_DEMAND")=="1",
         "Unexpected GGUF loading options")
    env.update(LLMCPU_INDEPENDENT="kv", LLMCPU_RAW_DEMAND="0")
    env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1", LLMCPU_TEST_IDS="1",
               LLMCPU_GREEDY="1", LLAMA_API_KEY=secrets.token_hex(24))
    if MODE[arm]:
        env.update(LLMCPU_SLOT_POLICY=arm, LLMCPU_SLOT_OSS="1")
        if arm=="exact" and args.scores:
            env["LLMCPU_SLOT_OSS_PROBE"]="1"
    if args.scores:
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    with socket.socket() as s:
        s.bind(("127.0.0.1",0))
        port = s.getsockname()[1]
    client = local.Client(port, env["LLAMA_API_KEY"])
    cmd = [binary, "-m", args.model, "--offline", "--no-webui", "--no-mmproj",
           "--host", "127.0.0.1", "--port", str(port), "--threads-http", "8", "--metrics", "--slots",
           "--parallel", str(slots), "--cont-batching", "--no-kv-unified", "-c", str(slots*CTX),
           "--batch-size", str(slots*CTX), "--ubatch-size", str(CTX), "--fit", "off",
           "-t", str(args.threads), "-tb", str(args.threads), "--cpu-mask", args.mask,
           "--cpu-mask-batch", args.mask, "-ngl", "0", "--device", "none",
           "--reasoning", "off", "--flash-attn", "on", "--no-cache-prompt", "--no-context-shift", *local.ONE_SHOT_ARGS,
           "--no-log-prefix", "--no-log-timestamps", *load]
    if "--no-warmup" not in cmd:
        cmd.append("--no-warmup")
    with tempfile.TemporaryFile() as log:
        start = CLOCK()
        p = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            while True:
                if p.poll() is not None or CLOCK()-start > 300:
                    raise RuntimeError(f"Failed to start {slots}-slot server")
                try:
                    with client.request("/health",timeout=.25) as r:
                        if json.load(r)["status"] == "ok":
                            break
                except (OSError,RuntimeError):
                    time.sleep(.02)
            client.setup = CLOCK()-start
            props, rows = client.json("/props"), client.json("/slots")
            if (props["total_slots"] != slots or props["default_generation_settings"]["n_ctx"] != CTX
                    or Path(props["model_path"]).resolve() != args.model or not props["endpoint_metrics"]
                    or sorted(r["id"] for r in rows) != list(range(slots))
                    or any(r["n_ctx"] != CTX or r["speculative"] or r["is_processing"] for r in rows)):
                raise ValueError("Unexpected CPU model, slot context or speculative state")
            expected=arm if MODE[arm] else None
            if any(r.get("llmcpu_slot_policy")!=expected for r in rows):
                raise ValueError(f"Unsupported slot policy {arm}, check the CPU build and model")
            yield client
            status = Path(f"/proc/{p.pid}/status").read_text().splitlines()
            client.peak_rss_kib=next(int(s.split()[1]) for s in status if s.startswith("VmHWM:"))
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
            log.seek(0)
            client.evidence = local.trace_evidence(log.read())


def launch(args,arm,binary,rotation,reference):
    slots=1 if arm=="solo" else args.slots
    with server(args,slots,binary,arm) as client:
        tasks,probe=prompts(client,args.steps,"short" if args.scenario=="swa" else args.scenario)
        if args.scenario=="swa":
            tasks=[(key,ids[:1]+(ids[1:]*size)[:size-1],count)
                   for (key,ids,count),size in zip(tasks,SWA,strict=True)]
        tasks=tasks[rotation:]+tasks[:rotation]
        sequence=[i%slots for i in range(args.slots)]
        warm=[turn(client,probe,i) for i in sequence]
        before=counters(client)
        rows,origin=schedule(client,tasks,slots)
        after=counters(client)
        reset=[turn(client,probe,i) for i in reversed(sequence)]
    turns=warm+rows+reset
    kernels=check_trace(client.evidence,turns,slots,arm,args.avx2)
    evidence={}
    if args.scores:
        evidence=parse_scores(client.evidence,turns,slots,arm,WIDTH,CTX)
    elif any(s.startswith("llmcpu slots ") for s in client.evidence):
        raise ValueError("Logit instrumentation leaked into timing mode")
    delivery=compare(turns,reference,arm,args.scores)
    ops=telemetry(client.evidence,arm,slots,args.threads,args.scores)
    result=account(rows,before,after,origin,slots,arm)
    if args.scores:
        if evidence["views"]!=result["calls"]+sum(t["output_n"] for t in warm+reset):
            raise ValueError("Internal render count disagrees with metrics")
        result={k:v for k,v in result.items() if not k.endswith("_s")}
    else:
        result.update(setup_s=client.setup)
    for r in rows:
        del r["tokens"]
        if args.scores:
            for k in list(r):
                if k.endswith("_s"):
                    del r[k]
    return dict(slots=slots,kernels=kernels,probe_sha256=warm[0]["output_sha256"],
                peak_rss_kib=client.peak_rss_kib,**ops,**evidence,**delivery,**result)


def run(args):
    binary=args.binary.resolve(strict=True)
    files=[binary,*weight_cache.shards(args.model)]
    need(files==[binary,args.model] and args.model.stat().st_size==SIZE, "Unexpected GPT-OSS file")
    snapshot=lambda:[weight_cache.identity(p) for p in files]
    stamp=snapshot()
    hashes=[weight_cache.sha256(p) for p in files]
    if hashes[1:]!=list(fetch_desktop.PACKAGES[args.alias][2].values()):
        raise ValueError("Unrecognized model hash")
    need(hashes[1:]==[GGUF], "Wrong model fingerprint")
    if args.binary_sha256:
        need(args.binary_sha256==hashes[0], "Wrong executable fingerprint")
    if args.proof:
        need(args.record["server_sha256"]==hashes[0], "Score control used a different binary")
    groups,reference=[],{}
    order=["solo",*args.controls]
    for i in range(args.rounds):
        group={}
        for arm in order:
            result=launch(args,arm,binary,i%len(TASKS),reference)
            if snapshot()!=stamp or sorted(os.sched_getaffinity(0))!=args.cpus:
                raise ValueError("Binary, model or workers changed")
            group[arm]=result
            announce(i+1,arm,result,args.scores)
        groups.append(group)
        order=order[1:]+order[:1]
    if args.scores:
        summary=dict(width=WIDTH,fp32_scores_per_arm=groups[0]["solo"]["output_ids"]*WIDTH,
                     exact_fp32={name:all(not g[name]["different_vectors"] for g in groups) for name in order})
    else:
        summary={}
        for name in order:
            rows=[r for group in groups for r in group[name]["rows"]]
            summary[name]=dict(ids_s=median(g[name]["ids_s"] for g in groups),
                paired_speedup_if_same_ids=(median(g["solo"]["wall_s"]/g[name]["wall_s"] for g in groups)
                                             if all(not g[name]["different_ids"] for g in groups) else None),
                latency_s=median(r["latency_s"] for r in rows),ttft_s=median(r["ttft_s"] for r in rows),
                completed_s=median(r["completed_s"] for r in rows),
                completed_p95_s=sorted(r["completed_s"] for r in rows)[math.ceil(.95*len(rows))-1])
    return dict(model=args.alias,server_sha256=hashes[0],gguf_sha256=hashes[1:],weights=args.weights,
                proof_sha256=args.proof_sha256,slots=args.slots,controls=args.controls,
                cpus=args.cpus,mask=args.mask,forced_avx2=args.avx2,slot_ctx=CTX,steps_base=args.steps,scenario=args.scenario,
                exact_answer_ids={name:all(not g[name]["different_ids"] for g in groups) for name in order},
                logit_audit=args.scores,summary=summary,rounds=groups)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots",type=int,choices=(2,4),default=4)
    p.add_argument("--controls",nargs="+",choices=("native","serial","exact"),default=["exact"])
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--model",type=Path,help="Explicit path to the pinned GGUF")
    p.add_argument("--binary-sha256")
    how=p.add_mutually_exclusive_group(required=True)
    how.add_argument("--scores",action="store_true")
    how.add_argument("--proof",type=Path,help="Require matching score controls before timing")
    p.add_argument("--scenario",choices=("short","pressure","swa"),default="short")
    p.add_argument("--rounds",type=int)
    p.add_argument("--steps",type=int,default=6)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    args.alias=MODEL
    args.weights="mapped"
    args.avx2=False
    if args.rounds is None:
        args.rounds=1 if args.scores else 4
    if (sys.platform!="linux" or "exact" not in args.controls or len(set(args.controls))!=len(args.controls)
            or args.rounds<1 or (args.rounds!=1 if args.scores else args.rounds%(len(args.controls)+1)!=0)
            or not 6<=args.steps<=80 or args.out.exists() or not args.out.parent.is_dir()):
        p.error("Use Linux, distinct controls including exact, one score round or balanced timing, 6–80 steps, fresh output")
    args.model=args.model.resolve(strict=True) if args.model else local.resolve_model(args.alias)
    args.cpus=sorted(os.sched_getaffinity(0))
    if not 1<=len(args.cpus)<=16 or max(args.cpus)>=512:
        p.error("Pin 1–16 logical CPUs below 512 with taskset")
    args.threads,args.mask=len(args.cpus),hex(sum(1<<cpu for cpu in args.cpus))
    args.proof_sha256=None
    if args.proof:
        raw=args.proof.read_bytes()
        args.record=json.loads(raw)
        validate(args.record)
        need(args.record["logit_audit"],"Supply the actual score run")
        for name in ("slots","controls","scenario","cpus","mask"):
            need(args.record[name]==getattr(args,name), f"Proof on different {name}")
        need(args.record["steps_base"]==args.steps, "Proof on different step count")
        args.proof_sha256=sha256(raw).hexdigest()
    report=run(args)
    report=json.loads(json.dumps(report,allow_nan=False))
    if args.proof:
        match(args.record,report,raw)
    describe(report)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
