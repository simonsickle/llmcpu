"""Check greedy HTTP delivery and optional full-logit parity under CPU slot reuse."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import re
import secrets
import socket
from statistics import median
import subprocess
import sys
import tempfile
from threading import Barrier
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import fetch_desktop
from bench_answers import examples
from bench_desktop import CODE, ENDING, QUESTION, digest
import local
import weight_cache

CTX = 256
TASKS = ("prose", "json", "merge", "utf8", "trace", "order", "join", "sort")
SHIFTS = (0, 7, 2, 5, 1, 6, 3, 4)
DENSE=("qwen2.5-1.5b","qwen3-4b")
WIDTH={"qwen3-0.6b":151936,"granite-moe":49155,**dict.fromkeys(DENSE,151936)}
MODE={"solo":0,"native":0,"serial":1,"exact":2}
CLOCK = time.perf_counter


@contextmanager
def server(args, slots, binary, arm):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "LLAMA_", "GGML_"))}
    _, load = weight_cache.options(args.model, "cpu", args.weights, env)
    env.update(LLMCPU_STOCK="0", LLMCPU_TRACE="1", LLMCPU_TEST_IDS="1",
               LLMCPU_GREEDY="1", LLAMA_API_KEY=secrets.token_hex(24))
    if args.avx2:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    if MODE[arm]:
        env["LLMCPU_SLOT_POLICY"]=arm
        if args.alias in DENSE:
            env["LLMCPU_SLOT_DENSE"]=args.alias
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
           "--reasoning", "off", "--no-cache-prompt", "--no-context-shift", *local.ONE_SHOT_ARGS,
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


def prompts(client, steps, scenario):
    source = {k:v for k,v,_ in examples(True)}
    source.update(prose=ENDING, merge=CODE, probe=QUESTION)
    def tokens(key):
        return client.json("/tokenize",dict(content=source[key],add_special=True,parse_special=True))["tokens"]
    tasks = [(key,tokens(key),steps+d) for key,d in zip(TASKS,SHIFTS,strict=True)]
    if scenario!="short":
        # Repetition preserves the original first token. The boundary case
        # needs both early and later rows, and a real 256 crossing.
        lengths=([52,71,252,257,81,61,39,88] if scenario=="boundary" else
                 [69,89,113,101,92,130,82,115])
        extended=[]
        for (key,ids,n),size in zip(tasks,lengths,strict=True):
            if len(ids)<2:
                raise ValueError("Need at least one text token")
            row=ids[:1]+(ids[1:]*size)[:size-1]
            extended.append((key,row,n))
        tasks=extended
    sizes = sorted((len(ids) for _,ids,_ in tasks), reverse=True)
    if (len(set(sizes))<2 or
            any(not ids or len(ids)+n+2>CTX for _,ids,n in tasks) or
            len({digest(ids) for _,ids,_ in tasks}) != len(tasks)):
        raise ValueError("Need distinct prompts fitting the short-context calibration")
    return tasks, ("probe",tokens("probe"),4)


def turn(client, task, slot):
    name, ids, steps = task
    data = dict(id_slot=slot, prompt=ids, n_predict=steps, seed=1, temperature=0,
                ignore_eos=True, cache_prompt=False, return_tokens=True)
    output, first, final = [], None, None
    start = CLOCK()
    for at, event in local.events(client,"/completion",data):
        if final or event["index"] != 0 or event["id_slot"] not in (-1,slot):
            raise ValueError(f"Unexpected stream association on {name}")
        chunk = event["tokens"]
        if len(chunk)>1 or any(type(t) is not int or not 0<=t<1048576 for t in chunk):
            raise ValueError("Invalid token")
        if chunk:
            first = first or at
            last = at
            output.extend(chunk)
        if event["stop"]:
            final=event
    end = CLOCK()
    if not final or final["id_slot"]!=slot or len(output)!=steps:
        raise ValueError(f"Incomplete stream on {name}")
    t, cfg = final["timings"], final["generation_settings"]
    if (final["truncated"] or final["stop_type"]!="limit" or t.get("cache_n",0) or
            t.get("draft_n",0) or t["prompt_n"]!=len(ids) or t["predicted_n"]!=steps or
            cfg["n_predict"]!=steps or cfg["temperature"]!=0 or not cfg["ignore_eos"] or
            cfg["backend_sampling"] or not start<first<=last<=end):
        raise ValueError(f"Incorrect work or sampler for {name}")
    return dict(case=name,slot=slot,prompt_n=len(ids),output_n=steps,input_sha256=digest(ids),
                output_sha256=digest(output),tokens=output,start=start,first=first,last=last,end=end)


def counters(client):
    with client.request("/metrics") as r:
        fields = {s.split()[0].split(":")[1]:float(s.split()[1]) for s in r.read().decode().splitlines()
                  if s.startswith("llamacpp:") and "{" not in s}
    if any(fields[k] for k in ("requests_processing","requests_deferred","prompt_tokens_cached_total",
                                "spec_decode_num_draft_tokens_total","spec_decode_num_drafts_total")):
        raise ValueError("Unexpected active, cached or speculative work")
    return fields


def schedule(client, tasks, slots, send=turn):
    pending = SimpleQueue()
    for task in tasks[slots:]:
        pending.put(task)
    origin = []
    gate = Barrier(slots,action=lambda: origin.append(CLOCK()))
    def worker(slot):
        gate.wait(timeout=15)
        rows = [send(client,tasks[slot],slot)]
        while True:
            try:
                task = pending.get_nowait()
            except Empty:
                return rows
            rows.append(send(client,task,slot))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        jobs = [pool.submit(worker,i) for i in range(slots)]
        rows = sorted((r for j in jobs for r in j.result()),key=lambda r:r["start"])
    return rows, origin[0]


def account(rows, before, after, origin, slots, arm):
    total = sum(r["output_n"] for r in rows)
    calls = after["n_decode_total"]-before["n_decode_total"]
    active = lambda c:c["n_decode_total"]*c["n_busy_slots_per_decode"]
    busy = round(active(after)-active(before))
    if (after["tokens_predicted_total"]-before["tokens_predicted_total"]!=total or
            after["prompt_tokens_total"]-before["prompt_tokens_total"]!=sum(r["prompt_n"] for r in rows)
            or not max(r["output_n"] for r in rows)<=calls<=total or not calls.is_integer()
            or not calls<=busy<=calls*slots or calls*slots<total):
        raise ValueError("Invalid server counters")
    # A replacement yields a token while a prior request is still generating.
    refills = sum(any(p["slot"]==r["slot"] and p["end"]<=r["start"] for p in rows)
                  and any(p["slot"]!=r["slot"] and p["first"]<r["start"]<r["first"]<p["last"]
                          for p in rows) for r in rows)
    if arm in ("solo","serial") and calls!=total:
        raise ValueError("Serial calls changed")
    if arm in ("native","exact") and (calls>=total or not refills or busy<=calls):
        raise ValueError("No proof of batched generation and a live slot refill")
    elapsed = max(r["end"] for r in rows)-origin
    for r in rows:
        start, first, end = r.pop("start"), r.pop("first"), r.pop("end")
        del r["last"]
        r.update(queue_s=start-origin,ttft_s=first-start,latency_s=end-start,completed_s=end-origin)
    return dict(wall_s=elapsed,output_ids=total,ids_s=total/elapsed,requests_s=len(rows)/elapsed,
                calls=int(calls),busy_per_call=busy/calls,refills=refills,rows=rows)


def check_trace(lines, turns, slots, arm, avx2=False):
    if lines.count("llmcpu independent rows 3")!=int(arm=="exact"):
        raise ValueError("Missing or unexpected ordered generation trace")
    reported = []
    for s in lines:
        if s.startswith("llmcpu delivered "):
            m = re.fullmatch(r"llmcpu delivered (\d+)",s)
            if not m:
                raise ValueError("Malformed delivery marker")
            reported.append(int(m[1]))
    expected = [t for row in turns for t in row["tokens"]]
    # The private trace is stream-agnostic. Ordered per-client IDs are
    # checked separately against the serial response for each input.
    if ((reported!=expected if slots==1 else Counter(reported)!=Counter(expected)) or
            "llmcpu greedy AVX2" not in lines or any(s.startswith(("llmcpu verification order",
            "llmcpu verified batch", "llmcpu bounded greedy", "llmcpu simple ", "llmcpu MTP ",
            "llmcpu suffix ", "llmcpu schema ")) for s in lines)):
        raise ValueError("Unexpected sampler or delivery trace")
    if avx2:
        from check_desktop_avx2 import dispatch
        selected=dispatch(lines)
        if not any("AVX2" in s for s in selected):
            raise ValueError("No quantized AVX2 execution observed")
        return selected
    return sorted({s for s in lines if re.fullmatch(r"llmcpu [A-Za-z0-9_ -]+ (?:AVX2(?:-FMA)?|AVX-VNNI|AVX-512 VNNI)",s)})


def parse_scores(lines,turns,slots,arm,width,ctx):
    trace=deque(line.split()[2:] for line in lines if line.startswith("llmcpu slots "))
    pending=[deque() for _ in range(slots)]
    for r in turns:
        r["scores_sha256"]=[]
        for i in range(r["output_n"]):
            pending[r["slot"]].append((r,i))
    calls,grouped,views,mixed,late,singletons=0,Counter(),Counter(),0,0,0
    active,completed,refills=set(),set(),0
    while trace:
        view=trace.popleft()
        if len(view)!=8 or view[0]!="view":
            raise ValueError("Missing render view")
        policy,n,slot,start,prompt,outputs,prompts=map(int,view[1:])
        cont=n-prompts
        if (policy!=MODE[arm] or not 0<=slot<slots or not 0<=start<ctx or prompt not in (0,1)
                or not 1<=outputs<=slots or not 0<=cont<=outputs<=n or bool(prompt)!=(cont==0)
                or bool(prompts)!=(outputs>cont)):
            raise ValueError(f"Unexpected view {view} on {arm}")
        views[outputs]+=1
        mixed+=int(bool(cont and prompts))
        if arm!="native":
            if prompt and (start or not 1<=n<=ctx or outputs!=1):
                raise ValueError("Segmented prompt")
            if not prompt and (prompts or not 1<=n<=slots-slot or not start):
                raise ValueError("Generation width")
            if cont>1:
                if arm!="exact" or not trace or trace.popleft()!=["order",str(n),"3"]:
                    raise ValueError("Missing ordered projection evidence")
                grouped[n]+=1
        seen=set()
        full=0
        for i in range(outputs):
            item=trace.popleft() if trace else []
            if len(item)!=6 or item[0]!="scores" or not re.fullmatch("[0-9a-f]{64}",item[-1]):
                raise ValueError("Missing FP32 score vector")
            row,pos,pflag,w=map(int,item[1:5])
            if (not 0<=row<slots or row in seen or (i==0 and row!=slot) or
                    (arm!="native" and row!=slot+i) or pflag!=int(i>=cont) or
                    w!=width or not pending[row]):
                raise ValueError("Unexpected output owner or score width")
            seen.add(row)
            task,index=pending[row].popleft()
            if (pos!=task["prompt_n"]-1+index or pos>=ctx or pflag!=(index==0) or
                    (not pflag and i==0 and start!=pos) or (prompt and start!=0)):
                raise ValueError(f"Prompt or token position changed for {task['case']}")
            if pflag:
                full+=task["prompt_n"]
            elif pos>=256:
                late+=1
                singletons+=int(n==1)
                if arm!="native" and n!=1:
                    raise ValueError("Long KV must take the single-sequence fallback")
            if pflag:
                refills+=int(row in completed and bool(active-{row}))
                active.add(row)
            if index+1==task["output_n"]:
                active.remove(row)
                completed.add(row)
            task["scores_sha256"].append(item[-1])
        if full!=prompts:
            raise ValueError("Lost or truncated prompt rows")
        calls+=1
    if any(pending):
        raise ValueError("Missing stream scores")
    if arm=="exact" and not grouped:
        raise ValueError("No grouped graphs")
    if ctx==512 and not late:
        raise ValueError("No long-context positions exercised")
    return dict(views=calls,group_widths=dict(grouped),output_widths=dict(views),mixed_views=mixed,
                reused_while_active=refills,
                singleton_ge256=singletons,rows_ge256=late)


def compare(turns,reference,arm,scores):
    # After the first changed ID the actual input histories may differ.
    # Count those later divergences separately, without teacher forcing.
    result=dict(different_ids=0,changed_requests=0)
    if scores:
        result.update(different_vectors=0,different_vectors_same_input=0)
    for r in turns:
        key=r["case"]
        ids=r["tokens"]
        fields=(r["input_sha256"],ids,r.get("scores_sha256"))
        if key not in reference:
            if arm!="solo":
                raise ValueError("Missing serial reference")
            reference[key]=fields
        prompt,gold,rows=reference[key]
        if r["input_sha256"]!=prompt or len(ids)!=len(gold):
            raise ValueError(f"Prompt or count changed for {key}")
        changed=[i for i,(x,y) in enumerate(zip(gold,ids,strict=True)) if x!=y]
        r["different_ids"]=changed
        result["different_ids"]+=len(changed)
        result["changed_requests"]+=int(bool(changed))
        same_through=changed[0] if changed else len(gold)-1
        if changed and (arm!="native" or key=="probe"):
            raise ValueError(f"Delivery mismatch on {arm} {key} at zero-based output {changed[0]}")
        if scores:
            observed=r["scores_sha256"]
            if len(observed)!=len(gold):
                raise ValueError("Score count")
            differences=[i for i,(x,y) in enumerate(zip(rows,observed,strict=True)) if x!=y]
            r["different_vectors"]=differences
            result["different_vectors"]+=len(differences)
            result["different_vectors_same_input"]+=sum(i<=same_through for i in differences)
            if changed and changed[0] not in differences:
                raise ValueError("First greedy winner changed despite identical scores")
            if differences and (arm!="native" or key=="probe"):
                raise ValueError(f"FP32 mismatch on {arm} {key} at zero-based output {differences[0]}")
    return result

def launch(args,arm,binary,rotation,reference):
    slots=1 if arm=="solo" else args.slots
    with server(args,slots,binary,arm) as client:
        tasks,probe=prompts(client,args.steps,args.scenario)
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
        evidence=parse_scores(client.evidence,turns,slots,arm,WIDTH[args.alias],CTX)
    elif any(s.startswith("llmcpu slots ") for s in client.evidence):
        raise ValueError("Logit instrumentation leaked into timing mode")
    delivery=compare(turns,reference,arm,args.scores)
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
                **evidence,**delivery,**result)


def run(args):
    binary=args.binary.resolve() if args.binary else local.runtime("cpu",None,{})
    files=[binary,*weight_cache.shards(args.model)]
    snapshot=lambda:[weight_cache.identity(p) for p in files]
    stamp=snapshot()
    hashes=[weight_cache.sha256(p) for p in files]
    if hashes[1:]!=list(fetch_desktop.PACKAGES[args.alias][2].values()):
        raise ValueError("Unrecognized model hash")
    groups,reference=[],{}
    order=["solo",*args.controls]
    for i in range(args.rounds):
        group={}
        for arm in order:
            result=launch(args,arm,binary,i%len(TASKS),reference)
            if snapshot()!=stamp or sorted(os.sched_getaffinity(0))!=args.cpus:
                raise ValueError("Binary, model or workers changed")
            group[arm]=result
            info=(f"scores {result['output_ids']*WIDTH[args.alias]} grouped {result['group_widths']}"
                  if args.scores else f"IDs/s {result['ids_s']:.2f}")
            print("round",i+1,arm,"calls",result["calls"],"refills",result["refills"],info,
                  "changed IDs",result["different_ids"],"changed score rows",result.get("different_vectors"),flush=True)
        groups.append(group)
        order=order[1:]+order[:1]
    if args.scores:
        summary=dict(width=WIDTH[args.alias],fp32_scores_per_arm=groups[0]["solo"]["output_ids"]*WIDTH[args.alias],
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
                cpus=args.cpus,mask=args.mask,forced_avx2=args.avx2,slot_ctx=CTX,steps_base=args.steps,scenario=args.scenario,
                exact_answer_ids={name:all(not g[name]["different_ids"] for g in groups) for name in order},
                logit_audit=args.scores,summary=summary,rounds=groups)


def main():
    global CTX
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=list(WIDTH))
    p.add_argument("--slots",type=int,choices=(2,4),default=4)
    p.add_argument("--controls",nargs="+",choices=("native","serial","exact"),default=["native","exact"])
    p.add_argument("--binary",type=Path,help="Optional local test build of the CPU server")
    p.add_argument("--avx2",action="store_true",help="Disable VNNI and AVX-512 dispatch and verify quantized AVX2")
    p.add_argument("--scores",action="store_true",help="Hash all pre-sampling FP32 logits and omit timings")
    p.add_argument("--scenario",choices=("short","pressure","boundary"),default="short")
    p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--weights",choices=("mapped","repack"),default="repack")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if (sys.platform!="linux" or len(set(args.controls))!=len(args.controls) or args.rounds<1
            or not 6<=args.steps<=80 or args.out.exists()):
        p.error("Use Linux, unique controls, positive rounds, 6–80 steps and a fresh report path")
    CTX=512 if args.scenario=="boundary" else 256
    args.model=local.resolve_model(args.alias)
    args.cpus=sorted(os.sched_getaffinity(0))
    if not 1<=len(args.cpus)<=256 or max(args.cpus)>=512:
        p.error("Pin 1–256 logical CPUs below 512 with taskset")
    args.threads,args.mask=len(args.cpus),hex(sum(1<<cpu for cpu in args.cpus))
    report=run(args)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":
    main()
