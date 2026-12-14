"""Compare two simultaneous offline requests with shared and separate graph groups."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import statistics
from threading import Barrier
import time

from bench_desktop import digest, workload
from local import MODELS, cpu_options, measure, resolve_model, running


# All three servers have polling disabled. Only the group number changes.
# Reuse A to ask one question and have B or C answer the other.
GROUPS = (1, 1, 2)
PAIRS = {"serial": (0, 1), "shared": (0, 1), "separate": (0, 2)}


def order(i):
    names = list(PAIRS)
    at = (i // 2) % len(names)
    seq = names[at:] + names[:at]
    return seq[::-1] if i % 2 else seq


def request(clients, prompts, steps, kind, workers):
    def run(i):
        if start:
            start.wait(timeout=10)
        before = time.perf_counter()
        prompt, ids = prompts[i]
        t = measure(clients[PAIRS[kind][i]], prompt, steps, len(ids))
        del t["text"]
        t.update(start=before, input_sha256=digest(ids), output_sha256=digest(t.pop("tokens")))
        return t

    start = None if kind == "serial" else Barrier(2)
    if start:
        futures = [workers.submit(run, i) for i in range(2)]
        pair = [f.result() for f in futures]
    else:
        pair = [run(0), run(1)]
    first = min(t["start"] for t in pair)
    for t in pair:
        t["offset_s"] = t.pop("start") - first
    elapsed = max(t["offset_s"]+t["wall_s"] for t in pair)
    return dict(mode=kind, pair_s=elapsed, runs=pair)


def validate(data):
    if data["rounds"] < 2 or data["rounds"] % 2 or len(data["trials"]) != data["rounds"]:
        raise ValueError("Need complete forward and reverse pairs")
    if len(data["sessions"]) != len(GROUPS) or len(data["inputs"]) != 2 or data["steps"] < 2:
        raise ValueError("Unexpected comparison shape")
    if data["model"] != MODELS[data["name"]]:
        raise ValueError("Unexpected model")
    for session, group in zip(data["sessions"], GROUPS):
        lines = session["trace"]
        if (session["group"] != group or f"llmcpu shared cores group {group}" not in lines or
                "llmcpu shared cores acquired" not in lines or
                any(line not in (f"llmcpu shared cores group {group}", "llmcpu shared cores acquired")
                    for line in lines)):
            raise ValueError("Missing or failed CPU coordination")
        if any(session[key] != data["sessions"][0][key] for key in ("weights","batch","threads","mask")):
            raise ValueError("Different CPU or file settings")
    seen = {}
    for i, trial in enumerate(data["trials"]):
        if [pair["mode"] for pair in trial] != order(i):
            raise ValueError("Incorrect order")
        for pair in trial:
            runs = pair["runs"]
            if len(runs) != 2 or min(t["offset_s"] for t in runs) != 0:
                raise ValueError("Missing request or invalid start time")
            stop = [t["offset_s"]+t["wall_s"] for t in runs]
            if not math.isclose(max(stop),pair["pair_s"],abs_tol=1e-8):
                raise ValueError("Pair did not include both final events")
            if pair["mode"] == "serial":
                if runs[1]["offset_s"] < stop[0]:
                    raise ValueError("Serial requests overlapped")
            elif max(t["offset_s"] for t in runs) >= min(stop):
                raise ValueError("Simultaneous requests did not overlap")
            for j, t in enumerate(runs):
                times = t["timings"]
                if (times["prompt_n"] != data["inputs"][j] or times["predicted_n"] != data["steps"] or
                        times.get("cache_n",0) or not 0 < t["ttft_s"] <= t["wall_s"] < math.inf):
                    raise ValueError("Invalid request count, reuse or latency")
                ids = t["input_sha256"], t["output_sha256"]
                if any(not re.fullmatch("[0-9a-f]{64}",h) for h in ids) or seen.setdefault(j,ids) != ids:
                    raise ValueError("Input or output IDs changed")


def run(args):
    model = resolve_model(args.name)
    threads, mask = cpu_options(model,None,None)
    data = dict(name=args.name, model=model.name, inputs=args.inputs, steps=args.steps,
                rounds=args.rounds, sessions=[], trials=[])
    with ExitStack() as stack:
        clients = []
        for group in GROUPS:
            c = stack.enter_context(running(model,"cpu",threads,4096,bench=True,mask=mask,
                                            share_cores=group,grouped=True))
            clients.append(c)
            data["sessions"].append(dict(group=group,threads=threads,mask=mask,batch=c.batch,weights=c.weights))
        prompts = [workload(clients[0], n) for n in args.inputs]
        for c in clients:
            for prompt, ids in prompts:
                measure(c,prompt,2,len(ids))
        with ThreadPoolExecutor(max_workers=2) as workers:
            for i in range(args.rounds):
                trial = []
                for mode in order(i):
                    result = request(clients, prompts, args.steps, mode, workers)
                    trial.append(result)
                    print(f"{args.name} round {i+1} {mode}: {result['pair_s']:.3f} s", flush=True)
                data["trials"].append(trial)
    for c, session in zip(clients,data["sessions"]):
        session["trace"] = [s for s in c.evidence if s.startswith("llmcpu shared cores ")]
    validate(data)
    return data


def render(data):
    validate(data)
    n = data["steps"]
    a,b = data["inputs"]
    lines = ["# Two CPU sessions on the same cores", "",
             f"{data['name']} with {a} → {n} and {b} → {n} tokens. "
             f"Each mode ran {data['rounds']} times in alternating order. "
             "All input and output token IDs matched by request. These are warm servers with prompt reuse and idle polling disabled.",
             "", "Serial sends the second request after the first stream finishes. Shared starts both at once "
             "and lets the servers take turns running each multi-worker graph. Separate starts both at once in different groups. "
             "The pair ends when both final events have arrived. The individual times start when each client sends its request.",
             "", "| Mode | First token A / B ms | Decode A / B tok/s | End A / B s | Pair s | Pair range s | Combined tok/s |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode in PAIRS:
        rows = [r for trial in data["trials"] for r in trial if r["mode"] == mode]
        elapsed = [r["pair_s"] for r in rows]
        end = statistics.median(elapsed)
        def both(get, fmt):
            return " / ".join(format(statistics.median(get(r["runs"][j]) for r in rows),fmt) for j in range(2))
        ttft = both(lambda t: t["ttft_s"]*1000,".1f")
        tps = both(lambda t: t["timings"]["predicted_per_second"],".2f")
        wall = both(lambda t: t["wall_s"],".3f")
        lines.append(f"| {mode} | {ttft} | {tps} | {wall} | {end:.3f} | "
                     f"{min(elapsed):.3f}–{max(elapsed):.3f} | {2*n/end:.2f} |")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=MODELS)
    p.add_argument("--inputs",type=int,nargs=2,default=[8,12])
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--rounds",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--report",type=Path)
    args = p.parse_args()
    if args.rounds < 2 or args.rounds % 2 or min(*args.inputs,args.steps) < 2 or max(args.inputs)+args.steps > 4096:
        p.error("Use even rounds, at least two tokens per input and output, and at most 4096 total per request.")
    if args.out.exists():
        p.error("Choose a new output path.")
    data = run(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    if args.report:
        args.report.write_text(render(data),encoding="utf-8")
