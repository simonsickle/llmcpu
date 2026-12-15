"""Locate a greedy ID change and its first pre-sampling FP32 row on the recorded Linux guest."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import common
WIDTH = common.MODELS
BASE = {"os4":"default", "mask3":"one_pool", "split":"split"}


def require(test, why):
    if not test:
        raise ValueError(why)


def evidence(lines, turns, width, stock, parts):
    # The slot parser verifies every view, output owner, position, vocabulary
    # width and SHA-256 of the full FP32 row on the original single-slot path.
    info = slot_replay.parse_scores(lines,turns,1,"solo",width,tune.CTX)
    require(info["views"] == sum(t["output_n"] for t in turns), "Wrong number of score rows")
    require(info["rows_ge256"] == info["singleton_ge256"], "Generation rows grouped after KV boundary")
    trace = [s for s in lines if s.startswith("llmcpu KV parts")]
    expected = [f"llmcpu KV parts {parts} workers 3"] if parts else []
    require(trace == expected, f"Expected {expected}, observed {trace}")
    require(("llmcpu greedy AVX2" in lines) != stock, "Unexpected sampler trace")
    require(not any(s.startswith(("llmcpu independent rows","llmcpu verification order","llmcpu verified batch",
                                  "llmcpu bounded greedy","llmcpu simple ","llmcpu MTP ","llmcpu suffix ",
                                  "llmcpu schema ")) for s in lines), "Unexpected experimental path")
    require([s for s in lines if s.startswith("llmcpu delivered ")] ==
            [f"llmcpu delivered {i}" for t in turns for i in t["tokens"]], "Trace differs from exact streamed IDs")
    return dict(views=info["views"], rows_ge256=info["rows_ge256"], kv=trace,
                greedy_fast_path=not stock, slot=0, width=width)


def replay(args, binary, options, stock=False, parts=None):
    configure, measure, collect = tune.local.cpu_kernel_options, tune.local.measure, tune.local.trace_evidence
    turns, lines = [], []
    require(not parts or (not stock and options["threads"]==3), "Only enable the KV trial on three-worker decode")

    def kernels(model, backend, env):
        # Keep the exact --no-repack mapped CPU loader and process flags.
        # The launcher labels --weights mapped CPU-only, so choose its stock
        # operator control directly and drop the greedy fast sampler as well.
        require(backend=="cpu" and "LLMCPU_KV_PARTS" not in env, "Unexpected injected configuration")
        configure(model,"stock" if stock else backend,env)
        require(env["LLMCPU_STOCK"] == str(int(stock)) and env["LLMCPU_TEST_IDS"]=="1", "Wrong mode")
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
        if stock:
            env["LLMCPU_GREEDY"]="0"
        if parts:
            env["LLMCPU_KV_PARTS"]=str(parts)

    def record(client, ids, count, expected):
        require(client.binary==binary, "Wrong binary")
        row = measure(client, ids, count, expected)
        tune.check_masks(client.pid, dict(options,mask=options["mask"] or "0x1f"))
        require(expected==len(ids) and len(row["tokens"])==count and
                all(type(t) is int and 0<=t<WIDTH[args.alias] for t in row["tokens"]), "Malformed IDs")
        turns.append(dict(slot=0,prompt_n=expected,output_n=count,tokens=list(row["tokens"]),
                          input_sha256=tune.bench.digest(ids),output_sha256=tune.bench.digest(row["tokens"])))
        return row

    def trace(raw):
        lines.extend(collect(raw))
        return lines

    request = SimpleNamespace(model=args.model,weights=args.weights,steps=args.steps)
    with (patch.object(tune.local,"runtime",lambda backend,server,env:binary),
          patch.object(tune.local,"measure",record), patch.object(tune.local,"trace_evidence",trace),
          patch.object(tune.local,"cpu_kernel_options",kernels)):
        sample = tune.sample(request,options,args.lengths)
    require(len(turns)==len(args.lengths)+2, "Wrong request count")
    for turn,(name,event) in zip(turns,sample["requests"].items(),strict=True):
        turn["case"] = name
        require(all(turn[k]==event[k] for k in ("input_sha256","output_sha256")), "Mismatched evidence")
    markers = evidence(lines,turns,WIDTH[args.alias],stock,parts)
    require(all(turns[0][k]==turns[-1][k] for k in ("input_sha256","tokens","scores_sha256")),
            "Probe changed during server reuse")
    return dict(options=options, batch=sample["batch"], stock=stock, parts=parts,
                trace=markers, requests={t["case"]:t for t in turns})


def contrast(gold, actual):
    require(gold["input_sha256"]==actual["input_sha256"] and gold["prompt_n"]==actual["prompt_n"] and
            gold["output_n"]==actual["output_n"], "Prompt or budget changed")
    changes = {k:[i for i,(a,b) in enumerate(zip(gold[k],actual[k],strict=True)) if a!=b]
               for k in ("tokens","scores_sha256")}
    tokens, scores = changes["tokens"], changes["scores_sha256"]
    require(not tokens or tokens[0] in scores, "Greedy token changed with identical FP32 scores")
    shared = tokens[0]+1 if tokens else gold["output_n"]

    def first(k):
        if not changes[k]:
            return None
        i = changes[k][0]
        return dict(index=i, position=gold["prompt_n"]-1+i, expected=gold[k][i], observed=actual[k][i])

    return dict(first_token=first("tokens"), first_fp32=first("scores_sha256"),
                different_tokens=len(tokens), identical_history_rows=shared,
                different_fp32_same_history=[i for i in scores if i<shared], different_fp32_all=len(scores))


def compare(a,b):
    require(list(a["requests"])==list(b["requests"]), "Mismatched prompt order")
    return {k:contrast(v,b["requests"][k]) for k,v in a["requests"].items()}


def check_reference(args, paths, runs):
    if not args.reference:
        return None
    ref = audit.read(args.reference)
    audit.audit(ref,model=paths[1:])
    require(ref["steps"]==args.steps and ref["ctx"]==tune.CTX and len(ref["rounds"])>=3,
            "Wrong original run")
    for mode, previous in BASE.items():
        now = runs["cpu_"+mode]
        require(ref["settings"][previous]==now["options"], "Different worker plan")
        for trial in ref["rounds"]:
            old = trial[previous]
            require(old["weights"]==args.weights and old["batch"]==now["batch"], "Layout change")
            for key, row in now["requests"].items():
                require(all(old["requests"][key][field]==row[field] for field in ("input_sha256","output_sha256")),
                        f"Original {previous} digest not reproduced on {key}")
    return dict(rounds=len(ref["rounds"]),binary_sha256=ref["binary_sha256"],same_binary=ref["binary_sha256"]==paths[0],
                matched=list(BASE))


def run(args):
    config = common.guest(tune,args.model)
    controls = {**config["settings"],"split":tune.plans(args.model)[0]["split"]}
    binary = args.binary.resolve() if args.binary else tune.local.runtime("cpu", None, {})
    files = [binary, *tune.weight_cache.shards(args.model)]
    snapshot = lambda:[tune.weight_cache.identity(p) for p in files]
    before = snapshot()
    paths = [tune.weight_cache.sha256(p) for p in files]
    require(paths[1:]==list(PACKAGES[args.alias][2].values()), "Model does not match pinned alias")
    source_hash = tune.weight_cache.sha256(Path(tune.__file__))
    runs, comparisons = {}, {}
    for group in ("cpu","stock","fixed"):
        for mode, options in controls.items():
            if group=="fixed" and (not args.parts or options["threads"]!=3):
                continue
            key = group+"_"+mode
            print("Tracing",key,flush=True)
            runs[key] = replay(args,binary,options,stock=group=="stock",parts=args.parts if group=="fixed" else None)
            require(before==snapshot() and config==common.guest(tune,args.model),
                    "Binary, model or CPU availability changed")
            if key=="cpu_os4":
                continue
            against = {"cpu_os4"}
            if group=="stock":
                against.add("cpu_"+mode)
                if mode!="os4":
                    against.add("stock_os4")
            if group=="fixed":
                against.add("cpu_"+mode)
            comparisons[key] = {ref:compare(runs[ref],runs[key]) for ref in sorted(against)}
            for name, diff in comparisons[key]["cpu_os4"].items():
                if diff["first_fp32"]:
                    first = diff["first_fp32"]
                    print(key,name,"first differing FP32 row index",first["index"],"position",first["position"],
                          "first changed ID",diff["first_token"],flush=True)
    original = check_reference(args,paths,runs)
    # A failed trial is useful evidence. Write the diagnostic before a nonzero exit.
    exact = {key:all(d["first_fp32"] is None and d["first_token"] is None for d in refs["cpu_os4"].values())
             for key, refs in comparisons.items()}
    for run in runs.values():
        for row in run["requests"].values():
            del row["tokens"]
    return dict(kind="guest_single_slot_fp32", **config, binary_sha256=paths[0], model=args.alias, model_sha256=paths[1:],
                tuner_sha256=source_hash, weights=args.weights, ctx=tune.CTX, input_lengths=args.lengths,
                steps=args.steps, parts=args.parts, original=original, exact_vs_cpu_os4=exact,
                runs=runs, comparisons=comparisons)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=list(WIDTH))
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--binary",type=Path)
    p.add_argument("--reference",type=Path,help="Check all recorded CPU token digests against a worker search")
    p.add_argument("--weights",choices=["mapped","repack"],default="mapped")
    p.add_argument("--parts",type=int,choices=[4],help="Add three fixed-split trials with trace checks")
    p.add_argument("--lengths",type=int,nargs="+",default=[248])
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if (args.out.exists() or len(set(args.lengths)) != len(args.lengths) or
            not 4<=args.steps<=128 or not 2<=min(args.lengths)<=max(args.lengths)<=512 or
            (args.parts and max(args.lengths)+args.steps-2<256)):
        p.error("Use fresh output, unique lengths 2–512, 4–128 steps and a position >=256 for --parts")
    global tune, slot_replay, audit, PACKAGES
    tune=common.runtime(args.repo)
    import slot_replay
    import audit_tune_workers as audit
    from fetch_desktop import PACKAGES
    args.model = tune.local.resolve_model(args.alias)
    data = run(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Exact scores and tokens vs OS 4",data["exact_vs_cpu_os4"])
    if args.parts and not all(v for k,v in data["exact_vs_cpu_os4"].items() if k.startswith("fixed_")):
        raise SystemExit("Fixed KV controls diverged from four workers. See the saved report.")


if __name__=="__main__":
    main()
