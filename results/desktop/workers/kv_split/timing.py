"""Measure late-context generation on one fixed-KV binary. No FP32 hashing inside timed requests."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import common

ARMS = ("os4","plain_split","fixed_split","fixed3")
SCOPES = ("queries","edit")
COUNTERS = ("usage_usec","nr_periods","nr_throttled","throttled_usec")
PAIRS = {"split_vs_default":("os4","fixed_split"),"single_vs_default":("os4","fixed3"),
         "split_cost":("plain_split","fixed_split"),"split_vs_single":("fixed3","fixed_split"),
         "plain_vs_default":("os4","plain_split")}


def need(ok,reason):
    if not ok:
        raise ValueError(reason)


def prompts():
    queries = "\n".join(f"SELECT * FROM orders WHERE user_id={100+17*i}  -- {7*i%11+1} rows, {310+i%7*47} ms"
                         for i in range(22))
    code = "\n".join(f'def item_{i}(row):\n    """Extract item {i}."""\n    return row["field_{i}"]\n'
                      for i in range(16))
    return dict(queries="Here is the last slow-query log from the orders database.\n"+queries+
                "\n\nExplain why so few rows can take so long to read. Give concrete steps for checking the index.\n",
                edit="Rewrite the following Python code. Keep the comments and rename row to record everywhere.\n\n"+
                     code+"\nUpdated code:\n\ndef item_0(record):\n")


def counters():
    raw = dict(x.split() for x in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    return [int(raw[k]) for k in COUNTERS]


def trial(args,tune,server,arm,plan,cases,reference):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_ARG_","GGML_"))}
    fixed = arm.startswith("fixed")
    if fixed:
        env["LLMCPU_KV_PARTS"]="4"
    data = {}
    collect = tune.local.trace_evidence

    def checked(raw):
        if any(s in raw.lower() for s in (b"failed to set affinity",b"threadpool create failed",b"not enough set bits")):
            raise ValueError("Could not confirm Linux pool")
        return collect(raw)

    with (patch.dict(os.environ,env,clear=True),patch.object(tune.local,"runtime",lambda *a:server),
          patch.object(tune.local,"trace_evidence",checked),
          tune.local.running(args.model,"cpu",ctx=1024,bench=True,weights="mapped",record_ids=True,**plan) as client):
        need(client.binary==server and client.weights=="mapped" and client.checkpoints_disabled,"Wrong runtime")
        expected = dict(threads=plan.get("batch_threads",plan["threads"]),mask=plan.get("batch_mask",plan["mask"]),
                        min_tokens=plan.get("batch_min",2),strict=False,expert_rows=0,expert_strip=0,matrix_rows=0)
        need(client.batch==expected,"Unexpected prompt pool")
        inputs = {k:client.json("/tokenize",dict(content=v,add_special=False))["tokens"] for k,v in prompts().items()}
        need(all(256<=len(ids)<=1024-args.steps-2 for ids in inputs.values()),"Not a late-context prompt")
        inputs["warm"]=inputs["reset"]=inputs["queries"][:32]
        for label in ("warm",*cases,"reset"):
            ids = inputs[label]
            probe = label in ("warm","reset")
            count = 4 if probe else args.steps
            before = counters()
            result = tune.local.measure(client,ids,count,expected=len(ids))
            delta = [a-b for a,b in zip(counters(),before,strict=True)]
            need(all(n>=0 for n in delta),"Cgroup counters reset")
            tune.check_masks(client.pid,dict(plan,mask=plan["mask"] or "0x1f"))
            t = result["timings"]
            need(not t.get("cache_n") and not t.get("draft_n") and t["predicted_n"]==count and
                 t["prompt_n"]==len(ids) and 0<result["ttft_s"]<=result["wall_s"]<math.inf and
                 all(0<t[k]<math.inf for k in ("prompt_ms","predicted_ms")),"Unexpected request accounting")
            tokens = tuple(result["tokens"])
            need(len(tokens)==count and all(type(i) is int and 0<=i<common.MODELS[args.alias] for i in tokens),
                 "Unexpected generated IDs")
            case = "probe" if probe else label
            need(reference.setdefault(("input",case),tuple(ids))==tuple(ids),"Input changed")
            # Uncontrolled three-worker grouping is a negative control. It may
            # change IDs. Never compare elapsed costs for different answers.
            group = "plain" if arm=="plain_split" and not probe else "exact"
            need(reference.setdefault((group,case),tokens)==tokens,f"Output changed for {arm} {label}")
            data[label]=dict(case=label,prompt_n=len(ids),input_sha256=tune.bench.digest(ids),
                             stream=tune.bench.digest(tokens),ttft_s=result["ttft_s"],wall_s=result["wall_s"],
                             cpu_delta=delta,timings={k:t[k] for k in ("prompt_ms","predicted_ms","predicted_n")})
    lines = tune.bench.delivered(dict(trials=list(data.values())),client.evidence,0)
    for row in data.values():
        need(row["output_sha256"]==row.pop("stream"),"Delivery trace mismatch")
    markers = [line for line in lines if line.startswith("llmcpu KV parts")]
    need(markers==(["llmcpu KV parts 4 workers 3"] if fixed else []),"Missing or unexpected KV marker")
    need("llmcpu greedy AVX2" in lines and not any(line.startswith("llmcpu slots ") for line in lines),
         "Missing fast sampler or timing contaminated by FP32 hashing")
    return dict(options=plan,batch=client.batch,markers=markers,setup_s=client.setup,requests=data)


def paired(rounds):
    summary = {}
    for name,(a,b) in PAIRS.items():
        summary[name] = {}
        for scope in (*SCOPES,"both"):
            cases = SCOPES if scope=="both" else (scope,)
            if any(group[a]["requests"][k]["output_sha256"]!=group[b]["requests"][k]["output_sha256"]
                   for group in rounds for k in cases):
                summary[name][scope] = None
                continue
            phases = {}
            for phase in ("wall_s","prompt_ms","predicted_ms"):
                def total(group,arm):
                    rows = [group[arm]["requests"][k] for k in cases]
                    return sum(r[phase] if phase=="wall_s" else r["timings"][phase] for r in rows)
                ratios = [total(g,a)/total(g,b) for g in rounds]
                center = median(ratios)
                phases[phase] = dict(median=center,mad=median(abs(x-center) for x in ratios),wins=sum(x>1 for x in ratios))
            summary[name][scope] = phases
    return summary


def run(args,tune):
    from fetch_desktop import PACKAGES
    args.model = tune.local.resolve_model(args.alias)
    server = args.binary.resolve()
    config = common.guest(tune,args.model)
    pools = tune.plans(args.model)[0]
    plans = dict(os4=pools["default"],plain_split=pools["split"],fixed_split=pools["split"],fixed3=pools["one_pool"])
    files = [server,*tune.weight_cache.shards(args.model)]
    snapshot = lambda:[tune.weight_cache.identity(f) for f in files]
    stamp = snapshot()
    reference, rounds = {}, []
    for i in range(args.rounds):
        group = {}
        for arm in tune.rotation(ARMS,i):
            need(common.guest(tune,args.model)==config,"CPU assignment or quota changed")
            print("Round",i+1,arm,flush=True)
            group[arm] = trial(args,tune,server,arm,plans[arm],SCOPES[::-1] if i%2 else SCOPES,reference)
        rounds.append(group)
    hashes = [tune.weight_cache.sha256(f) for f in files]
    need(hashes[1:]==list(PACKAGES[args.alias][2].values()),"Wrong model")
    need(snapshot()==stamp and common.guest(tune,args.model)==config,"Model, binary or CPU changed")
    return dict(kind="fixed_kv_time",model=args.alias,model_sha256=hashes[1:],binary_sha256=hashes[0],
                tuner_sha256=tune.weight_cache.sha256(Path(tune.__file__)),weights="mapped",ctx=1024,steps=args.steps,
                source_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in prompts().items()},
                cpu_counters=list(COUNTERS),**config,rounds=rounds,summary=paired(rounds))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("alias",choices=list(common.MODELS))
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--steps",type=int,choices=(32,64),default=32)
    p.add_argument("--rounds",type=int,choices=(4,8),default=4)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output path")
    result = run(args,common.runtime(args.repo))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    for comparison,scopes in result["summary"].items():
        for scope, row in scopes.items():
            if row is None:
                print(comparison,scope,"no ratio, different IDs")
            else:
                print(comparison,scope,"wall %.3fx generation %.3fx" %
                      (row["wall_s"]["median"],row["predicted_ms"]["median"]))


if __name__=="__main__":
    main()
