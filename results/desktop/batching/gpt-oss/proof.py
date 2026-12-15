"""Check the mapped GPT-OSS queue and its per-graph activation evidence."""
from collections import Counter
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import sys

from inputs import helper_files, root

ROOT = root()
helper_files(ROOT, audit_only=True)
sys.path.insert(0, str(ROOT/"tests"))
import slot_audit as slots

MODEL = "gpt-oss-20b"
GGUF = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
WIDTH = 201088
SIZE = 12_109_566_624
SWA = [119,122,125,128,121,123,127,137]
KERNELS = {"llmcpu greedy AVX2", "llmcpu F32 AVX2-FMA", "llmcpu MXFP4 rows AVX-512 VNNI",
           "llmcpu Q8_0 rows AVX-512 VNNI"}
Q8 = {"4096x2880":24, "512x2880":48, "2880x4096":24, "201088x2880":1}
START = "llmcpu gpt-oss partial rollback, no probe"
MODE = {"solo":0, "native":0, "serial":1, "exact":2}
FORBIDDEN = ("llmcpu raw GGUF", "llmcpu enabled GGUF", "llmcpu prefetched dense GGUF",
             "llmcpu MXFP4_pack", "llmcpu MXFP4 GEMV", "llmcpu MXFP4 routed ",
             "llmcpu simple ", "llmcpu MTP ", "llmcpu bounded greedy", "llmcpu schema ")
# Extend only this offline checker's registry in this process.
slots.MODELS.setdefault(MODEL, (WIDTH, GGUF))
need = slots.require


def marker(arm, n, workers):
    return f"llmcpu gpt-oss mapped slots {n} workers {workers} policy {MODE[arm]} F16 256 SWA 128"


def telemetry(lines, arm, n, workers, scores):
    need(START in lines, "Missing matched startup policy")
    need(KERNELS <= set(lines), f"Missing CPU products on {arm}: {sorted(KERNELS-set(lines))}")
    need(not any(s.startswith(FORBIDDEN) for s in lines), "Unexpected packed product, reader, draft or sampler")
    flags = [s for s in lines if s.startswith("llmcpu gpt-oss mapped slots ")]
    need(flags == ([marker(arm,n,workers)] if MODE[arm] else []), f"Wrong runtime admission on {arm}: {flags}")
    graphs = []
    current = None
    for line in lines:
        if line.startswith("llmcpu slots order "):
            _, _, _, count, kind = line.split()
            size = int(count)
            need(arm=="exact" and scores and current is None and kind=="3" and 2<=size<=n,
                 "Unexpected ordered view")
            current = dict(width=size, attention=0, gates=0, q8=Counter(), paired=Counter(),
                           distinct=Counter(), positions=[])
        elif line.startswith("llmcpu oss probe "):
            need(current is not None, "Orphaned operator marker")
            kind, s, x, y, z = line.split()[3:]
            s, x, y, z = map(int,(s,x,y,z))
            need(s==current["width"], "Marker has wrong stream count")
            if kind == "attn":
                need((x,y,z)==(256,workers,1), f"Attention extent, sink or shape changed: {line}")
                current["attention"] += 1
            elif kind == "gate":
                need((x,y,z)==(32,2880,workers), f"Unexpected F32 router: {line}")
                current["gates"] += 1
            elif kind == "q8":
                need(z==workers, "Q8_0 workers changed")
                current["q8"][f"{x}x{y}"] += 1
            else:
                need(kind=="mx" and x in (1,4) and 4<=y<=4*s and z==4*s, f"MXFP4 routing: {line}")
                current["paired" if x==1 else "distinct"][str(y)] += 1
        elif current and line.startswith("llmcpu slots scores "):
            slot, pos, prompt, width, _ = line.split()[3:]
            need(int(prompt)==0 and int(width)==WIDTH, "Grouped prompt or score width")
            current["positions"].append([int(slot), int(pos)])
            if len(current["positions"]) == current["width"]:
                check_graph(current,n)
                graphs.append(current)
                current = None
    need(current is None and bool(graphs)==bool(arm=="exact" and scores), "Incomplete activation trace")
    return dict(startup=START, admission=flags, graphs=graphs)


def check_graph(g, n):
    size = g["width"]
    need(type(size) is int and 2 <= size <= n, "Graph width")
    need(len(g["positions"]) == size and
         all(type(row) is int and type(pos) is int for row,pos in g["positions"]), "Position count or type")
    first = g["positions"][0][0]
    need(0 <= first <= n-size and
         all(row == first+j and 1 <= pos < 256 for j,(row,pos) in enumerate(g["positions"])),
         "Slot owner or context changed")
    need(g["attention"]==24 and g["gates"]==24 and dict(g["q8"])==Q8,
         f"Missing ordered layer or output: {g}")
    for key, products in (("paired",48),("distinct",24)):
        hist = g[key]
        need(all(str(int(k))==k and 4<=int(k)<=4*size and type(v) is int and v>0 for k,v in hist.items())
             and sum(hist.values())==products, f"Wrong MXFP4 coverage: {hist}")


def ownership(run, keys):
    # The HTTP rows are sorted by request start. Within each worker,
    # a new task can only start after its predecessor has completed.
    # The launcher takes replacements from a single FIFO. Across different
    # workers a later dequeue can still start first.
    streams = [[] for _ in range(run["slots"])]
    for row in run["rows"]:
        streams[row["slot"]].append(row)
    pending = []
    for slot, requests in enumerate(streams):
        order = [keys.index(row["case"]) for row in requests]
        need(order and order[0] == slot and order == sorted(order), "Wrong slot refill order")
        if "wall_s" in run:
            need(all(a["completed_s"] <= b["queue_s"] for a, b in zip(requests, requests[1:])),
                 "Overlapping requests on one slot")
        # The first vector belongs to the prompt at prompt_n-1. Only
        # the next output_n-1 positions can occur in grouped decode.
        pending.append(pos for row in requests
                       for pos in range(row["prompt_n"], row["prompt_n"]+row["output_n"]-1))
    # Only grouped positions survive the live trace. Consume the earliest
    # possible match to test that each slot's positions form a subsequence.
    for graph in run["graphs"]:
        check_graph(graph, run["slots"])
        for slot, pos in graph["positions"]:
            need(any(candidate == pos for candidate in pending[slot]),
                 "Reversed, repeated or unowned grouped score position")


def validate(doc):
    need(doc["model"]==MODEL and doc["weights"]=="mapped" and doc["forced_avx2"] is False and
         doc["scenario"] in ("short","swa","pressure") and doc["slot_ctx"]==256 and
         1<=len(doc["cpus"])<=16 and slots.MODELS[MODEL]==(WIDTH,GGUF), "Model or layout")
    n, rows = slots.audit(doc)
    need(n==doc["slots"] and "exact" in doc["controls"], "Wrong slot or policy")
    if doc["scenario"]=="swa":
        need([rows[k][0] for k in slots.TASKS]==SWA, "Wrong boundary fixture")
    order = ["solo",*doc["controls"]]
    need(set(order)<=MODE.keys() and len(order)==len(set(order)), "Invalid policies")
    workers = len(doc["cpus"])
    scores = doc["logit_audit"]
    need(len(doc["rounds"])==1 if scores else len(doc["rounds"])%len(order)==0, "Incomplete rotations")
    need(doc["proof_sha256"] is None if scores else slots.sha(doc["proof_sha256"]), "Missing evidence link")
    for i,group in enumerate(doc["rounds"]):
        off = i%len(order)
        need(list(group) == order[off:]+order[:off], "Launch order")
        rot = i%len(slots.TASKS)
        keys = slots.TASKS[rot:] + slots.TASKS[:rot]
        for arm,r in group.items():
            width = r["slots"]
            initial = {row["case"]: row["slot"] for row in r["rows"]}
            need(all(initial[t]==j for j,t in enumerate(keys[:width])), "Initial task ownership")
            ownership(r, keys)
            need(KERNELS <= set(r["kernels"]) and r["startup"]==START and
                 not any(s.startswith(FORBIDDEN) for s in r["kernels"]), "Operator or startup changed")
            need(r["admission"]==([marker(arm,width,workers)] if MODE[arm] else []), "Admission mismatch")
            need(r["peak_rss_kib"] > 0, "Missing server memory observation")
            if not scores:
                need(not r["graphs"] and math.isclose(r["wall_s"]*r["requests_s"],8), "Timing isolation")
                continue
            need(not any(key.endswith("_s") for key in r), "Timing in a score report")
            need(arm=="exact" or not r["graphs"], "Ordered graph outside exact")
            if arm!="exact":
                continue
            need(r["reused_while_active"]>0, "Missing real refill")
            need(Counter(str(g["width"]) for g in r["graphs"]) == r["group_widths"], "Graph histogram")
            if doc["scenario"]=="swa":
                used = [pair for g in r["graphs"] for pair in g["positions"]]
                need(any(pos >= 128 for _,pos in used) and any(pos < 128 for _,pos in used),
                     "No active grouped operations on both sides of the sliding boundary")
    return rows


def match(proof, timed, raw):
    need(proof["logit_audit"] and not timed["logit_audit"], "Wrong comparison type")
    for key in ("model", "server_sha256", "gguf_sha256", "weights", "cpus", "mask", "slot_ctx",
                "steps_base", "scenario", "slots", "controls", "forced_avx2"):
        need(proof[key]==timed[key], f"Workload changed: {key}")
    need(sha256(raw).hexdigest()==timed["proof_sha256"], "Score file changed")
    need(validate(proof)==validate(timed), "Timed prompts or answers differ from score proof")
    need(proof["rounds"][0]["solo"]["probe_sha256"]==timed["rounds"][0]["solo"]["probe_sha256"],
         "Probe changed")


def announce(round_id, arm, result, scores):
    if scores:
        widths = {int(k):v for k,v in result["group_widths"].items()}
        info = f"scores {result['output_ids']*WIDTH} grouped {widths}"
    else:
        info = f"IDs/s {result['ids_s']:.2f}"
    print("round",round_id,arm,"calls",result["calls"],"refills",result["refills"],info,
          "changed IDs",result["different_ids"],"changed score rows",result.get("different_vectors"),flush=True)


def describe(doc):
    validate(doc)
    run = doc["rounds"][0]["exact"]
    print(doc["scenario"],doc["slots"],"slots",len(doc["rounds"]),"rounds")
    if doc["logit_audit"]:
        groups = run["graphs"]
        offered = sum(g["width"]*72*4 for g in groups)
        unique = sum(int(x)*count for g in groups for k in ("paired","distinct") for x,count in g[k].items())
        print(run["output_ids"],"IDs",doc["summary"]["fp32_scores_per_arm"],"FP32 values")
        print("Ordered calls",run["calls"],"widths",run["group_widths"],"layer checks",len(groups)*24)
        print("Expert projections shared across columns",offered-unique,"of",offered)
    else:
        print("Solo/ordered",doc["summary"]["exact"]["paired_speedup_if_same_ids"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof",type=Path)
    p.add_argument("timing",nargs="?",type=Path)
    args=p.parse_args()
    raw=args.proof.read_bytes()
    proof=json.loads(raw)
    need(proof["logit_audit"],"First file must be score evidence")
    describe(proof)
    if args.timing:
        timed=json.loads(args.timing.read_bytes())
        match(proof,timed,raw)
        describe(timed)
