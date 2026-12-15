"""Independently verify the fixed-endpoint prefix credit and all per-row outputs."""
from collections import defaultdict
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE/"sources.json").read_bytes())
MODELS = CONFIG["models"]
SERVER = CONFIG["server_sha256"]
CLIENT = CONFIG["client_sha256"]
STUDY = next(p/"results/desktop/batching/prefix-blocks" for p in HERE.parents
             if (p/"results/desktop/batching/prefix-blocks/run.py").is_file())
ARMS = ("fresh", "blocks", "window")
B = 256


def checksum(data):
    return sha256(data).hexdigest()


for name, value in CONFIG["study_sha256"].items():
    if checksum((STUDY/name).read_bytes()) != value:
        raise ValueError("Changed study input " + name)
if checksum((HERE/"questions.py").read_bytes()) != CONFIG["questions_sha256"]:
    raise ValueError("Changed questions")
from questions import SOURCE, documents

sys.path.insert(0, str(STUDY))
import audit
from audit import need

need(checksum(SOURCE.read_bytes()) == CONFIG["fixture_sha256"], "Changed staff directory")


def metadata(model, server, client):
    item = MODELS[model]
    need(audit.MODELS[model] == (item["width"], item["sha256"]), "Model fingerprint differs")
    audit.sha(server, "Server")
    audit.sha(client, "Client")
    return dict(model=model, model_sha256=item["sha256"], width=item["width"], server_sha256=server,
                client_sha256=client, questions_sha256=CONFIG["questions_sha256"],
                documents_sha256=audit.digest(documents()), workers=[0, 2, 4], mask="0x15", context=2048,
                ubatch=B, weights="mapped", slots=1, raw=True, steps=8, ignore_eos=True, temperature=0,
                seed=1, window=8, scores=True, avx2=False)


def bounds(prompts, order):
    """Count one unit per completely shared nonterminal block, at every depth."""
    n = len(prompts)
    need(n >= 2 and all(type(i) is int for i in order) and sorted(order) == list(range(n))
         and order[0] == 0 and order[-1] == n-1, "Permutation or endpoint changed")
    members = defaultdict(set)
    for index, ids in enumerate(prompts):
        for end in range(B, len(ids), B):
            members[tuple(ids[:end])].add(index)
    groups = []
    for prefix, owners in members.items():
        if len(owners) == 1:
            continue
        forced_split = len(owners) < n and 0 in owners and n-1 in owners
        upper = len(owners)-1-int(forced_split)
        observed = sum(i in owners and j in owners for i,j in pairwise(order))
        need(observed <= upper, "Invalid shared prefix accounting")
        groups.append(dict(depth=len(prefix)//B, rows=sorted(owners), forced_split=forced_split,
                           bound=upper, hits=observed))
    return dict(maximum=B*sum(g["bound"] for g in groups), actual=B*sum(g["hits"] for g in groups),
                groups=groups)


def trace_for(rows, width, reuse):
    expected = []
    previous = None
    for row in rows:
        n = len(row["ids"])
        credit, marker = audit.reuse(previous, row["ids"], "blocks" if reuse else "fresh")
        need(row["cache_n"] == credit and row["prompt_n"] == n-credit, "Wrong prefix credit")
        if marker:
            expected.append(marker)
        for j, (digest, token) in enumerate(zip(row["scores"], row["tokens"], strict=True)):
            count = 1 if j else n-credit
            offset = n-1+j if j else credit
            expected += [f"llmcpu slots view 0 {count} 0 {offset} {int(j==0)} 1 {0 if j else count}",
                         f"llmcpu slots scores 0 {n-1+j} {int(j==0)} {width} {digest}",
                         f"llmcpu delivered {token}"]
        previous = row
    return expected


def check_row(row, index, name, width):
    audit.keys(row, "name original ids tokens scores text text_sha256 prompt_n cache_n", "Request")
    need(row["name"] == name and type(row["original"]) is int and row["original"] == index, "Wrong owner")
    for key, low, high in (("ids", 2, 2038), ("tokens", 8, 8)):
        items = row[key]
        need(type(items) is list and low <= len(items) <= high and
             all(audit.integer(i, 0, width-1) for i in items), "Invalid " + key)
    need(type(row["text"]) is str and checksum(row["text"].encode()) == row["text_sha256"], "Text digest")
    need(type(row["scores"]) is list and len(row["scores"]) == 8, "Score count")
    for h in row["scores"]:
        audit.sha(h, "Score row")
    need(audit.integer(row["cache_n"], 0, len(row["ids"])-1) and
         audit.integer(row["prompt_n"], 1, len(row["ids"])), "Prompt accounting")


def validate(doc, server=SERVER, client=CLIENT, *, planner=None):
    audit.keys(doc, "meta runs", "Record")
    meta = doc["meta"]
    model = meta["model"]
    need(model in MODELS and audit.digest(meta) == audit.digest(metadata(model, server, client)),
         "Wrong model, build or launch settings")
    need(type(doc["runs"]) is dict and tuple(doc["runs"]) == ARMS, "Wrong policy sequence")
    names = [name for name,_ in documents()]
    natural = list(range(8))
    width = meta["width"]
    summary = dict(model=model, width=width, output_ids=64, fp32_per_arm=64*width, arms={})
    gold = {}
    for arm, run in doc["runs"].items():
        audit.keys(run, "order rows trace events", "Launch")
        audit.products(run["events"], meta)
        order, rows = run["order"], run["rows"]
        need(type(order) is list and all(type(i) is int for i in order) and sorted(order) == natural
             and order[0] == 0 and order[-1] == 7, "Wrong execution order")
        need(arm == "window" or order == natural, "Control order changed")
        need(type(rows) is list and len(rows) == 8, "Missing request")
        for row, i in zip(rows, order, strict=True):
            check_row(row, i, names[i], width)
            signature = (row["ids"], row["tokens"], row["text"], row["scores"])
            if arm == "fresh":
                gold[i] = signature
            else:
                need(gold[i] == signature, f"Response, prompt IDs or full scores changed for {names[i]}")
        need(run["trace"] == trace_for(rows, width, arm != "fresh"), "View, prefix, score or delivery trace")
        summary["arms"][arm] = dict(order=order, cached=sum(r["cache_n"] for r in rows),
                                     evaluated=sum(r["prompt_n"] for r in rows))
    prompts = [gold[i][0] for i in natural]
    need(len({tuple(p) for p in prompts}) == 8, "Duplicate input")
    planned = doc["runs"]["window"]["order"]
    if planner is not None:
        need(planner([p.copy() for p in prompts]) == planned, "Client order changed")
    baseline, best = bounds(prompts, natural), bounds(prompts, planned)
    need(baseline["actual"] == summary["arms"]["blocks"]["cached"], "Input order credit")
    need(best["actual"] == best["maximum"] == summary["arms"]["window"]["cached"],
         "Fixed-endpoint upper bound was not reached")
    need(planned == natural or best["actual"] > baseline["actual"], "Unnecessary reorder")
    summary.update(input_tokens=sum(map(len, prompts)), improvement=best["actual"]-baseline["actual"],
                   optimum=best["maximum"], prefixes=best["groups"])
    return summary


def summarize(s):
    return (f'{s["model"]} matched {s["output_ids"]} IDs, 8 texts and {s["fp32_per_arm"]} FP32 values per arm. '
            f'Input order cached {s["arms"]["blocks"]["cached"]}, '
            f'window cached {s["arms"]["window"]["cached"]}, upper bound {s["optimum"]}.')
