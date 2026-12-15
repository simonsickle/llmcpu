"""Independent replay of the one-request-at-a-time prefix-bank protocol."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/document-alignment/staff.csv").is_file())
STUDY = ROOT/"results/desktop/batching/prefix-blocks"
SOURCE = json.loads((HERE/"sources.json").read_bytes())
SERVER = SOURCE["server_sha256"]
MODELS = {"q3":"qwen3-0.6b", "granite":"granite-moe"}
KIND = ("smoke", "directory", "edges", "avx2", "time")
LABELS = {f"cross54-{kind}-{key}": (kind, model) for kind in KIND for key, model in MODELS.items()}
SMOKE = ((0,257), (1,258), (2,259), (0,260))
EDGES = ((0,257), (1,257), (2,257), (0,513), (1,512), (2,256), (0,512),
         (1,513), (3,257), (2,257), (3,259), (0,255), (1,257))
BLOCK = 256


def checksum(raw):
    return sha256(raw).hexdigest()


if checksum((STUDY/"audit.py").read_bytes()) != SOURCE["check_sha256"]:
    raise ValueError("Changed shared score and ISA checks")
sys.path.insert(0, str(STUDY))
import audit
from audit import need


def sources(repo=None):
    for name, want in SOURCE["study_sha256"].items():
        need(checksum((HERE/name).read_bytes()) == want, "Changed input " + name)
    need(checksum(gzip.decompress((HERE/"candidate.patch.gz").read_bytes())) == SOURCE["patch_sha256"],
         "Changed experimental patch")
    need(checksum((ROOT/"results/desktop/document-alignment/staff.csv").read_bytes()) ==
         SOURCE["fixture_sha256"], "Changed staff records")
    if repo:
        for files in ("changes", "helper_sha256"):
            for name, want in SOURCE[files].items():
                need(checksum((repo/name).read_bytes()) == want, "Changed build input " + name)


def metadata(label, server):
    case, model = LABELS[label]
    m = SOURCE["models"][model]
    audit.sha(server, "CPU server")
    need((m["width"],m["sha256"]) == audit.MODELS[model], "Model pin")
    files = {k:SOURCE["study_sha256"][k] for k in ("banks.py","questions.py","run.py")}
    files["local.py"] = SOURCE["helper_sha256"]["scripts/local.py"]
    files["staff.csv"] = SOURCE["fixture_sha256"]
    short = case in ("smoke", "edges")
    return dict(model=model, model_sha256=m["sha256"], server_sha256=server, width=m["width"],
                sources=files, cpus=[0,2,4], ctx=2048, ubatch=BLOCK, batch=2048,
                scenario=case if short else "directory", steps=3 if short else 8,
                avx2=case=="avx2", raw=True, seed=1, temperature=0, ignore_eos=True, weights="mapped")


def payload(model):
    cfg = SOURCE["models"][model]
    # Two FP16 tensors of equal width per layer.
    return 2048 * 2 * 2 * cfg["layers"] * cfg["kv_heads"] * cfg["head_width"]


def shape(scenario):
    if scenario == "directory":
        return [(name, None, i) for i,name in enumerate(audit.NAMES)]
    cases = SMOKE if scenario == "smoke" else EDGES
    return [(f"{idx}-{branch}",n,branch) for idx,(branch,n) in enumerate(cases)]


def credits(state, ids, arm):
    """Compute the best cut from literal prefix lengths. No launcher imports."""
    if arm == "fresh":
        return 0, 0, None
    choices = []
    for index, (last, prior) in enumerate(state):
        old = prior["ids"] if prior else []
        stop = max(0, min(len(old), len(ids))-1) // BLOCK
        hit = min(stop, audit.lcp(old, ids)//BLOCK)
        choices.append((index, last, len(old) <= BLOCK, hit, stop))
    # Find the maximum number of usable blocks. Resolve ties by age,
    # with the lower bank ID winning if neither has ever been used.
    index, _, _, hit, limit = min(choices, key=lambda r: (-r[3], r[1], r[0]))
    free = [r for r in choices if r[2]]
    if free and (not hit or hit < limit):
        index, _, _, hit, _ = min(free, key=lambda r: (r[1], r[0]))
    prior = state[index][1]
    if prior is None:
        return index, 0, None
    stored = prior["ids"] + prior["tokens"][:-1]
    length = audit.lcp(stored, ids)
    saved = hit*BLOCK
    return index, saved, f"llmcpu prefix blocks {length} {len(prior['ids'])} {len(ids)} {saved}"


def row_check(row, width, count, scores):
    fields = "key ids slot tokens cache_n prompt_n text_sha256 ttft_s wall_s"
    audit.keys(row, fields + (" scores" if scores else ""), "Request")
    for field, lo, hi in (("ids",2,2048-count-2), ("tokens",count,count)):
        items = row[field]
        need(type(items) is list and lo <= len(items) <= hi and
             all(audit.integer(i,0,width-1) for i in items), "Invalid " + field)
    audit.sha(row["text_sha256"], "Response")
    if scores:
        need(type(row["scores"]) is list and len(row["scores"]) == count, "Score count")
        for h in row["scores"]:
            audit.sha(h, "Logit")
    for field in ("ttft_s", "wall_s"):
        audit.elapsed(row[field], field)
    need(row["ttft_s"] <= row["wall_s"], "First token came after completion")
    need(audit.integer(row["slot"],0,2) and audit.integer(row["prompt_n"],1,len(row["ids"])) and
         audit.integer(row["cache_n"],0,len(row["ids"])-1), "Invalid routing field")


def memory(run):
    for stage in ("initial_kib","final_kib"):
        mem = run[stage]
        audit.keys(mem, "VmRSS VmHWM", stage)
        need(audit.integer(mem["VmHWM"],1,2**50) and audit.integer(mem["VmRSS"],1,mem["VmHWM"]),
             "Invalid process memory")
    need(run["final_kib"]["VmHWM"] >= run["initial_kib"]["VmHWM"], "Peak resident size decreased")


def arm_check(meta, arm, run, scores):
    audit.keys(run, "rows trace events setup_s wall_s bank_bytes initial_kib final_kib", "Launch")
    audit.products(run["events"], meta)
    for field in ("setup_s","wall_s"):
        audit.elapsed(run[field], field)
    memory(run)
    multi = arm == "banks"
    expected_bytes = payload(meta["model"]) if multi else 0
    need(audit.integer(run["bank_bytes"], expected_bytes, expected_bytes), "KV payload")
    width = meta["width"]
    layout = shape(meta["scenario"])
    rows = run["rows"]
    need(type(rows) is list and len(rows) == len(layout), "Request count")
    seen = {}
    state = [(-1,None)] * (3 if multi else 1)
    trace = []
    for rank, (row,(key,length,branch)) in enumerate(zip(rows,layout,strict=True)):
        row_check(row, width, meta["steps"], scores)
        ids = row["ids"]
        n = len(ids)
        need(row["key"] == key and (length is None or n == length), "Order or length")
        previous = seen.get(branch, [])
        need(audit.lcp(ids, previous) == min(n,len(previous)), "Edition changed within a branch")
        if n > len(previous):
            seen[branch] = ids
        slot, hit, marker = credits(state, ids, arm)
        need(row["slot"] == slot and row["cache_n"] == hit and row["prompt_n"] == n-hit,
             f"Incorrect {arm} routing or credit at {key}")
        if marker is not None:
            trace.append(marker)
        for j, token in enumerate(row["tokens"]):
            if scores:
                is_prompt = int(j == 0)
                pos = n-1+j
                size, offset, prompts = (1,pos,0) if j else (n-hit,hit,n-hit)
                trace += [f"llmcpu slots view {int(multi)} {size} {slot} {offset} {is_prompt} 1 {prompts}",
                          f"llmcpu slots scores {slot} {pos} {is_prompt} {width} {row['scores'][j]}"]
            trace.append(f"llmcpu delivered {token}")
        state[slot] = (rank,row)
    need(run["trace"] == trace, f"Wrong {arm} view, score, cache or token trace")
    need(sum(r["wall_s"] for r in rows) <= run["wall_s"] + 1e-6, "Overlapping request clocks")
    if meta["scenario"] != "directory":
        need(len({tuple(ids[:BLOCK]) for ids in seen.values()}) == len(seen), "Missing distinct edition")
    else:
        need(sum(r["cache_n"] for r in rows) == {"fresh":0, "adjacent":768, "banks":5120}[arm],
             "Directory credit")
    return [(r["key"],r["ids"],r["tokens"],r["text_sha256"],r.get("scores")) for r in rows]


def input_check(meta, gold):
    if meta["scenario"] != "directory":
        return None
    pins = SOURCE["models"][meta["model"]]["directory"]
    need(audit.digest([r[1] for r in gold]) == pins["prompts_sha256"], "Changed directory prompt IDs")
    # Execute a new independent proof for each ISA. Compare exact row digests
    # to the previous unrestricted one-slot study only on its own ISA.
    if not meta["avx2"]:
        matches = audit.digest([r[2:] for r in gold]) == pins["responses_sha256"]
        need(matches, "Directory differs from the one-slot reference")
        return matches
    return None


def validate(label, doc, server=SERVER, proof=None):
    need(label in LABELS, "Unknown study case")
    audit.keys(doc, "meta scores proof_sha256 rounds", "Report")
    meta = metadata(label, server)
    need(json.dumps(doc["meta"],sort_keys=True) == json.dumps(meta,sort_keys=True), "Changed setup")
    case = LABELS[label][0]
    scores = case != "time"
    need(doc["scores"] is scores, "Score mode")
    if scores:
        need(doc["proof_sha256"] is None and proof is None, "Unexpected proof dependency")
        gold = None
    else:
        need(proof and checksum(proof) == doc["proof_sha256"], "Missing or changed proof bytes")
        ref = audit.decode(proof)
        gold = validate(label.replace("-time-", "-directory-"), ref, server)
    rounds = doc["rounds"]
    need(type(rounds) is list and len(rounds) == (1 if scores else 4), "Incomplete schedule")
    for i, group in enumerate(rounds):
        order = ("fresh","adjacent","banks") if scores else (
            ("adjacent","banks") if i in (0,3) else ("banks","adjacent"))
        need(type(group) is dict and tuple(group) == order, "Wrong launch order")
        for arm, run in group.items():
            got = arm_check(meta, arm, run, scores)
            if gold is None:
                gold = got
            if scores:
                need(gold == got, "Prompt, output, text or logit digest changed")
            else:
                need([r[:4] for r in got] == [r[:4] for r in gold], "Timed responses changed")
    input_check(meta, gold)
    return gold


def transcript(doc):
    lines = []
    for i, group in enumerate(doc["rounds"], 1):
        for arm, run in group.items():
            rows = run["rows"]
            line = (f'{i} {arm} slots {[r["slot"] for r in rows]} hits {sum(r["cache_n"] for r in rows)} '
                    f'per-bank {run["bank_bytes"]} bytes peak {run["final_kib"]["VmHWM"]} KiB ')
            lines.append(line + ("" if doc["scores"] else f'{run["wall_s"]:.3f}s'))
    if doc["scores"]:
        meta = doc["meta"]
        lines.append(f'PASS {meta["width"]*meta["steps"]*len(rows)} FP32 values per arm')
    else:
        gains = [g["adjacent"]["wall_s"]/g["banks"]["wall_s"] for g in doc["rounds"]]
        lines.append(f"paired median {median(gains)} wins {sum(g>1 for g in gains)} {len(gains)}")
    return ("\n".join(lines) + "\n").encode()
