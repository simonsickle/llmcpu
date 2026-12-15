"""Validate the GPT-OSS original, recompute and reuse CPU paths without a server or weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import cases
from cases import a, HERE

SOURCE = a.parse((HERE/"source.json").read_bytes())
SERVER = "72b2a9c51d84c8465b4be142df622d090a728880b138f40ff84a1dd9b0212f52"
SERVER_BYTES = 20617016
ARMS = ("original", "recompute", "reuse")
MARK = "llmcpu prefix blocks "


def tools():
    paths = [HERE/name for name in ("source.json", "cases.py", "gate.py", "study.py")]
    paths.extend(HERE.parent/"pilot"/name for name in ("run.py", "audit.py"))
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}


def metadata(m, timed):
    a.need(m["scenario"] in cases.SCENARIOS, "Unknown scenario")
    a.equal(m, dict(scenario=m["scenario"], workers=[0,2,4], tools=tools(), tree=SOURCE["tree"], timed=timed,
                    model="gpt-oss-20b-MXFP4.gguf", model_bytes=a.BYTES, model_sha256=a.MODEL, fixture_sha256=a.STAFF,
                    server_sha256=SERVER, server_bytes=SERVER_BYTES), "Artifact identity")


def slot(arm):
    return a.SLOT if arm == "original" else dict(a.SLOT, llmcpu_prefix_block=256, llmcpu_prefix_oss="gpt-oss-20b")


def setup(launch, arm, timed):
    a.keys(launch, "arm flags controls slots config affinity setup events inputs_sha256 rows" + (" wall startup" if timed else ""))
    a.need(launch["arm"] == arm, "Unexpected policy order")
    expected = dict(a.CONTROLS)
    if timed:
        del expected["LLMCPU_TEST_SLOT_LOGITS"]
    if arm != "original":
        expected.update(LLMCPU_PREFIX_BLOCKS="1", LLMCPU_PREFIX_OSS="gpt-oss-20b")
    for key, value in (("controls", expected), ("flags", a.FLAGS), ("slots", [slot(arm)]),
                       ("config", a.CONFIG), ("affinity", [[0,2,4]])):
        a.equal(launch[key], value, (arm, key, launch[key]))
    # Match the observed allocation and actual context of the original
    # ordinary-ring server. Exclude only server-specific banner lines.
    def context(lines):
        return sorted(s for s in lines if s.startswith(("print_info:", "llama_context:", "llama_kv_cache")))
    ref = cases.control("quick")["launches"][0]
    a.equal(context(launch["setup"]), context(ref["setup"]), (arm, "Different cache shape", launch["setup"]))
    events = launch["events"]
    a.need(a.OPS <= set(events) and any("CPU_Mapped model buffer size" in s for s in events),
           (arm, "Missing mapped CPU kernels", sorted(a.OPS - set(events))))
    for bad in ("CPU_REPACK", "using device CUDA", "llmcpu MXFP4 x8", "llmcpu verification ", "llmcpu requested MXFP4 strip"):
        a.need(not any(bad in s for s in events), "Competing backend " + bad)


def tokens(row):
    return [t for part in row["stream"] for t in part["tokens"]]


def continuation(launch):
    return tokens(launch["rows"][0])[:-1]


def response(row, plan, use, timed):
    a.keys(row, "payload stream final settings counts text_sha256" + (" times" if timed else ""))
    ids, limit, ignore = plan
    size = len(ids)
    a.need(0 < size <= 2048-limit-2 and all(map(a.valid_token, ids)), "Context size")
    a.equal(row["payload"], dict(id_slot=0, prompt=ids, n_predict=limit, cache_prompt=use, seed=1, temperature=0,
                                 ignore_eos=ignore, return_tokens=True), "Different request")
    temp = row["settings"]["temperature"]
    a.need(type(temp) in (float, int) and temp == 0, "Temperature")
    a.equal(row["settings"], dict(n_predict=limit, temperature=temp, seed=1, ignore_eos=ignore, backend_sampling=False,
                                  stream=True, n_probs=0), "Generation settings")
    for i, part in enumerate(row["stream"]):
        a.keys(part, "index id_slot stop tokens content")
        last = i == len(row["stream"])-1
        a.need(type(part["index"]) is int and part["index"] == 0 and type(part["id_slot"]) is int and
               part["id_slot"] in (-1,0) and (not last or part["id_slot"] == 0) and part["stop"] is last,
               "Stream order or slot")
        a.need(type(part["tokens"]) is list and len(part["tokens"]) <= 1 and all(map(a.valid_token,part["tokens"])),
               "Streaming IDs")
    output = tokens(row)
    n = len(output)
    text = "".join(part["content"] for part in row["stream"])
    a.need(1 <= n <= limit and row["text_sha256"] == sha256(text.encode()).hexdigest(), "Count or visible text")
    stop = row["final"]["stop_type"]
    a.need((stop == "limit" and n == limit) or (stop == "eos" and not ignore), "Stop reason")
    a.equal(row["final"], dict(tokens_predicted=n, tokens_evaluated=size, tokens_cached=size+n-1, stop_type=stop,
                               truncated=False, stopping_word=""), "Finish and decoded length")
    cached = row["counts"]["cache_n"]
    a.need(type(cached) is int and 0 <= cached < size and (use or not cached), "Cache accounting")
    a.equal(row["counts"], dict(cache_n=cached, prompt_n=size-cached, predicted_n=n), "Processed tokens")
    return dict(tokens=output, text=text, scores=[], stop=stop, cache=cached)


def credit(previous, outputs, current):
    stored = previous + outputs[:-1]
    common = next((j for j,(x,y) in enumerate(zip(stored,current)) if x != y), min(len(stored),len(current)))
    cut = min(common,len(previous)-1,len(current)-1) // 256 * 256
    distance = len(stored)-cut
    return common, distance, cut if 1 <= distance <= 256 else 0


def trace(launch, arm, plans, timed, data_hash):
    setup(launch, arm, timed)
    a.need(launch["inputs_sha256"] == data_hash, "Tokenizer changed")
    events = [s for s in launch["events"] if s.startswith((MARK, "llmcpu slots ", "llmcpu delivered "))]
    index = 0
    def read(expected):
        nonlocal index
        a.need(index < len(events) and events[index] == expected, (arm,index,expected,events[index:index+2]))
        index += 1

    rows, misses = [], []
    for i,(row,plan) in enumerate(zip(launch["rows"],plans,strict=True)):
        use = arm == "reuse" and i > 0
        rec = response(row, plan, use, timed)
        ids, cache = plan[0], rec["cache"]
        if use:
            prior = plans[i-1][0]
            common, distance, goal = credit(prior,rows[-1]["tokens"],ids)
            read(f"{MARK}{common} {len(prior)} {len(ids)} {cache}")
            if cache != goal:
                misses.append(dict(index=i, common=common, distance=distance, expected=goal, actual=cache))
        for j,t in enumerate(rec["tokens"]):
            if not timed:
                pos, pp = len(ids)-1+j, int(j == 0)
                start = cache if pp else pos
                count = pos+1-start
                read(f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {count*pp}")
                head = f"llmcpu slots scores 0 {pos} {pp} 201088 "
                h = events[index].removeprefix(head)
                a.need(re.fullmatch("[0-9a-f]{64}",h), (arm,i,j,"Score or position"))
                read(head+h)
                rec["scores"].append(h)
            read(f"llmcpu delivered {t}")
        rows.append(rec)
    a.need(index == len(events), "Extra events")
    return rows, misses


def compare(left, right):
    diff = []
    for i,(x,y) in enumerate(zip(left,right,strict=True)):
        changed = [k for k in ("tokens","text","stop","scores") if x[k] != y[k]]
        if changed:
            first = next((j for j,(s,t) in enumerate(zip(x["tokens"],y["tokens"])) if s != t),
                         min(len(x["tokens"]),len(y["tokens"])))
            scores = [j for j,(s,t) in enumerate(zip(x["scores"],y["scores"])) if s != t]
            diff.append(dict(i=i, fields=changed, rows=scores, same_history=[j for j in scores if j <= first]))
    return diff


def evaluate(doc, staff):
    metadata(doc["meta"],False)
    name = doc["meta"]["scenario"]
    prior = continuation(doc["launches"][0]) if name == "edges" else []
    plans = cases.plans(name,doc["inputs"],staff,prior)
    rows, misses = {}, []
    for arm, launch in zip(ARMS,doc["launches"],strict=True):
        rows[arm], faults = trace(launch,arm,plans,False,a.digest(doc["inputs"]))
        misses.extend(faults)
    original = rows["original"]
    changes = {arm:compare(original,rows[arm]) for arm in ARMS[1:]}
    if name in cases.PILOT:
        old = cases.control(name)["launches"][0]
        baseline = a.trace(old,[p[0] for p in plans],dict(steps=4,boundary=len(plans[0][0])-7))
        changes["prior_release"] = compare([dict(row,stop="limit") for row in baseline],original)
    caches = [r["cache"] for r in rows["reuse"]]
    counts = [len(r["tokens"]) for r in original]
    eos = sum(r["stop"] == "eos" for r in original)
    coverage = max(caches)>0 and (name not in ("chat","final") or eos>0)
    return dict(scenario=name, passed=coverage and not misses and not any(changes.values()), cache_n=caches,
                lengths=[len(p[0]) for p in plans], outputs=counts, eos=eos, scores_per_reference=sum(counts)*a.WIDTH,
                misses=misses, differences=changes)


def validate(path, fixture):
    raw = path.read_bytes()
    doc = a.parse(raw)
    a.need("invalid" not in doc, doc.get("invalid"))
    a.keys(doc, "meta inputs launches result")
    a.equal(evaluate(doc,fixture),doc["result"],"Result differs")
    return doc,sha256(raw).hexdigest()


def check(path, fixture, review):
    try:
        doc,h = validate(path,fixture)
    except Exception as exc:
        print("INVALID",path,str(exc),file=sys.stderr)
        return 2
    result = doc["result"]
    print("PASS" if result["passed"] else "REJECT",path,h,json.dumps(result,sort_keys=True))
    return 0 if review or result["passed"] else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",nargs="+",type=Path)
    p.add_argument("--fixture",type=Path,default=a.FIXTURE)
    p.add_argument("--review",action="store_true")
    args = p.parse_args()
    sys.exit(max(check(f,args.fixture,args.review) for f in args.reports))
