"""Check the saved Qwen2.5 queue reports offline, without weights or a server."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
MODEL = "qwen2.5-1.5b"
GGUF = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
SERVER = "f00e0c126912d2a7ec5694b27d06e538167ab8013e448ecd11a25d70aa5b57a5"
CLI = "1addc4d692a6dfa5c29382edcfb1261d7a3935cafa650947f729b18df1456ac8"
LOCAL = "cbb477dea0e888e3d05e36c1c3bb7032144df609a3e76bcb542c04601574e7ad"
ARMS = ["solo", "native", "serial", "exact"]
# Report basename, test, weight layout, slots.
CASES = {
    "more45-q25": ("short", "repack", 4),
    "more45-q25-mapped": ("short", "mapped", 4),
    "batch46-q25-slot2": ("short", "repack", 2),
    "batch46-q25-avx2": ("avx2", "repack", 4),
    "batch46-q25-pressure": ("pressure", "repack", 4),
    "batch46-q25-boundary": ("boundary", "repack", 4),
    "batch46-natural-q25": ("natural", "repack", 4),
    "batch46-natural-mapped-q25": ("natural", "mapped", 4),
    "batch46-time-q25": ("timing", "repack", 4),
    "cli46-q25": ("command", "repack", None),
    "cli46-q25-mapped": ("command", "mapped", None),
}
PROMPTS = {
    "short": [24, 49, 19, 47, 40, 30, 56, 35],
    "pressure": [69, 89, 113, 101, 92, 130, 82, 115],
    "boundary": [52, 71, 252, 257, 81, 61, 39, 88],
}
CAPS = dict(city=32, count=11, word=32, plan=13, math=32, names=8, bool=32, days=7)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def recipe(name):
    case, layout, slots = CASES[name]
    if case == "command":
        program = "results/desktop/batching/commands/commands.py"
        args = "--threads 3 --mask 0x15 --ctx 256"
    else:
        program = "tests/slot_natural.py" if case == "natural" else "tests/slot_replay.py"
        args = f"--slots {slots}"
        if case != "natural":
            scenario = case if case in PROMPTS else "short"
            controls = "exact --avx2" if case == "avx2" else "native serial exact"
            mode = "--rounds 8" if case == "timing" else "--scores"
            args += f" --steps 6 --scenario {scenario} --controls {controls} {mode}"
    return (f"taskset -c 0,2,4 python3 -B {program} {MODEL} --weights {layout} {args} "
            f"--out local-runs/{name}.json")


def gain(pairs):
    ratios = [a/b for a, b in pairs]
    return f"{median(ratios):.3f}× ({sum(r > 1 for r in ratios)}/{len(ratios)})"


def check_times(doc):
    groups = doc["rounds"]
    require(set(doc["summary"]) == set(ARMS), "Timing modes")
    for arm in ARMS:
        runs = [g[arm] for g in groups]
        rows = [r for v in runs for r in v["rows"]]
        for v in runs:
            require(all(math.isfinite(v[k]) and v[k] > 0 for k in
                        ("wall_s", "setup_s", "requests_s", "ids_s")), "Invalid timer")
            require(math.isclose(v["requests_s"]*v["wall_s"], 8), "Request rate")
            require(all(0 <= r["queue_s"] < r["completed_s"] <= v["wall_s"]
                        for r in v["rows"]), "Queue offsets")
        expected = {k: median(r[k] for r in rows) for k in ("ttft_s", "latency_s", "completed_s")}
        expected["ids_s"] = median(v["ids_s"] for v in runs)
        expected["completed_p95_s"] = sorted(r["completed_s"] for r in rows)[math.ceil(.95*len(rows))-1]
        require(all(math.isclose(y, doc["summary"][arm][k]) for k, y in expected.items()), "Timing medians")


def validate(name, d, slots_test, commands):
    case, layout, n = CASES[name]
    require(d["model"] == MODEL and d["server_sha256"] == SERVER and d["weights"] == layout, "Identity")
    if case == "command":
        require((d["model_sha256"], d["script_sha256"], d["local_sha256"]) == (GGUF, CLI, LOCAL), "Files")
        require(d["threads"] == 3 and d["mask"] == "0x15" and d["ctx"] == 256 and d["raw"] is False, "CLI")
        with redirect_stdout(io.StringIO()):
            commands.summarize(d)  # input queue, response bytes, repeat, bounds, all six permutations
        return
    require(d["gguf_sha256"] == [GGUF] and d["cpus"] == [0, 2, 4] and
            d["forced_avx2"] is (case == "avx2"), "CPU or weights")
    require(d["slot_ctx"] == (512 if case == "boundary" else 256), "Position limit")
    if case == "natural":
        require(d.get("natural") is True and list(d["runs"]) == ["solo", "exact"], "Chat controls")
        slots_test.natural(d)
        groups = [d["runs"]]
        require({v["case"]: v["cap"] for v in groups[0]["solo"]["rows"]} == CAPS, "Natural caps")
    else:
        scenario = case if case in PROMPTS else "short"
        require(d["scenario"] == scenario and d["steps_base"] == 6 and d["mask"] == "0x15" and
                d["logit_audit"] is (case != "timing"), "Workload")
        workers, inputs = slots_test.audit(d)
        require(workers == n and [inputs[k][0] for k in slots_test.TASKS] == PROMPTS[scenario], "Prompt lengths")
        groups = d["rounds"]
        order = ["solo", "exact"] if case == "avx2" else ARMS
        require(len(groups) == (8 if case == "timing" else 1), "Round count")
        for i, g in enumerate(groups):
            offset = i % len(order)
            require(list(g) == order[offset:] + order[:offset], "Launch order")
        if case == "timing":
            check_times(d)
    for g in groups:
        r = g["exact"]
        require(r["slots"] == n, "Ordered width")
        kernels = r["kernels"]
        if case == "avx2":
            require("llmcpu Q4_K routed AVX2-FMA" in kernels, "No AVX2 routing")
        else:
            kind = "routed" if layout == "repack" else "rows"
            require(f"llmcpu Q4_K {kind} AVX-512 VNNI" in kernels and
                    "llmcpu Q6_K_pair AVX-VNNI" in kernels, "Missing row kernels")
        if case != "timing":
            require(r["reused_while_active"] > 0, "No live reuse")
            if case == "short" and n == 4:
                require(set(r["group_widths"]) == {"2", "3", "4"}, "Missing group sizes")
            require(bool(r["rows_ge256"]) == (case == "boundary"), "KV transition")
            for row in g.values():
                require(not any(k.endswith("_s") for k in row), "Timing in a score file")


def rows(doc):
    return {r["case"]: r for r in doc["rounds"][0]["solo"]["rows"]}


def inspect(repo, raw, complete):
    sys.path[:0] = [str(repo/"tests"), str(repo/"results/desktop/batching/commands")]
    import slot_audit
    import commands
    require(slot_audit.MODELS[MODEL] == (151936, GGUF), "Pinned GGUF")
    require(not complete or set(raw) == set(CASES), f"Missing reports: {sorted(CASES.keys() - raw.keys())}")
    require({"more45-q25", "more45-q25-mapped", "batch46-q25-avx2", "batch46-natural-q25"} <= raw.keys(),
            "Missing primary score controls")
    docs = {name: json.loads(data) for name, data in raw.items()}
    for name, d in docs.items():
        validate(name, d, slot_audit, commands)
    repack = rows(docs["more45-q25"])
    for name in ("more45-q25-mapped", "batch46-q25-slot2", "batch46-q25-avx2", "batch46-time-q25"):
        if name not in docs:
            continue
        actual = rows(docs[name])
        for key in repack:
            require(actual[key]["input_sha256"] == repack[key]["input_sha256"], "Changed prompts")
            if CASES[name][1] == "repack":
                require(actual[key]["output_sha256"] == repack[key]["output_sha256"], "Solo IDs changed")
                if name != "batch46-time-q25":
                    require(actual[key]["scores_sha256"] == repack[key]["scores_sha256"], "Solo scores changed")
    return docs


def index(raw, readme):
    return {"model": MODEL, "gguf_sha256": GGUF, "server_sha256": SERVER,
            "batch_prompts_sha256": CLI, "local_sha256": LOCAL,
            "readme_sha256": sha256(readme).hexdigest(), "reports": {
        f"raw/{k}.json": dict(bytes=len(b), sha256=sha256(b).hexdigest(), reproduce=recipe(k))
        for k, b in raw.items()}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parents[3])
    p.add_argument("--require-all", action="store_true")
    args = p.parse_args()
    raw = {path.stem: path.read_bytes() for path in sorted((HERE/"raw").glob("*.json"))}
    require(index(raw, (HERE/"README.md").read_bytes()) == json.loads((HERE/"manifest.json").read_text()),
            "File or recipe changed")
    docs = inspect(args.repo.resolve(), raw, args.require_all)
    for name, d in sorted(docs.items()):
        case = CASES[name][0]
        if case == "command":
            import commands
            commands.summarize(d)
        elif case == "timing":
            print(name, "paired solo/ordered", gain((g["solo"]["wall_s"], g["exact"]["wall_s"]) for g in d["rounds"]))
        else:
            r = d["runs"] if case == "natural" else d["rounds"][0]
            print(name, r["exact"]["output_ids"], "matching positions", r["exact"]["group_widths"])
    print(len(docs), "reports verified")
