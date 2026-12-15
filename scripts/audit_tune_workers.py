"""Audit published worker searches and confirmations without loading models or launching servers.

Keep the original JSON object order. The audit recomputes all choices and
checks reported ID hashes. Optional pins identify a trusted artifact set.
It cannot recover tokens, CPU residency or host topology from a report.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median

PHASES = ("wall", "prompt_ms", "predicted_ms")
POOLS = ("default", "one_pool", "three_quarters", "pinned", "split")
LAYOUTS = ("mapped", "repack", "adaptive", "packed", "stream", "pipeline", "preload", "stream-gguf", "resident")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def same(got, expected, key):
    if type(expected) is float:
        require(type(got) in (float, int) and math.isfinite(got) and
                math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-15), key)
    elif type(expected) is dict:
        require(type(got) is dict and got.keys() == expected.keys(), key)
        for name, value in expected.items():
            same(got[name], value, f"{key}.{name}")
    elif type(expected) is list:
        require(type(got) is list and len(got) == len(expected), key)
        for i, value in enumerate(expected):
            same(got[i], value, f"{key}[{i}]")
    else:
        require(type(got) is type(expected) and got == expected, key)


def digest(v):
    return isinstance(v, str) and re.fullmatch(r"[a-f0-9]{64}", v)


def positive(v):
    return type(v) in (float, int) and v > 0 and math.isfinite(v)


def pools(data, confirmation):
    available = data["available_cpus"]
    require(type(available) is list and available and all(type(i) is int and i >= 0 for i in available)
            and available == sorted(set(available)), "Invalid CPU allowance")
    allowed = sum(1 << i for i in available if i < 512)
    settings = data["settings"]
    names = list(settings)
    require(2 <= len(names) <= (2 if confirmation else 4) and names[0] == "default"
            and names == [p for p in POOLS if p in settings], "Unexpected pool list or order")
    masks, batch, seen = {}, {}, set()

    def pool(n, mask):
        require(type(n) is int and 1 <= n <= min(24, len(available)), "Worker count outside allowance")
        if mask is not None:
            require(isinstance(mask, str) and re.fullmatch(r"0x[1-9a-f][0-9a-f]{0,127}", mask), "Invalid CPU mask")
            bits = int(mask, 16)
            require(bits & allowed == bits and bits.bit_count() == n and masks.setdefault(n, bits) == bits,
                    "Mask, count or affinity mismatch")

    for name, entry in settings.items():
        split = name == "split"
        fields = ["threads", "mask"] + (["batch_threads", "batch_mask", "batch_min"] if split else [])
        require(list(entry) == fields, f"Unexpected pool fields for {name}")
        n, mask = entry["threads"], entry["mask"]
        bn, bm = entry.get("batch_threads", n), entry.get("batch_mask", mask)
        pool(n, mask)
        pool(bn, bm)
        require((mask is None) == (bm is None) and (not split or
                (bn > n and type(entry["batch_min"]) is int and entry["batch_min"] == 128)), "Invalid split pool")
        if name == "default":
            require(n <= 8 and mask is None, "Invalid automatic default")
        if name == "pinned":
            require(mask and n == settings["default"]["threads"], "Pinned default count changed")
        if name == "three_quarters" and "one_pool" in settings:
            require(n == max(1, 3*settings["one_pool"]["threads"]//4), "Wrong intermediate worker count")
        require((n, mask, bn, bm) not in seen, "Duplicate worker settings")
        seen.add((n, mask, bn, bm))
        batch[name] = dict(threads=bn, mask=bm, min_tokens=128 if split else 2, strict=False,
                           expert_rows=0, expert_strip=0, matrix_rows=0)
    require(len({settings[p]["mask"] is None for p in names[1:]}) == 1, "Inconsistent masking")
    ordered = [masks[n] for n in sorted(masks)]
    require(all(a & b == a for a, b in zip(ordered, ordered[1:])), "Non-nested masks")
    return batch


def inspect_sample(sample, batch, weights, inputs, steps, confirmation):
    require(set(sample) == {"weights", "setup_s", "batch", "requests"} and sample["weights"] == weights
            and positive(sample["setup_s"]), "Layout or setup changed")
    same(sample["batch"], batch, "Resolved batch")
    rows = sample["requests"]
    require(list(rows) == ["warm", *map(str, inputs), "reset"], "Missing request or wrong request order")
    for case, row in rows.items():
        probe = case in ("warm", "reset")
        expected = {"case", "input_sha256", "output_sha256", "timings", "ttft_s", "wall_s"}
        if confirmation and not probe:
            expected.add("prefix_sha256")
            require(digest(row["prefix_sha256"]), "Missing prefix hash")
        require(set(row) == expected and row["case"] == case and digest(row["input_sha256"])
                and digest(row["output_sha256"]), "Unexpected fields, invalid case or missing ID hash")
        t = row["timings"]
        require(set(t) == {"predicted_n", *PHASES[1:]} and type(t["predicted_n"]) is int
                and t["predicted_n"] == (4 if probe else steps), "Wrong output budget")
        require(all(positive(x) for x in (row["ttft_s"], row["wall_s"], t["prompt_ms"], t["predicted_ms"]))
                and row["ttft_s"] <= row["wall_s"], "Invalid timing")
    return rows


def costs(row):
    return row["wall_s"], row["timings"]["prompt_ms"], row["timings"]["predicted_ms"]


def sequence(items, i):
    if len(items) == 4:
        return [items[j] for j in ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))[i % 4]]
    offset = i % len(items)
    return items[offset:] + items[:offset]


def margin(gains):
    center = median(gains)
    spread = median(abs(v-center) for v in gains)
    wins = sum(v > 1 for v in gains)
    return wins, spread, wins >= math.ceil(2*len(gains)/3) and center > 1+max(.03, spread)


def search(data, batch, require_all_ids):
    rounds, steps, names = data["rounds"], data["steps"], list(batch)
    inputs = [32, 64, 248, 509] if len(names) == 4 else [32, 248, 509]
    same(data["input_lengths"], inputs, "Unexpected inputs")
    require(type(steps) is int and 12 <= steps <= 128, "Invalid step count")
    require(len(rounds) % math.lcm(len(names), len(inputs)) == 0, "Incomplete rotation")
    baseline = rounds[0]["default"]
    ref, layout = baseline["requests"], baseline["weights"]
    require(layout in LAYOUTS, "Unknown layout")
    require(ref["warm"]["input_sha256"] == ref["32"]["input_sha256"]
            and len({ref[str(n)]["input_sha256"] for n in inputs}) == len(inputs), "Wrong prompt IDs")
    changed = {name: set() for name in names}
    totals = {name: [] for name in names}
    for i, trial in enumerate(rounds):
        require(list(trial) == sequence(names, i), "Wrong server order")
        for name, sample in trial.items():
            rows = inspect_sample(sample, batch[name], layout, sequence(inputs, i), steps, False)
            for case, row in rows.items():
                expected = ref["warm" if case == "reset" else case]
                require(row["input_sha256"] == expected["input_sha256"], "Changed input IDs")
                if row["output_sha256"] != expected["output_sha256"]:
                    changed[name].add(case)
            totals[name].append(tuple(map(sum, zip(*(costs(rows[str(n)]) for n in inputs)))))
    require(not changed["default"], "Unstable default IDs")
    require(not require_all_ids or not any(changed.values()), "Some alternatives changed IDs")
    results = {}
    for name in names:
        gains = [[v/u for v, u in zip(a, b)] for a, b in zip(totals["default"], totals[name])]
        phases = dict(zip(PHASES, map(median, zip(*gains))))
        per_input = {k: median(t["default"]["requests"][k]["wall_s"]/t[name]["requests"][k]["wall_s"]
                               for t in rounds) for k in map(str, inputs)}
        regress = [k for k, v in {**phases, **per_input}.items() if v < 1/1.03]
        wins, mad, enough = margin([g[0] for g in gains])
        results[name] = dict(changed_ids=sorted(changed[name]), paired_median=phases, paired_by_input=per_input,
                             regressions=regress, wins=wins, paired_mad=mad,
                             qualified=enough and not changed[name] and not regress)
    same(data["stats"], results, "Mismatched statistics")
    best = "default"
    for name in sorted(names, key=lambda n: (n == "split", batch[n]["threads"])):
        if not results[name]["qualified"] or results[name]["paired_median"]["wall"] <= results[best]["paired_median"]["wall"]:
            continue
        if margin([a[0]/b[0] for a, b in zip(totals[best], totals[name])])[2]:
            best = name
    flags = ["--weights", layout]
    if best != "default":
        for key, value in data["settings"][best].items():
            if value is not None:
                flags.extend(["--"+key.replace("_", "-"), str(value)])
    same(data["selected"], best, "Incorrect selected mode")
    same(data["launcher"], flags, "Incorrect launcher flags")
    return dict(selected=best, launcher=flags, stats=results, rounds=len(rounds), weights=layout)


def confirmation(data, batch):
    rounds, names = data["rounds"], list(batch)
    require(len(rounds) in (2, 4) and data["weights"] in LAYOUTS, "Invalid confirmation settings")
    inputs = [58, 192] if names[1] == "split" else [58]
    same(data["input_lengths"], inputs, "Unexpected confirmation inputs")
    reference, ratios = {}, {}
    for i, trial in enumerate(rounds):
        require(list(trial) == (["64", "16"] if i%2 else ["16", "64"]), "Output budget order")
        for budget, pair in trial.items():
            require(list(pair) == (names[::-1] if i in (1, 2) else names), "Confirmation launch order")
            for name, sample in pair.items():
                rows = inspect_sample(sample, batch[name], data["weights"],
                                      inputs[::-1] if i%2 else inputs, int(budget), True)
                for case, row in rows.items():
                    probe = case in ("warm", "reset")
                    key = "warm" if probe else case
                    ident = (key, 4 if probe else int(budget))
                    require(reference.setdefault(key, row["input_sha256"]) == row["input_sha256"], "Input IDs differ")
                    require(reference.setdefault(ident, row["output_sha256"]) == row["output_sha256"], "Output IDs differ")
                    if not probe:
                        require(reference[(key, 16)] == row["prefix_sha256"], "First 16 IDs differ")
    require(len({reference[k] for k in ("warm", *map(str, inputs))}) == len(inputs)+1,
            "Different input lengths share a digest")
    for key in map(str, inputs):
        require(reference[key, 16] != reference[key, 64], "Different output lengths share a digest")
    for budget in ("16", "64"):
        ratios[budget] = {}
        for key in map(str, inputs):
            paired = []
            for trial in rounds:
                a, b = (costs(trial[budget][name]["requests"][key]) for name in names)
                paired.append(dict(zip(PHASES, [x/y for x, y in zip(a, b)])))
            ratios[budget][key] = dict(paired=paired, median={k: median(p[k] for p in paired) for k in PHASES})
    same(data["ratios"], ratios, "Confirmation ratios")
    return dict(candidate=names[1], ratios=ratios, rounds=len(rounds), weights=data["weights"])


def audit(data, *, model=None, binary=None, require_all_ids=False):
    confirm = data.get("kind") == "worker_confirmation"
    fields = {"ctx", "available_cpus", "settings", "input_lengths", "rounds", "model_sha256", "binary_sha256"}
    fields |= {"kind", "weights", "ratios"} if confirm else {"steps", "selected", "stats", "launcher"}
    require(set(data) == fields and type(data["rounds"]) is list and data["rounds"], "Invalid report")
    same(data["ctx"], 1024, "Wrong context")
    hashes = data["model_sha256"]
    require(type(hashes) is list and hashes and all(map(digest, hashes)) and digest(data["binary_sha256"]),
            "Missing or malformed artifact hashes")
    if model is not None:
        same(hashes, model, "Wrong model hashes")
    if binary is not None:
        same(data["binary_sha256"], binary, "Wrong executable hash")
    batch = pools(data, confirm)
    return confirmation(data, batch) if confirm else search(data, batch, require_all_ids)


def read(path):
    def unique(entries):
        obj = dict(entries)
        require(len(obj) == len(entries), "Duplicate JSON key")
        return obj

    def reject(value):
        raise ValueError("Nonfinite JSON number")

    return json.loads(path.read_text(encoding="utf8"), object_pairs_hook=unique, parse_constant=reject)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+")
    pins = p.add_mutually_exclusive_group()
    pins.add_argument("--model", help="Validate a pinned model alias from fetch_desktop.py")
    pins.add_argument("--model-sha256", action="append", help="Repeat in shard order for a local model")
    p.add_argument("--binary-sha256")
    p.add_argument("--same-binary", action="store_true", help="Require one server across all input reports")
    p.add_argument("--require-all-ids", action="store_true", help="Also fail on a disqualified pool's ID changes")
    args = p.parse_args()
    model, binary = args.model_sha256, args.binary_sha256
    if args.model:
        from fetch_desktop import PACKAGES
        if args.model not in PACKAGES:
            p.error("Unknown model alias")
        model = list(PACKAGES[args.model][2].values())
    for path in args.reports:
        try:
            data = read(path)
            result = audit(data, model=model, binary=binary, require_all_ids=args.require_all_ids)
            if args.same_binary:
                binary = data["binary_sha256"]
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as exc:
            p.error(f"{path.name} failed validation ({exc})")
        print(f"{path.name} passed, {result['rounds']} rounds, {result['weights']}")
        if "selected" in result:
            print(f"  selected {result['selected']} with", *result["launcher"])
            for name, stats in result["stats"].items():
                note = " IDs changed" if stats["changed_ids"] else ""
                print(f"  {name} wall {stats['paired_median']['wall']:.3f}x, wins {stats['wins']}{note}")
        else:
            for steps, inputs in result["ratios"].items():
                for length, ratio in inputs.items():
                    print(f"  {result['candidate']} in {length} out {steps} wall {ratio['median']['wall']:.3f}x")


if __name__ == "__main__":
    main()
