"""Verify a GPT-OSS queue archive or append new reports without rewriting previous evidence."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from inputs import HERE, META, require
from proof import GGUF, SIZE, WIDTH, announce, describe, slots, validate
from review import coverage, rates

EXACT = ["exact"]
ALL = ["native", "serial", "exact"]
# slot count, input profile, controls in launch order, prior score report
RUNS = {
    "quick": (4, "short", EXACT, None),
    "swa": (4, "swa", EXACT, None),
    "short": (4, "short", ALL, None),
    "slot2": (2, "short", EXACT, None),
    "time": (4, "short", ALL, "short"),
    "paired": (4, "short", EXACT, "quick"),
    "time2": (2, "short", EXACT, "slot2"),
    "slot2-swa": (2, "swa", EXACT, None),
    "pressure": (4, "pressure", EXACT, None),
}
RAW = HERE / "raw"
MANIFEST = HERE / "manifest.json"
SUMMARY = HERE / "summary.md"


def files(name):
    return [f"oss50-{name}.{ext}" for ext in ("json", "log")]


def command(name):
    n, profile, controls, ref = RUNS[name]
    mode = f'--proof "$out/{files(ref)[0]}" --rounds 4' if ref else "--scores"
    return ('taskset -c 0,2,4 python3 -Bu "$study/replay.py" --binary "$binary" '
            '--binary-sha256 "$server_sha" --model "$gguf" '
            f'--slots {n} --scenario {profile} --steps 6 --controls {" ".join(controls)} {mode} '
            f'--out "$out/{files(name)[0]}" > "$out/{files(name)[1]}" 2>&1')


def digest(raw):
    return {"bytes":len(raw), "sha256":sha256(raw).hexdigest()}


def record(name, raw, log, server):
    n, profile, controls, ref = RUNS[name]
    doc = json.loads(raw)
    # The launcher writes pretty-printed JSON exactly once. Round-tripping
    # rejects duplicate keys, NaN/Infinity, edits to layout and partial files.
    require((json.dumps(doc, indent=2, allow_nan=False)+"\n").encode() == raw, "Raw encoding")
    require(doc["server_sha256"] == server and doc["cpus"] == [0, 2, 4]
            and doc["mask"] == "0x15" and doc["steps_base"] == 6, "Binary or workers changed")
    require(doc["slots"] == n and doc["scenario"] == profile and doc["controls"] == controls
            and doc["logit_audit"] is (ref is None) and len(doc["rounds"]) == (4 if ref else 1),
            f"Protocol mismatch for {name}")
    validate(doc)
    require(set(doc["summary"] if ref else doc["summary"]["exact_fp32"]) == {"solo", *controls},
            "Wrong summary arms")
    lines = StringIO()
    with redirect_stdout(lines):
        for index, group in enumerate(doc["rounds"], 1):
            for arm, run in group.items():
                require(run["output_ids"] == 76 and 0 <= run["refills"] <= 8-run["slots"],
                        "Output or refill accounting")
                require(run["calls"] <= 76 and type(run["calls"]) is int and
                        type(run["peak_rss_kib"]) is int, "Invalid call count or RSS")
                if ref:
                    require(not ({"views","different_vectors","group_widths","output_widths"} & run.keys())
                            and all("different_vectors" not in row for row in run["rows"]),
                            "Score instrumentation in timed record")
                else:
                    require(all(not any(k.endswith("_s") for k in row) for row in run["rows"]),
                            "Timing fields in score record")
                announce(index, arm, run, not ref)
        describe(doc)
    require(lines.getvalue().encode() == log, f"Console transcript disagrees with {name}")
    return doc


def score_table(doc):
    table = [
        f'Each arm delivered 76 IDs. Each score row contained {WIDTH:,} FP32 values, '
        f'for {doc["summary"]["fp32_scores_per_arm"]:,} values per arm.',
        "",
        "| Arm | Calls | Live refills | Changed IDs | Changed score rows | Same prefix | Peak MiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, r in doc["rounds"][0].items():
        table.append(f'| {arm} | {r["calls"]} | {r["refills"]} | {r["different_ids"]} | '
                     f'{r["different_vectors"]} | {r["different_vectors_same_input"]} | '
                     f'{r["peak_rss_kib"]/1024:.1f} |')
    c = coverage(doc)
    widths = ", ".join(f'{count} of width {n}' for n,count in sorted(c["grouped_widths"].items()))
    used = c["grouped_expert_uses"]
    shared = used-c["grouped_distinct_expert_matrices"]
    graphs = doc["rounds"][0]["exact"]["graphs"]
    table += ["", f'Ordered generation grouped {c["grouped_positions"]} of {c["decode_positions"]} '
              f'decode positions into {len(graphs)} calls ({widths}). The grouped calls covered '
              f'{24*len(graphs)} layer checks. Across these calls, {shared:,} of {used:,} expert '
              f'projection uses shared a matrix with another column. Estimated logical weight bytes '
              f'fell by {c["logical_decode_reduction"]:.1%} across all decode positions.']
    if doc["scenario"] == "swa":
        positions = [pos for g in graphs for _,pos in g["positions"]]
        table += ["", f'{sum(p < 128 for p in positions)} grouped positions were below 128 and '
                  f'{sum(p >= 128 for p in positions)} were at or above it.']
    return table


def timing_table(proof, doc, raw):
    results = rates(proof, doc, raw)
    table = [
        "Four rotations of eight requests per arm. Times are in seconds. "
        "The last column counts wins against one slot. A changed output ID suppresses the ratio.",
        "",
        "| Arm | IDs/s | Wall | First token | Completion | p95 completion | Peak MiB | Changed IDs | Paired ratio | Wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, r in results.items():
        pair = r["solo_over_this"]
        ratio = f'{pair["ratio"]:.3f}×' if pair else "—"
        wins = f'{pair["wins"]}/{pair["rounds"]}' if pair else "—"
        table.append(f'| {arm} | {r["ids_s"]:.2f} | {r["wall_s"]:.3f} | {r["ttft_s"]:.3f} | '
                     f'{r["completed_s"]:.3f} | {r["completed_p95_s"]:.3f} | '
                     f'{r["peak_server_rss_mib"]:.1f} | {r["changed_ids"]} | {ratio} | {wins} |')
    return table


def report(data, server):
    names = [name for name in RUNS if files(name)[0] in data]
    require(names and set(data) == {filename for n in names for filename in files(n)}, "Unpaired reports")
    controls, references = {}, {}
    entries = {}
    lines = ["# GPT-OSS 20B CPU queue results", "",
             "The [protocol](README.md) explains the controls and limits. "
             "Same prefix counts score mismatches through the first differing output ID, inclusive. "
             "Logical weight estimates count each distinct matrix once per graph. "
             "They do not measure memory traffic or elapsed time."]
    for name in names:
        fn, log = files(name)
        doc = record(name, data[fn], data[log], server)
        n, profile, _, ref = RUNS[name]
        entries[name] = dict(report=dict(path="raw/"+fn, **digest(data[fn])),
                             transcript=dict(path="raw/"+log, **digest(data[log])),
                             score_report=ref, command=command(name))
        lines += ["", f'## {name} · {n} slots · {profile} prompts · {"timing" if ref else "scores"}',
                  "", f"[Report](raw/{fn}) · [Console](raw/{log})", ""]
        if ref:
            require(ref in controls, f"{name} needs {ref} score evidence")
            lines += timing_table(controls[ref], doc, data[files(ref)[0]])
        else:
            solo = doc["rounds"][0]["solo"]
            key = {r["case"]:(r["input_sha256"], r["output_sha256"], r["scores_sha256"])
                   for r in solo["rows"]}
            require(references.setdefault(profile, key) == key, "Changed one-slot reference")
            controls[name] = doc
            lines += score_table(doc)
    return entries, ("\n".join(lines)+"\n").encode()


def bind(entries):
    paths = sorted([*HERE.glob("*.py"), HERE/"gate.inc", HERE/"sources.json"])
    return (json.dumps(dict(inputs={p.name:digest(p.read_bytes()) for p in paths},
                            reports=entries), indent=2)+"\n").encode()


def new_files(paths):
    data = {}
    allowed = {files(n)[0] for n in RUNS}
    for p in paths:
        require(p.name in allowed and p.name not in data, "Unknown or duplicate report")
        for file in (p, p.with_suffix(".log")):
            data[file.name] = file.read_bytes()
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--add", nargs="+", type=Path, help="Append complete named JSON/log pairs")
    mode.add_argument("--fresh", nargs="+", type=Path, help="Audit a new build without changing the archive")
    mode.add_argument("--commands", action="store_true", help="Print replay commands for the archived arms")
    args = parser.parse_args()
    require((META["model"]["sha256"], META["model"]["bytes"]) == (GGUF, SIZE), "Unpinned model")
    if args.fresh:
        data = new_files(args.fresh)
        server = json.loads(data[args.fresh[0].name])["server_sha256"]
        require(slots.sha(server), "Bad binary digest")
        print(report(data, server)[1].decode(), end="")
        return
    data = {p.name:p.read_bytes() for p in RAW.iterdir()}
    if data or MANIFEST.exists() or SUMMARY.exists():
        entries, summary = report(data, META["server_sha256"])
        require(MANIFEST.read_bytes() == bind(entries), "Manifest, script, source or raw digest changed")
        require(SUMMARY.read_bytes() == summary, "Stale summary")
    else:
        require(args.add, "Empty archive")
    if args.add:
        additions = new_files(args.add)
        for name, raw in additions.items():
            require(name not in data or data[name] == raw, "Refusing to overwrite " + name)
        entries, summary = report({**data, **additions}, META["server_sha256"])
        for name, raw in additions.items():
            if name not in data:
                with (RAW/name).open("xb") as f:
                    f.write(raw)
        SUMMARY.write_bytes(summary)
        MANIFEST.write_bytes(bind(entries))
    if args.commands:
        for name in entries:
            print(command(name))
    else:
        print("Verified", len(entries), "report and transcript pair" + ("s" if len(entries)>1 else ""))
        print(summary.decode(), end="")


if __name__ == "__main__":
    main()
