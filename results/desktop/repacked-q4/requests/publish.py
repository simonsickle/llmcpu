"""Build an offline evidence directory from completed CPU server request trials."""
import argparse
from hashlib import sha256
from pathlib import Path

import audit
from audit import need

HERE = Path(__file__).resolve().parent
NAMES = {"qwen2.5-1.5b": "Qwen2.5 1.5B", "qwen3-4b": "Qwen3 4B"}
CODE = ("audit.py", "run.py", "test_audit.py", "publish.py")


def filename(model, kind):
    return ("mapped-" if kind == "mapped-guard" else "requests-") + model + ".json"


def check(reports):
    paired, guards = {}, {}
    files = None
    for data in reports:
        audit.verify(data)
        cfg = data["settings"]
        model, kind = cfg["model"], cfg["kind"]
        need(kind in ("paired", "mapped-guard"), "Exclude smoke checks")
        if files is None:
            files = data["binaries"]
        need(files == data["binaries"], "Server build or harness changed across reports")
        table = paired if kind == "paired" else guards
        need(model not in table, f"Duplicate {kind} report for {model}")
        table[model] = data
    need(set(paired) == set(NAMES), "Require one paired report per model")
    for model in NAMES:
        # Fixtures must match across layouts. Output arithmetic may differ.
        refs = {}
        for data in [paired[model]] + ([guards[model]] if model in guards else []):
            for launch in data["trials"]:
                for r in launch["requests"]:
                    key = r["prompt_n"]
                    fixture = (r["prompt_ids"], r["prompt_sha256"])
                    need(refs.setdefault(key, fixture) == fixture, "Prompt changed across layouts")
    return paired, guards, files


def cell(m):
    return f"{m['prior']:.1f} / {m['dual']:.1f}"


def ratio(m):
    return f"{m['paired']:.3f}× ({m['wins']}/{m['pairs']})"


def render(paired, guards, files):
    requests = [r for d in paired.values() for t in d["trials"] for r in t["requests"]]
    tokens = sum(len(r["stream_ids"]) for r in requests)
    lines = [
        "# Repacked Q4_K on the CPU server",
        "",
        f"All {tokens:,} delivered token IDs from {len(requests)} uncached requests matched the client streams. "
        "The two settings agreed on every output ID and text digest for each prompt and model. "
        "The first 32 IDs of each longer PP15 completion also matched the shorter completion.",
        "",
        "Milliseconds are arm medians in **prior / x16** order. Speedups are medians of matched "
        "prior time divided by x16 time. Parentheses count faster pairs. A value below 1× means a slower request.",
        "",
        "## Warm requests",
        "",
        "| Model | Input → output | Server prompt | First ID | After first | Total | Total speedup | "
        "After-first speedup | p95 gap | Worst gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, label in NAMES.items():
        for case in audit.WARM:
            m = paired[model]["summary"][case]
            fields = [f"[{label}]({filename(model, 'paired')})", case.replace("x", " → "),
                      *(cell(m[k]) for k in ("prompt_ms", "ttft_ms", "after_first_ms", "wall_ms")),
                      ratio(m["wall_ms"]), ratio(m["after_first_ms"]), cell(m["itl_p95_ms"]), cell(m["itl_max_ms"])]
            lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "The client clock starts before sending prompt text to the local streaming endpoint. "
        "After first spans the first token ID to HTTP completion. The final two columns show the median "
        "of each request’s 95th-percentile and maximum inter-token gaps. IDs in one event share a timestamp. "
        "The JSON retains individual gaps, server decode timing for 31 or 63 steps and results by launch order.",
        "",
        "## First request per process",
        "",
        "| Model | Ready | Launch to first ID | Launch to complete | Complete speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, label in NAMES.items():
        m = paired[model]["summary"][audit.COLD]
        fields = [label, cell(m["setup_ms"]), cell(m["launch_ttft_ms"]),
                  cell(m["launch_wall_ms"]), ratio(m["launch_wall_ms"])]
        lines.append("| " + " | ".join(fields) + " |")
    lines += [
        "",
        "Each arm starts a new CPU process with server warmup disabled. The first 15 → 32 request warms "
        "that process before the three rotated warm cases. Launch timing includes readiness and fixture "
        "tokenization calls. Hashing the GGUF before the study can warm the OS page cache. "
        "The trial measures process startup and excludes shutdown.",
        "",
        "## Controls",
        "",
        "Each pair uses the same Linux executable, GGUF, three workers on CPUs 0, 2 and 4, one slot, "
        "4,096 context tokens, zero GPU layers, greedy sampling, fixed length and no draft, prompt cache "
        "or checkpoints. The two launch orders alternate in ABBA and BAAB blocks. Each pair shares one "
        "request order. The only kernel switch is `LLMCPU_Q4_REPACK_GEMV`, unset for prior and `1` for x16. "
        "Both repacked arms must emit the AVX-512 VNNI GEMV and GEMM markers. The x16 marker must appear "
        "only in the enabled process. Markers identify a process path and do not count calls.",
        "",
    ]
    if guards:
        links = [f"[{NAMES[m]}]({filename(m, 'mapped-guard')})" for m in NAMES if m in guards]
        lines += [
            "Mapped controls for " + " and ".join(links) + " used PP15 → 32 twice in each of two processes. "
            "Both settings retained the raw Q4_K path, with matching IDs within each layout. "
            "These controls carry no speed claims. Different layouts may produce different outputs.",
            "",
            "An earlier check rejected the first mapped launch of each model. It required the row-kernel "
            "marker even though PP15 used the AVX-512 tiled path. The corrected audit requires the tiled "
            "128 × 256 FMA marker with tail 2, raw GEMV and no packed or x16 markers. Both complete controls "
            "were rerun, using the same audit as the paired trials. The [regression test](test_audit.py) "
            "checks that a row-only trace still fails. The rejected launches produced no timing reports.",
            "",
        ]
    lines += [
        "## Reproduce",
        "",
        "The original Linux build used llmcpu revision `567c6bc` with llama.cpp b13171 on an AMD EPYC 9V74 VM. "
        "Use Python 3.11 or later. Verify this directory offline with the following commands.",
        "",
        "~~~sh",
        "sha256sum -c SHA256SUMS",
        f"python3 -BS audit.py --server-sha256 {files['server_sha256']} ./*.json",
        "python3 -BS test_audit.py",
        "~~~",
        "",
        "To collect fresh pairs, place these scripts in the llmcpu checkout under "
        "`results/desktop/repacked-q4/requests`. Use a Linux build with the x16 path, the named local GGUFs, "
        "AVX-512 VNNI and otherwise idle CPUs. Run these commands from the repository root using new output names.",
        "",
        "~~~sh",
        "R=results/desktop/repacked-q4/requests",
    ]
    for model in NAMES:
        command = f'taskset -c 0,2,4 python3 -BS "$R/run.py" {model}'
        rounds = paired[model]["settings"]["rounds"]
        lines.append(f"{command} --rounds {rounds} --out {filename(model, 'paired')}")
        if model in guards:
            lines.append(f"{command} --mapped-guard --out {filename(model, 'mapped-guard')}")
    lines += ["~~~", ""]
    return "\n".join(lines)


def publish(paths, out):
    reports = [audit.read(p) for p in paths]
    paired, guards, files = check(reports)
    contents = {k:(HERE/k).read_bytes() for k in CODE}
    for name in ("run.py", "audit.py"):
        need(sha256(contents[name]).hexdigest() == files["scripts"][name], f"Measured {name} changed")
    for path, data in zip(paths, reports, strict=True):
        cfg = data["settings"]
        contents[filename(cfg["model"], cfg["kind"])] = path.read_bytes()
    contents["README.md"] = render(paired, guards, files).encode()
    contents["SHA256SUMS"] = "".join(f"{sha256(value).hexdigest()}  {name}\n"
                                     for name,value in sorted(contents.items())).encode()
    out.mkdir(parents=True, exist_ok=False)
    for name, value in contents.items():
        (out/name).write_bytes(value)
    for path in out.glob("*.json"):
        audit.read(path, files["server_sha256"])
    print(out/"README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    publish(args.reports, args.out)
