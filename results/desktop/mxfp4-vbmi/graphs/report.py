"""Check the published evidence or tabulate a fresh run of the synthetic VBMI graphs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import graph
from graph import equal, need

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"native"))
import patches

# Process order, including a separate single-pair smoke check.
LABELS = ("pair3-smoke", "single", "pair3", "pair0", "pair4", "single-hot", "pair3-hot",
          "pair3-strip", "pair1", "pair2")
EXECUTABLE = "d7ba1d02fb285b689f987da3bdaef0466a1c89fbe79ad502442479492892b09e"
FILES = ("README.md", "build-graph.sh", "graph.cpp", "graph.py", "report.py", "test_report.py", "tables.md")


def manifest():
    paths = list(FILES) + [f"raw/{name}.json" for name in LABELS]
    return "".join(f"{graph.digest(HERE/path)}  {path}\n" for path in sorted(paths))


def config(name):
    smoke = name == "pair3-smoke"
    return graph.parameters(name.split("-")[0], smoke or name.endswith("-hot"),
                            64 if name.endswith("-strip") else 0, 1 if smoke else 8, 2 if smoke else 4)


def load(root, archived):
    # The frozen launcher hashed the author's plain unified diff. The
    # published patch uses Git headers and blank context lines. Rebuild
    # the exact author bytes in memory and retain the original raw records.
    _, author = patches.validate()
    inputs = graph.sources()
    if archived:
        inputs["candidate.patch"] = sha256(author).hexdigest()
    summaries = {}
    executable = EXECUTABLE if archived else None
    for name in LABELS:
        data = json.loads((root/f"{name}.json").read_bytes(), object_pairs_hook=graph.unique)
        need(set(data) == {"config", "cpus", "source_sha256", "executable_sha256", "trace", "raw", "summary"},
             "Unexpected report fields")
        equal(data["cpus"], graph.CPUS, "Worker mask")
        equal(data["source_sha256"], inputs, "Patch, input source or launcher changed")
        if executable is None:
            graph.verify(data)
            executable = data["executable_sha256"]
        equal(data["executable_sha256"], executable, "Executable identity")
        equal(data["config"], config(name), f"Unexpected settings for {name}")
        derived = graph.inspect(data["config"], data["raw"], data["trace"])
        equal(data["summary"], derived, f"Summary mismatch in {name}")
        summaries[name] = derived
    return executable, summaries


def tables(root, archived):
    executable, summaries = load(root, archived)
    measured = list(LABELS[1:])
    lines = [
        "# Routed graph timings",
        "",
        "Each time is the median of eight per-arm medians, with four timed graph passes per arm in each pair. "
        "The paired speedup is the median of prior time divided by VBMI time within each pair. "
        "Values above 1× favor VBMI. The order columns split those ratios by which arm ran first.",
        "",
    ]
    for title, names in (("One pass over distinct weights", ("single", *(f"pair{i}" for i in range(5)))),
                         ("Repeated weights and strip control", ("single-hot", "pair3-hot", "pair3-strip"))):
        lines.extend([f"## {title}", "",
                      "| Trial | Inputs | Shared experts | Distinct MiB | Prior ms | VBMI ms | Paired | Wins | "
                      "Prior first | VBMI first |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for name in names:
            summary = summaries[name]
            shape = graph.shape(config(name))
            shared = "—" if shape["inputs"] == 1 else str(shape["shared"])
            lines.append(f"| [{name}](raw/{name}.json) | {shape['inputs']} | {shared} | "
                         f"{shape['distinct_bytes']/2**20:,.2f} | {summary['prior_ms']:.3f} | "
                         f"{summary['vbmi_ms']:.3f} | {summary['paired']:.4f}× | {summary['wins']}/8 | "
                         f"{summary['prior_first']:.4f}× | {summary['vbmi_first']:.4f}× |")
        lines.append("")
    lines += [
        "The hot trials reuse the same selected expert matrices across all 72 products. "
        "The strip trial returns to distinct weights and requests 64 rows per ticket on both arms. "
        "Each trial is a separate process. Compare kernels within each row.",
        "",
        "## Dispatch checks per graph",
        "",
        "Each assembly call computes four output rows per input. The columns below count calls to each entry "
        "point and to the corresponding activation preparation. Each trial checks both input variants "
        "on both arms before and after the measurements. Hot controls use the same counts as their "
        "corresponding distinct-weight trials.",
        "",
        "| Trial | Single-input tiles | Paired-input tiles | Single panels | Paired panels | FP32 outputs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("single", *(f"pair{i}" for i in range(5)), "pair3-strip"):
        rec = graph.counts(config(name), 0, 0)
        lines.append(f"| {name} | " + " | ".join(f"{x:,}" for x in (*rec["tiles"], *rec["panels"], rec["scores"])) + " |")
    total = sum(summaries[label]["checked_fp32"] for label in measured)
    lines.extend(["",
        f"The nine measured trials compared **{total:,} output values** with the mapped GGML dot. "
        "This includes both arms, preflights, warmups and repeated inputs. "
        f"The [separate smoke run](raw/pair3-smoke.json) checked {summaries['pair3-smoke']['checked_fp32']:,} "
        "values and contributes no speed estimate.",
        "",
        f"Executable SHA-256 is `{executable}`.", "",
    ])
    return "\n".join(lines)


def verify():
    need((HERE/"SHA256SUMS").read_text() == manifest(), "Graph archive checksum mismatch")
    need((HERE/"tables.md").read_text(encoding="utf-8") == tables(HERE/"raw", True), "Graph tables changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="Directory with fresh JSON reports from graph.py")
    args = parser.parse_args()
    if args.replay:
        print(tables(args.replay, False), end="")
    else:
        verify()
        print("PASS ten graph records, input and binary hashes, dispatch, timing order, counts and tables")
