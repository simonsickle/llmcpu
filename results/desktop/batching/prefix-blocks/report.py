"""Summarize independently checked prefix-cache reports in Markdown or JSON."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median

from audit import MODELS, SERVER, digest, need, read_all, sources

PHASES = {
    "all": "Sequence wall",
    "repeated": "Later requests",
    "ttft": "Later first tokens",
    "prompt": "Later server prompts",
    "generation": "Later generation",
    "first": "First request",
    "setup": "Server setup",
}


def compare(groups, phase):
    def value(run):
        rows = run["rows"]
        if phase == "setup":
            return run["setup_s"]
        if phase == "all":
            return run["wall_s"]
        if phase == "first":
            return rows[0]["wall_s"]
        field = {"repeated": "wall_s", "ttft": "ttft_s", "prompt": "prompt_ms",
                 "generation": "predicted_ms"}[phase]
        return sum(r[field] for r in rows[1:]) / (1000 if field.endswith("_ms") else 1)

    fresh, blocks = ([value(g[arm]) for g in groups] for arm in ("fresh", "blocks"))
    ratios = [a / b for a, b in zip(fresh, blocks)]
    def order(name):
        return median(v for g, v in zip(groups, ratios) if next(iter(g)) == name)
    # Pair rounds 1/2 and 3/4 within each cycle. They have opposite first launches.
    paired = [sum(fresh[i:i+2]) / sum(blocks[i:i+2]) for i in range(0, len(groups), 2)]
    return dict(fresh_s=median(fresh), blocks_s=median(blocks), median=median(ratios),
                wins=sum(x > 1 for x in ratios), pairs=len(groups), fresh_first=order("fresh"),
                blocks_first=order("blocks"), four_launch_median=median(paired),
                four_launch_wins=sum(x > 1 for x in paired), four_launch_blocks=len(paired),
                ratios=ratios, median_saved_s=median(a-b for a, b in zip(fresh, blocks)))


def difference(x, y):
    return sum(a != b for a, b in zip(x, y, strict=True))


def study(h, doc, timed):
    group = doc["rounds"][0]
    meta = doc["meta"]
    requests = []
    for f, b, c in zip(*(g["rows"] for g in group.values()), strict=True):
        a = f["scores"]
        other = c["scores"]
        tokens = c["tokens"]
        requests.append(dict(name=f["name"], inputs=len(f["ids"]), block_cache=b["cache_n"],
                             automatic_cache=c["cache_n"], automatic_changed_scores=difference(a, other),
                             automatic_changed_ids=difference(f["tokens"], tokens),
                             automatic_changed_text=c["text_sha256"] != f["text_sha256"],
                             automatic_first_score_changed=a[0] != other[0]))
    def total(key):
        return sum(r[key] for r in requests)
    n = len(requests)
    rows = n * meta["steps"]
    width, _ = MODELS[meta["model"]]
    inputs = [r["ids"] for r in group["fresh"]["rows"]]
    answers = [(r["tokens"], r["text_sha256"], r["scores"]) for r in group["fresh"]["rows"]]
    return dict(meta=meta, proof_sha256=h, input_sha256=digest(inputs), answer_sha256=digest(answers),
                requests=requests, totals=dict(
                    inputs=total("inputs"), later_inputs=total("inputs")-requests[0]["inputs"],
                    reused=total("block_cache"), automatic_reused=total("automatic_cache"),
                    rows=rows, width=width, float_values=width * rows, matched_output_ids=rows,
                    matched_text_digests=n, changed_automatic_scores=total("automatic_changed_scores"),
                    changed_automatic_first_scores=total("automatic_first_score_changed"),
                    changed_automatic_ids=total("automatic_changed_ids"),
                    changed_automatic_texts=total("automatic_changed_text")),
                timings=[dict(report_sha256=ref, launches=2*len(t["rounds"]),
                              measurements={phase: compare(t["rounds"], phase) for phase in PHASES})
                         for ref, t in timed])


def summarize(records):
    studies = []
    for h, doc in records.items():
        if doc["scores"]:
            timed = sorted((key, item) for key, item in records.items() if item["proof_sha256"] == h)
            studies.append(study(h, doc, timed))
    studies.sort(key=lambda x: (*[x["meta"][k] for k in ("model", "weights", "scenario", "avx2", "steps")],
                                x["proof_sha256"]))
    return dict(studies=studies)


def timing_lines(t):
    yield "### Paired timings"
    yield ""
    yield f"Report SHA-256 is `{t['report_sha256']}`. Each pair uses two new servers."
    yield ""
    yield "| Phase | Fresh s | Blocks s | Ratio (wins) | Fresh first | Blocks first | Four launches (wins) | Saved s |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    for phase, title in PHASES.items():
        x = t["measurements"][phase]
        yield (f"| {title} | {x['fresh_s']:.3f} | {x['blocks_s']:.3f} | "
               f"{x['median']:.3f}× ({x['wins']}/{x['pairs']}) | "
               f"{x['fresh_first']:.3f}× | {x['blocks_first']:.3f}× | "
               f"{x['four_launch_median']:.3f}× ({x['four_launch_wins']}/{x['four_launch_blocks']}) | "
               f"{x['median_saved_s']:+.3f} |")
    yield ""


def render(result):
    studies = result["studies"]
    has_timing = any(s["timings"] for s in studies)
    lines = [
        "# Reusing complete 256-token prompt blocks", "",
        "Three CPU workers used guest CPUs 0, 2 and 4, a single 2,048-token slot and 256-token microbatches. "
        "Fresh recomputes each prompt. Blocks reuses only a common prefix ending at a complete block strictly before "
        "the last token of both prompts. Automatic allows the server’s standard longest prefix, including decoded answer "
        "tokens that happen to match. Each server starts with one uncached request.", "",
        "The directory sequence asks eight questions about a shared staff list. The boundary sequence uses nested "
        "prefixes of one longer text. Inputs are pretokenized. The test measures consistency with a fresh completion. "
        "It does not grade the answers for factual accuracy.", "",
        "Score runs compare the generated IDs, text hashes and full-vocabulary FP32 row hashes before sampling at "
        "each output step. Positions before the final prompt token are outside that comparison. Automatic is a "
        "separate control. After a different generated ID, later score differences can reflect different histories.", "",
    ]
    if has_timing:
        lines.extend([
            "Timing runs repeat the same requests without hashing logits and must match the corresponding proof’s "
            "prompts, outputs and text hashes. Each cycle runs fresh then blocks, reverses order twice, then returns "
            "to fresh first. Ratios are fresh seconds divided by block seconds within a pair. Above one favors reuse. "
            "Times, paired ratios and seconds saved are separate medians. A win requires a strictly lower time. "
            "Four-launch ratios divide the total fresh time by total block time across two opposite-order pairs.", "",
            "Sequence wall includes the first uncached request and client overhead after input preparation. "
            "Later rows sum all requests after the first per server. First-token time starts with the HTTP request "
            "and ends on the first ID. Server generation covers steps after that ID. The initial request, setup and "
            "generation provide controls for variation unrelated to the saved prompt work. No setup time enters "
            "sequence wall. No score run enters the timing table.", "",
        ])
    for s in studies:
        m, t = s["meta"], s["totals"]
        isa = "AVX2 restricted" if m["avx2"] else "AVX-512 VNNI"
        n = len(s["requests"])
        lines.extend([
            f"## {m['model']} · {m['weights']} · {m['scenario']} · {isa} · {m['steps']} outputs", "",
            f"Blocks reused **{t['reused']:,} of {t['later_inputs']:,} later input tokens**. "
            f"All {t['rows']} output IDs, {n} text digests and {t['rows']} score-row digests matched fresh. "
            f"Each row covers {t['width']:,} scores, or {t['float_values']:,} values across the comparison.", "",
            f"Automatic reused {t['automatic_reused']:,} tokens. Compared with fresh, "
            f"{t['changed_automatic_first_scores']}/{n} first score rows, "
            f"{t['changed_automatic_scores']}/{t['rows']} total score rows, "
            f"{t['changed_automatic_ids']}/{t['rows']} output IDs and "
            f"{t['changed_automatic_texts']}/{n} text digests differed.", "",
            "| Request | Input | Blocks cached | Auto cached | Auto first score changed | Auto score rows changed | Auto IDs changed |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in s["requests"]:
            lines.append(f"| {r['name']} | {r['inputs']} | {r['block_cache']} | {r['automatic_cache']} | "
                         f"{int(r['automatic_first_score_changed'])} | {r['automatic_changed_scores']} | "
                         f"{r['automatic_changed_ids']} |")
        lines.extend(["", f"Proof SHA-256 is `{s['proof_sha256']}`.", ""])
        for timed in s["timings"]:
            lines.extend(timing_lines(timed))
    lines.extend([
        "## Scope", "",
        "The checker recomputes the cache boundaries from the recorded token IDs and checks the order and arithmetic "
        "of each launch. The model and executable hashes identify the study inputs. Offline validation cannot "
        "retokenize text, recover logits or delivered streams, confirm physical affinity, or establish the same "
        "behavior on another host.", "",
    ])
    return "\n".join(lines)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="+", help="Score records and any corresponding timing records")
    p.add_argument("--server-sha", default=SERVER, help="Use one other expected executable SHA-256 for a local replay")
    p.add_argument("--sources", type=Path, help="Check both original launcher scripts in this directory")
    p.add_argument("--json", action="store_true")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, help="Write a new summary")
    mode.add_argument("--check", type=Path, help="Require an identical existing summary")
    a = p.parse_args()
    if a.sources:
        sources(a.sources)
    result = summarize(read_all(a.reports, server=a.server_sha))
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n" if a.json else render(result)
    if a.check:
        need(a.check.read_bytes() == text.encode("utf8"), "Summary differs")
        print(f"Verified {len(a.reports)} reports and their summary")
    elif a.out:
        with a.out.open("xb") as f:
            f.write(text.encode("utf8"))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
