"""Verify the archived rotation offline, or calculate a report for a fresh local replay."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median

from validate import ARMS, COUNTERS, ORDERS, PHASES, SERVER, WINDOW, check, journal_bytes, load, need

HERE = Path(__file__).resolve().parent
PAIRS = (("meta", "issue"), ("layer", "issue"), ("layer", "meta"))
TITLES = {"tiny":"The", "short":"Short question", "code":"Python function"}


def times(r):
    result = {"setup": r["setup_s"]}
    for k in PHASES:
        result[k+"_ttft"] = r[k]["ttft_s"]
        result[k+"_finish"] = r[k]["wall_s"]
        if k != "launch":
            result[k+"_after"] = r[k]["wall_s"] - r[k]["ttft_s"]
    return result


def window_totals(row):
    return tuple(sum(g[key] for g in row["next_plane"][:8]) for key in ("sent", "selected", "ready"))


def advice(row):
    return sum(row["layer_hint_bytes"][:8]) + WINDOW*window_totals(row)[0]


def comparisons(reports):
    for prompt, report in reports.items():
        for i, g in enumerate(report["rounds"], 1):
            order = "".join(k[0].upper() for k in g)
            for control, candidate in PAIRS:
                a, b = g[control], g[candidate]
                left, right = times(a), times(b)
                row = dict(prompt=prompt, round=i, order=order, control=control, candidate=candidate,
                           earlier=list(g).index(candidate) < list(g).index(control))
                for k, v in left.items():
                    row[k+"_ratio"] = v/right[k]
                for phase in PHASES:
                    for k in sorted(COUNTERS):
                        row[phase+"_"+k+"_delta"] = b[phase][k] - a[phase][k]
                row["first_advice_bytes_delta"] = advice(b) - advice(a)
                yield row


def ratio(rows, name):
    samples = [row[name+"_ratio"] for row in rows]
    return f"{median(samples):.3f}× ({sum(x > 1 for x in samples)}/{len(samples)})"


def pick(pairs, control, candidate, prompt=None):
    return [r for r in pairs if r["control"] == control and r["candidate"] == candidate
            and (prompt is None or r["prompt"] == prompt)]


def render(reports, pairs):
    first = next(iter(reports.values()))
    prompts = list(reports)
    m = pick(pairs, "meta", "issue")
    l = pick(pairs, "layer", "issue")
    launches = [r for data in reports.values() for group in data["rounds"] for r in group.values()]
    header = [
        "# GPT-OSS 20B with every launch order", "",
        f"Adding next-layer forecasts and advice to early router reads gave **{ratio(m, 'launch_finish')}** "
        f"for launch through the eighth output ID. For the first request alone the result was "
        f"**{ratio(m, 'first_finish')}**. With ordinary layer reads as the control, the two changes "
        f"together gave **{ratio(l, 'launch_finish')}** for launch through completion.", "",
        f"All {len(launches)} launches began with zero GGUF pages resident. All prompt hashes and "
        f"all {2*len(launches)} output ID hashes matched their references. "
        f"The server used three CPU workers on mask `{first['mask']}`. "
        "The second request reused the same process with prompt caching disabled.", "",
        "## Matched comparisons", "",
        "**Layer** advises the current layer’s selected weights. **Meta** also prioritizes router data. "
        "**Issue** adds next-layer scoring and predicted reads to Meta. Every cell gives the median of "
        "control time divided by candidate time within a round. Parentheses show strict wins for the candidate. "
        "A ratio above 1× favors the candidate. Pooled rows include all rounds without filtering.", "",
        "Launch includes server startup and the first request. Request excludes setup and the separate prompt-length check. After first covers the "
        "remaining seven output IDs and completion overhead. Repeat measures the second request alone.", "",
        "| Candidate vs control | Prompt | Launch to first ID | Launch to finish | Request | After first | Repeat |",
        "|---|---|---:|---:|---:|---:|---:|"]
    md = list(header)
    for a, b in PAIRS:
        for prompt in [*prompts, None]:
            matched = pick(pairs, a, b, prompt)
            title = TITLES[prompt] if prompt else "**Pooled**"
            cells = [ratio(matched, k) for k in ("launch_ttft", "launch_finish", "first_finish",
                                                "first_after", "repeat_finish")]
            md.append(f"| {b.title()} vs {a.title()} | {title} | " + " | ".join(cells) + " |")
    md.extend(["", "## Absolute times and process reads", "",
               "Times are medians in seconds. Linux counters cover launch through the first completion, including "
               "other files read by the server. Each prompt label links to all six rounds.", "",
               "| Prompt | Arm | Setup | Launch to first ID | Launch to finish | Request | After first | Repeat | Read GiB | Major faults |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for prompt, data in reports.items():
        for arm in ARMS:
            rows = [g[arm] for g in data["rounds"]]
            values = [f"{median(times(r)[k] for r in rows):.3f}" for k in
                      ("setup", "launch_ttft", "launch_finish", "first_finish", "first_after", "repeat_finish")]
            reads = median(r["launch"]["read_bytes"] for r in rows)/2**30
            faults = median(r["launch"]["major_faults"] for r in rows)
            label = f"[{TITLES[prompt]}]({prompt}.json)" if arm == "layer" else ""
            md.append(f"| {label} | {arm.title()} | " + " | ".join(values) + f" | {reads:.3f} | {faults:g} |")
    md.extend(["", "## What reached memory", "",
               "Each predicted window spans 2 MiB. Needed means the next layer selected that expert. "
               "Ready means all window pages were resident at the check before ordinary demand hints. "
               "Counts sum first requests. Changes are paired medians for Issue minus Meta. Expert advice "
               "adds ordinary expert hints and forecast windows, excluding startup hints. Neither counter "
               "can measure physical device traffic.", "",
               "| Prompt | Sent | Needed | Ready | Δ expert advice (MiB) | Δ process reads (MiB) |",
               "|---|---:|---:|---:|---:|---:|"])
    for prompt in [*prompts, None]:
        subset = pick(pairs, "meta", "issue", prompt)
        rows = [g["issue"] for key, data in reports.items() if prompt in (None, key) for g in data["rounds"]]
        sent, selected, ready = map(sum, zip(*(window_totals(x) for x in rows)))
        delta = median(p["first_advice_bytes_delta"] for p in subset)/2**20
        reads = median(p["launch_read_bytes_delta"] for p in subset)/2**20
        md.append(f"| {TITLES.get(prompt, '**Pooled**')} | {sent:,} | {selected:,} | {ready:,} | "
                  f"{delta:+.2f} | {reads:+.2f} |")
    repeats = sum(sum(x["layer_hint_bytes"][8:]) + WINDOW*sum(k["sent"] for k in x["next_plane"][8:])
                  for x in launches)
    md.extend(["", f"Across all first requests, {selected/sent:.1%} of proposed windows were needed and "
               f"{ready/sent:.1%} were both needed and ready. Repeats received {repeats/2**20:,.2f} MiB of "
               "expert advice in total.", "", "## Sensitivity to launch order", "",
               "Each candidate ran before each control three times per prompt and after it three times. "
               "The last two columns split launch-to-finish ratios by order. The setup column shows how "
               "much elapsed time could differ before a forecast was possible. Each order subgroup has only three pairs.", "",
               "| Prompt | Candidate vs control | Setup | Earlier | Later |", "|---|---|---:|---:|---:|"])
    for prompt in prompts:
        for a, b in PAIRS:
            subset = pick(pairs, a, b, prompt)
            cells = [ratio([p for p in subset if p["earlier"] is earlier], "launch_finish")
                     for earlier in (True, False)]
            md.append(f"| {TITLES[prompt]} | {b.title()} vs {a.title()} | {ratio(subset, 'setup')} | "
                      + " | ".join(cells) + " |")
    md.extend(["", "## Data and identity", "",
               "The [individual comparisons](pairs.csv) retain every ratio, order and counter change. "
               "Order uses L for Layer, M for Meta and I for Issue. The journal digests below cover the original "
               "launch plan, all 18 compact row records per prompt and the completion marker. The full JSON "
               "preserves the values and insertion order required to reconstruct those exact bytes.", "",
               f"* GGUF SHA-256 `{first['model_sha256']}`",
               f"* Server SHA-256 `{first['server_sha256']}`"])
    for name, data in reports.items():
        md.append(f"* {TITLES[name]} journal SHA-256 `{sha256(journal_bytes(data)).hexdigest()}`")
    return "\n".join(md) + "\n"


def generate(folder, prompts=tuple(ORDERS), *, archived=True, journals=False):
    reports, blobs = {}, {}
    server, cpus = SERVER, (0, 2, 4)
    for name in prompts:
        path = folder/(name+".json")
        obj = reports[name] = load(path)
        if len(reports) == 1 and not archived:
            server, cpus = obj["server_sha256"], obj["cpus"]
        check(obj, name, server=server, cpus=cpus)
        raw = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
        need(path.read_bytes() == raw, "Unexpected serialization or changed measurement file")
        if journals:
            need(path.with_suffix(".json.rows").read_bytes() == journal_bytes(obj), "Journal mismatch")
        blobs[path.name] = raw
    pairs = list(comparisons(reports))
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(pairs[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    blobs["pairs.csv"] = out.getvalue().encode()
    blobs["findings.md"] = render(reports, pairs).encode()
    blobs["SHA256SUMS"] = "".join(f"{sha256(data).hexdigest()}  {p}\n" for p,data in blobs.items()).encode()
    return blobs, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="New reports and matching .json.rows journals")
    parser.add_argument("--references", type=Path, help="Cross-check published read-ahead controls")
    args = parser.parse_args()
    if args.references:
        from references import verify
        verify(args.references)
    folder = args.replay or HERE
    blobs, pairs = generate(folder, archived=not args.replay, journals=bool(args.replay))
    outputs = ("pairs.csv", "findings.md", "SHA256SUMS")
    if args.replay:
        need(not any((folder/f).exists() for f in outputs), "Choose a fresh report folder")
        for f in outputs:
            with (folder/f).open("xb") as stream:
                stream.write(blobs[f])
    else:
        for f in outputs:
            need((folder/f).read_bytes() == blobs[f], "Archived derivative mismatch in "+f)
    print(f"Validated 54 launches, 108 matching responses and {len(pairs)} comparisons.")


if __name__ == "__main__":
    main()
