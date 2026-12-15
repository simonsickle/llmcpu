"""Derive all tables from validated report bytes. Timings use the raw integer samples."""
import csv
import io
import json
from statistics import median

from evidence import LABELS, OBSERVED, SQUARE, W, decode, filename, need


def totals(records):
    n = len(records)
    k = sum(r["timed"] > 0 for r in records)
    checked = sum(r["checked"] for r in records)
    timed = sum(r["timed"] for r in records)
    # The probe-only case has no sweep. Each timed case has 6 x 6 sample blocks.
    graphs = 24*n + (12 + 36*6)*k
    if n == len(LABELS):
        need((k, graphs, checked, timed) == (16, 4056, 6519398400, 3702620160), "Whole-study counts")
    return dict(probe_processes=n, sweep_processes=k, probe_graphs=24*n, sweep_audit_graphs=12*k,
                warmup_graphs=72*k, timed_graphs=144*k, total_graphs=graphs,
                checked_fp32=checked, timed_fp32=timed,
                counted_panel_preparations=sum(r["probe_preparations"] for r in records),
                counted_probe_schedule_calls=24*n*216)


def pooled(records):
    groups = {"Single input": [], "Synthetic pairs": [], "Paired singleton masks": []}
    for rec in records:
        k = rec["label"]
        if rec["timed"]:
            groups["Paired singleton masks" if k in OBSERVED else "Single input" if k == "single"
                   else "Synthetic pairs"].append(rec)
    out = []
    for group, cases in groups.items():
        if not cases:
            continue
        for ref in (0, 64):
            for w in W:
                if w == ref:
                    continue
                first, second = [], []
                for case in cases:
                    result = change(case, ref, w)
                    for seq, r in zip(SQUARE, result["ratios"], strict=True):
                        (first if seq.index(ref) < seq.index(w) else second).append(r)
                all_ratios = first + second
                need(len(first) == len(second) == 3*len(cases), "Unbalanced group")
                out.append(dict(group=group, reference=ref, width=w, pairs=len(all_ratios),
                                median=median(all_ratios), wins=sum(r>1 for r in all_ratios),
                                reference_first=median(first), width_first=median(second)))
    return out


def change(case, ref, w):
    item, = [c for c in case["changes"] if c["width"] == w and c["reference"] == ref]
    return item


def csv_text(rows):
    handle = io.StringIO(newline="")
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerows(rows)
    return handle.getvalue()


def breakdown(records):
    lines = [["case","reference","width","reference_first","width_first","all_six","wins","median_saved_ms",
              *("round_"+str(i) for i in range(1, 7))]]
    for case in records:
        for item in case["changes"]:
            lines.append([case["label"], item["reference"], item["width"], item["control_first"],
                          item["width_first"], item["paired"], item["wins"], item["saved_ms"], *item["ratios"]])
    return csv_text(lines)


def samples(records, raw):
    lines = [["case","round","position","width","one_input_panels","two_input_panels",
              "ns_1","ns_2","ns_3","ns_4","median_ns"]]
    for case in records:
        if not case["timed"]:
            continue
        label = case["label"]
        rows = decode(raw[label])["sweep"]["rows"][2:]
        for i, row in enumerate(rows):
            w = row["width"]
            lines.append([label, row["round"], i%6+1, w, *case["panels"][w], *row["ns"], median(row["ns"])])
    return csv_text(lines)


def table(headers, rows):
    lines = [headers, ["---"]+["---:"]*(len(headers)-1), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def factor(x):
    return f"{x:.3f}×"


def markdown(info):
    t, records = info["totals"], info["cases"]
    cases = [r for r in records if r["timed"]]
    count = len(records)
    labels = {r["label"]: f"[{r['label']}](raw/{filename(r['label'])})" for r in records}
    top = ["# MXFP4 graph measurements", ""]
    if info["missing"]:
        top += [f"**Partial archive.** {count} of {len(LABELS)} reports passed. "
                "Missing cases include " + ", ".join(f"`{s}`" for s in info["missing"]) + ".", ""]
    else:
        top += [f"All **{count} reports** passed. One is a separate untimed probe.", ""]
    top += [f"The workers checked **{t['checked_fp32']:,} FP32 values** across {t['total_graphs']:,} graph "
            f"executions. The {t['timed_graphs']:,} timed graphs account for {t['timed_fp32']:,} of those values. "
            "Checks repeat the same two activation sets. Each comparison is bitwise against GGML’s row dot.",
            "", "These times cover synthetic expert projection graphs. Observed cases combine two singleton "
            "expert masks. Ordered verification matched singleton expert counts. Ordinary grouping changed some selections. "
            "See the [method and limitations](README.md) before interpreting ratios.",
            "", "## Coverage", "",
            table(["Probe graphs","Sweep checks","Warm-ups","Timed graphs","Probe schedule calls","Probe panel prepares"],
                  [[f"{t[k]:,}" for k in ("probe_graphs","sweep_audit_graphs","warmup_graphs","timed_graphs",
                                         "counted_probe_schedule_calls","counted_panel_preparations")]]),
            "", "Shared counts expert IDs selected by both inputs, summed across 24 layers. "
            "The histogram counts layers with 0, 1, 2, 3 or 4 shared experts. MiB measures initialized matrix "
            "payload. The two panel columns count preparations per graph in the separate probe process.",
            "", table(["Case","Shared","Layer histogram","MiB","Default panels","64 panels","FP32 checks"],
               [[labels[r["label"]], r["shape"]["shared"] if r["shape"]["inputs"] == 2 else "—",
                 "/".join(map(str,r["histogram"])) if r["shape"]["inputs"] == 2 else "—",
                 f"{r['shape']['distinct_bytes']/2**20:.2f}", f"{sum(r['panels'][0]):,}",
                 f"{sum(r['panels'][64]):,}", f"{r['checked']:,}"] for r in records])]
    if not cases:
        return "\n".join(top+["", "No timed cases in this archive.", ""])
    trio = [r for r in records if r["label"] in ("pair3","pair3-last","pair3-rotate")]
    if len(trio) == 3:
        primary = [x for case in trio for x in change(case,0,64)["ratios"]]
        top += ["", "## Holding expert overlap fixed", "",
                "In each of the three pair3 cases, the two inputs share three of four experts in every layer. "
                "The shared IDs appear first, last or in rotating positions. The preparation count for "
                "each width stays fixed. Across these three sweeps, explicit 64 was faster than the default "
                f"in **{sum(x>1 for x in primary)}/18 rounds**, with a median ratio of **{factor(median(primary))}**. "
                "Compare larger widths with explicit 64 to keep the queue implementation fixed.", "",
                table(["Width vs 64","First","Last","Rotate"],
                      [[w, *[factor(change(r,64,w)["paired"]) for r in trio]] for w in W[2:]]),
                "", "Placement changes which ranks see the generated matrices. These cases do not isolate "
                "an ordering cost from the resulting memory access pattern."]
    top += ["", "## Graph time in milliseconds", "",
            "The median of four timed executions gives each width’s time in a round. "
            "Each cell below is the median of those six round times. "
            "[All four samples](samples.csv) are retained for every position.", "",
            table(["Case", "0 default", *W[1:]], [[labels[r["label"]], *[f"{r['graph_ms'][w]:.3f}" for w in W]]
                                                for r in cases])]
    for ref in (0, 64):
        targets = [w for w in W if w != ref]
        name = "the default queue" if ref == 0 else "the global queue at 64 rows"
        lines = []
        for r in cases:
            vals = [change(r,ref,w) for w in targets]
            lines.append([labels[r["label"]], *[f"{factor(v['paired'])} ({v['wins']}/6)" for v in vals]])
        top += ["", "## Compared with " + name, "",
                "Median of reference time divided by candidate time within each round. "
                "Above 1× favors the column. Parentheses count faster rounds.", "",
                table(["Case", *("0 default" if w == 0 else w for w in targets)], lines)]
    top += ["", "## Width order within a sweep", "",
            "Each comparison has three rounds with the reference earlier and three with the candidate earlier. "
            "These medians pool round ratios within the indicated group. A sweep runs all widths in a single process. "
            "The [case-level order splits](comparisons.csv) include six ratios and signed milliseconds saved for "
            "every width against both references. Inputs and masks repeat, so these rounds are correlated. "
            "Each timed report contributes six rounds, including each placement of the three-expert overlap.", "",
            table(["Group","Reference","Candidate","Median","Wins","Reference earlier","Candidate earlier"],
                  [[r["group"], r["reference"], r["width"], factor(r["median"]), f"{r['wins']}/{r['pairs']}",
                    factor(r["reference_first"]),factor(r["width_first"])] for r in info["pooled"]]), "",
            "The [machine-readable results](summary.json) retain each layer’s expert multiplicities and every "
            "comparison at full precision. The [checksums](SHA256SUMS) cover the inputs, reports and tables.", ""]
    return "\n".join(top)


def render(records, raw, route_sha):
    ids = [r["label"] for r in records]
    need(ids == [name for name in LABELS if name in raw], "Record set or presentation order")
    info = dict(format=1, route_sha256=route_sha, missing=[k for k in LABELS if k not in ids],
                totals=totals(records), pooled=pooled(records), cases=records)
    files = {"summary.json": json.dumps(info, indent=2, allow_nan=False)+"\n",
             "findings.md": markdown(info), "comparisons.csv": breakdown(records), "samples.csv": samples(records,raw)}
    return {name: text.encode("utf-8") for name,text in files.items()}
