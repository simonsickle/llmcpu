"""Read the saved singleton proof and timings. Verify all inputs, summaries, orders and transcripts."""
from pathlib import Path
import json

import single as s

D = Path(__file__).resolve().parent
RAW = D / "raw"
INPUTS = ("build.sh", "archives.sha256", "sources.sha256", "replay.cpp", "run.py",
          "single.py", "test_single.py", "archive.py", "test_archive.py", "fresh.py")
RECEIPTS = ("raw/build.sha256", "raw/original.sh")
RECORDS = tuple(f"raw/decode61-{k}.{ext}" for k in ("proof","time") for ext in ("json","txt"))


def transcript(doc, summary, ref):
    kind = doc["phase"]
    lines = [f"Verified model, fixed history and {kind} {doc['executables'][kind]}",
             f"PASS per arm {s.VECTORS} singleton FP32 values plus first vector {ref['single']['runs']['upstream']['scores_sha256']}",
             json.dumps(summary, allow_nan=False, indent=2)]
    return ("\n".join(lines)+"\n").encode()


def compare(doc, summary, ref, link, lines):
    expected = {**s.archives(), **doc["executables"],
                **{key:doc["policy"]["sources"][key] for key in ("build.sh","replay.cpp")}}
    s.same(s.receipt(link), expected, "Wrong link evidence")
    s.require(transcript(doc,summary,ref)==lines,"Saved launch transcript differs")


def read():
    ref = s.reference()
    link = (RAW/"build.sha256").read_bytes()
    proof = (RAW/"decode61-proof.json").read_bytes()
    timed = (RAW/"decode61-time.json").read_bytes()
    a,b = s.load(proof),s.load(timed)
    s.require(a["phase"]=="proof" and b["phase"]=="time","Wrong evidence roles")
    for doc,raw in ((a,None),(b,proof)):
        summary = s.validate(doc,ref,raw)
        compare(doc,summary,ref,link,(RAW/("decode61-"+doc["phase"]+".txt")).read_bytes())
    return a,b,summary


def ms(ns):
    return f"{ns/1e6:.3f}"


def table(a,b,summary):
    observed = [t["observed_strips"] for t in a["trials"]]
    scores = a["trials"][0]["scores_sha256"]
    rows = {(r["round"],r["strip"]):r for r in b["trials"] if r["round"]>=0}
    lines = [
        "# Singleton MXFP4 work distribution",
        "",
        f"The median paired ratio was **{summary['paired_median']:.4f}×** with the 480-row schedule faster in "
        f"**{summary['wins']} of 8 pairs**. The median absolute deviation of the ratios was "
        f"{summary['mad']:.4f}. Ratios divide default time by candidate time in the same round.",
        "",
        f"With the default first, the median ratio was {summary['default_first']:.4f}×. "
        f"With the candidate first it was {summary['candidate_first']:.4f}×. "
        "Each order appears four times. No round was discarded.",
        "",
        "| Scheduler | Observed work items in proof | Median ms/ID | Median IDs/s | CPU ms/64 IDs | Prefix ms | Gap ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i,mode in enumerate(("0","480")):
        v = summary[mode]
        label = ("Default","480 rows")[i]
        lines.append(f"| {label} | {observed[i]:,} | {v['median_ms_per_step']:.3f} | "
                     f"{v['median_tokens_s']:.3f} | {v['median_cpu_ms']:.2f} | "
                     f"{v['median_prefill_ms']:.2f} | {v['median_gap_ms']:.2f} |")
    lines.extend([
        "",
        "Rates and durations are medians of eight passes per scheduler. Each pass feeds 64 known IDs one at a time. "
        "The clock covers synchronized model calls. The prefix and inter-call gaps are shown separately.",
        "",
        "| Scheduler | Measured calls | Mean ms | p95 ms | CPU time / (3 × wall) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for label,mode in (("Default",0),("480 rows",480)):
        calls = [sample for i in range(8) for sample in rows[i,mode]["samples"]]
        values = sorted(w for w,_,_ in calls)
        rank = (95*len(values)+99)//100
        occupied = sum(c for _,c,_ in calls)/(3*sum(values))
        lines.append(f"| {label} | {len(values)} | {ms(sum(values)/len(values))} | "
                     f"{ms(values[rank-1])} | {occupied:.2%} |")
    lines.extend([
        "",
        "These figures pool measured calls within each arm. The 95th percentile uses the nearest rank. "
        "CPU time can include active waiting. The pooled mean gives long calls more influence than the median "
        "of paired pass ratios.",
        "",
        "| Round | First | Default ms | 480 rows ms | Ratio | Major faults A/B | Involuntary switches A/B |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for i,order in enumerate(s.ROUNDS):
        d,c = rows[i,0],rows[i,480]
        counts = [sums(x["samples"]) for x in (d,c)]
        lines.append(f"| {i+1} | {'480 rows' if order[0] else 'Default'} | {ms(d['wall_ns'])} | {ms(c['wall_ns'])} | "
                     f"{d['wall_ns']/c['wall_ns']:.4f}× | {counts[0][1]}/{counts[1][1]} | "
                     f"{counts[0][5]}/{counts[1][5]} |")
    lines.extend([
        "",
        "A is the default per-expert queue and B is the shared 480-row queue. Linux process counters cover the "
        "same model intervals. Setup, warm-up, score hashing and other work appear separately in the "
        "[timing transcript](raw/decode61-time.txt).",
        "",
        "## Numerical checks",
        "",
        f"Both proof arms, both timing warm-ups and all 16 measured passes reproduced the final prompt vector "
        f"and all {s.VECTORS:,} continuation FP32 values per pass. Each continuation contained 64 vectors of "
        f"201,088 logits. They share SHA-256 `{scores}`.",
        "",
        f"The separate row observer verified {observed[0]:,} real work items on the default scheduler and "
        f"{observed[1]:,} on the shared queue. Each arm visited 18,432 selected expert projections. "
        "The timing executable checked all dispatch counts while leaving the per-item observer unlinked.",
    ])
    return "\n".join(lines)+"\n"


def sums(samples):
    return [sum(items) for items in zip(*(x[2] for x in samples),strict=True)]


def summaries():
    a,b,stats = read()
    result = dict(policy=a["policy"],executables=a["executables"],host=a["host"],
                  inputs={p:s.digest((D/p).read_bytes()) for p in INPUTS+RECEIPTS+RECORDS},
                  proof=s.digest((RAW/"decode61-proof.json").read_bytes()),
                  time=s.digest((RAW/"decode61-time.json").read_bytes()),
                  continuation_sha256=a["trials"][0]["scores_sha256"],results=stats)
    return {"manifest.json":(json.dumps(result, indent=2,allow_nan=False)+"\n").encode(),
            "measurements.md":table(a,b,stats).encode()}


def checksums():
    files = INPUTS + RECEIPTS + RECORDS + ("manifest.json","measurements.md","README.md")
    return "".join(f"{s.digest((D/p).read_bytes())}  {p}\n" for p in sorted(files)).encode()


def main():
    for k,v in summaries().items():
        s.require((D/k).read_bytes()==v,"Changed derived file "+k)
    s.require((D/"SHA256SUMS").read_bytes()==checksums(),"Changed archive digests")
    print("Verified both binaries, 20 passes, singleton scores, row coverage, paired orders, clocks and receipts.")


if __name__=="__main__":
    main()
