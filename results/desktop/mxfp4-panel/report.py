"""Reconstruct the activation-panel report from recorded measurements."""
import argparse

import verify
from verify import HERE, NAMES, digest, require

SOURCES = (
    "audit.py", "build.json", "build.sh", "candidate.patch", "check.cpp", "fixtures.py", "flow.cpp",
    "flow.py", "journal.py", "native.sh", "native.txt", "protocol.md", "report.py", "run.py",
    "test_report.py", "test_runner.py", "verify.py", "rejected/fixtures.py.txt",
    "rejected/test_runner.py.txt", "rejected/traceback.txt",
)


def link(job):
    return f"[{job}](raw/{NAMES[job]})"


def synthetic(doc,meta):
    trials=verify.check_flow(doc,meta)
    s=doc["summary"]
    pairs=doc["steps"]*doc["rounds"]
    lines=[
        "## Synthetic expert traffic","",
        f"The {link('flow')} run used {len(trials)} fresh processes and {pairs} paired graph passes. "
        f"The panel path won {s['positive_pairs']} pairs and {s['positive_launches']} process medians. "
        f"The median paired ratio was **{s['ratio']:.4f}×** with a median absolute deviation of "
        f"{s['mad']:.4f}. Dividing total durations within each process and taking the median gave "
        f"**{s['aggregate']:.4f}×**.","",
        "Each pass used 72 GGML expert projections and touched 1,269,043,200 distinct weight bytes. "
        "Both arms shared the same mapped weights, activations and three-worker pool. Every pair compared "
        "829,440 FP32 values and sampled 864 independent GGML row dots. Each process alternated which arm ran first. "
        "The starting arm reversed between processes.","",
        "| Process | Baseline ms | Reuse ms | Paired ratio | Baseline first | Reuse first | Faster pairs |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for i,t in enumerate(trials,1):
        lines.append(f"| {i} | {t['mapped_ms']:.3f} | {t['panel_ms']:.3f} | {t['ratio']:.4f}× | "
                     f"{t['mapped_first']:.4f}× | {t['panel_first']:.4f}× | {t['wins']}/{doc['steps']} |")
    lines.extend(["", "Durations are per-process medians. Ratios divide baseline time by time with reuse for each "
                  "matched pair before taking medians. Values above one favor reuse. The test excludes model loading, "
                  "attention, dense projections, sampling and streaming.",""])
    return lines


def scores(docs):
    m=docs["step" if "step" in docs else "full"]["meta"]
    host=m["host"]
    memory=host["memory_max"]
    capacity=f" The memory limit was {int(memory)/2**30:g} GiB." if str(memory).isdigit() else ""
    lines=["## GPT-OSS 20B score checks","",
           f"The Linux VM reported {host['cpu']} and used three workers on CPUs "
           f"{', '.join(map(str,m['cpus']))} with zero GPU layers.{capacity} "
           "Both accelerated arms used the same patched build and mapped GGUF. Only the candidate enabled panel reuse.","",
           "The independent b13171 CPU build, accelerated mapped control and panel candidate agreed on "
           "every input ID, top choice, per-position FP32 row hash and complete score-stream hash. Each "
           "row contains 201,088 vocabulary scores. The [protocol](protocol.md) explains the separate workloads.","",
           "| Workload | Positions | FP32 values per arm | Shared inputs | Four-slot inputs |",
           "|---|---:|---:|---:|---:|"]
    for job in ("step","full","history"):
        if job not in docs:
            continue
        run=docs[job]["runs"]["candidate"]
        counts=run["trace"]["counts"]
        s=run["scores"]
        lines.append(f"| {link(job)} | {s['positions']:,} | {s['logits']:,} | {counts[0]:,} | {counts[1]:,} |")
    lines.extend(["","The last two columns count successful preparations traced by worker zero. Only singleton "
                  "projections qualify. The full-score schedule contains one singleton chunk. When a prompt requests "
                  "only the last output, b13171 crops the final feed-forward layer to one column. Subsequent single-token "
                  "steps each have 24 eligible layers.",""])
    if "history" in docs:
        lines.extend(["History replay uses the prompt and the first 31 delivered IDs. All three checkers selected the "
                      "recorded IDs 2 through 32. The first ID comes from the prompt and is compared by delivery. "
                      "The 31 recorded post-prompt vocabulary rows cover the remaining choices.",""])
    return lines


def times(doc,history):
    s=doc["summary"]
    t=doc["settings"]
    rounds=t["rounds"]
    n=t["steps"]
    lines=["## Full-model latency",""]
    if not history:
        lines.extend(["The generated-history replay has not been archived. Treat the latency records as provisional.",""])
    lines.extend([
        f"The {link('time')} comparison used a fixed {t['prompt_n']}-token prompt and {n} greedy outputs. "
        f"Each of the {rounds} pairs launched fresh CPU processes in alternating order. Each process served "
        f"one initial request and {t['repeats']} repeats without prompt caching. Every visible token and text "
        "hash agreed across all launches. The untimed diagnostic enabled detailed preparation traces.","",
        "| Interval | Baseline s | Reuse s | Paired ratio | MAD | Faster pairs | Baseline first | Reuse first |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    fields=(("Health readiness","setup_s"),("Launch through first reply","launch_first_s"),
            ("Initial request","first_wall_s"),("Initial tail","first_tail_s"),
            ("Warm time to first token","warm_ttft_s"),("Warm prompt evaluation","warm_prompt_ms"),
            ("Warm tail","warm_tail_s"),("Warm request","warm_wall_s"),("Process including shutdown","process_s"))
    for label,key in fields:
        row=s[key]
        scale=.001 if key.endswith("_ms") else 1.
        lines.append(f"| {label} | {scale*row['mapped']:.3f} | {scale*row['candidate']:.3f} | "
                     f"{row['paired']:.4f}× | {row['mad']:.4f} | {row['wins']}/{rounds} | "
                     f"{row['mapped_first']:.4f}× | {row['candidate_first']:.4f}× |")
    lines.extend(["",
        "Warm durations are averaged within each process before forming pairs. The displayed arm times "
        "are separate medians. Each paired ratio is the median of baseline time divided by time with reuse. MAD "
        "is the median absolute deviation of those ratios. The tail starts at the first visible token and "
        "includes the last streaming event. Warm prompt evaluation uses the server timer and can overlap "
        "other reported intervals. The GGUF hash pass can warm file pages.","",
        "| Arm | Warm tail tokens/s | Max peak RSS MiB | Final anonymous MiB | Warm major faults | Warm read MiB |",
        "|---|---:|---:|---:|---:|---:|"])
    for key,label in (("mapped","Baseline"),("candidate","Reuse")):
        x=s[key]
        lines.append(f"| {label} | {x['post_first_ids_s']['median']:.3f} | {x['peak_mib']['maximum']:.1f} | "
                     f"{x['final_anon_mib']['median']:.1f} | {x['warm_major_faults']['median']:g} | "
                     f"{x['warm_read_bytes']['median']/2**20:.2f} |")
    lines.extend(["", f"Tail rate divides {n-1} post-first-token IDs by the mean warm tail duration within each "
                  "process. Peak RSS is the maximum across launches. Other values are medians across processes. "
                  "Read and fault totals cover the two repeats.",""])
    return lines


def render(docs,meta):
    cases=verify.native((HERE/"native.txt").read_text())
    lines=["# Reusing MXFP4 activation panels on AVX-512 CPUs","",
           "**A three-worker expert projection needed 12 panel preparations, down from 180.** "
           "The candidate keeps the mapped GGUF weights and GGML’s original queue. Each worker prepares "
           "one Q8_0 activation per eligible expert and reuses it across its 64-row tickets.",""]
    if "time" in docs and "history" in docs:
        s=docs["time"]["summary"]
        wall=s["warm_wall_s"]
        tail=s["warm_tail_s"]
        lines.extend([f"In four GPT-OSS 20B process pairs, the panel path finished the warm request faster in "
                      f"**{wall['wins']}/4** pairs. The median warm-request ratio was **{wall['paired']:.4f}×** "
                      f"and the warm-tail ratio was **{tail['paired']:.4f}×**. These results apply to one "
                      "host, prompt and worker assignment.",""])
        split=[name for name,r in (("warm request",wall),("warm tail",tail))
               if (r["mapped_first"]-1)*(r["candidate_first"]-1)<0]
        if split:
            lines.extend(["The faster arm changed with launch order for the "+" and ".join(split)+
                          ". With only two pairs per order, the comparison has limited precision.",""])
    elif "flow" in docs:
        lines.extend(["The synthetic timings were mixed. This snapshot does not establish a full-model speedup.",""])
    else:
        lines.extend(["This snapshot covers graph correctness and dispatch counts. It makes no throughput claim.",""])
    lines.extend([
        "## What changed","",
        "GGML quantizes the activation and builds the expert list before the usual barrier. Each expert "
        "has 2,880 output rows split into 45 tickets. Normally each ticket prepares a panel in an "
        "8,640-byte slot within the worker’s existing 144 KiB scratch allocation. A preparation writes "
        "6,120 bytes of codes, corrections and scales. Reuse saves those repeated writes. Both paths "
        "still read the same weights and perform the same row products.","",
        "The [experimental patch](candidate.patch) targets the GPT-OSS 20B raw MXFP4 layout. "
        "It requires `LLMCPU_STOCK=0 LLMCPU_MX_PANEL=1` with AVX-512 VNNI. "
        "The worker discards the panel at the end of each selected expert, even when the next graph "
        "reuses the same input address. Each ticket still invokes the original four-row assembly kernel 16 times. "
        "The wider prompt path, exceptional signed bytes and unsupported layouts keep the existing execution path.","",
        "## Graph checks","",
        f"The [wrapped oracle](check.cpp) compared **{sum(c['values'] for c in cases):,} FP32 values** "
        f"across **{sum(c['graphs'] for c in cases)} graphs** with GGML’s x86 row dot. "
        "Every value matched bit for bit. The [transcript](native.txt) records four preparations on one worker "
        "and twelve on three workers for both shared and four-slot input layouts. In both cases the new path "
        "handled all 180 tickets of a plain four-expert projection.","",
        "| Configuration | Graphs | FP32 values | Reused-panel tickets |",
        "|---|---:|---:|---:|"])
    for case in cases:
        lines.append(f"| {case['name']} | {case['graphs']} | {case['values']:,} | {case['tickets']:,} |")
    lines.extend(["","A zero in the final column means the new ticket function was bypassed. The recorded "
                  "assembly counts are distinct from the number of tickets that use the prepared panel. "
                  "The tests include changed input bytes at reused addresses, mixed signed-byte exceptions, padded "
                  "views, repeated and missing expert IDs, projection scales, reference mode and wider inputs.",""])
    if "flow" in docs:
        lines.extend(synthetic(docs["flow"],meta))
    if "step" in docs or "full" in docs:
        lines.extend(scores(docs))
    if "time" in docs:
        lines.extend(times(docs["time"],"history" in docs))
    lines.extend(["## Verification","",
        "The [build record](build.json) identifies the original source, patched tree, compiler, four executables "
        "and native guard. The [manifest](manifest.json) binds the results, helper sources and launch journals. "
        "The [protocol](protocol.md) explains reproduction, control settings and the [rejected initial fixture]"
        "(rejected/traceback.txt). The fixture mixed checker-only and server markers. The strict audit rejected "
        "it before model measurement. The corrected test retains that rejection as a regression case.","",
        "Run the offline checks from this directory with Python 3.11 or newer.","",
        "~~~bash","python3 -BS report.py","python3 -BS test_report.py","python3 -BS fixtures.py",
        "python3 -BS test_runner.py","~~~"])
    return ("\n".join(lines)+"\n").encode()


def package(paths,originals=False,complete=False):
    meta=verify.build()
    records,docs=verify.reports(paths,meta,originals,complete)
    text=render(docs,meta)
    index=dict(format=1,base=meta["base"],tree=meta["tree"],readme_sha256=digest(text),
               sources={name:verify.sha(HERE/name) for name in SOURCES},reports=records)
    return verify.encode(index),text


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--complete",action="store_true",help="Require all five measurements and replay")
    args=p.parse_args()
    paths={k:HERE/"raw"/n for k,n in NAMES.items() if (HERE/"raw"/n).is_file()}
    expected=set(SOURCES)|{"manifest.json","README.md"}|{"raw/"+p.name for p in paths.values()}
    actual={str(p.relative_to(HERE)) for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    require(expected==actual,"Unexpected or missing archived files")
    manifest,text=package(paths,complete=args.complete)
    require((HERE/"manifest.json").read_bytes()==manifest,"Changed source, journal or raw result")
    require((HERE/"README.md").read_bytes()==text,"Report differs from raw evidence")
    print("Verified 136 GGML graphs and",len(paths),"reports",", ".join(paths) or "(native checks only)")


if __name__=="__main__":
    main()
