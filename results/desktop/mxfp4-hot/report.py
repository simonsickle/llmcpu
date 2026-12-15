"""Derive synthetic and full-model tables for the bounded MXFP4 cache."""
import admission
import audit


def synthetic(docs):
    out = ["## Synthetic expert graphs", "",
           "A ratio above one favors caching. Each row summarizes four fresh processes. "
           "Coverage refers to the fraction of selections retaining a cached ID after step eight. "
           "Total includes binding and conversion. Later covers steps 9–32 alone.", "",
           "| Cohort | Coverage | First 8 | Total (wins) | Raw starts | Cache starts | Later (wins) | Step 4 excess ms | Sustained recovery |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    runs = 0
    for case in ("best","drift"):
        if case not in docs:
            continue
        doc = docs[case]
        runs += len(doc["trials"])
        for k in doc["modes"]:
            v = doc["summary"][str(k)]
            recovery = ", ".join("—" if step is None else str(step) for step in v["sustained_by_step"])
            out.append(f"| [{case}](raw/mxhot53-{case}.json) | {25*k}% | {v['first8']:.4f}× "
                       f"| {v['total']:.4f}× ({v['total_wins']}/4) | {v['total_raw_first']:.4f}× "
                       f"| {v['total_cache_first']:.4f}× | {v['steady']:.4f}× ({v['steady_wins']}/4) "
                       f"| {v['admission_ms']:+.2f} | {recovery} |")
    out.extend(["", "The starting arm alternates within each process. The two start columns separate "
                "total ratios by the arm that ran first at step one. Step 4 excess is cached minus raw "
                "time on the first conversion step. A dash means cumulative recovery through step 32 "
                "was never sustained.", "",
                f"{runs} processes checked {runs*32:,} timed graph pairs and {runs} warm-up pairs, "
                f"comparing {runs*33*829440:,} FP32 values and making {runs*33*864:,} "
                "additional checks against the row dot product."])
    return out


def coverage(key, trace):
    seen, slots, built, reused, busy = trace["counts"]
    used = reused//45
    return (f"| [{key}](raw/mxhot53-{key}.json) | {seen:,} | {slots} | {built:,} | {reused:,} "
            f"| {busy:,} | {used:,} / {4*seen:,} | {used/(4*seen):.2%} |")


def model(docs):
    out = ["## GPT-OSS 20B checks", ""]
    checks = [k for k in ("step","full","history") if k in docs]
    if not checks:
        return out+["This archive has no original GGUF results yet."]
    out.extend(["Each of the independent b13171, accelerated mapped and cache-enabled arms matched "
                "on input IDs, winners, SHA-256 digests of every FP32 score row and the complete "
                "score stream. Each output position has 201,088 scores.", "",
                "| Workload | Scored positions | FP32 values per arm | Score SHA-256 prefix |",
                "| --- | ---: | ---: | --- |"])
    for case in checks:
        s=docs[case]["runs"]["upstream"]["scores"]
        out.append(f"| [{case}](raw/mxhot53-{case}.json) | {s['positions']} "
                   f"| {s['logits']:,} | {s['logits_sha256'][:16]} |")
    out.extend(["", "Counters cover only eligible singleton projections in the instrumented candidate. "
                "Forty-five 64-row strips make one matrix. The final two columns count subsequent reuses "
                "among all four selected matrix visits per observation. First conversions are excluded "
                "from the numerator.", "",
                "| Workload | Observations | Admitted | Built strips | Reused strips | Busy | Visits reused | Fraction |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for case in checks:
        out.append(coverage(case,docs[case]["runs"]["candidate"]["trace"]))
    if "time" in docs:
        out.append(coverage("time",docs["time"]["diagnostic"]["trace"]))
        out.extend(["","The time row uses the separate one-request diagnostic server. "
                    "The measured launches had diagnostic counters disabled."])
    return out


def service(docs):
    if "time" not in docs:
        return []
    summary = docs["time"]["summary"]
    status = ("History verification confirmed 127 post-prefill score vectors and identical cache counts."
              if "history" in docs else "Full post-prefill score replay remains unverified.")
    out = ["## Greedy service", "",
           "Four alternating process pairs each returned two identical 128-ID replies from 32 input IDs. "
           "Every delivered token and text digest matched the independent diagnostic launch. "+status, "",
           "Times are separate medians. Ratios are medians of within-round comparisons. "
           "The two right columns split paired ratios by starting arm.", "",
           "| Phase | Mapped s | Cache s | Ratio (wins) | Mapped first | Cache first |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key,name in (("setup_s","Setup"),("launch_ttft_s","Launch through first token"),
                     ("launch_first_s","Launch through first reply"),("first_wall_s","First request"),
                     ("first_tail_s","First request after first token"),("warm_ttft_s","Warm first token"),
                     ("warm_tail_s","Warm after first token"),("warm_wall_s","Warm request"),
                     ("process_s","Both replies and shutdown")):
        s=summary[key]
        out.append(f"| {name} | {s['mapped']:.3f} | {s['candidate']:.3f} | "
                   f"{s['paired']:.4f}× ({s['wins']}/4) | {s['mapped_first']:.4f}× | {s['candidate_first']:.4f}× |")
    out.extend(["", "All sizes below are process medians in MiB. Reads and faults cover only "
                "the warm request. RSS is for the server process and includes mapped pages.", "",
                "| Arm | Ready anonymous | After first anonymous | Final anonymous | Peak RSS | Warm reads | Major faults | Minor faults |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for arm in audit.COMPARE:
        s = {k:x["median"] for k,x in summary[arm].items()}
        out.append(f"| {arm} | {s['ready_anon_mib']:.1f} | {s['after_first_anon_mib']:.1f} "
                   f"| {s['final_anon_mib']:.1f} | {s['peak_mib']:.1f} | {s['warm_read_bytes']/2**20:.1f} "
                   f"| {s['warm_major_faults']:,.1f} | {s['warm_minor_faults']:,.1f} |")
    return out


def render(docs, groups):
    out = ["# Hot MXFP4 expert measurements", "",
           "The [protocol](README.md) separates graph dispatch checks, synthetic timing, "
           "a counterfactual based on recorded routes and full-model runs.", "",
           f"The [native tests](native.log) checked {sum(g['values'] for g in groups):,} FP32 values "
           f"across {sum(g['graphs'] for g in groups)} graphs and two contention tests.", "",
           *synthetic(docs), "",
           "## Estimated reuse on a different prompt", "",
           "The [database trace](../mxfp4-tickets/routes/database.json) supplies 64 fixed singleton "
           "inputs after a 32-token prefill. The last prefill layer also contributes one singleton. "
           "The [simulation](admission.py) applies the admission rule to 18,444 selected matrix visits. "
           "It assumes every eligible conversion succeeds, with no contention. These are theoretical "
           "opportunities. No cache, timing or file residency was observed in this calculation.", "",
           *admission.table(), "",
           "The upper bound chooses permanent slots with advance knowledge of the entire trace and "
           "builds each matrix on its first use. Newly built matrices begin contributing reuses at "
           "their next selection. This bound applies only to permanent slots on this history.", "",
           *model(docs)]
    more=service(docs)
    if more:
        out.extend(["",*more])
    return ("\n".join(out)+"\n").encode()
