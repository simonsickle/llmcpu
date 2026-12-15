"""Build all release tables directly from already validated queue reports."""
import json
from statistics import median

from guard import PILOT,SLOTS,digest,require
from bundle import ALIASES,SCORES,TIMES,name,split,proof_id


def archived_pilot(key,tag):
    # Compare the candidate solo output to the independently archived
    # historical control. There is no old AVX2 Qwen width sweep.
    f=PILOT/"raw-map.json"
    data=f.read_bytes()
    require(digest(data)=="2274376cf1a00b75ee245cd27f721055646137f80d9f9c9977fab05240abe295",
            "Historical pilot map changed")
    width=key.startswith("widths")
    avx2=key.endswith("avx2")
    if width and avx2 and tag=="q3":
        return None
    path="raw/slots8-"+("avx2-" if avx2 else "")+("widths-" if width else "")+tag+".json"
    receipt=next(r for r in json.loads(data)["reports"] if r["file"]==path)
    raw=(PILOT/path).read_bytes()
    require(digest(raw)==receipt["sha256"],"Changed historical pilot "+path)
    doc=json.loads(raw)
    require(doc["model"]==ALIASES[tag] and doc["forced_avx2"]==avx2 and doc["weights"]=="repack",
            "Wrong historical control")
    return doc["rounds"][0]["solo"]["rows"]


def compare(a,b):
    def keyed(rows):
        return {r["case"]:r for r in rows}
    left,right=keyed(a),keyed(b)
    common=left.keys()&right.keys()
    require(common and len(common)==min(len(a),len(b)),"No full overlap")
    streams=aligned=equal=0
    for key in common:
        x,y=left[key],right[key]
        require(x["input_sha256"]==y["input_sha256"] and x["output_n"]==y["output_n"],
                "Comparison prompt or budget changed")
        same=x["output_sha256"]==y["output_sha256"]
        streams+=same
        # The historical pilot stores an ID digest per request. Count the
        # first row alone when its subsequent input history cannot be shown.
        n=x["output_n"] if same else 1
        aligned+=n
        equal+=sum(u==v for u,v in zip(x["scores_sha256"][:n],y["scores_sha256"][:n],strict=True))
    return f"{streams}/{len(common)}",f"{equal}/{aligned}"


def order_splits(groups,control):
    front,back=[],[]
    for g in groups:
        ratio=g[control]["wall_s"]/g["pool8"]["wall_s"]
        order=list(g)
        (front if order.index(control)<order.index("pool8") else back).append(ratio)
    def point(values):
        return f"{median(values):.4f}× ({len(values)})" if values else "—"
    return point(front),point(back)


def lab(key):
    case=key.removesuffix("avx2")
    return {"queue":"Queue","widths":"Widths","natural":"Natural stops"}[case]+(" AVX2" if key.endswith("avx2") else "")


def link(stem):
    key,_=split(stem)
    return f"[{lab(key)}](raw/{stem}.json.gz)"


def report(docs):
    positions={key:sum(d["summary"]["ids_per_arm"] for d in docs.values()
                       if d["kind"]=="scores" and d["model"]==model) for key,model in ALIASES.items()}
    scores=sum(d["summary"]["fp32_per_arm"] for d in docs.values() if d["kind"]=="scores")
    lines=["# Eight-slot candidate measurements","",
           f"The two parallel policies each matched the single-slot reference across {sum(positions.values()):,} "
           f"output positions and {scores:,} FP32 scores. These counts include repeated workloads. "
           "The [protocol](README.md) explains all three policies. "
           "The tables exclude the warm-up and reset requests.","",
           "## Score checks","",
           "Calls include the separate prefill for each prompt. Widths refer to the number of simultaneous "
           "output rows in one call. A prompt contributes one row. Each FP32 count covers a complete "
           "vocabulary vector for every sampled ID in one arm. The same positions are checked against "
           "the single-slot reference in both parallel arms.","",
           "| Model | Workload | Requests | Prompt IDs | Output IDs | Scores per arm | Calls 1 / 4 / 8 | Active refills 4 / 8 | Widths at 8 | EOS |",
           "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |"]
    pairs=[]
    for tag,model in ALIASES.items():
        for key in SCORES:
            stem=name(key,tag)
            if stem not in docs:
                continue
            d=docs[stem]
            g=d["rounds"][0]
            s=d["summary"]
            pilot=None if key=="natural" else archived_pilot(key,tag)
            if pilot:
                pairs.append((model,lab(key),"Historical solo",*compare(g["solo"]["rows"],pilot)))
            if key.endswith("avx2"):
                prior=name(key.removesuffix("avx2"),tag)
                if prior in docs:
                    pairs.append((model,lab(key),"Automatic solo",*compare(g["solo"]["rows"],
                                  docs[prior]["rounds"][0]["solo"]["rows"])))
            calls=" / ".join(str(s["calls"][k]) for k in SLOTS)
            refills=" / ".join(str(s["active_refills"][k]) for k in ("exact","pool8"))
            widths=", ".join(str(w) for w in s["widths"])
            lines.append(f"| {model} | {link(stem)} | {len(g['solo']['rows'])} | {g['solo']['prompt_ids']:,} "
                         f"| {s['ids_per_arm']:,} | {s['fp32_per_arm']:,} | {calls} | {refills} "
                         f"| {widths} | {s['natural_eos']} |")
    lines+=["","The fixed queue and widths diagnostic suppress EOS. Their first 16 prompts and IDs overlap. "
            "Active refills count prompt starts in a previously used slot while a different slot is still live.","",
            "## Separate reference comparisons","",
            "The [historical control](../README.md) comes from an earlier binary. Automatic and AVX2 "
            "refer to dispatch on the same host. Each fraction counts identical complete ID streams or "
            "identical pre-sampling score vectors divided by the number compared. If delivery differs "
            "and only a stream digest is available, just the first score vector has verified shared history.","",
            "| Model | Current solo | Comparison | ID streams | FP32 rows |",
            "| --- | --- | --- | ---: | ---: |"]
    lines.extend("| "+" | ".join(items)+" |" for items in pairs)
    if any(d["kind"]=="cli" for d in docs.values()):
        lines+=["","## Whole-command checks","",
                "| Model | Requests per command | Generated IDs | Natural EOS | Commands yielding identical output bytes |",
                "| --- | ---: | ---: | ---: | ---: |"]
    for tag,model in ALIASES.items():
        stem=name("cli",tag)
        if stem in docs:
            s=docs[stem]["summary"]
            lines.append(f"| [{model}](raw/{stem}.json.gz) | {s['requests']} | {s['tokens']} "
                         f"| {s['eos']} | {s['launches']} |")
    for tag,model in ALIASES.items():
        for key in TIMES:
            stem=name(key,tag)
            if stem not in docs:
                continue
            d=docs[stem]
            groups=d["rounds"]
            s=d["summary"]
            lines+=["",f"## {model} · {len(groups)} rotations","",
                    f"[Timing data](raw/{stem}.json.gz) · [Score proof](raw/{proof_id(stem)}.json.gz) · "
                    f"[Original console](raw/{stem}.log.gz)","",
                    "Queue time and throughput use separate medians across launches. First ID and request "
                    "latency start at HTTP submission. The 95th percentile of finish time starts at the common "
                    "queue release. Request-level statistics pool all launches of the policy.","",
                    "| Slots | Queue ms | IDs/s | Calls | Live refills | First ID ms | Request ms | P95 finish ms |",
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for arm,n in SLOTS.items():
                v=s[arm]
                lines.append(f"| {n} | {1000*v['wall_s']:.2f} | {v['ids_s']:.2f} | {v['calls']:g} "
                             f"| {v['refills']:g} | {1000*v['ttft_s']['median']:.2f} "
                             f"| {1000*v['latency_s']['median']:.2f} | {1000*v['completed_s']['p95']:.2f} |")
            lines+=["",f"An eight-row graph was observed in {s['pool8']['eight_marker_runs']} of "
                    f"{len(groups)} eight-slot launches. Each ratio divides the control queue time by "
                    "the matching eight-slot time. The two order columns show median ratios and pair counts.","",
                    "| Control slots | Median paired ratio | Eight-slot wins | Control earlier | Eight earlier |",
                    "| ---: | ---: | ---: | ---: | ---: |"]
            for arm in ("solo","exact"):
                v=s["pool8"]["vs_"+arm]
                first,last=order_splits(groups,arm)
                lines.append(f"| {SLOTS[arm]} | {v['median']:.4f}× | {v['wins']}/{len(groups)} | {first} | {last} |")
            lines+=["","| Rotation | Launch order | 1 slot ms | 4 slots ms | 8 slots ms | 1 vs 8 | 4 vs 8 |",
                    "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
            for i,g in enumerate(groups,1):
                seq=" → ".join(str(SLOTS[a]) for a in g)
                one,four,eight=(g[a]["wall_s"]*1000 for a in SLOTS)
                lines.append(f"| {i} | {seq} | {one:.2f} | {four:.2f} | {eight:.2f} "
                             f"| {one/eight:.4f}× | {four/eight:.4f}× |")
    return "\n".join(lines)+"\n"
