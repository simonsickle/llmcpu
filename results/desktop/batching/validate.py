"""Check slot evidence or regenerate private publication tables from raw reports."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
for ancestor in HERE.parents:
    if (ancestor/"tests"/"slot_audit.py").is_file():
        sys.path.insert(0,str(ancestor/"tests"))
        break
from slot_audit import MODELS,audit,natural,require

SUITES={"pilot43":("slot43-",),"batch44":("slot44-","batch44-")}
ORDER={"short":0,"pressure":1,"boundary":2,"natural":3}
BLANK="—"


def records(suite,files):
    result=[]
    for p in sorted(files):
        prefix=next((s for s in SUITES[suite] if p.name.startswith(s)),None)
        require(prefix and re.fullmatch(r"[a-zA-Z0-9._-]+\.json",p.name),"Unexpected filename")
        raw=p.read_bytes()
        d=json.loads(raw)
        require(d["model"] in MODELS and d["weights"] in ("repack","mapped"),"Unknown model or layout")
        nat=d.get("natural",False)
        if nat:
            natural(d)
            groups=[d["runs"]]
            slots=groups[0]["exact"]["slots"]
            kind="scores"
            workload="natural"
        else:
            slots,_=audit(d)
            groups=d["rounds"]
            kind="scores" if d["logit_audit"] else "timing"
            workload=d["scenario"]
        require(workload in ORDER and "exact" in groups[0],"Missing ordered candidate")
        arms=list(groups[0])
        require(arms[0]=="solo","Expected initial solo reference")
        for n,g in enumerate(groups):
            offset=n%len(arms)
            require(list(g)==arms[offset:]+arms[:offset],"Unbalanced launch order")
            if kind=="timing":
                for arm,r in g.items():
                    for row in r["rows"]:
                        require(0<=row["queue_s"] and row["completed_s"]<=r["wall_s"]+1e-8,"Elapsed time")
                    require(math.isclose(len(r["rows"])/r["wall_s"],r["requests_s"]),"Request rate")
        if kind=="timing":
            for arm in arms:
                rows=[row for g in groups for row in g[arm]["rows"]]
                expected={"ids_s":median(g[arm]["ids_s"] for g in groups),
                          "completed_p95_s":sorted(r["completed_s"] for r in rows)[math.ceil(.95*len(rows))-1]}
                for col in ("latency_s","ttft_s","completed_s"):
                    expected[col]=median(r[col] for r in rows)
                for col,value in expected.items():
                    require(math.isclose(d["summary"][arm][col],value),"Wrong summary for "+col)
        rows=groups[0]["solo"]["rows"]
        inputs={r["case"]:(r["prompt_n"],r["input_sha256"],r.get("cap",r["output_n"])) for r in rows}
        outputs={r["case"]:(r["output_n"],r["output_sha256"]) for r in rows}
        total=sum(g["exact"]["output_ids"] for g in groups)
        info=dict(file=p.name,sha256=sha256(raw).hexdigest(),bytes=len(raw),case=p.stem[len(prefix):],
                  kind=kind,model=d["model"],weights=d["weights"],workload=workload,cpus=d["cpus"],
                  slot_ctx=d["slot_ctx"],slots=slots,forced_avx2=d.get("forced_avx2",False),
                  rounds=len(groups),arms=arms,positions=total,gguf_sha256=d["gguf_sha256"][0],
                  step_base=d.get("steps_base"),server_sha256=d["server_sha256"])
        key=(info["model"],info["weights"],workload,tuple(info["cpus"]),slots,info["slot_ctx"],
             info["forced_avx2"],info["step_base"])
        info["published_as"]="raw/"+p.name
        avx512=all(any(s.endswith(" AVX-512 VNNI") for s in g["exact"]["kernels"]) for g in groups)
        info["dispatch"]="AVX2 restricted" if info["forced_avx2"] else "AVX-512 VNNI" if avx512 else "Auto"
        if nat:
            limits={row["cap"] for row in rows if row["case"] in ("city","word","math","bool")}
            require(len(limits)==1,"Natural output limits")
            args=["tests/slot_natural.py",d["model"],"--max-steps",str(next(iter(limits)))]
        else:
            args=["tests/slot_replay.py",d["model"],"--steps",str(d["steps_base"]),"--scenario",workload,
                  "--rounds",str(len(groups)),"--controls",*arms[1:]]
            if kind=="scores": args.append("--scores")
        args+=["--slots",str(slots),"--weights",d["weights"]]
        if info["forced_avx2"]: args.append("--avx2")
        info["replay"]=["taskset","-c",",".join(map(str,d["cpus"])),"python3","-B",*args,
                        "--out","local-runs/replay-"+p.name]
        result.append(dict(meta=info,raw=raw,groups=groups,inputs=inputs,outputs=outputs,key=key))
    require(result and len({r["meta"]["server_sha256"] for r in result})==1,"Need one build per suite")
    require(len({r["meta"]["case"] for r in result})==len(result),"Duplicate report label")
    parity={}
    for rec in result:
        pair=rec["inputs"],rec["outputs"]
        require(parity.setdefault(rec["key"],pair)==pair,"Mismatched solo workload or answers across runs")
    return sorted(result,key=lambda r:(r["meta"]["kind"],r["meta"]["model"],ORDER[r["meta"]["workload"]],
                                       r["meta"]["weights"],r["meta"]["forced_avx2"],len(r["meta"]["cpus"]),
                                       r["meta"]["file"]))


def table(headers,rows):
    body=["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]+["---:"]*(len(headers)-1))+" |"]
    for row in rows:
        require(len(row)==len(headers),"Column count")
        body.append("| "+" | ".join(map(str,row))+" |")
    return "\n".join(body)


def link(rec):
    m=rec["meta"]
    return f"[{m['case']}](raw/{m['file']})"


def speed(groups,numerator,denominator):
    if numerator=="native" and any(g[numerator]["different_ids"] for g in groups):
        return "IDs differ"
    ratios=[g[numerator]["wall_s"]/g[denominator]["wall_s"] for g in groups]
    return f"{median(ratios):.3f}× ({sum(x>1 for x in ratios)}/{len(ratios)})"


def arm_stats(groups,arm):
    runs=[g[arm] for g in groups]
    rows=[r for run in runs for r in run["rows"]]
    return dict(rate=median(r["ids_s"] for r in runs),wall=median(r["wall_s"] for r in runs),
                first=median(r["ttft_s"] for r in rows),latency=median(r["latency_s"] for r in rows),
                completion=median(r["completed_s"] for r in rows),
                tail=sorted(r["completed_s"] for r in rows)[math.ceil(.95*len(rows))-1])


def compare_layouts(reports):
    layouts=defaultdict(dict)
    for r in reports:
        if r["meta"]["workload"]=="natural": continue
        key=r["key"]
        layouts[key[:1]+key[2:]][key[1]]=r
    pairs=[]
    for pair in layouts.values():
        if {"repack","mapped"}-pair.keys(): continue
        left,right=pair["repack"],pair["mapped"]
        require(left["inputs"]==right["inputs"],"Layout prompts changed")
        def by_case(r):
            return {row["case"]:row for row in r["groups"][0]["solo"]["rows"]}
        a,b=by_case(left),by_case(right)
        stream_count=sum(a[k]["output_sha256"]!=b[k]["output_sha256"] for k in a)
        rows=sum(x!=y for k in a for x,y in zip(a[k]["scores_sha256"],b[k]["scores_sha256"],strict=True))
        pairs.append([link(left),link(right),f"{stream_count}/{len(a)}",f"{rows}/{left['groups'][0]['solo']['output_ids']}"])
    return pairs

def render(suite,items):
    scores=[r for r in items if r["meta"]["kind"]=="scores"]
    times=[r for r in items if r["meta"]["kind"]=="timing"]
    label="Independent requests before the worker guard" if suite=="pilot43" else "Independent requests with the worker guard"
    build=items[0]["meta"]["server_sha256"]
    out=["# "+label+" on the pinned CPU server",
         "The reports cover the local Granite 3.0 1B A400M Q4_K_M and Qwen3 0.6B Q8_0 aliases. Each arm used one CPU server and an eight-request queue. A free slot took the next job while other users were still generating. The reference submitted requests one at a time. The ordered arm kept each prompt whole and grouped adjacent independent generation rows below position 256. Later tokens ran individually.",
         "The [report map](raw-map.json) lists file names, byte sizes, SHA-256 digests, CPUs, model identities, and replay commands. Run each command from the repository root with the corresponding server build and a fresh output path. The server SHA-256 was \x60"+build+"\x60."]
    if scores:
        candidates=[]
        native=[]
        positions=values=eos=0
        for rec in scores:
            m,groups=rec["meta"],rec["groups"]
            count=m["positions"]
            fp=count*MODELS[m["model"]][0]
            positions+=count
            values+=fp
            natural_eos=sum(g["exact"].get("eos",0) for g in groups)
            eos+=natural_eos
            calls=sum(g["exact"].get("calls",g["exact"]["views"]) for g in groups)
            grouped=sum(sum(int(i)*k for i,k in g["exact"]["group_widths"].items()) for g in groups)
            candidates.append([link(rec),len(m["cpus"]),m["slots"],m["slot_ctx"],m["weights"],
                               m["dispatch"],count,f"{fp:,}",grouped,calls])
            if "native" in groups[0]:
                stat=lambda k:sum(g["native"][k] for g in groups)
                native.append([link(rec),stat("changed_requests"),stat("different_ids"),stat("different_vectors"),
                               stat("different_vectors_same_input")])
        methods=["Each row uses the worker count shown for the entire model. Grouped IDs count positions actually processed in groups of two to four. Other calls cover whole prompts and singletons."]
        if any(r["meta"]["dispatch"]=="AVX-512 VNNI" for r in scores):
            methods.append("An AVX-512 VNNI label requires an explicit kernel trace in the ordered arm of every round. Individual operations can use narrower vectors.")
        if any(r["meta"]["forced_avx2"] for r in scores):
            methods.append("AVX2 restricted disables VNNI and AVX-512 in software and requires a positive quantized AVX2 trace on this host.")
        cases={r["meta"]["workload"] for r in scores}
        details=[]
        if "short" in cases: details.append("Short trials use eight distinct public prompts.")
        if "pressure" in cases: details.append("Pressure uses repeated text tokens. The four initial prompts together exceed one slot’s capacity.")
        if "boundary" in cases: details.append("Boundary uses a 512-position context with two prompts of 252 and 257 tokens.")
        if cases-{"natural"}: details.append("Fixed trials ignore EOS for equal work.")
        out.extend(["## Full score checks",
            f"The ordered arm matched all **{positions:,} generated positions** and **{values:,} FP32 values** against its own single-user reference. The server hashed the full vocabulary’s FP32 scores with SHA-256 before sampling each response token, including the first token from the final prompt row. The counts include repeated cases under different configurations. Warmup and reset probes are excluded.",
            table(["Raw report","Workers","Slots","Context","Weights","Dispatch","IDs","FP32 values","Grouped IDs","Calls"],candidates),
            " ".join(methods)," ".join(details)])
        if eos:
            out.append(f"Natural trials use the chat template and allow ordinary termination. The two arms agreed on visible responses, token IDs, stop reasons, and every score. There were {eos} natural end-of-sequence stops in the ordered trials.")
        if native:
            out.extend(["## Ordinary parallel batching",
                "This control uses the original multi-slot scheduler in the same executable with the ordering policy disabled. The table counts differences from one-user results. Earlier changed winners can change later inputs. The final column includes only rows up to and including the first changed ID per request, when both histories were still identical.",
                table(["Raw report","Answers changed","IDs changed","Score rows changed","Changed on same history"],native),
                "A matching ID stream alone cannot establish bitwise scores. The recorded per-position ID differences are checked against the complete answer hashes. Score differences can be reconstructed directly from the stored per-row hashes."])
        pairs=compare_layouts(scores)
        if pairs:
            out.extend(["## Weight layout matters",
                "Each ordered test used the same weight layout as its one-user reference. Changing layouts can change the result. These comparisons use the single-user records on both sides, with identical prompt IDs and matching CPU settings.",
                table(["Repacked report","Mapped report","Answer streams changed","Score rows changed"],pairs)])
        else:
            out.append("The one-user baseline uses the same weight layout as the ordered arm. Switching between repacked and memory-mapped weights can change model scores and answers.")
    if times:
        through=[]
        latency=[]
        controls=[]
        matched={r["key"] for r in scores}
        for rec in times:
            groups=rec["groups"]
            a=arm_stats(groups,"solo")
            b=arm_stats(groups,"exact")
            pair=lambda key:f"{a[key]:.3f} → {b[key]:.3f}"
            m=rec["meta"]
            proof="IDs + paired score run" if rec["key"] in matched else "IDs only"
            through.append([link(rec),m["rounds"],m["positions"]//m["rounds"],f"{a['rate']:.2f}",
                            f"{b['rate']:.2f}",speed(groups,"solo","exact"),pair("wall"),proof])
            latency.append([link(rec),pair("first"),pair("latency"),pair("completion"),pair("tail")])
            control=[link(rec)]
            for key in ("serial","native"):
                if key in groups[0]:
                    control.extend([f"{arm_stats(groups,key)['rate']:.2f}",speed(groups,key,"exact")])
                else: control.extend([BLANK,BLANK])
            changed=[g["native"]["different_ids"] for g in groups if "native" in g]
            control.append(", ".join(map(str,changed)) or BLANK)
            controls.append(control)
        out.extend(["## Queue throughput",
            "Timing runs excluded startup, warmup, tokenization and reset probes. They disabled score hashing. Each measured request's complete delivered IDs were checked against the single-user reference. Where indicated, a separate full-score check used matching prompts, weight layout, executable, context, worker placement and dispatch. Rates and queue times are medians. Speedups are median paired wall-time ratios. Parentheses show faster pairs out of all rotations.",
            table(["Raw report","Rounds","IDs per round","Solo IDs/s","Ordered IDs/s","Ordered vs solo","Queue seconds, solo → ordered","Checks"],through),
            "## What a user waits for",
            "The first token and request latency are measured from submission. Queue completion includes time waiting to be submitted. Times are seconds and run from solo to ordered. The first three time columns are medians over requests. The last column is a nearest-rank p95 over the same sample.",
            table(["Raw report","First token","Request latency","Queue completion","p95 completion"],latency),
            "## Concurrent controls",
            "Serial admits several clients and still runs one sequence per model call. Native uses ordinary parallel batching. We withhold a same-answer speedup whenever a control changes any delivered ID.",
            table(["Raw report","Serial IDs/s","Ordered vs serial","Native IDs/s","Ordered vs native","Native ID changes by round"],controls),
            "A faster queue can still make an individual interactive request wait longer. Compare first-token delay and per-request latency alongside throughput. No GPU comparison or speed on other processors follows from these trials."])
    return "\n\n".join(out)+"\n"


def process(suite,source,generate):
    directory=HERE/suite
    if generate:
        if not source:
            raise ValueError("Specify the existing report directory")
        paths=[p for prefix in SUITES[suite] for p in source.glob(prefix+"*.json")
               if not p.stem.startswith(("batch44-cli","slot44-cli"))]
    else:
        paths=list((directory/"raw").glob("*.json"))
    docs=records(suite,paths)
    table_text=render(suite,docs)
    manifest=dict(suite=suite,reports=[r["meta"] for r in docs])
    content=json.dumps(manifest,indent=2,allow_nan=False,sort_keys=True)+"\n"
    if generate:
        (directory/"raw").mkdir(exist_ok=True,parents=True)
        for rec in docs:
            target=directory/"raw"/rec["meta"]["file"]
            if target.exists():
                require(target.read_bytes()==rec["raw"],"Existing raw copy changed")
            else:
                with target.open("xb") as out: out.write(rec["raw"])
        (directory/"raw-map.json").write_text(content,encoding="utf-8")
        (directory/"README.md").write_text(table_text,encoding="utf-8")
    require((directory/"raw-map.json").read_text(encoding="utf-8")==content,"Manifest or raw hash changed")
    require((directory/"README.md").read_text(encoding="utf-8")==table_text,"Tables differ from data")
    require({p.name for p in (directory/"raw").glob("*.json")}=={r["meta"]["file"] for r in docs},"Unexpected reports")
    if source:
        originals={p.name for prefix in SUITES[suite] for p in source.glob(prefix+"*.json")
                   if not p.stem.startswith(("batch44-cli","slot44-cli"))}
        require(originals=={r["meta"]["file"] for r in docs},"New or missing original report")
        for r in docs:
            require((source/r["meta"]["file"]).read_bytes()==r["raw"],"Original record changed")
    print(suite,len(docs),"reports",sum(r["meta"]["positions"] for r in docs if r["meta"]["kind"]=="scores"),
          "scored positions",sum(r["meta"]["positions"]*MODELS[r["meta"]["model"]][0]
          for r in docs if r["meta"]["kind"]=="scores"),"FP32 comparisons")

    return docs


def cross_build(left,right):
    # Exclude timings and ordinary multi-user scheduling. The two builds
    # can legitimately render different sets of simultaneous requests.
    def fingerprints(items):
        result={}
        for rec in items:
            if rec["meta"]["kind"]!="scores": continue
            for group in rec["groups"]:
                def rows(arm):
                    return {r["case"]:(r["input_sha256"],r["output_sha256"],
                            r.get("stop"),r.get("text_sha256"),tuple(r["scores_sha256"]))
                            for r in group[arm]["rows"]}
                key=rec["key"]
                require(rows("solo")==rows("exact"),"Ordered comparison differs")
                values=rows("exact")
                require(result.setdefault(key,values)==values,"Repeated profile drift")
        return result
    l,r=fingerprints(left),fingerprints(right)
    shared=l.keys() & r.keys()
    positions=floats=0
    for key in shared:
        require(l[key]==r[key],"Different one-user or ordered results across matched builds: "+repr(key))
        count=sum(len(v[-1]) for v in l[key].values())
        positions+=count
        floats+=count*MODELS[key[0]][0]
    return len(shared),positions,floats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("suites",choices=tuple(SUITES),nargs="+")
    p.add_argument("--source",type=Path)
    p.add_argument("--generate",action="store_true")
    args=p.parse_args()
    checks={suite:process(suite,args.source,args.generate) for suite in args.suites}
    if len(checks)==2:
        n,positions,values=cross_build(*checks.values())
        print("Matched both builds:",n,"score settings,",positions,"positions,",values,"FP32 values")
