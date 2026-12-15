"""Rebuild the GPT-OSS x8 study from launch files or verify its exact published tables."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

import audit as a
import journal
from audit import require

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
EARLY="oss49-step"
SOURCES=("audit.py","run.py","fixtures.py","test_runner.py","journal.py","report.py","protocol.md")
STAGES=("step","full","time","history")
BASE="800ef181599e6076f84b055275e0b6ebe4d3acce5fd5228023848c9ae5fc96da"
FIRST_CHECKER="31721b440ebbbc6caf197f94c8216b4dd55d7ac7d104bc25ae5d42d1c217a31e"
FIRST_SERVER="3dae19c971d4f81ecf0bd95b5e9c17e19f791ab0e5046c32015a75b3da013df1"
REFERENCE="c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5"


def check_public(raw):
    require(all(s not in raw for s in (b"/workspace/",b"/home/",b"/dev/shm",b"/tmp/",b"127.0.0.1",
                                      b"localhost", b"Bearer ", b"LLAMA_API_KEY")),
            "Unexpected host paths or server identity")


def save(rel,raw,generate,*,immutable=False):
    p=ROOT/rel
    if generate:
        if not p.exists():
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open("xb") as f:
                f.write(raw)
        elif not immutable and p.read_bytes()!=raw:
            p.write_bytes(raw)
    require(p.is_file() and not p.is_symlink() and p.read_bytes()==raw,f"Changed file {rel}")


def info(path):
    raw=path.read_bytes()
    return dict(bytes=len(raw),sha256=a.digest(raw))


def first_rejection(jobs):
    """The initial audit wrongly expected all 24 expert layers to run at width 32."""
    base=ROOT/"rejected"
    logs=(base/f"{EARLY}.txt").read_bytes()
    raw=(base/f"{EARLY}.rows").read_bytes()
    check_public(logs+raw)
    early=[json.loads(s,object_pairs_hook=a.unique) for s in raw.splitlines()]
    require(len(early)==3 and [r.get("arm") for r in early]==[None,"upstream","mapped"],
            "Initial diagnostic is incomplete or changed")
    head=early[0]["header"]
    meta=head["meta"]
    require(head["case"]=="step" and head["plan"]==a.PLAN["step"] and meta["format"]==1 and
            meta["sha256"]["checker"]==FIRST_CHECKER and meta["sha256"]["server"]==FIRST_SERVER,
            "Wrong first build")
    a.check_meta(dict(meta,format=2))
    for row in early[1:]:
        a.row_check(row["data"],"step",row["arm"],a.PLAN["step"])
    reason="ValueError: Routed graph coverage at batch 0: Counter({(32, 1): 46, (32, 4): 23, (1, 1): 2, (1, 4): 1})"
    require(logs.decode().splitlines()[-1]==reason,"Unexpected first rejection")
    # No candidate scores survived this rejected check. Compare only completed controls.
    matching=[]
    for name,d in jobs.items():
        if d["case"]=="step" and d["meta"]==dict(meta,format=2):
            for item in early[1:]:
                arm=item["arm"]
                for k in ("prefix","inputs","scores","winners","rows"):
                    require(item["data"][k]==d["runs"][arm][k],"First-attempt control changed")
            matching.append(name)
    require(matching,"Need a corrected step proof from the same release")
    return dict(accepted=False,reason=reason,matching_control_replays=matching)


def probe_rejection(all_files):
    raw=(ROOT/"rejected/oss49-time-32.rows").read_bytes()
    check_public(raw)
    header,failed=(json.loads(s,object_pairs_hook=a.unique) for s in raw.splitlines())
    h=header["header"]
    require(h["case"]=="time" and h["rounds"]==[] and h["settings"]["steps"]==32
            and h["settings"]["prompt_n"]==32 and failed["failed"]=="candidate" and
            failed["error"]=="Expected 2304 routed graphs, got 2376","Wrong rejected diagnostic")
    step,full=(a.load(all_files[h["proofs"][mode]]) for mode in ("step","full"))
    require(h["meta"]==step["meta"] and h["prompt"]==a.proofs(step,full)[:32],"Probe identity")
    row,=failed["data"]["requests"]
    a.trial_check(row,32,32)
    events=[tuple(map(int,m.groups())) for line in failed["dispatch"] if (m:=a.GRAPH.fullmatch(line))]
    extra=[(2 if i<23 else 1,s) for i in range(24) for s in (1,1,4)]
    require(events[:72]==extra and len(events)==2376,"Unexpected startup operation")
    a.graph_groups(events[72:],a.server_plan(h["settings"]))
    return dict(accepted=False,completed_pairs=0,startup_tokens=2,reason=failed["error"])


def claims(name,doc,all_files):
    stage=doc["case"]
    require(stage in STAGES,"Unexpected study stage")
    meta=doc["meta"]
    require(meta["sha256"]["reference"]==REFERENCE,"Different upstream build")
    links={}
    if stage in ("step","full"):
        require(doc["plan"]==a.PLAN[stage],"Expected pinned input trace")
        a.score_report(doc)
    else:
        if stage=="history":
            links["time"]=all_files[doc["timing"]]
            t=a.load(links["time"])
        else:
            t=doc
        require(t["case"]=="time" and set(t["proofs"])=={"full","step"},"Prerequisite score runs")
        links.update({k:all_files[v] for k,v in t["proofs"].items()})
        args=[t,a.load(links["step"]),a.load(links["full"])]
        if stage=="history":
            a.history_report(doc,*args)
        else:
            a.timing_report(*args)
    return {key:path.name for key,path in links.items()}


def recipe(d,links):
    cmd=["taskset","-c",",".join(map(str,d["meta"]["cpus"])),"python3","-BuS",
         "$STUDY/run.py",d["case"],"--bin-dir","$BIN","--reference-dir","$REF","--repo","$SRC"]
    if "packed" in d.get("runs",{}):
        cmd.append("--also-packed")
    for kind in ("step","full","time"):
        if kind in links:
            cmd.extend(["--timing" if kind=="time" else "--"+kind,"$OUT/"+links[kind]])
    if d["case"]=="time":
        s=d["settings"]
        for key in ("prompt_n","steps","rounds","repeats"):
            cmd.extend(["--"+key.removesuffix("_n"),str(s[key])])
    return cmd


def ingest(paths,generate):
    require(paths and len({p.name for p in paths})==len(paths),"Need distinct study records")
    all_files={a.digest(p.read_bytes()):p for p in paths}
    require(len(all_files)==len(paths),"Duplicate record")
    entries,jobs={},{}
    for p in sorted(paths,key=lambda f:f.name):
        require(p==p.resolve() and p.is_file() and re.fullmatch(r"[a-zA-Z0-9._-]+\.json",p.name),
                "Use a plain JSON report filename")
        body=p.read_bytes()
        check_public(body)
        doc=a.load(p)
        links=claims(p.name,doc,all_files)
        journal_data=journal.rebuild(doc,body)
        if generate:
            require(p.with_name(p.name+".rows").read_bytes()==journal_data,"Launch journal mismatch")
        save("raw/"+p.name,body,generate,immutable=True)
        entries[p.name]=dict(**info(p),journal_sha256=a.digest(journal_data),stage=doc["case"],
                             controls=links,sha256_inputs=doc["meta"]["sha256"],
                             reproduce=recipe(doc,links)+["--out","$OUT/"+p.name])
        jobs[p.name]=doc
    require({p.name for p in RAW.iterdir()}==set(jobs),"Unexpected archived records")
    rejected={EARLY:first_rejection(jobs),"oss49-time-32":probe_rejection(all_files)}
    artifacts=[ROOT/f for f in SOURCES]+sorted((ROOT/"rejected").iterdir())
    manifest=dict(base=BASE,helpers={p.relative_to(ROOT).as_posix():info(p) for p in artifacts},
                  rejected=rejected,reports=entries)
    return manifest,jobs


def table(headers,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in
                     [headers,["---"]+["---:"]*(len(headers)-1),*rows])


def link(name):
    return f"[{name.removesuffix('.json')}](raw/{name})"


def factor(s,metric):
    row=s[metric]
    return f"{row['paired']:.3f}× ({row['wins']}/{len(row['ratios'])})"


def compare(s,metric,mult=1,digits=2):
    return " → ".join(f"{s[metric][k]*mult:.{digits}f}" for k in a.COMPARE)


def cost(s,name,digits=2):
    return " → ".join(f"{s[k][name]['median']:.{digits}f}" for k in a.COMPARE)


def values(d,get,digits=0):
    return " → ".join(f"{median(get(g[k]) for g in d['rounds']):,.{digits}f}" for k in a.COMPARE)


def faults(d,key,phase):
    def count(run):
        r=run["requests"]
        if phase=="ready":
            return r[0]["before"][key]
        if phase=="launch":
            return r[0]["after"][key]
        return sum(t["after"][key]-t["before"][key] for t in r[1:])
    return values(d,count,1)


def observed(g):
    r=g["requests"]
    return [
        f"{g['setup_s']:.3f}", f"{r[0]['start_s']+r[0]['ttft_s']:.3f}", f"{r[0]['end_s']:.3f}",
        *(f"{sum(t[k] for t in r[1:])/(len(r)-1):.3f}" for k in ("tail_s","wall_s")),
        f"{r[-1]['after']['peak_kib']/1024:,.1f}",
        r[0]["after"]["major_faults"],sum(t["after"]["major_faults"]-t["before"]["major_faults"] for t in r[1:])]


def draw(items):
    rows=[]
    for k,d in items:
        for i,pair in enumerate(d["rounds"],1):
            for arm,run in pair.items():
                rows.append([link(k),i,arm,*observed(run)])
    return table(["Run","Pair","Arm","Ready s","First ID s","First reply s","Warm tail s","Warm reply s",
                  "Peak MiB","Major faults through first reply","Major faults in repeats"],rows)


def render(manifest,jobs):
    controls={name:item["controls"] for name,item in manifest["reports"].items()}
    histories={p["time"] for p in controls.values() if "time" in p}
    timing=[(k,v) for k,v in jobs.items() if v["case"]=="time"]
    scores=[(k,v) for k,v in jobs.items() if v["case"]!="time"]
    headers=["Report","Checker","Position count","FP32 values per arm","Routed calls checked","Packed control"]
    proof=[]
    for name,d in scores:
        trace=d["runs"]["candidate"]["trace"]
        n=sum(3*len(batch) for batch in trace["graphs"])
        ref=d["runs"]["upstream"]["scores"]
        proof.append([link(name),d["meta"]["sha256"]["checker"][:8],ref["positions"],
                      f"{ref['logits']:,}",f"{n:,}","Yes" if "packed" in d["runs"] else "—"])
    text=["# GPT-OSS 20B with eight-row storage and mapped arithmetic",""]
    eligible=[(k,d) for k,d in timing if d["settings"]["rounds"]>=4 and k in histories]
    if eligible:
        text+=["The comparison uses the same AVX-512 CPU server in both arms. Mapped weights are the control. The candidate packs the existing expert bytes in groups of eight rows while retaining the mapped dot-product order. Each timing result below has its own process pairs. All measured responses matched their controls.",""]
        if all(d["summary"]["launch_first_s"]["wins"]==0 for _,d in eligible):
            text+=["**Keep ordinary mapping for fresh launches on this machine.** The x8 option took longer to return the first answer in every pair. The tables below separate this cost from the repeated requests.",""]
        for k,d in eligible:
            cfg,s=d["settings"],d["summary"]
            tail=s["warm_tail_s"]
            explanation=""
            if (tail["paired"]>1)!=(tail["mapped"]>tail["candidate"]):
                explanation=(f" The separate median tail times point in the other direction ({compare(s,'warm_tail_s',1,3)} s). "
                             "With so few process pairs, that disagreement makes the generation result uncertain.")
            text+=[f"* {link(k)} used {cfg['prompt_n']} input and {cfg['steps']} output tokens. The median within-pair time ratio after the first token was **{factor(s,'warm_tail_s')}**. The whole warm reply ratio was **{factor(s,'warm_wall_s')}**. Median time from launch through the first reply was {compare(s,'launch_first_s')} s.{explanation}"]
        text+=["","A ratio below 1 means the candidate took longer. Treat these as local measurements on one Linux VM. The measured application includes attention, routing, sampling and prompt processing. A synthetic projection gain alone cannot predict a faster complete request. No GPU ran in this comparison.",""]
    else:
        text+=["These CPU experiments compare the original mapped GGUF with a different expert storage order that preserves the mapped arithmetic. Numerical checks, one-pair smoke tests and unconfirmed timing records do not establish an end-to-end speedup.",""]
    text+=["## Numerical checks","",
           "The same 11.28 GiB file feeds an independent llama.cpp b13171 checker, an accelerated build using mapped weights and that build with the experimental x8 option. Each accepted comparison matches the exact input tokens, top IDs and SHA-256 of the FP32 bytes for every scored position. The last column marks an additional ordinary x8 comparison with its own published reference. It is a negative control for preserving mapped arithmetic.","",
           table(headers,proof),""]
    if any("packed" in d["runs"] for _,d in scores):
        text+=["Ordinary CPU_REPACK changed all 456 score vectors and 61 top IDs on the fixed-input run. Both original score fingerprints match the [independent layout check](../avx512/gpt-oss-20b-layouts.json). Repacking by itself changes the numerical path on this model. The candidate explicitly changes how those packed bytes are consumed.",""]
    text+=["A full probe requests every logit on each of nine input chunks. The step probe requests only the last prompt output and checks every subsequent singleton against a fixed continuation. A history probe replays the exact IDs delivered by a timed run and compares all scores on the subsequent greedy decisions. The first token comes from the prompt and is checked by delivered ID in that study. These workloads overlap.","",
           "**The first graph check correctly stopped the experiment when a trace disagreed with its expected shape.** Our initial rule expected a full-width final expert layer even on the 32-token prefix. The [original diagnostic](rejected/oss49-step.txt) found 23 full-width layers and one singleton. The [launch journal](rejected/oss49-step.rows) retained both controls but no candidate scores. This attempt is excluded. The [b13171 builder](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/src/models/openai-moe.cpp#L105-L131) gathers the requested rows before the last expert layer. The [checker](../../../tests/desktop_logits.cpp) requests only the final prefix row. The revised audit verifies the width and shared, shared, distinct activation order of each layer in sequence. A fresh run under that rule supplies the accepted evidence.",""]
    text+=["**The first server diagnostic stopped before timing.** The [rejected journal](rejected/oss49-time-32.rows) shows an extra two-token decode followed by the expected request. The [pinned server](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/tools/server/server-context.cpp#L1510) checks [sequence removal](https://github.com/ggml-org/llama.cpp/blob/88405c1afe4557e6e90e078650d94d61a3a568aa/common/common.cpp#L1592-L1635) on startup. The launcher normally skips this test on mapped GPT-OSS. Its repacked setting needs an explicit request. The corrected protocol requires the [verified KV shortcut](../../../src/desktop/startup.cpp) on both arms and excludes this failed diagnostic from all timings.",""]
    if timing:
        perf=[]
        launch=[]
        decode=[]
        memory=[]
        paging=[]
        replies=[]
        for k,d in timing:
            cfg,s=d["settings"],d["summary"]
            m=d["meta"]["sha256"]["server"][:8]
            status="Smoke" if cfg["rounds"]<4 else "History verified" if k in histories else "History pending"
            perf.append([link(k),m,f"{cfg['prompt_n']} / {cfg['steps']}",cfg["repeats"],
                         cost(s,"post_first_ids_s"),factor(s,"warm_tail_s"),compare(s,"warm_wall_s"),factor(s,"warm_wall_s"),status])
            launch.append([link(k),compare(s,"setup_s"),compare(s,"launch_ttft_s"),compare(s,"launch_first_s"),
                          compare(s,"warm_ttft_s",1000,0),compare(s,"warm_prompt_ms",1,0),compare(s,"process_s")])
            decode.append([link(k),compare(s,"warm_tail_s",1,3),compare(s,"warm_predicted_ms",1,0),
                           factor(s,"setup_s"),factor(s,"launch_ttft_s"),factor(s,"launch_first_s")])
            ids=d["rounds"][0]["mapped"]["requests"][0]["ids"]
            total=sum(len(r["ids"]) for pair in d["rounds"] for g in pair.values() for r in g["requests"])
            replies.append([link(k),cfg["prompt_n"],len(ids),2*len(d["rounds"]),total,a.ids_hash(ids)[:16]])
            def maximum(k,scale=1):
                return " → ".join(f"{s[arm][k]['maximum']/scale:,.1f}" for arm in a.COMPARE)
            memory.append([link(k),cost(s,"ready_rss_mib",0),cost(s,"final_rss_mib",0),maximum("peak_mib"),
                           maximum("warm_read_bytes",2**20),maximum("warm_major_faults")])
            paging.append([link(k),values(d,lambda g:g["requests"][0]["after"]["read_bytes"]/2**20,1),
                           values(d,lambda g:sum(r["after"]["read_bytes"]-r["before"]["read_bytes"]
                                              for r in g["requests"][1:])/2**20,1),
                           faults(d,"major_faults","ready"),faults(d,"major_faults","launch"),
                           faults(d,"major_faults","warm"),faults(d,"minor_faults","launch"),
                           faults(d,"minor_faults","warm")])
        text+=["## Request timing","",
               "A separate instrumented server pass verifies every routed product before each study. Each timed process then serves one full warmup and the stated number of uncached repeats. Both layouts receive identical input token IDs. Neither caches the prompt nor uses drafts. Every generated ID and response text digest must match, including the warmup. The server independently records every delivered ID. Pair order alternates. A repeated measurement inside a process is never an extra pair.","",
               "Arrows point from the mapped build to the experimental x8 path in that same executable. Durations and rates are separate medians. Each speedup is the median of within-pair mapped time divided by candidate time. Parentheses count faster candidate pairs. For post-first-token throughput, divide the remaining output count by elapsed time from the first token to completion. CPU worker placement is fixed within each study.","",
               table(["Report","Server","Input / output","Repeats","After first ID (IDs/s)","After first ID gain","Warm seconds","Warm gain","Check"],perf),"",
               table(["Report","Ready (s)","Launch to first ID (s)","Launch to first reply (s)","Warm first ID (ms)","Warm prefill (ms)","Whole process (s)"],launch),"",
               table(["Report","Warm client tail (s)","Server prediction (ms)","Setup gain","Launch to first ID gain","Launch to first reply gain"],decode),"",
               "The client tail runs from the first ID to end of stream. The server prediction timer is a separate measurement inside llama.cpp. Whole-process time includes setup, the warmup, all repeats and shutdown. Setup includes the pack on the candidate. The Linux page cache is allowed to vary. The file is read for hashing before the first launch, and the diagnostic process also touches the model. This is a fresh-process measurement with uncontrolled file residency.","",
               table(["Report","Input IDs","Output IDs per reply","Timed processes","All output IDs","Output hash prefix"],replies),"",
               "The total counts every warmup and repeat on both arms within the timed processes. It excludes the extra graph-proof process. All replies in a report have identical ordered IDs and matching text hashes. Repetition does not increase the number of independent inputs.","",
               "## Memory and storage","",
               table(["Report","Ready RSS (MiB)","Final RSS (MiB)","Largest peak (MiB)","Max repeat reads (MiB)","Max repeat major faults"],memory),"",
               "Peak is the largest server high-water reading through the last reply. Process RSS omits some file cache charged to the guest. Max repeat reads and faults use the largest within-process sum across measured repeats. Each x8 server allocated 9,682.03 MiB in CPU_REPACK buffers. Inspect the [timing reports](raw/) for the before-launch resident page counts, anonymous and file-backed RSS and timing dispersion.","",
               table(["Report","MiB read to first reply","MiB in repeats","Major at ready","Major to first reply","Major in repeats","Minor to first reply","Minor in repeats"],paging),"",
               "Paging entries are medians over processes. The first-reply readings include startup. Repeat counts are the sum of the measured request intervals in one process.","",
               "## Every pair in execution order","",
               "Each row represents one process. The two warm intervals are averages over that process’s repeats. First ID and first reply include setup.","",
               draw(timing),""]
    meta=jobs[next(iter(jobs))]["meta"]
    cpu=meta["host"]["cpu"]
    text+=["## Verification","",
           f"The recorded host used {cpu}, Linux x86-64, {meta['threads']} CPU workers on logical CPUs {', '.join(map(str,meta['cpus']))}, mask `{meta['mask']}` and zero GPU layers. The [manifest](manifest.json) binds each report to a specific build, model, source helpers, launch journal and reproduction command. Files keep the original paired samples and response hashes. The [graph controls and patch](graphs/README.md) identify the numerical kernel. See the [run protocol](protocol.md) for all prerequisites.","",
           "From this directory, the following checks use Python 3.11 or newer and need no model.","",
           "~~~sh","python3 -BS report.py","python3 -BS fixtures.py","python3 -BS test_runner.py","~~~",""]
    return "\n".join(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,nargs="+",help="Explicit complete report JSON files and adjacent journals")
    p.add_argument("--graphs",type=Path,default=ROOT/"graphs",help="Directory containing the synthetic graph build evidence")
    p.add_argument("--complete",action="store_true",help="Require all registered timings to have a matching history")
    args=p.parse_args()
    generate=bool(args.source)
    paths=[p.absolute() for p in args.source] if generate else list(RAW.glob("*.json"))
    manifest,docs=ingest(paths,generate)
    graph_folder=args.graphs
    if graph_folder.exists() or args.complete:
        identification=a.load(graph_folder/"build.json")
        require(identification["base"]==BASE and identification["binaries"]=={
                "check-desktop-logits":FIRST_CHECKER,"llama-server":FIRST_SERVER} and
                info(graph_folder/"candidate.patch")["sha256"]==identification["artifacts"]["candidate.patch"],
                "Graph evidence and model binaries do not agree")
    groups={item["controls"]["time"] for item in manifest["reports"].values() if item["stage"]=="history"}
    if args.complete:
        require(any("packed" in d.get("runs",{}) for d in docs.values()),"No packed control")
        require(any(d["case"]=="time" and d["settings"]["rounds"]>=4 for d in docs.values()),"No paired study")
        require(all(k in groups for k,v in docs.items() if v["case"]=="time" and
                    v["settings"]["rounds"]>=4),"Missing history verification")
    readme=render(manifest,docs).encode()
    manifest["readme_sha256"]=a.digest(readme)
    save("README.md",readme,generate)
    save("manifest.json",(json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode(),generate)
    print("Verified",len(docs),"complete records,",len(groups),"history checks and two rejected attempts.")


if __name__=="__main__":
    main()
