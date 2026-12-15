"""Verify and summarize full-model fixed-input MXFP4 scheduling records offline."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

import study
from study import digest,require

ROOT=Path(__file__).resolve().parent
HELPERS=("results.py","study.py","run.py","test_study.py","build.sh","replay.cpp","protocol.md")
ROUTE_INPUTS=("database.json","paired-v2.json","paired-stable.json","audit.py","capture.py","pair_diff.py")
LABELS={"ordered":"Ordered pairs","paired":"Ordinary pairs","single":"Ordinary singleton"}


def table(head,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in
                     [head,["---"]+["---:"]*(len(head)-1),*rows])


def distinct(pairs):
    obj=dict(pairs)
    require(len(obj)==len(pairs),"Duplicate JSON key")
    return obj


def kind(doc):
    return "single" if doc["phase"].startswith("single") else "ordered" if doc["meta"]["stable"] else "paired"


def selected(routes,repo,k):
    two=routes/"paired-v2.json" if k!="single" else None
    order=routes/"paired-stable.json" if k=="ordered" else None
    return study.reference(routes,routes/"database.json",repo,two,order)


def check_links(routes,meta):
    link=routes/"link.json"
    if link.exists():
        linked=json.loads(link.read_bytes(),object_pairs_hook=distinct)
        require(all(linked["shared_inputs"][k]==v for k,v in meta["archives"].items()),
                "Linked static libraries differ from the route studies")


def gather(paths,routes,repo):
    require(paths,"Choose at least one completed study")
    runs={}
    refs={}
    shared=None
    for f in sorted(paths,key=lambda p:p.name):
        require(f.is_file() and not f.is_symlink() and re.fullmatch("[A-Za-z0-9_-]+[.]json",f.name)
                and f.name not in runs,"Ambiguous run file")
        raw=f.read_bytes()
        doc=json.loads(raw,object_pairs_hook=distinct)
        require(set(doc)=={"phase","meta","trials","setup","complete","markers","mapped_mib"},
                "Unexpected run fields")
        k=kind(doc)
        if k not in refs:
            refs[k]=selected(routes,repo,k)
        ref=refs[k]
        summary=study.validate(doc,ref)
        meta=doc["meta"]
        fixed={key:meta[key] for key in meta if key not in ("paired_sha256","ordered_sha256","width","stable")}
        if shared is None:
            shared=fixed
            check_links(routes,meta)
        require(fixed==shared,"Separate trials with changed executables, models, hosts or CPU policy")
        runs[f.name]=(doc,summary,ref,digest(raw))
    require(len({x[3] for x in runs.values()})==len(runs),"Duplicate replay")
    return runs,shared


def graph(k):
    if k=="ordered":
        return "Ordered width two"
    if k=="paired":
        return "Ordinary width two"
    return "Ordinary width one"


def timing(key,doc,summary):
    k=kind(doc)
    info=summary["arms"]
    lines=[f"## {graph(k)} · [{key}](raw/{key})"]
    if k=="single":
        item=info["0"]
        lines.append(f"Eight singleton replays had a median of **{item['median_ms']:.1f} ms** "
                     "each across 64 calls. The production scheduling function always supplied the "
                     "original value. This is a separate process and has no paired speedup comparison.")
    else:
        ratio=", ".join(f"{int(w)} rows gave {a['median_ratio']:.3f}× ({a['wins']}/8)"
                          for w,a in info.items() if int(w))
        lines.append(f"At the same two-input graph width, {ratio}. A ratio below one means the "
                     "override took longer. Each ratio divides the default time by the tested time in "
                     "the same round. The summary reports the median of eight ratios, their median "
                     "absolute deviation and the number of faster rounds.")
    rows=[]
    for w,s in info.items():
        data=[f"{s[m]:.1f}" for m in ("median_ms","mean_ms","median_cpu_ms","median_prefix_ms","median_gap_ms")]
        comparison=["—"]*4 if w=="0" else [f"{s[m]:.3f}" for m in
                         ("median_ratio","mad","default_first","candidate_first")]
        rows.append([w if w!="0" else "Default",*data,*comparison,*s["counters"][:3]])
    lines.append(table(["Rows","Median ms","Mean ms","CPU ms","Prompt ms","Gap ms","Ratio","MAD",
                        "Default first","Override first","Minor","Major","Block inputs"],rows))
    lines.append("Wall and process CPU time cover the 64 fixed positions. Prompt and gap columns are "
                 "separate medians of excluded work. The final three counters sum all measured call "
                 "intervals for the corresponding arm. Order-specific ratios use only the matching "
                 "rounds. Warm-ups are excluded.")
    rows=[]
    by_round={}
    for r in doc["trials"]:
        if r["round"]>=0:
            by_round.setdefault(r["round"],[]).append(r)
    for i,group in by_round.items():
        arms={str(r["strip"]):r["wall_ns"]/1e6 for r in group}
        labels=" → ".join(str(r["strip"]) if r["strip"] else "D" for r in group)
        rows.append([i+1,labels,*[f"{arms[w]:.1f}" for w in info]])
    lines.append(table(["Round","Execution order",*["Default ms" if w=="0" else w+" ms" for w in info]],rows))
    lines.append("D marks the unmodified default. Every row retains all call intervals, including "
                 "faults and scheduling delays. These are repeated observations from one process.")
    return lines


def describe(runs,shared):
    ordered=[r for r,_,_,_ in runs.values() if kind(r)=="ordered"]
    proof=(f"Ordered two-input replay matched all 64 singleton winners and all 12,869,632 FP32 "
           f"scores in each of {sum(len(r['trials']) for r in ordered)} passes. "
           "The production scheduler and the 64-, 160- and 480-row overrides each passed."
           if ordered else "Every replay used a separate numerical control with the same input width.")
    lines=["# GPT-OSS 20B · MXFP4 row scheduling on fixed inputs",
           proof,
           "This CPU experiment replays a public database prompt and 64 known target IDs. "
           "It measures how long the mapped model spends evaluating those inputs. "
           "It does not measure generated tokens per second, assistant acceptance, "
           "end-to-end response time or GPU performance.",
           "The prompt and inputs are identical across runs. An ordinary two-input graph can change "
           "the scores and expert choices relative to processing one ID at a time. The "
           "[routing controls](../routes/README.md) document that difference. Ordered pairs use "
           "LLMCPU_STABLE=15 to preserve singleton scores. Both two-input studies keep the "
           "graph width fixed when comparing row schedules. See the [protocol](protocol.md).",
           "## Correctness and coverage"]
    clinical=[]
    samples=[]
    budgets=[]
    for key,(doc,summary,ref,sha) in runs.items():
        k=kind(doc)
        setup=doc["setup"]
        trials=doc["trials"]
        count=len(trials)
        warm=sum(r["round"]<0 for r in trials)
        oracle=study.control(ref)
        base=ref["single"]["runs"]["upstream"]["rows"]
        changed=[sum(x[i]!=y[i] for x,y in zip(base,oracle["rows"],strict=True)) for i in (1,0)]
        clinical.append([f"[{key}](raw/{key})",graph(k),warm,count-warm,*changed,
                         oracle["scores_sha256"][:16]])
        samples.append([key,f"{setup['setup_ns']/1e9:.3f}",f"{doc['complete']['peak_kib']/1024:.1f}",
                        trials[0]["events"],trials[0]["active"],trials[0]["workers"][0][2],
                        trials[0]["workers"][0][3]])
        budgets.append((key,summary["counters"]))
    lines.extend([table(["Study","Graph","Warm-ups","Measured","Changed score rows","Changed winners",
                         "Score hash prefix"],clinical),
                  "The changed columns compare each graph with singleton execution. Within a study, "
                  "every arm matched the corresponding independent control on every replay. This covers "
                  "64 winners and 12,869,632 FP32 scores, plus the final prompt vector, in each pass. "
                  "Score fingerprints are checked after each pass. A changed winner in the ordinary "
                  "two-input control cannot affect later inputs because the history is fixed.",
                  table(["Study","Setup s","Peak MiB","Warm checks","Active expert visits",
                         "One-input gates","Two-input gates"],samples),
                  "Warm checks count expert projections in one warm-up after prefill. Active visits "
                  "sum experts with at least one routed input in those projections. Gates count scheduler "
                  "calls per worker per pass. Each pass also has 69 unchanged prompt-width calls per "
                  "worker. Three one-input calls come from the cropped final prompt layer. "
                  "Each two-input pass has 2,304 calls per worker at that width."])
    warmcases={}
    for doc,_,_,_ in runs.values():
        for r in doc["trials"]:
            if r["round"]>=0:
                continue
            group=(kind(doc),r["strip"])
            details=[r["events"],r["active"],r["planned_strips"],r["workers"][0][-1]]
            require(warmcases.setdefault(group,details)==details,"Warm-up evidence differs")
    lines.append(table(["Graph","Rows","Projections","Active visits","Planned strips","Overrides per worker"],
                       [[LABELS[k],w or "Default",*v] for (k,w),v in warmcases.items()]))
    lines.append("The warm-up observer checked the actual inputs to each projection and the production "
                 "partition calculation. Zero planned strips denotes the original dynamic scheduler. "
                 "The observer does not count individual ticket claims.")
    for selected_kind in ("ordered","paired","single"):
        for key,(doc,summary,ref,sha) in runs.items():
            if kind(doc)==selected_kind and "arms" in summary:
                lines.extend(timing(key,doc,summary))
    if not any("arms" in s for _,s,_,_ in runs.values()):
        lines.append("The archived passes are verification runs only.")
    lines.extend(["## Resource accounting",
                  "Each table uses Linux process counters from before input parsing through model "
                  "teardown. The last row sums the disjoint phases. Other includes setup, output "
                  "between passes and cleanup. Input and output blocks are resource counters. "
                  "A zero count does not imply that weights were untouched."])
    for key,bins in budgets:
        rows=[[label.replace("_"," "),*v] for label,v in bins.items()]
        lines.extend([f"### {key}",table(["Phase","Minor faults","Major faults","Block inputs",
                                       "Block outputs","Voluntary switches","Involuntary switches"],rows)])
    host=shared["host"]
    lines.extend(["## Reproduction",
                  f"The host reported {host['cpu']}. The pool had three workers on logical CPUs "
                  f"{', '.join(map(str,shared['cpus']))} with strict affinity and zero polling. "
                  f"The Linux CPU quota was {host['cpu_max']}. The memory limit was {host['memory_max']} bytes.",
                  "The [manifest](manifest.json) records executable, library, capture and source identities. "
                  "Use the [build and replay instructions](protocol.md) for new runs. "
                  "The following checks run without a model from the repository root.",
                  "~~~bash\npython3 -BS results/desktop/mxfp4-tickets/model/results.py --check\n"
                  "python3 -BS results/desktop/mxfp4-tickets/model/test_study.py\n~~~"])
    return "\n\n".join(lines)+"\n"


def render(files,routes,repo):
    records,shared=gather(files,routes,repo)
    manifest={"format":1,"common":shared,
              "source":{f:digest((ROOT/f).read_bytes()) for f in HELPERS},
              "routes":{f:digest((routes/f).read_bytes()) for f in ROUTE_INPUTS},
              "runs":{name:dict(sha256=sha,kind=kind(doc),phase=doc["phase"],
                                scores_sha256=study.control(ref)["scores_sha256"],summary=summary)
                      for name,(doc,summary,ref,sha) in records.items()}}
    evidence={"manifest.json":(json.dumps(manifest,indent=2,sort_keys=True,allow_nan=False)+"\n").encode(),
              "README.md":describe(records,shared).encode()}
    all_hashes={**manifest["source"],**{k:digest(v) for k,v in evidence.items()},
                **{"raw/"+key:v["sha256"] for key,v in manifest["runs"].items()}}
    evidence["SHA256SUMS"]="".join(f"{sha}  {k}\n" for k,sha in sorted(all_hashes.items())).encode()
    return evidence


def verify(folder,routes,repo):
    files=sorted((folder/"raw").glob("*.json"))
    expected=render(files,routes,repo)
    for name in HELPERS:
        require((ROOT/name).read_bytes()==(folder/name).read_bytes(),"Changed helper "+name)
    for name,data in expected.items():
        require((folder/name).read_bytes()==data,"Changed report "+name)
    return files


def package(out,new,prior,routes,repo):
    require(not out.exists() and not out.is_symlink(),"Use a fresh folder")
    old=verify(prior,routes,repo) if prior else []
    files=old+new
    evidence=render(files,routes,repo)
    out.mkdir()
    (out/"raw").mkdir()
    for name in HELPERS:
        (out/name).write_bytes((ROOT/name).read_bytes())
    for name,data in evidence.items():
        (out/name).write_bytes(data)
    for f in files:
        (out/"raw"/f.name).write_bytes(f.read_bytes())
    return verify(out,routes,repo)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--routes",type=Path,default=study.ROUTES)
    p.add_argument("--check",action="store_true")
    p.add_argument("--out",type=Path)
    p.add_argument("--add",nargs="+",type=Path)
    p.add_argument("--prior",type=Path)
    args=p.parse_args()
    if bool(args.out)!=bool(args.add) or (args.prior and not args.out) or (args.out and args.check):
        p.error("Choose --check or --out with --add and optionally --prior")
    if args.out:
        paths=package(args.out,args.add,args.prior,args.routes,args.repo)
    else:
        paths=verify(ROOT,args.routes,args.repo)
    print("Verified",len(paths),"fixed-history records")
    for path in paths:
        print(path.name,digest(path.read_bytes()))
