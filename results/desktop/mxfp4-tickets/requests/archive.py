"""Collect unchanged request captures, check their logs, and derive score and time tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

import audit as a
from audit import need

D=Path(__file__).resolve().parent
RAW=D/"raw"
LAUNCHER=("verify.cpp","build.sh","bind.py","build.json","run.py","audit.py","test_audit.py")
FILES=(*LAUNCHER,"archive.py","test_archive.py","README.md")
DERIVED=("manifest.json","findings.md","SHA256SUMS")
PREFIX="mxexact54-v2-"
CASES={"database":(32,64,4,4),"weather":(10,64,14,14),"merge":(19,96,8,4)}
EXPECTED_SERVER="72369744594d2f0766bb119fefb589a0c263d28f371008b1f5888c8bc3f98d4c"
EXPECTED_BUILD="b30184d64cd24a2aa31839b2b22bd6ef8cf0d652b783c43d2f4abc9f41b95f8f"


def digest(raw):
    return sha256(raw).hexdigest()


def links():
    need(a.SERVER==EXPECTED_SERVER and a.BUILD==EXPECTED_BUILD,"Expected the original link receipt")
    for name in ("build.sh","verify.cpp"):
        need(digest((D/name).read_bytes())==a.BUILD_DATA["inputs"][name],"Changed link input "+name)


def transcript(name,doc,raw):
    key=doc["meta"]["case"]
    n=doc["meta"]["steps"]
    offers,hits=CASES[key][2:]
    text=[f"Expected {key} {n} {offers} offers {hits} accepts"]
    for i,group in enumerate(doc["rounds"],1):
        for arm,row in group.items():
            text.append(f"Launch {i} {arm}")
            lost=offers-hits if arm!="direct" and doc["scores"] else 0
            tail=("scores verified" if doc["scores"] else f"{row['wall_s']-row['ttft_s']:.4f}s")
            text.append(f"{arm} {row['offered']} {row['accepted']} discarded {lost} {tail}")
    text.append(f"Verified {name}.json {digest(raw)} "+str(doc["summary"] or "all score rows"))
    return ("\n".join(text)+"\n").encode()


def profile(name,doc):
    key=doc["meta"]["case"]
    p,n,sent,hits=CASES[key]
    pilot=name==PREFIX+"smoke"
    if pilot:
        need(key=="database" and doc["scores"] is True,"Smoke case")
        n=10
    need(type(doc["meta"]["steps"]) is int and doc["meta"]["steps"]==n,"Fixed completion length")
    if doc["scores"]:
        need(pilot or name==PREFIX+"scores-"+key,"Unexpected proof label")
        need(len(doc["rounds"])==1,"Score launch count")
        arms=list(doc["rounds"][0])
        need(arms==(["direct","0","64"] if pilot else ["direct","0","64","160","480"]),
             "Proof schedule changed")
        return key,n,None
    before,after=doc["baseline"],doc["trial"]
    need(len(doc["rounds"])==4 and before in ("direct","0","64") and after in ("0","64","160","480"),
         "Timing workload changed")
    label=after if before=="0" else before+"-"+after
    need(name==PREFIX+f"time-{label}-{key}","Unexpected timing label")
    return key,n,PREFIX+"scores-"+key


def check(name,record,data,repo):
    raw,log=record
    doc=a.parse(raw)
    key,n,proof_label=profile(name,doc)
    if proof_label:
        need(proof_label in data,"Missing controlling score record")
    proof=data[proof_label][0] if proof_label else None
    task=a.reference(repo,key,n)
    stale=a.verify(doc,task,proof)
    p,_,offers,hits=CASES[key]
    need(len(task["prompt"])==p and a.counts(a.plan(task,False))==[offers,hits],"Proposal control")
    need(transcript(name,doc,raw)==log,"Console differs from report "+name)
    info=dict(case=key,steps=n,prompt=p,sha256=digest(raw),log_sha256=digest(log),
              proof_sha256=doc["proof_sha256"],arms=[list(group) for group in doc["rounds"]],
              offered=offers,accepted=hits,lookup_calls=n-hits,
              response_sha256=next(iter(doc["rounds"][0].values()))["text_sha256"])
    if doc["scores"]:
        info.update(committed_fp32_per_arm=n*a.WU,discarded_fp32_per_lookup=len(stale)*a.WU,
                    discarded=stale,selector_calls_per_pair=216)
    else:
        info.update(baseline=doc["baseline"],trial=doc["trial"],timing=doc["summary"])
        for key,get in (("wall_s",lambda r:r["wall_s"]),("ttft_s",lambda r:r["ttft_s"]),
                        ("decode_s",lambda r:r["wall_s"]-r["ttft_s"])):
            diffs=[get(g[doc["baseline"]])-get(g[doc["trial"]]) for g in doc["rounds"]]
            info["timing"][key]["median_saved_s"]=median(diffs)
    return info



def rejection(repo):
    base=D/"initial"
    raw=(base/"build.json").read_bytes()
    need(digest(raw)=="e7c87df8b442129c08b28c37429626e9396c9947ca3f38a537e49317f815093e",
         "Changed earlier link receipt")
    initial=a.parse(raw)
    for name in ("build.sh","verify.cpp"):
        need(initial["inputs"][name]==digest((base/name).read_bytes()),"Changed rejected wrapper")
    # The server was relinked after a launcher update. Its CPU math inputs
    # must still match the earlier experiment byte for byte.
    for path,h in initial["inputs"].items():
        if path.endswith(("libllama.a","libggml.a","libggml-base.a","libggml-cpu.a","raw_tasks.inc",
                          "matrix.cpp","dispatch.cpp","suffix.cpp","rows.h","slot_proof.hpp")):
            need(a.BUILD_DATA["inputs"][path]==h,"Math or trace source changed")
    task=a.reference(repo,"database",10)
    trace=["Expected database 10 4 offers 4 accepts","Launch 1 direct",
           "llmcpu slots view 0 32 0 0 1 1 32","llmcpu mxexact configured 0 proof 1"]
    trace.extend(f"llmcpu mxexact input {i} {t}" for i,t in enumerate(task["prompt"]))
    trace.extend(["llmcpu mxexact failed inconsistent graph selection",
                  "RuntimeError: Completion stream ended without a final event."])
    expected=dict(reason="uniform_selector_check",
                  original_log_sha256="6e53c138de219f1ca5633741b5810f1d1c76c061086b755f97837ea337e2000d",
                  retained=trace)
    a.exact(a.parse((base/"rejection.json").read_bytes()),expected,"Unexpected earlier failure")


def table(header,rows):
    return ["| "+" | ".join(map(str,row))+" |" for row in [header,["---"]+["---:"]*(len(header)-1),*rows]]


def render(study):
    proof=[]
    timing=[]
    for name,row in study.items():
        case=row["case"]
        label=case if row["steps"]!=10 else "database pilot"
        link=f"[{label}](raw/{name}.json)"
        if not row["proof_sha256"]:
            proof.append([link,row["prompt"],row["steps"],", ".join(row["arms"][0]),
                          row["offered"],row["accepted"],row["lookup_calls"],
                          f"{row['committed_fp32_per_arm']:,}",f"{row['discarded_fp32_per_lookup']:,}"])
        else:
            for metric,title in (("wall_s","Request"),("ttft_s","First token"),("decode_s","After first")):
                t=row["timing"][metric]
                timing.append([link,row["baseline"],row["trial"],title,
                               f"{t['base']:.3f}",f"{t['trial']:.3f}",f"{t['median']:.4f}×",
                               f"{t['wins']}/{len(t['ratios'])}",f"{t['base_first']:.4f}×",
                               f"{t['trial_first']:.4f}×",f"{t['median_saved_s']:+.3f}"])
    lines=["# Verified GPT-OSS requests","",
           "[Configuration and controls](README.md) · [Original build](build.json) · "
           "[Per-pair ratios and fingerprints](manifest.json)","","## Score checks","",
           "Every committed vocabulary row and delivered ID matched direct generation. The response text digests "
           "matched across arms. A row holds 201,088 FP32 values. Discarded values are compared across lookup arms only.",
           "",*table(["Case","Prompt IDs","New IDs","Arms","Offered","Accepted","Lookup calls",
                      "Committed FP32 per arm","Discarded per lookup arm"],proof),"",
           "Calls include prefill. Direct uses one call per new ID. Lookup saves one call per accepted proposal. "
           "Every lookup process also checks rollback with one extra two-zero startup call. "
           "The database pilot overlaps the first ten database outputs.",""]
    if timing:
        lines.extend(["## Paired requests","",
                      "A ratio above one favors the trial. Each comparison starts separate server processes in both "
                      "orders. Times are seconds. Ratios, times and signed savings use separate medians. "
                      "The two order columns give median ratios for that launch order.","",
                      *table(["Case","Base","Trial","Phase","Base s","Trial s","Paired","Wins",
                              "Base first","Trial first","Saved s"],timing),"",
                      "Width zero uses the standard scheduler with lookup. Comparing a positive width to zero tests "
                      "the scheduler within lookup. Comparing lookup to direct generation also includes the cost "
                      "of proposing and rejecting tokens. These clocks exclude server startup.",""])
    else:
        lines.extend(["No paired request timing has been archived. The score checks enable instrumentation "
                      "inside the server and give no estimate of speed.",""])
    return "\n".join(lines).encode()


def source_paths():
    return (*FILES,"initial/build.sh","initial/verify.cpp","initial/build.json","initial/rejection.json")


def gather(repo,data,complete):
    links()
    rejection(repo)
    pilot=PREFIX+"smoke"
    required=[pilot]+[PREFIX+"scores-"+k for k in CASES]
    need(pilot in data,"Database pilot required")
    if complete:
        need(all(k in data for k in required),"Missing full workload proof")
    keys=[k for k in required if k in data]+sorted(set(data)-set(required))
    reports={k:check(k,data[k],data,repo) for k in keys}
    inputs={name:digest((D/name).read_bytes()) for name in source_paths()}
    index=dict(schema=1,server=a.SERVER,link=a.BUILD,history=a.PINS,sources=inputs,reports=reports)
    results={"findings.md":render(reports),
             "manifest.json":(json.dumps(index,indent=2,allow_nan=False)+"\n").encode()}
    sums={**inputs,**{name:digest(raw) for name,raw in results.items()}}
    for name,row in reports.items():
        sums[f"raw/{name}.json"]=row["sha256"]
        sums[f"raw/{name}.log"]=row["log_sha256"]
    results["SHA256SUMS"]="".join(f"{v}  {k}\n" for k,v in sorted(sums.items())).encode()
    return reports,results


def pair(path):
    need(path.suffix==".json" and re.fullmatch(re.escape(PREFIX)+"[a-z0-9-]+",path.stem),
         "Unexpected report name")
    log=path.with_suffix(".log")
    need(all(p.is_file() and not p.is_symlink() for p in (path,log)),"Missing or linked recording")
    return path.read_bytes(),log.read_bytes()


def retained():
    data={}
    if RAW.exists():
        need(RAW.is_dir() and not RAW.is_symlink(),"Unexpected raw folder")
        data={p.stem:pair(p) for p in RAW.glob("*.json")}
        need({p.name for p in RAW.iterdir()}=={k+ext for k in data for ext in (".json",".log")},
             "Unexpected raw files")
    return data


def combine(old, paths):
    result=dict(old)
    for p in paths:
        incoming=pair(p)
        need(p.stem not in result or result[p.stem]==incoming,"Refusing to replace "+p.name)
        result[p.stem]=incoming
    return result


def verify(results):
    for name,raw in results.items():
        p=D/name
        need(p.is_file() and not p.is_symlink() and p.read_bytes()==raw,"Stale or changed "+name)


def archive(repo,paths,complete):
    old=retained()
    if old or any((D/k).exists() for k in DERIVED):
        reports,results=gather(repo,old,complete and not paths)
        verify(results)
    else:
        need(paths,"No original recordings")
    if paths:
        data=combine(old,paths)
        reports,results=gather(repo,data,complete)
        if data!=old:
            RAW.mkdir(exist_ok=True)
            for name,(raw,log) in data.items():
                if name in old:continue
                for ext,payload in ((".json",raw),(".log",log)):
                    with (RAW/(name+ext)).open("xb") as f:
                        f.write(payload)
            for name,raw in results.items():
                path=D/name
                need(not path.is_symlink() and (not path.exists() or path.stat().st_nlink==1),
                     "Linked result")
                path.write_bytes(raw)
            need(retained()==data,"Archive round trip")
            verify(results)
    return reports


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("."))
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--add",type=Path,nargs="+",help="Original JSON paths with matching console logs")
    action.add_argument("--import-dir",type=Path,help="Merge all completed reports from one run directory")
    parser.add_argument("--complete",action="store_true",help="Require the pilot and all three complete score cases")
    args=parser.parse_args()
    paths=args.add or []
    if args.import_dir:
        paths=sorted(args.import_dir.glob(PREFIX+"*.json"))
        need(paths,"No matching reports to import")
    reports=archive(args.repo,paths,args.complete)
    n=sum(r["proof_sha256"] is None for r in reports.values())
    print(f"Verified {n} score checks, {len(reports)-n} timing records, logs and initial rejection")
