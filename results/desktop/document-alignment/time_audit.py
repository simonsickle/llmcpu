"""Check the timing reports against the predeclared correct questions and their raw score controls."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

import audit
from audit import ARMS, LAYOUT, require, sha

ROOT=Path(__file__).resolve().parent
MODEL="qwen3-0.6b"
DETAILS={"short":("roster45-both-short.json",("Name","City")),
         "name24":("roster45-both-full.json",("Name",))}
PAIRS=(("direct","cache"),("direct","schema"),("cache","combined"),
       ("schema","combined"),("direct","combined"))
METRICS=("launch_s","launch_ttft_s","launch_visible_s","request_s","after_first_s")


def reference(study):
    name,fields=DETAILS[study]
    path=ROOT/"runs"/name
    manifest=audit.load(ROOT/"manifest.json")
    digest=sha(path.read_bytes())
    require(digest==manifest["records"][name]["sha256"] and
            sha((ROOT/"staff.csv").read_bytes())==manifest["fixture_sha256"], "Changed control or fixture")
    report=audit.load(path)
    checks=audit.audit(report)
    require(report["model"]==MODEL and report["rows"]==(12 if study=="short" else 24) and
            all(x["field"]==f and x["strict"] and x["scores"]=="equal" for x,f in zip(checks,fields)),
            "The selected questions did not pass the independent controls")
    return report,digest


def header(r,digest):
    require(r["format"]=="staff-time-v1" and r["model"]==MODEL and r["model_sha256"]==audit.MODELS[MODEL]
            and r["reference_sha256"]==digest and audit.valid(r["server_sha256"]) and
            audit.BUILDS.get(r["server_sha256"])!="both" and
            (r["threads"],r["mask"],r["ctx"],r["steps"],r["weights"],r["batch"])==(3,"0x15",2048,256,"mapped",LAYOUT),
            "Changed benchmark configuration or instrumented server")


def check_row(x,ref):
    for key in ("field","arm","inputs","input_sha256","cache_n","prompt_n","prefix_sha256","preparation_ids",
                "generated","finish","text_sha256","output_sha256","answer_ok","offered","accepted",
                "verified_batches","source_extensions","verification"):
        require(x[key]==ref[key],f'{x["field"]} {x["arm"]} differs from reference in {key}')
    require(x["answer_ok"] is True and x["finish"]=="stop" and x["kernels"], "Incorrect or untraced completion")
    audit.verify_draft(x,MODEL)
    cp=x["checkpoint"]
    prep=0
    if ref["checkpoint"]:
        require(set(cp)=={"wall_s","restored","bytes","tokens"} and
                {k:cp[k] for k in ref["checkpoint"]}==ref["checkpoint"] and cp["wall_s"]>0, "Checkpoint")
        prep=cp["wall_s"]
    else:
        require(cp is None,"Unexpected checkpoint")
    for key in (*METRICS,"setup_s","ttft_s","visible_s"):
        require(type(x[key]) in (int,float) and math.isfinite(x[key]) and x[key]>0,"Invalid clock")
    before=x["launch_s"]-x["request_s"]
    close=lambda a,b:math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-7)
    require(before+1e-6>=x["setup_s"]+prep and x["ttft_s"]<=x["visible_s"]<=x["request_s"] and
            close(x["launch_ttft_s"],before+x["ttft_s"]) and close(x["launch_visible_s"],before+x["visible_s"])
            and close(x["after_first_s"],x["request_s"]-x["ttft_s"]), "Inconsistent launch timing")


def validate(r):
    ref,digest=reference(r["study"])
    header(r,digest)
    fields=DETAILS[r["study"]][1]
    require(len(r["rounds"]) in (4,8),"Incomplete rotations")
    for i,g in enumerate(r["rounds"]):
        require(tuple(g)==fields,"Wrong question order")
        for j,arms in enumerate(g.values()):
            expected="0132 1203 2310 3021".split()[(i+2*j)%4]
            require(list(arms)==[ARMS[int(v)] for v in expected],"Unbalanced arm order")
            for k,x in arms.items():
                check_row(x,ref["groups"][j]["arms"][k])


def summary(r):
    fields=DETAILS[r["study"]][1]
    out=["## "+("12 rows, Name then City" if len(fields)==2 else "24 rows, Name only"),"",
         f"{len(r['rounds'])} rotations. Medians use seconds. A new server is started for each question. "
         "Name pays the first save in both checkpoint modes.","",
         "| Field | Arm | Setup | Save or restore | First ID from launch | Visible from launch | Finish from launch | Request | After first ID |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f in fields:
        for k in ARMS:
            xs=[g[f][k] for g in r["rounds"]]
            med=lambda metric:median(x[metric] for x in xs)
            cp=median((x["checkpoint"] or {}).get("wall_s",0) for x in xs)
            values=(med("setup_s"),cp,med("launch_ttft_s"),med("launch_visible_s"),med("launch_s"),
                    med("request_s"),med("after_first_s"))
            out.append(f"| {f} | {k} | "+" | ".join(f"{v:.3f}" for v in values)+" |")
    out.extend(["","Paired ratios divide the control time by the candidate time in each rotation. Above 1× favors the candidate. "
                "The total uses the sum of launch-to-finish times within the same rotation.","",
                "| Candidate vs control | Field | Finish | First ID | Visible | Request | After first ID |",
                "|---|---|---:|---:|---:|---:|---:|"])
    for a,b in PAIRS:
        def result(ratios):
            return f"{median(ratios):.3f}× ({sum(v>1 for v in ratios)}/{len(ratios)})"
        for f in fields:
            vals=[result([g[f][a][key]/g[f][b][key] for g in r["rounds"]]) for key in METRICS]
            out.append(f"| {b} vs {a} | {f} | "+" | ".join(vals)+" |")
        if len(fields)==2:
            total=lambda g,k:sum(g[f][k]["launch_s"] for f in fields)
            paired=[total(g,a)/total(g,b) for g in r["rounds"]]
            out.append(f"| {b} vs {a} | Total | {result(paired)} | — | — | — | — |")
    out.extend(["","All individual launch-to-finish ratios for combined vs direct and combined vs schema.","",
                "| Rotation | Direct / combined | Schema / combined |","|---:|---:|---:|"])
    for i,g in enumerate(r["rounds"],1):
        total=lambda k:sum(g[f][k]["launch_s"] for f in fields)
        out.append(f"| {i} | {total('direct')/total('combined'):.3f}× | {total('schema')/total('combined'):.3f}× |")
    return "\n".join(out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",nargs="+",type=Path)
    p.add_argument("--detached",action="store_true",help="Allow an archived report without its local journal")
    args=p.parse_args()
    for path in args.reports:
        r=audit.load(path)
        validate(r)
        journal=path.with_suffix(path.suffix+".rows")
        if journal.exists() or not args.detached:
            records=[json.loads(line,object_pairs_hook=audit.unique) for line in journal.read_bytes().splitlines()]
            expected=[dict(round=i,**x) for i,g in enumerate(r["rounds"],1) for arms in g.values() for x in arms.values()]
            require(records==expected,"Journal disagreement")
        print(summary(r)+"\n")


if __name__=="__main__":
    main()
