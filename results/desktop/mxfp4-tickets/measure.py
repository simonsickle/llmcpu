"""Measure row scheduling on CPU-only GPT-OSS-shaped expert graphs."""
from pathlib import Path
from hashlib import file_digest, sha256
from statistics import median
import argparse
import json
import os
import subprocess
import derive

HERE = Path(__file__).resolve().parent
WIDTHS = (0, 64, 160, 320, 480, 960)
NAMES = dict(single=(1,0), **{f"pair{i}":(2,i) for i in range(5)})
ORDER = (0,1,5,2,4,3)
CPUS = [0,2,4]
SCORES = 72 * 4 * 2880
MARKERS = {"llmcpu MXFP4 AVX-VNNI", "llmcpu MXFP4 rows AVX-512 VNNI"}


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def sources():
    return {name:digest(HERE/name) for name in ("measure.py", "build.sh", "derive.py")}


def exact(a, b, name):
    def encode(v):
        return json.dumps(v, sort_keys=True, allow_nan=False)
    need(encode(a)==encode(b), name)


def unique(items):
    out = dict(items)
    need(len(out)==len(items), "Duplicate JSON key")
    return out


def bins(directory, base):
    def files(name):
        rows = (directory/name).read_text().splitlines()
        result = {}
        for row in rows:
            checksum, filename = row.split("  ",1)
            path = Path(filename)
            need(path.name not in result and digest(path)==checksum, "Build input changed")
            result[path.name] = checksum
        return result
    inputs = files("inputs.sha256")
    fileset = {"derive.py","graph.cpp","build.sh","widths.cpp","libggml-cpu.a","libggml.a","libggml-base.a"}
    need(set(inputs)==fileset and inputs["graph.cpp"]==digest(base)==derive.BASE, "Build recipe mismatch")
    need(inputs["derive.py"]==digest(HERE/"derive.py") and inputs["build.sh"]==digest(HERE/"build.sh"),
         "Rebuild the comparison binaries")
    need(inputs["widths.cpp"]==digest(directory/"widths.cpp")==sha256(derive.edited(base.read_text()).encode()).hexdigest(),
         "Generated source changed")
    outputs = files("outputs.sha256")
    exact(outputs, {name:digest(directory/name) for name in ("probe","sweep")}, "Binary path mismatch")
    return {**inputs, **outputs}


def synthetic(key, order):
    n, shared = NAMES[key]
    active = n*4-shared
    masks = []
    for layer in range(24):
        shift = {"first":0,"last":active-shared,"rotate":layer}[order]
        def mask(ranks):
            value = sum(1 << ((i+shift)%active) for i in ranks)
            return f"{value:08x}"
        masks.append([mask(range(4)), mask((*range(shared),*range(4,active))) if n==2 else "00000000"])
    return {"case":key, "order":order, "inputs":n, "masks":masks}


def shape(spec):
    n = spec["inputs"]
    masks = spec["masks"]
    need(type(n) is int and n in (1,2) and isinstance(masks,list) and len(masks)==24, "Route shape")
    if spec["order"] != "observed":
        exact(spec, synthetic(spec["case"],spec["order"]), "Synthetic masks")
    else:
        need(n==2 and type(spec["step"]) is int and spec["step"]>=0 and
             len(bytes.fromhex(spec["file_sha256"]))==32, "Mask source")
    shared=0
    for x,y in masks:
        a,b = int(x,16),int(y,16)
        need(0<=a<2**32 and 0<=b<2**32 and x==f"{a:08x}" and y==f"{b:08x}" and
             a.bit_count()==4 and b.bit_count()==4*(n-1), "Expected four distinct experts per input")
        shared += (a & b).bit_count()
    return dict(kind="shape", inputs=n, shared=shared, banks=72, distinct_bytes=(96*n-shared)*3*4406400)


def panels(spec, width):
    shared=spec["shared"]
    return [3*(96*spec["inputs"]-2*shared)*(2880//(width or 64)), 3*shared*(2880//(width or 16))]


def check_run(record):
    spec, rounds, reps = (record[k] for k in ("spec","rounds","reps"))
    need(type(spec) is dict and type(rounds) is type(reps) is int, "Case controls")
    need(rounds in (0,6,12) and (reps==0 if not rounds else reps in (2,4,6,8)), "Timing controls")
    exact(record["cpus"], CPUS, "Worker count")
    exact(record["source"], sources(), "Unrecognized harness")
    ids = record["build"]
    need(set(ids)=={"derive.py","build.sh","graph.cpp","widths.cpp","libggml-cpu.a","libggml.a",
                    "libggml-base.a","probe","sweep"} and ids["probe"]!=ids["sweep"], "Build fingerprints")
    for name, h in ids.items():
        need(len(h)==64 and bytes.fromhex(h).hex()==h, "Malformed hash")
        if name in ("derive.py","build.sh"):
            need(h==digest(HERE/name), "Build source changed")
    need(ids["graph.cpp"]==derive.BASE, "Graph oracle changed")
    expect = shape(spec)
    scores = spec["inputs"]*SCORES
    for name in ("probe", "sweep"):
        mode = record[name]
        if name=="sweep" and not rounds:
            need(mode is None, "Timing in a check-only run")
            continue
        exact(mode["events"], sorted(MARKERS), "Unexpected MXFP4 markers")
        exact(mode["rows"][0], dict(kind="masks",values=spec["masks"]), "Actual expert masks")
        exact(mode["rows"][1], expect, "Shape, physical bank count or unique bytes")
    checks = [dict(kind="check", width=w, variant=v, mask=21, panels=panels(expect,w), calls=216, scores=scores)
              for w in WIDTHS+WIDTHS[::-1] for v in (0,1)]
    exact(record["probe"]["rows"][2:], checks, "Preparation counts, worker placement or graph order")
    result = dict(comparisons=len(checks)*scores)
    if not rounds:
        return result
    rows = record["sweep"]["rows"][2:]
    need(len(rows)==rounds*6, "Missing rounds")
    times = []
    for r in range(rounds):
        grouped = {}
        for pos in range(6):
            w = WIDTHS[(ORDER[pos]+r)%6]
            row = rows[r*6+pos]
            vals = row["ns"]
            need(isinstance(vals,list) and len(vals)==reps and all(type(v) is int and v>0 for v in vals), "Duration")
            exact(row, dict(kind="sample",round=r+1,width=w,scores=(reps+2)*scores,ns=vals),
                  "Schedule order, coverage or sample fields")
            grouped[w] = median(vals)
        times.append(grouped)
    result["comparisons"] += (12 + len(rows)*(reps+2))*scores
    result["timed"] = len(rows)*reps*scores
    result["by_width"] = []
    for w in WIDTHS:
        ratios = [t[0]/t[w] for t in times]
        before, after = [], []
        for t,v in zip(times, ratios, strict=True):
            (before if list(t).index(w) < list(t).index(0) else after).append(v)
        result["by_width"].append(dict(width=w, panels=panels(expect,w), graph_ms=median(t[w] for t in times)/1e6,
                                        paired=median(ratios), wins=sum(v>1 for v in ratios),
                                        baseline_first=median(after), wider_first=median(before) if before else None,
                                        ratios=ratios))
    return result


def verify(record):
    need(set(record)=={"spec","rounds","reps","cpus","source","build","probe","sweep","summary"},
         "Record fields")
    exact(record["summary"], check_run(record), "Derived results")
    return record


def read(path):
    return verify(json.loads(path.read_bytes(),object_pairs_hook=unique))


def observed(path, step):
    masks = json.loads(path.read_bytes(),object_pairs_hook=unique)["masks"]
    need(type(step) is int and 0<=step<len(masks)-1, "Invalid adjacent pair")
    return {"case":"pair", "order":"observed", "inputs":2, "file_sha256":digest(path), "step":step,
            "masks":[list(pair) for pair in zip(masks[step], masks[step+1], strict=True)]}


def launch(directory, mode, spec, rounds=0, reps=0):
    env = dict(PATH=os.environ["PATH"], LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="1")
    n = spec["inputs"]
    cmd = [directory/mode, str(n), str(rounds), str(reps)]
    masks = "".join(" ".join(bits[:n])+"\n" for bits in spec["masks"])
    trial = subprocess.run(cmd, env=env, input=masks, text=True, capture_output=True, timeout=600)
    need(trial.returncode==0, f"{mode} status {trial.returncode} {trial.stderr[-1000:]}")
    trace = [s for s in trial.stderr.splitlines() if "MXFP4" in s]
    return dict(events=sorted(trace), rows=[json.loads(s,object_pairs_hook=unique) for s in trial.stdout.splitlines()])


def run(args):
    need(args.bin and args.base and args.out.parent.is_dir() and not args.out.exists(), "Use a new report")
    need((args.case is not None) != (args.routes is not None), "Choose a synthetic case or a routing trace")
    if args.routes:
        need(not args.order, "Actual masks already determine order")
        spec = observed(args.routes,args.step)
    else:
        need(args.step is None, "No step for synthetic masks")
        spec = synthetic(args.case,args.order or "first")
    shape(spec)
    need(sorted(os.sched_getaffinity(0))==CPUS, "Use taskset -c 0,2,4")
    identity = bins(args.bin, args.base)
    rounds, reps = (0,0) if args.probe else (args.rounds,args.reps)
    record = dict(spec=spec, rounds=rounds, reps=reps, cpus=CPUS, source=sources(),
                  build=identity, probe=launch(args.bin, "probe", spec), sweep=None)
    check_run(dict(record, rounds=0, reps=0))
    if rounds:
        record["sweep"] = launch(args.bin, "sweep", spec, rounds, reps)
    if args.routes:
        exact(spec, observed(args.routes,args.step), "Route source changed")
    need(sorted(os.sched_getaffinity(0))==CPUS and identity==bins(args.bin,args.base), "Changed affinity or files")
    record["summary"] = check_run(record)
    verify(record)
    with args.out.open("x") as f:
        json.dump(record, f, allow_nan=False, indent=2)
        f.write("\n")
    return read(args.out)


def show(record):
    res = record["summary"]
    spec = record["spec"]
    print(spec["case"], spec["order"], spec.get("step",""), res["comparisons"], "FP32 values checked")
    for row in res.get("by_width", []):
        before, after = row["baseline_first"], row["wider_first"]
        print(f"{row['width']:>3}  {sum(row['panels']):>5} panels {row['graph_ms']:>8.3f} ms "
              f"{row['paired']:.4f}x {row['wins']}/{record['rounds']}  " +
              (f"control first {before:.4f}x wider first {after:.4f}x" if after else "baseline"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--audit",nargs="+",type=Path)
    p.add_argument("--base",type=Path)
    p.add_argument("--bin",type=Path)
    p.add_argument("--case",choices=NAMES)
    p.add_argument("--order",choices=("first","last","rotate"))
    p.add_argument("--routes",type=Path)
    p.add_argument("--step",type=int)
    p.add_argument("--probe",action="store_true")
    p.add_argument("--rounds",type=int,choices=(6,12),default=6)
    p.add_argument("--reps",type=int,choices=(2,4,6,8),default=4)
    args=p.parse_args()
    if args.audit:
        records = list(map(read,args.audit))
        need(all(r["build"]==records[0]["build"] for r in records),"Mixed builds")
        for rec in records:
            if rec["spec"]["order"]=="observed":
                need(args.routes, "Supply the original --routes file")
                exact(rec["spec"], observed(args.routes,rec["spec"]["step"]), "Wrong route masks")
            show(rec)
    else:
        show(run(args))
