"""Verify all three Qwen3 4B arms before measuring the same singleton trajectories."""
import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
from statistics import median
import sys

import generate as gen

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(gen.BASE))
import run as r
from run import eq, need

MODEL = "qwen3-4b"
MODES = ("plain", "pair", "quad")
LENGTHS = (2048, 3584)
FILES = ("inputs.sha256", "build.sh", "kernel.inc", "bridge.cpp", "guard.inc", "generate.py")
NEGATIVE = ("absent","QUAD_TEST=0","QUAD_TEST=01","KV512=0","GROUPED_KV=0","AVX512=0",
            "AVX512=256","VNNI=0","STOCK=1","NO_F32=1")
GOOD = "PASS four-head attention 12 layouts and masks, 36 chunks, 149760 FP32 per arm, 254192 rows"
OFF = "PASS four-head dispatch disabled"
BINARY = {
    "quad.cpp":"bd44e2236816aeacbd8b21b780de33dcbc71cbc81b2b716b2f8a4d2733222c59",
    "reducer.inc":"289a2e3336cedd42144fa584a9995ce62320f6e9791d386b415cd6944ca1023f",
    "bridge.o":"4dedbcdda364b6f3a7e05ed4698f9fde27cc48214ba21407bf2e00632136692c",
    "quad":"421914974592ce203a9ecf886d6ac2e820df055d9789c8e7ab4bc973f035dffc",
}


def setup(check, prefix):
    need(type(check) is bool and type(prefix) is int and prefix in (0,*LENGTHS),"Lengths or phase")
    cfg = r.settings(MODEL, prefix, check)
    cfg["lengths"] = list(LENGTHS) if not prefix else [prefix]
    del cfg["first"]
    cfg["env"] = {**r.environment("wide" if check else "time"), "LLMCPU_QUAD_TEST":"1"}
    need(Counter(gen.ORDERS)==Counter({t:2 for t in itertools.permutations(range(3))}),
         "Every triplet must occur twice")
    cfg.update(arms=list(MODES), order=[] if check else gen.ORDERS, wall="CLOCK_MONOTONIC_RAW",
               process="CLOCK_PROCESS_CPUTIME_ID", controller=r.digest(HERE/"compare.py"))
    return cfg


def build(work):
    hashes = r.hashes(work/"binary.sha256")
    for f in ("quad", "bridge.o", "quad.cpp", "reducer.inc"):
        need(hashes[f]==r.digest(work/f),"Changed compiled artifact "+f)
    eq(hashes["reducer.inc"], r.sha(gen.reducer()), "Different b13171 reducer")
    logs = r.hashes(work/"guards.sha256")
    evidence = {}
    for name in (*NEGATIVE, "positive"):
        f = "guards/"+name+".log"
        data = (work/f).read_bytes()
        eq(r.sha(data),logs[f],"Guard log changed")
        evidence[f] = data.decode()
    return dict(binary=hashes, drivers=r.hashes(work/"drivers.sha256"), guards=evidence,
                guard_sha256=logs, inputs=r.hashes(HERE/"inputs.sha256"),
                static=r.hashes(gen.BASE/"static.sha256"))


def verify_build(record):
    eq(record["binary"],BINARY,"Expected pinned replay program and b13171 reducer")
    eq(record["binary"]["quad.cpp"],r.sha(gen.probe()),"Changed single-process driver")
    logs = {}
    for name in (*NEGATIVE, "positive"):
        f = "guards/"+name+".log"
        logs[f] = record["guards"][f]
        lines = [line for line in logs[f].splitlines() if line.startswith(("PASS ","FAIL "))]
        eq(lines,[GOOD if name=="positive" else OFF],"Missing native guard evidence")
    inputs = r.hashes(HERE/"inputs.sha256")
    for f in ("probe.cpp","run.py","source.sha256","static.sha256"):
        eq(inputs["results/desktop/kv-wide/probe/"+f], r.digest(gen.BASE/f),"Changed released probe "+f)
    eq(record,dict(binary=record["binary"],drivers={name:r.digest(HERE/name) for name in FILES},
                   guards=logs,guard_sha256={name:r.sha(text.encode()) for name,text in logs.items()},
                   inputs=inputs,static=r.hashes(gen.BASE/"static.sha256")),"Build or guards changed")


def set_as_list(d):
    need(type(d) is dict,"Expected an object")
    return sorted(d)


def schedule(check):
    for arm in range(3):
        yield -1,arm,arm
    if not check:
        for triplet,order in enumerate(gen.ORDERS):
            for place,arm in enumerate(order):
                yield triplet,place,arm
    for place in range(3):
        yield -2,place,2-place


def coverage(n, mode, step):
    expected = [0]*9
    expected[mode] = 36*3
    rows = 36*8*(n+step+1)
    if mode==1:
        expected[7:9] = [rows*2]*2
    if mode==2:
        expected[3:5] = [rows]*2
    return expected


def records(cfg, result):
    header = result["header"]
    ids = header["tokens"]
    need(type(ids) is list and len(ids)==max(cfg["lengths"]) and
         all(type(x) is int and 0<=x<r.WIDTH for x in ids),"Invalid tokenized input")
    eq(header,dict(tokens=ids,heads=32,kv_heads=8,layers=36,phase="check" if cfg["check"] else "time"),
       "Unexpected model geometry")
    eq(set_as_list(result),["events","header","rows"],"Process record fields")
    if cfg["check"]:
        events = result["events"]
        need(type(events) is list and all(type(s) is str and s.startswith("llmcpu ") for s in events)
             and events.count(r.GROUP)==1 and r.MODELS[MODEL][-1] in events,
             "Need both grouped control and mapped Q4_K dispatch")
    else:
        eq(result["events"],[],"Timed process should suppress tracing")
    plan = list(schedule(cfg["check"]))
    rows = result["rows"]
    need(type(rows) is list and len(rows)==(len(plan)+1)*len(cfg["lengths"]),"Unexpected replay length")
    it = iter(rows)
    fingerprints = {}
    base = 0
    for n in cfg["lengths"]:
        top = None
        for triplet,place,mode in plan:
            row = next(it)
            need(set(row)==set("prefix pair place mode top hits wall_ns cpu_ns usage".split()),"Row fields")
            eq([row[k] for k in ("prefix","pair","place","mode")],[n,triplet,place,mode],"Schedule")
            if top is None:
                top = row["top"]
                need(type(top) is list and len(top)==r.STEPS+1 and
                     all(type(x) is int and 0<=x<r.WIDTH for x in top),"Greedy history")
            eq(row["top"],top,"Changed greedy history")
            count = triplet<0
            eq(row["hits"],[coverage(n,mode,i) for i in range(r.STEPS)] if count else [],"Kernel coverage")
            for f in ("wall_ns","cpu_ns"):
                clocks = row[f]
                need(type(clocks) is list and len(clocks)==(0 if count else r.STEPS) and
                     all(type(v) is int and v>0 for v in clocks),"Graph timing")
            u = row["usage"]
            need(type(u) is list and len(u)==4 and all(type(v) is int and v>=0 for v in u) and
                 (not count or not any(u)),"Resource counters")
        final = next(it)
        scores = final["scores"]
        eq(final,dict(prefix=n,base=base,scores=scores),"Unaligned prefill")
        need(type(scores) is list and len(scores)==r.STEPS+1 and all(r.valid_hash(x) for x in scores),
             "Output fingerprints")
        fingerprints[n] = (top,scores)
        base = n
    return ids,fingerprints


def summarize(cfg, result):
    if cfg["check"]:
        return dict(values_per_arm=len(cfg["lengths"])*(r.STEPS+1)*r.WIDTH,
                    upstream_fp32=len(cfg["lengths"])*r.STEPS*r.WIDTH)
    table = {}
    for n in cfg["lengths"]:
        rows = [x for x in result["rows"] if x["prefix"]==n and x.get("pair",-1)>=0]
        out = {}
        for key in ("wall_ns","cpu_ns"):
            times = [[sum(row[key]) for row in rows if row["mode"]==mode] for mode in range(3)]
            stats = {"median_ms":{mode:median(t)/r.STEPS/1e6 for mode,t in zip(MODES,times,strict=True)}}
            for i,j in ((0,2),(1,2),(0,1)):
                a,b = times[i],times[j]
                ratios = [x/y for x,y in zip(a,b,strict=True)]
                rel = [order.index(i)<order.index(j) for order in gen.ORDERS]
                mid = median(ratios)
                stats[MODES[i]+"_over_"+MODES[j]] = dict(paired=mid,wins=sum(v>1 for v in ratios),
                    mad=median(abs(v-mid) for v in ratios),combined=sum(a)/sum(b),
                    baseline_first=median(v for v,f in zip(ratios,rel,strict=True) if f),
                    candidate_first=median(v for v,f in zip(ratios,rel,strict=True) if not f),ratios=ratios)
            out[key]=stats
        table[str(n)]=out
    return table


def match_primary(raw, cfg, ids, fingerprints):
    base = r.read(raw)
    need(base["settings"]["check"] is True and base["settings"]["model"]==MODEL,"Need 4B check")
    older, ref = r.verify(base)
    eq(ids,older[:len(ids)],"Primary prompt tokens")
    eq(fingerprints,{n:ref[n] for n in cfg["lengths"]},"Different primary scores")
    return [entry for entry in base["upstream"] if entry["prefix"] in cfg["lengths"]]


def verify(doc, proof=None, primary=None):
    need(set(doc)==set("settings build process proof_sha256 primary_sha256 upstream summary".split()),
         "Unexpected record fields")
    cfg = doc["settings"]
    eq(cfg,setup(cfg["check"],cfg["prefix"]),"Configuration")
    verify_build(doc["build"])
    ids,fp = records(cfg,doc["process"])
    eq(doc["primary_sha256"],r.sha(primary) if primary else None,"Primary identity")
    if cfg["check"]:
        need(proof is None and doc["proof_sha256"] is None,"Unexpected prior proof")
        expected = (match_primary(primary,cfg,ids,fp) if primary else
                    [r.reference(n,ids,fp[n][0],item["stream_sha256"])
                     for n,item in zip(cfg["lengths"],doc["upstream"],strict=True)])
        eq(doc["upstream"],expected,"Independent reference")
    else:
        need(proof and doc["proof_sha256"]==r.sha(proof) and doc["upstream"]==[],"Need score comparison")
        original = r.read(proof)
        eq(original["settings"],setup(True,cfg["prefix"]),"Incompatible proof")
        eq(original["build"],doc["build"],"Different checker build")
        eq(verify(original,primary=primary),(ids,fp),"Timed results changed")
    eq(doc["summary"],summarize(cfg, doc["process"]),"Statistics changed")
    return ids,fp


def capture(args, proof, primary):
    check = args.action=="check"
    need(check==(proof is None),"Supply --proof only for timing")
    need(args.work and args.out.parent.is_dir() and not args.out.exists() and not args.out.is_symlink(),
         "Use --work and a fresh --out")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Use CPUs 0,2,4")
    cfg = setup(check, args.prefix or (0 if check else r.read(proof)["settings"]["prefix"]))
    work = args.work.resolve(strict=True)
    linked = build(work)
    verify_build(linked)
    if proof is not None:
        earlier = r.read(proof)
        eq(earlier["settings"],setup(True,cfg["prefix"]),"Incompatible proof")
        eq(earlier["build"],linked,"Proof binary")
        verify(earlier,primary=primary)
    if primary:
        earlier = r.read(primary)
        need(earlier["settings"]["model"]==MODEL and earlier["settings"]["check"] is True and
             set(cfg["lengths"])<=set(earlier["settings"]["lengths"]),"Incompatible earlier primary")
        r.verify(earlier)
    filename,size,expected,*_ = r.MODELS[MODEL]
    model = (Path("models")/MODEL/filename).resolve(strict=True)
    exe = work/"quad"
    checker = Path("build/upstream/bin/check-desktop-logits")
    paths = [model,exe,*([args.proof] if proof else []),*([args.primary] if primary else [])]
    if check and not primary:
        paths.append(checker)
        eq(r.digest(checker),r.UPSTREAM,"Unexpected independent binary")
    before = [r.identity(p) for p in paths]
    need(model.stat().st_size==size and r.digest(model)==expected,"Different model")
    doc = dict(settings=cfg, build=linked, primary_sha256=r.sha(primary) if primary else None,
               proof_sha256=r.sha(proof) if proof else None, upstream=[])
    fd = os.memfd_create("quad73") if check else None
    try:
        data,events = r.invoke([exe,model,MODEL,args.action,str(fd if check else -1),str(cfg["prefix"])],
                               cfg["env"],r.text(),fd)
        rows = [r.read(line) for line in data.splitlines()]
        doc["process"] = dict(header=rows[0],rows=rows[1:],events=events)
        ids,fp = records(cfg,doc["process"])
        print("All three paths matched for",cfg["lengths"],"at all",r.STEPS,"steps",flush=True)
        if check:
            block = (r.STEPS+1)*r.ROW
            eq(os.fstat(fd).st_size,block*len(cfg["lengths"]),"Reference size")
            for j,n in enumerate(cfg["lengths"]):
                raw = os.pread(fd,block,j*block)
                eq([r.sha(raw[i*r.ROW:(i+1)*r.ROW]) for i in range(r.STEPS+1)], fp[n][1],
                   "Reference bytes")
                if not primary:
                    doc["upstream"].append(r.upstream(checker,model,fd,n,j,ids,fp[n]))
                    print("Fresh upstream comparison",n,r.STEPS*r.WIDTH,"values",flush=True)
            if primary:
                doc["upstream"] = match_primary(primary,cfg,ids,fp)
                print("Matched scores linked to earlier upstream comparison",r.sha(primary),flush=True)
    finally:
        if fd is not None:
            os.close(fd)
    eq(before,[r.identity(p) for p in paths],"Changed input")
    eq(build(work),linked,"Changed build")
    if proof:
        need(args.proof.read_bytes()==proof,"Changed proof file")
    if primary:
        need(args.primary.read_bytes()==primary,"Changed primary file")
    doc["summary"] = summarize(cfg,doc["process"])
    verify(doc,proof,primary)
    with args.out.open("x") as f:
        json.dump(doc,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","time","audit","preflight"))
    parser.add_argument("--work",type=Path)
    parser.add_argument("--primary",type=Path,help="Earlier b13171-linked 4B kvbench65 check")
    parser.add_argument("--proof",type=Path,help="This driver's score comparison")
    parser.add_argument("--out",type=Path,help="New report path, or existing report for audit")
    parser.add_argument("--prefix",type=int,choices=LENGTHS,help="One length, otherwise both")
    args = parser.parse_args()
    if args.action=="preflight":
        need(args.work and not (args.out or args.proof or args.primary or args.prefix),"Use --work only")
        verify_build(build(args.work))
        for phase in (True, False):
            setup(phase,0)
        print("PASS replay build, kernels, eleven native guards and balanced triplets")
        return
    need(args.out,"Require --out")
    proof = args.proof.read_bytes() if args.proof else None
    primary = args.primary.read_bytes() if args.primary else None
    if args.action=="audit":
        doc = r.read(args.out.read_bytes())
        verify(doc,proof,primary)
    else:
        doc = capture(args,proof,primary)
    if doc["settings"]["check"]:
        stats=doc["summary"]
        print("PASS",stats["values_per_arm"],"FP32 per arm,",stats["upstream_fp32"],"linked to b13171")
    else:
        for n,stats in doc["summary"].items():
            for metric,data in stats.items():
                print(n,metric,"ms per token",json.dumps(data["median_ms"],sort_keys=True))
                for key,value in data.items():
                    if key!="median_ms":
                        print(key,f'{value["paired"]:.4f}x {value["wins"]}/12 wins, '
                              f'first {value["baseline_first"]:.4f}x second {value["candidate_first"]:.4f}x, '
                              f'total {value["combined"]:.4f}x')
        print("PASS balanced singleton triplets with exact score comparisons")


if __name__=="__main__":
    try:
        main()
    except (ValueError,OSError,TypeError,KeyError,IndexError) as exc:
        raise SystemExit("DECLINED quad comparison. "+str(exc)) from exc
