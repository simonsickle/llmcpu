"""Build a measured proof or gate timing on a completed exact-score proof."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import subprocess
import tempfile

import capture
from capture import require
import screen

MARKERS={"llmcpu verification order 15","llmcpu MXFP4 rows AVX-512 VNNI",
         "llmcpu Q8_0 rows AVX-512 VNNI","llmcpu Q4_0 raw rows AVX-512 VNNI"}
PHASES={"proof":["DSG"],"time":["DG","DG","GD"]}  # warm-up pass then AB, BA


def inputs(control,draft):
    log=json.loads(draft)
    screen.validate(control,log)
    return {r["key"]:(r,s["steps"]) for r,s in zip(screen.rows(control),log["runs"],strict=True)}


def plan(keys,phase):
    for i,sequence in enumerate(PHASES[phase]):
        for key in keys:
            for mode in sequence:
                yield i,key,mode


def extract(rec,reference,steps,policy,mode,proof):
    prefix=rec["key"]+" "+mode
    require(rec["mode"]==mode and rec["total_us"]>rec["ttft_us"]>0 and rec["draft_reset_us"]>=0,
            prefix+" backend or timing")
    require(rec["peak_kib"]>0 and len(rec["faults"])==2 and min(rec["faults"])>=0,prefix+" memory")
    output=reference["output"]
    committed=[rec["first"]]
    history=[rec["first"]]
    expected=[]
    widths=[]
    measured=rec["draft_reset_us"]
    for g in rec["groups"]:
        idx=len(committed)-1
        remain=len(output)-1-idx
        require(remain>0,prefix+" unexpected trailing evaluation")
        want=screen.select(steps[idx],remain,policy) if mode!="D" else []
        require(g["guess"]==want and len(g["rows"])==1+len(want),prefix+f" proposal changed at {idx}")
        winners=[r[0] for r in g["rows"]]
        accepted=screen.accepted(want,winners)
        require(g["accept"]==accepted and accepted<len(g["rows"])<=remain,prefix+" acceptance")
        require(g["target_us"]>0 and g["draft_us"]>=0 and (mode!="D" or not g["draft_us"]),
                prefix+" invalid call timing")
        measured+=g["target_us"]+g["draft_us"]
        committed.extend(g["rows"][:accepted+1])
        history.extend(g["rows"])
        expected.append((want,accepted))
        if mode=="G" and want:
            widths.append(1+len(want))
    for winner,h in history:
        require(type(winner) is int and 0<=winner<201088 and
                ((proof and re.fullmatch("[0-9a-f]{64}",h)) or (not proof and h=="")),
                prefix+" score fingerprint")
    require([r[0] for r in committed]==output,prefix+" changed target ID")
    # Consecutive integer microsecond readings may differ from the whole by one.
    require(measured<=rec["total_us"]-rec["ttft_us"]+1,prefix+" timer accounting")
    return committed,history,expected,widths


def audit(control,draft,raw,prior=None):
    records=inputs(control,draft)
    phase=raw["phase"]
    proof=phase=="proof"
    keys=raw["keys"]
    require(keys in [list(records),[k for k,(r,_) in records.items() if r["role"]=="dev"],
                     [k for k,(r,_) in records.items() if r["role"]!="dev"]] and keys,"Selection")
    policy=raw["policy"]
    require(policy in screen.POLICIES and raw["workers"]==[0,2,4],"Configuration")
    require(raw["control"]==sha256(control).hexdigest() and raw["screen"]==sha256(draft).hexdigest()
            and raw["target"]==capture.SHA and raw["assistant"]==screen.SMOL_SHA,"File identities")
    require(raw["setup_us"]>=raw["target_us"]+raw["assistant_us"]>0,"Missing setup")
    require(bool(prior)!=proof,"Proof lineage")
    if prior:
        require(raw["proof"]==sha256(prior).hexdigest(),"Wrong proof")
        earlier=json.loads(prior)
        audit(control,draft,earlier)
        require(all(earlier[k]==raw[k] for k in ("keys","policy","exe","target","assistant","control","screen")),
                "Evidence from a different pipeline")
    emitted={}
    branches={}
    schedules={}
    widths=[]
    counts=Counter()
    for (index,key,mode),rec in zip(plan(keys,phase),raw["runs"],strict=True):
        require(rec["pass"]==index and rec["key"]==key,"Order")
        chosen,all_rows,events,groups=extract(rec,*records[key],policy,mode,proof)
        require(emitted.setdefault(key,chosen)==chosen,key+" committed scores differ from direct")
        if mode!="D":
            require(branches.setdefault(key,all_rows)==all_rows,key+" wrong-history singleton/grouped drift")
            require(schedules.setdefault(key,events)==events,key+" inconsistent choices")
        widths.extend(groups)
        if mode=="G" and not index:
            counts["outputs"]+=len(chosen)
            counts["rows"]+=len(all_rows)
            counts["groups"]+=len(groups)
            counts["hits"]+=sum(n for _,n in events)
            counts["offers"]+=sum(len(t) for t,_ in events)
    require(widths and MARKERS<=set(raw["markers"]),"No grouped verification or missing backend marker")
    require(raw["verified"]==(widths if proof else []),"Verification trace mismatch")
    return counts


def run(a,control,draft,prior):
    refs=inputs(control,draft)
    sys.path.insert(0,str(a.repo.resolve()/"scripts"))
    import local
    import weight_cache
    phase="time" if prior else "proof"
    keys=[k for k,(r,_) in refs.items() if a.scope=="all" or (a.scope=="dev")==(r["role"]=="dev")]
    require(keys,"Empty prompt set")
    exe=a.exe.resolve(strict=True)
    large=local.resolve_model(capture.TARGET)
    smol=local.resolve_model(screen.SMOL)
    files=[exe,large,smol]
    before=[weight_cache.identity(p) for p in files]
    require(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    log=dict(phase=phase,keys=keys,workers=[0,2,4],policy=a.policy,control=sha256(control).hexdigest(),
             screen=sha256(draft).hexdigest(),exe=weight_cache.sha256(exe),target=capture.SHA,
             assistant=screen.SMOL_SHA,runs=[])
    if prior:
        proof=json.loads(prior)
        audit(control,draft,proof)
        require(all(proof[k]==log[k] for k in ("policy","keys","exe","target","assistant","control","screen")),
                "Proof differs from timing request")
        log["proof"]=sha256(prior).hexdigest()
    require(weight_cache.sha256(large)==capture.SHA and weight_cache.sha256(smol)==screen.SMOL_SHA,
            "Model integrity")
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    env.update(LLMCPU_STOCK="0",LLMCPU_STABLE="15",LLMCPU_TRACE="1",LLMCPU_AVX512="1")
    if not prior:
        env["LLMCPU_TEST_IDS"]="1"
    depth,gap,cap=screen.POLICIES[a.policy]
    require(depth==cap,"Unexpected rollout")
    with tempfile.TemporaryFile(mode="w+t") as stderr:
        command=[exe,large,smol,phase,str(depth),str(int(gap))]
        with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,
                              text=True,env=env,bufsize=1) as p:
            def read():
                line=p.stdout.readline()
                if not line:
                    stderr.seek(0)
                    raise RuntimeError(stderr.read()[-3000:])
                return json.loads(line)
            try:
                log.update(read())
                for index,key,mode in plan(keys,phase):
                    r=refs[key][0]
                    # The child never receives the control completion, draft transcript or cache.
                    command=[mode,len(r["prompt"]),len(r["output"]),*r["prompt"]]
                    p.stdin.write(" ".join(map(str,command))+"\n")
                    p.stdin.flush()
                    rec=read()
                    rec.update({"pass":index,"key":key})
                    log["runs"].append(rec)
                    print(index,key,mode,len(rec["groups"]),rec["total_us"],"us",flush=True)
                p.stdin.write("Q\n")
                p.stdin.close()
                require(not p.stdout.read() and p.wait(timeout=30)==0,"Malformed verifier shutdown")
            finally:
                if p.poll() is None:
                    p.kill()
        stderr.seek(0)
        markers=[line.strip() for line in stderr if line.startswith("llmcpu ")]
    log["markers"]=sorted(set(s for s in markers if "verified batch" not in s))
    log["verified"]=[int(s.split()[-1]) for s in markers if s.startswith("llmcpu verified batch ")]
    require(before==[weight_cache.identity(p) for p in files],"Changed model or executable")
    return log


def stats(raw,counts):
    print("First pass",dict(counts))
    if raw["phase"]!="time":
        print("Verified FP32 logits per branch",201088*counts["rows"])
        return
    for ipass in (1,2):
        for mode in "DG":
            rows=[r for r in raw["runs"] if r["pass"]==ipass and r["mode"]==mode]
            prep=sum(r["ttft_us"] for r in rows)
            total=sum(r["total_us"] for r in rows)
            calls=[g for r in rows for g in r["groups"]]
            helper=sum(r["draft_reset_us"] for r in rows)+sum(g["draft_us"] for g in calls)
            print(ipass,mode,"prefill_us",prep,"decode_us",total-prep,"draft_us",helper,
                  "total_us",total,"major_faults",sum(r["faults"][1] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--exe",type=Path,default=Path("build/oss50-proposal/verify"))
    p.add_argument("--control",type=Path,default=Path(screen.PILOT))
    p.add_argument("--draft",type=Path,required=True)
    p.add_argument("--policy",choices=list(screen.POLICIES),default="one-gap3")
    p.add_argument("--scope",choices=("dev","held","all"),default="all")
    p.add_argument("--time-after",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--audit",type=Path)
    a=p.parse_args()
    control=a.control.read_bytes()
    draft=a.draft.read_bytes()
    prior=a.time_after.read_bytes() if a.time_after else None
    if a.audit:
        log=json.loads(a.audit.read_bytes())
    else:
        require(not a.out.exists() and a.out.parent.is_dir(),"Use a fresh output file")
        log=run(a,control,draft,prior)
        with a.out.open("x") as f:
            json.dump(log,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    stats(log,audit(control,draft,log,prior))
