"""Paired, fixed-continuation AVX-512 singleton Granite routing pilot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/q40-split/profile.cpp").is_file())
PARENT = ROOT/"results/desktop/q40-split"
BASE = {"profile.cpp":"c7d71ddd36afa52aa6128a5270d0903a80e4047f49faa27b4d5dd27559891c31",
        "experiment.py":"2885ce1799ce2cc49ced8e17f3d8797da123075fff340c0cc20e38b61a2e148b"}
for path, expected in BASE.items():
    if hashlib.sha256((PARENT/path).read_bytes()).hexdigest() != expected:
        raise ValueError("Changed profiler helper " + path)
sys.path.insert(0, str(PARENT))
import experiment as old
from experiment import digest, identity, load, need
MODEL = "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"
SCOPES = {"all":7, "q4":3, "q6":4, "gate":1, "down":6, "down4":2}
META = dict(model="granite-moe", cpus=[0,2,4], threads=3, strict=True, gpu_layers=0,
            scheduler="ABBA/BAAB", warmup=["off","on"], scores="all FP32 bytes for every step",
            clock="llama_process + synchronize per token", prompt_tokens=128,
            call_order=["Q4_K gate/up","Q4_K down","Q6_K down"])


def source():
    ref = (PARENT/"profile.cpp").read_text()
    def cut(start, end):
        i = ref.index(start)
        return ref[i:ref.index(end,i)]
    return "\n".join([cut('#include "llama.h"', "struct llmcpu_row;"),
                      (HERE/"measure.inc").read_text(),
                      cut("Counts & local_counts() {", "} // namespace"),
                      cut("using ns=long long;", "struct Sample {"),
                      (HERE/"pilot.inc").read_text()])


def sources():
    return {**{"q40-split/"+k:v for k,v in BASE.items()},
            "profile.cpp": hashlib.sha256(source().encode()).hexdigest(),
            **{k:digest(HERE/k) for k in ("measure.inc","pilot.inc","strips.hpp")}}


def build(a):
    llama = ROOT/".deps/llama.cpp"
    cpu = ROOT/"src/desktop"
    libs = [a.desktop/"llama"/("src" if k=="libllama.a" else "ggml/src")/k for k in old.LIBS]
    if (a.desktop/"libllama.a").is_file():
        libs = [a.desktop/k for k in old.LIBS]
    before = [identity(p) for p in libs]
    bound = sources()
    a.work.mkdir(parents=True,exist_ok=False)
    cpp = a.work/"profile.cpp"
    cpp.write_text(source())
    binary = a.work/"profile"
    includes = [HERE, cpu, llama/"include", llama/"ggml/include", llama/"ggml/src", llama/"ggml/src/ggml-cpu"]
    cmd = [os.getenv("CXX","c++"),"-O3","-DNDEBUG","-std=c++17","-DGGML_USE_CPU","-pthread",
           *["-I"+str(p) for p in includes],"-Wl,--wrap=llmcpu_direct_experts",cpp,
           *libs[:2],"-ldl",*libs[2:],"-lm","-lcrypto","-o",binary]
    subprocess.run(cmd,check=True)
    manifest = dict(sources=bound,binary=digest(binary),model=MODEL,archives={p.name:digest(p) for p in libs})
    need(before==[identity(p) for p in libs] and bound==sources() and digest(cpp)==bound[cpp.name],
         "Build input changed")
    (a.work/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


def evidence(repacked):
    return {"llmcpu Q6_K dot AVX-512 VNNI", "llmcpu Q8_K quantize AVX-512 VNNI",
            "llmcpu Q4_K "+("" if repacked else "raw ")+"GEMV AVX-512 VNNI"}


def run(a):
    need(sorted(os.sched_getaffinity(0))==META["cpus"],"Use taskset -c 0,2,4")
    need(not a.out.exists(),"Report exists")
    sys.path.insert(0,str(ROOT/"scripts"))
    from local import resolve_model
    model = resolve_model(a.model)
    binary = a.work/"profile"
    before = [identity(p) for p in (binary,model)]
    manifest = load(a.work/"manifest.json")
    need(sources()==manifest["sources"] and digest(binary)==manifest["binary"] and
         digest(model)==manifest["model"]==MODEL,"Rebuild or check GGUF")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
    env.update(LLMCPU_TRACE="1", LLMCPU_AVX512="1", LLMCPU_STOCK="0")
    packed = a.weights=="repack"
    cmd = [binary,model,str(a.steps),str(a.pairs),str(a.poll),str(SCOPES[a.scope]),str(int(packed))]
    proc = subprocess.run(cmd,capture_output=True,env=env)
    lines = proc.stderr.decode(errors="replace").splitlines()
    need(proc.returncode==0,"Profiler failed\n"+"\n".join(lines[-32:]))
    events = sorted(set(s for s in lines if s.startswith("llmcpu ") and "/" not in s))
    need(evidence(packed)<=set(events),"Missing AVX-512 products. Observed "+str(events))
    obj = json.loads(proc.stdout,object_pairs_hook=old.unique)
    need((obj["steps"],obj["pairs"],obj["poll"],obj["scope"],obj["repack"])==
         (a.steps,a.pairs,a.poll,SCOPES[a.scope],packed),"Wrong workload")
    need(before==[identity(p) for p in (binary,model)],"Inputs changed")
    return dict(meta=META,sha256=manifest,events=events,run=obj,summary=old.summarize(obj["samples"],a.steps))


def validate(data):
    need(data["meta"]==META,"Metadata")
    bound = data["sha256"]
    need(bound["model"]==MODEL and bound["sources"]==sources() and
         set(bound["archives"])==set(old.LIBS),"Model or build inputs")
    x = data["run"]
    for v in [bound["binary"],*bound["archives"].values(),x["prefill_sha256"],x["logits_sha256"]]:
        need(re.fullmatch("[0-9a-f]{64}",v),"SHA-256")
    need(type(x["repack"]) is bool and evidence(x["repack"])<=set(data["events"]),"Weight layout or ISA")
    n, pairs = x["steps"], x["pairs"]
    need(1<=n<=96 and 2<=pairs<=64 and pairs%2==0 and 0<=x["poll"]<=100 and
         x["scope"] in SCOPES.values(),"Settings")
    need([x[k] for k in ("context","batch","ubatch","width")]==[256,128,128,49155],"Shape")
    need(len(x["prompt"])==128 and len(x["greedy"])==n+1 and
         all(type(t) is int and 0<=t<x["width"] for t in x["prompt"]+x["greedy"]),"IDs")
    ids = json.dumps(x["prompt"],separators=(",",":")).encode()
    need(hashlib.sha256(ids).hexdigest()==x["prompt_sha256"],"Prompt fingerprint")
    samples = x["samples"]
    need(len(samples)==2*pairs,"Sample count")
    for j,r in enumerate(samples):
        on = ("ABBA","BAAB")[(j//4)%2][j%4]=="B"
        mask = x["scope"] if on else 0
        gate = 48*n*bool(mask & 1)
        down = 12*n*(bool(mask & 2)+bool(mask & 4))
        need(r["on"] is on and r["worker_calls"]==[3*k*n for k in (48,12,12)] and
             r["taken"]==3*(gate+down) and r["pieces"]==10*(gate+down) and
             r["rows"]==8*(512*gate+1024*down) and r["quantized"]==3*gate+10*down,
             "Schedule or worker coverage")
        for k in ("wall_ns","cpu_ns","runqueue_ns","voluntary","involuntary","major","minor"):
            if k=="runqueue_ns" and r[k] is None:
                continue
            need(type(r[k]) is int and r[k]>=int(k in ("wall_ns","cpu_ns")),"Metric "+k)
    need(old.summarize(samples,n)==data["summary"],"Arithmetic")


def selftest():
    code = source()
    need(code.count("int main(")==1 and code.count("namespace {")==2 and
         code.count("} // namespace")==2 and "q40_prompt512" not in code,"Source composition")
    for m in (512,1024):
        groups = 8*m//16
        covered = []
        for i in range(3):
            start,end = 16*(groups*i//3),16*(groups*(i+1)//3)
            while start<end:
                rank = start//m
                stop = min(end,(rank+1)*m)
                covered.append((rank,start%m,stop-start))
                start = stop
        rows = [r*m+a+d for r,a,b in covered for d in range(b)]
        need(rows==list(range(8*m)) and len(covered)==10,"Rank coverage")
        print(m,covered)
    print("assembled",sources()["profile.cpp"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    sub.add_parser("selftest")
    b = sub.add_parser("build")
    b.add_argument("--desktop",type=Path,default=Path("build/linux"))
    r = sub.add_parser("run")
    for p in (b,r):
        p.add_argument("--work",type=Path,default=Path("build/decode54"))
    r.add_argument("--model",default=META["model"])
    r.add_argument("--steps",type=int,default=16)
    r.add_argument("--pairs",type=int,default=12)
    r.add_argument("--poll",type=int,default=50)
    r.add_argument("--weights",choices=("repack","mapped"),default="repack")
    r.add_argument("--scope",choices=SCOPES.keys(),default="all")
    r.add_argument("--out",type=Path,required=True)
    c = sub.add_parser("check")
    c.add_argument("report",type=Path)
    a = parser.parse_args()
    if a.action=="selftest":
        return selftest()
    if a.action=="build":
        return build(a)
    data = run(a) if a.action=="run" else load(a.report)
    validate(data)
    if a.action=="run":
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    x,s = data["run"],data["summary"]
    print(x["steps"],"steps, repack",x["repack"],"scope",x["scope"],"logits",x["logits_sha256"])
    print("tokens/s",s["off"]["tokens_s"],"->",s["on"]["tokens_s"])
    for k in ("wall_ns","cpu_ns"):
        print(k,s[k])


if __name__=="__main__":
    main()
