"""Granite Q6_K singleton rows on a fixed continuation. Use build, then guard and run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"results/desktop/q40-split/profile.cpp").is_file())
PARENT=ROOT/"results/desktop/q40-split"
sys.path.insert(0,str(PARENT))
import experiment as old
from experiment import need, digest, identity, load

META=dict(model="granite-moe",cpus=[0,2,4],workers=3,strict=True,gpu_layers=0,
          projection="Q6_K x Q8_K, K=512, M=1024, pitch=420, 12 layers, 8 experts",
          checks="all 49,155 FP32 scores per output step",clock="process plus synchronize",
          pairs="ABBA/BAAB",warmups=["off","on"],prefill=128)
MODEL="074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"
NAME="llmcpu_q6_fixed512"
PINS=json.loads((HERE/"pins.json").read_text())


def pins():
    need(all(digest(ROOT/name)==v for name,v in PINS.items()),"Pinned source changed")


def cpp():
    original=(PARENT/"profile.cpp").read_text()
    def cut(begin,end):
        i=original.index(begin)
        return original[i:original.index(end,i)]
    return "\n".join((cut('#include "llama.h"', "struct llmcpu_row;"),
                      (HERE/"wrap.inc").read_text(),
                      cut("Counts & local_counts() {","} // namespace"),
                      cut("using ns=long long;","struct Sample {"),
                      (HERE/"pilot.inc").read_text()))


def asm():
    root=ROOT/"src/desktop"
    first=(root/"kquants.S").read_text()
    second=(root/"kquants_vl.S").read_text()
    def macro(name):
        i=first.index(".macro "+name+" ")
        return first[i:first.index(".endm",i)+5]
    # Use the production calling convention, reduction order and group indices.
    constants=second[second.rindex("#ifdef _WIN32",0,second.index(".Lleft:")):
                     second.index('#include "fold6_512.inc"')]
    return "\n".join(("#define LLMCPU_VL",".intel_syntax noprefix",macro("kernel"),
        macro("end_kernel"),macro("reduce_rows"),constants,(HERE/"q6fixed.inc").read_text(),
        '#ifndef _WIN32\n.section .note.GNU-stack,"",@progbits\n#endif\n'))


def sources():
    local=("study.py","pins.json","pilot.inc","wrap.inc","q6fixed.inc","gate.hpp","guards.cpp")
    return dict(files={p:digest(HERE/p) for p in local},inputs=PINS,
                generated={k:hashlib.sha256(v.encode()).hexdigest()
                           for k,v in [("profile.cpp",cpp()),("fixed.S",asm())]})


def invoke(*args,**kw):
    return subprocess.run(list(map(str,args)),check=True,**kw)


def windows(cc,out):
    sys.path.insert(0,str(ROOT/"scripts"))
    import check_win64_abi as abi
    # Use the real Win64 prologue and epilogue. Only remove the PE-specific directives.
    pp=subprocess.check_output([cc,"-E","-P","-D_WIN32=1",out/"fixed.S"],text=True)
    adapted=abi.for_elf(pp).replace(NAME,"win_"+NAME)
    (out/"fixed-win.s").write_text(adapted)
    invoke(cc,"-c",out/"fixed-win.s","-o",out/"fixed-win.o")
    bridge=(ROOT/"tests/win64_abi.S").read_text()
    bridge+="\n.bss\n.globl coverage\ncoverage: .zero 1\n"+abi.adapter(NAME,0)
    (out/"bridge.s").write_text(bridge)
    invoke(cc,"-c",out/"bridge.s","-o",out/"bridge.o")
    invoke(cc,"-O2","-DENTRY_COUNT=1","-c",ROOT/"tests/win64_abi.c","-o",out/"driver.o")
    return [out/(x+".o") for x in ("fixed-win","bridge","driver")]


def build(a):
    pins()
    out=a.work
    out.mkdir(parents=True,exist_ok=False)
    cc=os.getenv("CC","cc")
    cxx=os.getenv("CXX","c++")
    llama=ROOT/".deps/llama.cpp"
    includes=[HERE,ROOT/"src/desktop",llama/"include",llama/"ggml/include",
              llama/"ggml/src",llama/"ggml/src/ggml-cpu"]
    libs=[a.desktop/"llama"/("src" if k=="libllama.a" else "ggml/src")/k for k in old.LIBS]
    before=[identity(p) for p in libs]
    bound=sources()
    (out/"profile.cpp").write_text(cpp())
    (out/"fixed.S").write_text(asm())
    invoke(cc,"-c",out/"fixed.S","-o",out/"fixed.o")
    flags=[cxx,"-O3","-DNDEBUG","-std=c++17","-DGGML_USE_CPU","-pthread","-march=x86-64-v3",
           "-Wall","-Wextra","-Wno-unused-function",*["-I"+str(p) for p in includes]]
    def guard(tag,objects,extra=()):
        invoke(*flags,*extra,HERE/"guards.cpp",*objects,
               "-Wl,--start-group",*libs[1:],"-Wl,--end-group","-ldl","-lm","-o",out/tag)
    guard("guard",[out/"fixed.o"])
    guard("guard-avx2",[],["-DLLMCPU_TEST_AVX2_ONLY"])
    guard("guard-win",windows(cc,out))
    wrappers=("llmcpu_direct_experts","llmcpu_use_pairs","llmcpu_pairs")
    invoke(*flags,out/"profile.cpp",out/"fixed.o",*["-Wl,--wrap="+x for x in wrappers],
           "-Wl,--start-group",*libs,"-Wl,--end-group","-ldl","-lm","-lcrypto","-o",out/"profile")
    syms=subprocess.check_output(["nm","--defined-only",out/"profile"],text=True)
    for key in (NAME,*wrappers,*["__wrap_"+w for w in wrappers]):
        need(len(re.findall("^\\w+ T "+key+"$",syms,re.M))==1,"Missing or ambiguous symbol "+key)
    need(all(digest(out/k)==h for k,h in bound["generated"].items()),"Generator changed")
    manifest=dict(sources=bound,model=MODEL,archives={p.name:digest(p) for p in libs},
                  executables={n:digest(out/n) for n in ("profile","guard","guard-avx2","guard-win")})
    need(before==[identity(p) for p in libs] and bound==sources(),"Build input changed")
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Verified link symbols, input files, archives and generated sources",out)


def environment():
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_STOCK="0",LLMCPU_AVX512="1",LLMCPU_Q6_RETAIN="1")
    return env


def bound(a):
    manifest=load(a.work/"manifest.json")
    need(manifest["sources"]==sources() and manifest["model"]==MODEL,"Changed pilot")
    need(all(digest(a.work/k)==v for k,v in manifest["executables"].items()),"Changed executable")
    return manifest


def guards(a):
    bound(a)
    env=environment()
    def one(name,flags=None,disabled=False):
        cmd=[a.work/name]+(["disabled"] if disabled else [])
        p=invoke(*cmd,env={**env,**(flags or {})},capture_output=True,text=True)
        if not disabled:
            need("864 guarded strips" in p.stdout,"Incomplete strip tests")
            if name=="guard-win":
                need("Entered 1 of 1 Win64 assembly wrappers" in p.stderr,"No Win64 crossing")
        else:
            need("declined with output untouched" in p.stdout,"Missing negative control")
        print(name,flags or {},p.stdout.strip())
    ctl=subprocess.run([a.work/"guard-win"],env=dict(env,LLMCPU_ABI_CLOBBER="1"),
                       capture_output=True,text=True)
    need(ctl.returncode==90 and "Win64 ABI mismatch in abi_probe, xmm6" in ctl.stderr,
         "Failed Win64 negative control")
    print("Detected deliberate XMM6 clobber")
    for k in ("guard","guard-win"):
        one(k)
    one("guard-avx2",disabled=True)
    for option in ("STOCK=1","AVX512=0","AVX512=256","VNNI=0","NO_PAIRS=1",
                   "NO_Q6_PAIR=1","Q6_RETAIN=0","Q6_RETAIN=01","Q6_RETAIN=1x","Q6_RETAIN="):
        key,value=option.split("=")
        one("guard",{"LLMCPU_"+key:value},True)
    bound(a)


def events(repack):
    return {"llmcpu Q6_K dot AVX-512 VNNI","llmcpu Q8_K quantize AVX-512 VNNI",
            "llmcpu Q4_K "+("" if repack else "raw ")+"GEMV AVX-512 VNNI"}


def run(a):
    need(sorted(os.sched_getaffinity(0))==META["cpus"],"Use taskset -c 0,2,4")
    need(not a.out.exists(),"Report exists")
    sys.path.insert(0,str(ROOT/"scripts"))
    from local import resolve_model
    model=resolve_model(META["model"])
    binary=a.work/"profile"
    before=[identity(p) for p in (binary,model)]
    manifest=bound(a)
    need(digest(model)==MODEL,"Different model")
    repack=a.weights=="repack"
    cmd=[binary,model,str(a.steps),str(a.pairs),str(a.poll),str(int(repack))]
    p=subprocess.run(cmd,capture_output=True,env=environment())
    lines=p.stderr.decode(errors="replace").splitlines()
    need(not p.returncode,"Profile error\n"+"\n".join(lines[-30:]))
    obj=json.loads(p.stdout,object_pairs_hook=old.unique)
    need([obj[k] for k in ("steps","pairs","poll","repack")]==[a.steps,a.pairs,a.poll,repack],
         "Changed arguments")
    evidence=sorted(set(s for s in lines if s.startswith("llmcpu ") and "/" not in s))
    need(events(repack)<=set(evidence),"Missing AVX-512 dispatch. Observed "+str(evidence))
    need(before==[identity(p) for p in (binary,model)] and bound(a)==manifest,"Inputs changed")
    return dict(meta=META,sha256=manifest,events=evidence,run=obj,summary=old.summarize(obj["samples"],a.steps))


def validate(d):
    ids=d["sha256"]
    need(d["meta"]==META and ids["model"]==MODEL and ids["sources"]==sources(),"Inputs")
    need(set(ids["archives"])==set(old.LIBS) and set(ids["executables"])==
         {"profile","guard","guard-avx2","guard-win"},"Artifacts")
    x=d["run"]
    need(type(x["repack"]) is bool and events(x["repack"])<=set(d["events"]),"Missing ISA")
    for h in [*ids["archives"].values(),*ids["executables"].values(),x["prefill_sha256"],x["logits_sha256"]]:
        need(re.fullmatch("[a-f0-9]{64}",h),"Fingerprint")
    n,pairs=x["steps"],x["pairs"]
    need(type(n) is int and type(pairs) is int and type(x["poll"]) is int and 1<=n<=96
         and 2<=pairs<=64 and pairs%2==0 and 0<=x["poll"]<=100,"Workload")
    need([x[k] for k in ("context","batch","ubatch","width")]==[256,128,128,49155],"Shape")
    need(len(x["prompt"])==128 and len(x["greedy"])==n+1 and
         all(type(t) is int and 0<=t<49155 for t in x["prompt"]+x["greedy"]),"Token IDs")
    prompt=json.dumps(x["prompt"],separators=(",",":")).encode()
    need(hashlib.sha256(prompt).hexdigest()==x["prompt_sha256"],"Prompt fingerprint")
    need(len(x["samples"])==pairs*2,"Sample count")
    for j,r in enumerate(x["samples"]):
        on=("ABBA","BAAB")[(j//4)%2][j%4]=="B"
        need(r["on"] is on and r["worker_products"]==36*n and r["gates"]==1536*n and
             r["taken"]==(1536*n if on else 0),"Worker or task coverage")
        for k in ("wall_ns","cpu_ns","runqueue_ns","voluntary","involuntary","minor","major"):
            if k=="runqueue_ns" and r[k] is None: continue
            need(type(r[k]) is int and r[k]>=int(k in ("wall_ns","cpu_ns")),"Metric "+k)
    need(old.summarize(x["samples"],n)==d["summary"],"Arithmetic")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    b=sub.add_parser("build")
    b.add_argument("--desktop",type=Path,default=Path("build/linux"))
    g=sub.add_parser("guard")
    r=sub.add_parser("run")
    for cmd in (b,g,r):
        cmd.add_argument("--work",type=Path,default=Path("build/retained54"))
    r.add_argument("--weights",choices=("mapped","repack"),default="mapped")
    r.add_argument("--steps",type=int,default=16)
    r.add_argument("--pairs",type=int,default=12)
    r.add_argument("--poll",type=int,default=50)
    r.add_argument("--out",type=Path,required=True)
    c=sub.add_parser("check")
    c.add_argument("report",type=Path)
    c.add_argument("--reference",type=Path)
    a=p.parse_args()
    if a.action=="build":return build(a)
    if a.action=="guard":return guards(a)
    d=run(a) if a.action=="run" else load(a.report)
    validate(d)
    x=d["run"]
    if a.action=="run":
        with a.out.open("x") as f:
            json.dump(d,f,indent=2,allow_nan=False)
            f.write("\n")
    elif a.reference:
        ref=load(a.reference)
        need(ref["sha256"]["model"]==MODEL and all(ref["run"][k]==x[k] for k in
             ("steps","repack","greedy","prompt","prefill_sha256","logits_sha256")),"Reference mismatch")
        print("Matching entire scoring history",a.reference)
    print(x["steps"],"steps, repack",x["repack"],"logits",x["logits_sha256"])
    print("tokens/s",d["summary"]["off"]["tokens_s"],"->",d["summary"]["on"]["tokens_s"])
    for k in ("wall_ns","cpu_ns"):print(k,d["summary"][k])


if __name__=="__main__":
    main()
