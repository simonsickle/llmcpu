"""Build, measure or audit the mapped Q4_0 split threshold. Check mode is model-free."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from generate import BASE, COUNTERS, HERE, LENGTHS, PARENT, ROOT, WRAPS, old, source
from experiment import digest, identity, need, unique

REVISION = "567c6bc0affd2f3d119ff825d5f53a2afa337cdfc2daf71ee19b6ce4a003b54a"
UPSTREAM = "88405c1afe4557e6e90e078650d94d61a3a568aa"
ABI = {
    "matrix.cpp":"4243e5a7a139c7d47233751af425e992dcc87a6d8fa9eb4811b0e2c217a47d93",
    "dispatch.cpp":"8b5a02862dec14a7d5b09ac91f76e6cbef5d625876b08d57c153d762ff34ba6c",
    "matrix.inc":"192ce5b9d76482e81604df118eaa4db9bee73c91172be6963f57954d3783b55c",
    "rows.h":"7e41d618cf579fd95afcc34735afc131051dfb67b807447057165ac67ae47eb2",
}
PROOF = PARENT.parent / "repacked-q4/rebuild"
SYMBOLS = sorted([*WRAPS, *("__wrap_"+name for name in WRAPS)])
META = dict(**old.META, activation="real gate or suppression only", basis_tokens=128,
            projection=[1536,8960], checked_per_call=151936, model_sha256=old.MODEL,
            model_bytes=1066227232, avx512="512", mask="0x15")
METRICS = ("cpu_ns","wall_ns","runqueue_ns","voluntary","involuntary","minor","major")
X1 = old.PREFIX + "split prompt x1 AVX-512 VNNI"
X2 = old.PREFIX + "split prompt x2 AVX-512 VNNI"
RAW = old.PREFIX + "raw prompt AVX-512 VNNI"
FLAGS = ["-O3","-DNDEBUG","-std=c++17","-DGGML_USE_CPU","-pthread"]


def release_binaries():
    path = PROOF / "binaries.json"
    need(digest(path) == "03e1cf9a8f830cbab599f3e4490d12eb1a0531bb5ace06ec08e45e2c03628fdb",
         "Changed companion fingerprints")
    return {Path(k).name:h for k,h in old.load(path).items() if k.startswith("build/linux/bin/")
            and not k.endswith("llama-server")}


def check_equal(a, b, reason):
    def compact(x):
        return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",",":"))
    need(compact(a)==compact(b), reason)


def workload_hash(ids):
    return sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest()


def source_info():
    return dict(production=REVISION, upstream=UPSTREAM, abi=ABI, base=BASE,
                generated_sha256=sha256(source()).hexdigest(),
                extensions={k:digest(HERE/k) for k in ("boundary.py","generate.py","panels.inc")},
                wraps=SYMBOLS, flags=FLAGS)


def validate_build(info, strict):
    need(set(info)=={"source","compiler","profile","archives","companions"}, "Build keys")
    check_equal(info["source"], source_info(), "Profiler source or linkage changed")
    need(re.fullmatch(r"[0-9]+(?:\.[0-9]+)*",info["compiler"]), "Compiler version")
    need(set(info["archives"])==set(old.LIBS), "Archive names")
    need(all(re.fullmatch("[0-9a-f]{64}",x) for x in
             [info["profile"], *info["archives"].values(), *info["companions"].values()]), "Build digest")
    if strict:
        check_equal(info["companions"], release_binaries(), "Different production executables")
    else:
        need(not info["companions"] or set(info["companions"])==set(release_binaries()), "Companions")


def build(args):
    llama = args.source/".deps/llama.cpp"
    runtime = args.source/"src/desktop"
    check_equal({k:digest(runtime/k) for k in ABI}, ABI, "Dispatch sources must match 567c6bc")
    libs = [args.desktop/"llama"/("src" if name=="libllama.a" else "ggml/src")/name
            for name in old.LIBS]
    companions = [args.desktop/"bin"/name for name in release_binaries()] if args.production else []
    stamp = [identity(p) for p in libs+companions]
    args.work.mkdir(parents=True, exist_ok=False)
    src, binary = args.work/"profile.cpp", args.work/"profile"
    src.write_bytes(source())
    cxx = os.getenv("CXX", "g++")
    compiler = subprocess.check_output([cxx, "-dumpfullversion", "-dumpversion"], text=True).strip()
    includes = [runtime, llama/"include", llama/"ggml/include", llama/"ggml/src", llama/"ggml/src/ggml-cpu"]
    cmd = [cxx, *FLAGS, *("-I"+str(p) for p in includes), *("-Wl,--wrap="+name for name in WRAPS),
           src, *libs[:2], "-ldl", *libs[2:], "-lm", "-lcrypto", "-o", binary]
    subprocess.run(cmd, check=True)
    symbols = subprocess.check_output(["nm","-g","--defined-only",binary], text=True)
    found = {line.split()[-1] for line in symbols.splitlines() if line.split()}
    need(set(SYMBOLS) <= found, "Expected C ABI symbols and all link wrappers")
    info = dict(source=source_info(), compiler=compiler, profile=digest(binary),
                archives={p.name:digest(p) for p in libs},
                companions={p.name:digest(p) for p in companions})
    validate_build(info, args.production)
    need(stamp==[identity(p) for p in libs+companions] and digest(src)==info["source"]["generated_sha256"],
         "Inputs changed during build")
    (args.work/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Verified three wrapper interfaces, production dispatch sources and four static libraries")


def signals(n):
    events = old.EVENTS - {X2, RAW}
    if n >= 16:
        events.add(RAW)
    if n % 32 >= 16:
        events.add(X1)
    if n >= 32:
        events.add(X2)
    return sorted(events)


def counts(n, on):
    # Derive from consuming pairs of 16-token groups rather than from
    # the implementation's loops or its n%32 test.
    pairs, single = divmod(n//16, 2)
    groups = 27*3
    units = groups if on else 0
    return dict(projections=groups, gates=groups if n>=16 else 0, one_full=8*units*single,
                one_tail=units*single, two_full=8*units*pairs, two_tail=units*pairs)


def validate_record(record, n, pairs, poll, strict):
    need(set(record)=={"meta","build","profile"}, "Unexpected report fields")
    check_equal(record["meta"],META,"Run settings")
    validate_build(record["build"], strict)
    obj = record["profile"]
    need(set(obj)==set("n pairs poll context batch ubatch width input_sha256 logits_sha256 "
                       "top basis samples summary evidence".split()), "Workload fields")
    check_equal([obj[k] for k in ("n","pairs","poll","context","batch","ubatch","width")],
                [n,pairs,poll,256,n,n,151936],"Context, length or sampling settings")
    basis = obj["basis"]
    need(type(basis) is list and len(basis)==128 and all(type(x) is int and 0<=x<151936 for x in basis)
         and workload_hash(basis)==old.INPUTS[128] and workload_hash(basis[-n:])==obj["input_sha256"],
         "Wrong prompt suffix")
    need(type(obj["top"]) is int and 0<=obj["top"]<151936 and
         re.fullmatch("[a-f0-9]{64}",obj["logits_sha256"]), "FP32 identity")
    need(obj["evidence"] == signals(n), "Wrong kernel markers")
    rows = obj["samples"]
    need(len(rows)==pairs*2, "Wrong number of trials")
    for i,r in enumerate(rows):
        on = "ABBABAAB"[i%8] == "B"
        need(set(r)=={"on",*COUNTERS,*METRICS} and r["on"] is on, "Wrong order or fields")
        check_equal({k:r[k] for k in COUNTERS}, counts(n,on), "Wrong down-projection or panel counts")
        for key in METRICS:
            if key=="runqueue_ns" and r[key] is None:
                continue
            need(type(r[key]) is int and r[key]>=int(key in ("cpu_ns","wall_ns")), "Clock or counter")
    check_equal(obj["summary"],old.summarize(rows,n),"Changed timing summary")
    return obj


def profile(args, n, model, binary):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_AVX512="512",LLMCPU_STOCK="0")
    child = subprocess.run([binary,model,str(n),str(args.pairs),str(args.poll)],capture_output=True,env=env)
    lines = child.stderr.decode(errors="replace").splitlines()
    need(child.returncode==0, "Profiler failed\n"+"\n".join(lines[-15:]))
    observed = sorted({s for s in lines if s in old.EVENTS or s.startswith(old.PREFIX+"split prompt")})
    need(observed==signals(n), f"Unexpected PP{n} dispatch {observed}")
    o = json.loads(child.stdout, object_pairs_hook=unique)
    o.update(evidence=observed, summary=old.summarize(o["samples"],n))
    return o


def execute(args):
    if args.action == "run":
        need(sorted(os.sched_getaffinity(0)) == [0,2,4], "Use taskset -c 0,2,4")
        sys.path.insert(0, str(args.source/"scripts"))
        from local import resolve_model
        model = resolve_model(args.model)
        binary = args.work/"profile"
        identity_before = [identity(p) for p in (model,binary)]
        info = old.load(args.work/"manifest.json")
        validate_build(info, args.production)
        need(digest(binary)==info["profile"] and model.stat().st_size==META["model_bytes"] and
             digest(model)==old.MODEL,"Wrong profiler or model")
        args.output.mkdir(exist_ok=True,parents=True)
        need(all(not (args.output/f"pp{n}.json").exists() for n in args.lengths),"Use fresh output paths")
    else:
        info = None
    for n in args.lengths:
        path = args.output/f"pp{n}.json"
        if args.action=="run":
            data = dict(meta=META, build=info, profile=profile(args,n,model,binary))
            need(identity_before == [identity(p) for p in (model,binary)], "Model or profiler changed")
        else:
            data = old.load(path)
            if info is None:
                info = data["build"]
            check_equal(data["build"],info,"Mixed builds")
        obj = validate_record(data,n,args.pairs,args.poll,args.production)
        if args.reference:
            ref = old.load(args.reference/path.name)
            for k in ("input_sha256","logits_sha256","top","width"):
                need(obj[k]==ref["profile"][k],f"Reference PP{n} {k} changed")
        if args.action=="run":
            with path.open("x") as stream:
                json.dump(data,stream,indent=2,allow_nan=False)
                stream.write("\n")
        old.show(dict(lengths={str(n):obj}))
        sys.stdout.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action",required=True)
    b = actions.add_parser("build")
    b.add_argument("--desktop",type=Path,default=Path("build/linux"))
    r = actions.add_parser("run")
    r.add_argument("--model",default=old.ALIAS)
    c = actions.add_parser("check")
    for action in (b,r,c):
        action.add_argument("--production",action="store_true",help="Require exact 567c6bc companion binaries")
    for action in (b,r):
        action.add_argument("--source",type=Path,default=ROOT)
        action.add_argument("--work",type=Path,default=Path("build/q40-boundary"))
    for action in (r,c):
        action.add_argument("--output",type=Path,required=True,help="Directory of ppN.json reports")
        action.add_argument("--lengths",nargs="+",type=int,choices=LENGTHS,default=LENGTHS)
        action.add_argument("--pairs",type=int,default=20)
        action.add_argument("--poll",type=int,default=50)
        action.add_argument("--reference",type=Path)
    args = p.parse_args()
    if args.action=="build":
        build(args)
        return
    need(len(args.lengths)==len(set(args.lengths)) and 2<=args.pairs<=64 and not args.pairs%2 and
         0<=args.poll<=100, "Use distinct lengths, even pairs and poll in [0,100]")
    execute(args)


if __name__=="__main__":
    main()
