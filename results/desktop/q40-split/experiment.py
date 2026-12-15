"""CPU-only, paired mapped Q4_0 prompt study. The check command is offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ALIAS = "qwen2.5-1.5b-q4-0"
MODEL = "dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb"
INPUTS = {128:"af7cae14f7864254da2d53214edd798317b9143f1de2a44f85bf011925ed89bf",
          256:"8fca0b400a341aef82ea5fdd21ed67f0688c1ac4b681d2c022265f1f3ae94e84"}
LIBS = ["libllama.a", "libggml.a", "libggml-cpu.a", "libggml-base.a"]
PREFIX = "llmcpu Q4_0 "
EVENTS = {PREFIX+"raw prompt AVX-512 VNNI", PREFIX+"raw GEMV AVX-512 VNNI",
          PREFIX+"raw rows AVX-512 VNNI", PREFIX+"split prompt x2 AVX-512 VNNI",
          "llmcpu Q6_K dot AVX-512 VNNI", "llmcpu Q8_K quantize AVX-512 VNNI"}
META = dict(model=ALIAS, cpus=[0,2,4], threads=3, strict=True, gpu_layers=0, repack=False,
            scheduler="ABBA/BAAB", warmup_per_length=["off","on"], output="last token only",
            exact_bytes_checked=True, wall_clock="CLOCK_MONOTONIC_RAW", cpu_clock="CLOCK_PROCESS_CPUTIME_ID")


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique(items):
    obj = dict(items)
    need(len(obj)==len(items), "Repeated JSON key")
    return obj


def load(path):
    return json.loads(path.read_text(), object_pairs_hook=unique)


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def root():
    for path in HERE.parents:
        if (path/"src/desktop/CMakeLists.txt").is_file() and (path/"scripts/local.py").is_file():
            return path
    raise ValueError("Build and run from a copy inside the llmcpu repository")


def build(args):
    # Use the same link order as the CPU-only check-desktop-logits target.
    llama = root()/".deps/llama.cpp"
    desktop = args.desktop
    libs = [desktop/"llama"/("src" if k=="libllama.a" else "ggml/src")/k for k in LIBS]
    if (desktop/"libllama.a").is_file():
        libs = [desktop/k for k in LIBS]
    src = HERE/"profile.cpp"
    before = [identity(p) for p in [src,*libs]]
    args.work.mkdir(parents=True, exist_ok=False)
    binary = args.work/"profile"
    cmd = [os.getenv("CXX","c++"),"-O3","-DNDEBUG","-std=c++17","-DGGML_USE_CPU","-pthread",
           "-I",llama/"include","-I",llama/"ggml/include","-Wl,--wrap=llmcpu_use_q40_large",
           "-Wl,--wrap=llmcpu_q40_prompt512",src,*libs[:2],"-ldl",*libs[2:],"-lm","-lcrypto","-o",binary]
    subprocess.run(cmd, check=True)
    bound = dict(sha256={"profile":digest(binary),"profile.cpp":digest(src),"model":MODEL},
                 archive_sha256={p.name:digest(p) for p in libs})
    need(before==[identity(p) for p in [src,*libs]], "Inputs changed during build")
    (args.work/"manifest.json").write_text(json.dumps(bound,indent=2)+"\n")


def contrast(samples, key):
    def ratio(block):
        return sum(r[key] for r in block if not r["on"])/sum(r[key] for r in block if r["on"])
    pairs = [samples[i:i+2] for i in range(0,len(samples),2)]
    ratios = [ratio(p) for p in pairs]
    blocks = [ratio(samples[i:i+4]) for i in range(0,len(samples),4)]
    mid = median(ratios)
    return dict(paired=mid, wins=sum(x>1 for x in ratios), pairs=len(pairs),
                off_first=median(ratio(p) for p in pairs if not p[0]["on"]),
                on_first=median(ratio(p) for p in pairs if p[0]["on"]),
                paired_mad=median(abs(x-mid) for x in ratios),
                block_median=median(blocks), block_wins=sum(x>1 for x in blocks), blocks=len(blocks))


def summarize(rows, n):
    out = {k:contrast(rows,k) for k in ("wall_ns","cpu_ns")}
    for name in ("off","on"):
        arm = [x for x in rows if x["on"]==(name=="on")]
        def mid(k):
            return median(r[k] for r in arm) if all(r[k] is not None for r in arm) else None
        out[name] = dict(wall_ms=mid("wall_ns")/1e6, cpu_ms=mid("cpu_ns")/1e6,
                         tokens_s=median(n*1e9/r["wall_ns"] for r in arm),
                         worker_occupancy=median(r["cpu_ns"]/(3*r["wall_ns"]) for r in arm),
                         runqueue_ns=mid("runqueue_ns"), involuntary=mid("involuntary"),
                         voluntary=mid("voluntary"), minor=mid("minor"), major=mid("major"))
    return out


def validate(report, pairs, poll, lengths):
    need(set(report)==set(META)|{"sha256","archive_sha256","lengths"}, "Unexpected report fields")
    need(all(type(report[k]) is type(v) and report[k]==v for k,v in META.items()), "Wrong settings")
    sha, libs = report["sha256"], report["archive_sha256"]
    need(set(sha)=={"profile","profile.cpp","model"} and set(libs)==set(LIBS),"Missing provenance")
    need(sha["model"]==MODEL and sha["profile.cpp"]==digest(HERE/"profile.cpp"), "Source or model hash")
    need(all(re.fullmatch("[a-f0-9]{64}",v) for v in [*sha.values(),*libs.values()]), "Invalid digest")
    need(set(report["lengths"])==set(map(str,lengths)), "Unexpected prompt lengths")
    for n in lengths:
        o = report["lengths"][str(n)]
        need(set(o)==set("n pairs poll context batch ubatch input_sha256 logits_sha256 top width samples summary evidence".split()),
             "Unexpected workload fields")
        need([o[k] for k in ("n","pairs","poll","context","batch","ubatch","width")]==
             [n,pairs,poll,256,n,n,151936] and sorted(EVENTS)==o["evidence"],"Workload or dispatch")
        need(o["input_sha256"]==INPUTS[n], "Different tokenized prompt")
        need(type(o["top"]) is int and 0<=o["top"]<o["width"] and
             re.fullmatch("[a-f0-9]{64}",o["logits_sha256"]), "Score identity")
        rows = o["samples"]
        need(len(rows)==2*pairs,"Wrong number of samples")
        for i,r in enumerate(rows):
            enabled = ("ABBA","BAAB")[(i//4)%2][i%4]=="B"
            need(r["on"] is enabled and r["gates"]==81 and
                 r["split_x2_calls"]==(81*9*(n//32) if enabled else 0),"Order or incomplete product coverage")
            metrics = "cpu_ns wall_ns runqueue_ns voluntary involuntary minor major gates split_x2_calls".split()
            need(set(r)==set(metrics)|{"on"}, "Unexpected sample fields")
            for k in metrics:
                if k=="runqueue_ns" and r[k] is None:
                    continue
                need(type(r[k]) is int and r[k]>=int(k in ("wall_ns","cpu_ns")), "Invalid "+k)
        need(o["summary"]==summarize(rows,n),"Published arithmetic mismatch")


def compare(data, ref):
    need(ref["sha256"]["model"]==MODEL, "Wrong reference model")
    for n,o in data["lengths"].items():
        for k in ("input_sha256","logits_sha256","width","top"):
            need(o[k]==ref["lengths"][n][k],"Reference mismatch pp"+n+" "+k)


def run(args):
    need(sorted(os.sched_getaffinity(0))==META["cpus"],"Use taskset -c 0,2,4")
    need(not args.out.exists(), "Choose a fresh output path")
    sys.path.insert(0,str(root()/"scripts"))
    from local import resolve_model
    model = resolve_model(args.model)
    binary = args.work/"profile"
    before = [identity(p) for p in (binary,model)]
    result = dict(**META,**load(args.work/"manifest.json"),lengths={})
    need(digest(binary)==result["sha256"]["profile"] and digest(model)==MODEL,"Executable or GGUF changed")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
    env.update(LLMCPU_TRACE="1", LLMCPU_AVX512="1", LLMCPU_STOCK="0")
    for n in args.lengths:
        proc = subprocess.run([binary,model,str(n),str(args.pairs),str(args.poll)],capture_output=True,env=env)
        lines = proc.stderr.decode(errors="replace").splitlines()
        need(proc.returncode==0,"Profiler failed\n"+"\n".join(lines[-12:]))
        need(EVENTS<=set(lines) and [s for s in lines if s.startswith(PREFIX+"split")] ==
             [PREFIX+"split prompt x2 AVX-512 VNNI"], "Missing or unexpected products")
        obj = json.loads(proc.stdout,object_pairs_hook=unique)
        obj.update(evidence=sorted(EVENTS),summary=summarize(obj["samples"],n))
        result["lengths"][str(n)] = obj
    need(before==[identity(p) for p in (binary,model)],"Input changed during the run")
    return result


def show(report):
    for n,o in report["lengths"].items():
        print(f"pp{n}  top {o['top']}  final logits {o['logits_sha256']}")
        if o["pairs"]<4:
            print("  Smoke check only")
            continue
        for key in ("wall_ns","cpu_ns"):
            x=o["summary"][key]
            print(f"  {key} {x['paired']:.4f}x ({x['wins']}/{x['pairs']})  "
                  f"off first {x['off_first']:.4f}x  on first {x['on_first']:.4f}x  "
                  f"four-call blocks {x['block_median']:.4f}x ({x['block_wins']}/{x['blocks']})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action",required=True)
    b = actions.add_parser("build")
    b.add_argument("--desktop",type=Path,default=Path("build/linux"))
    r = actions.add_parser("run")
    for target in (b,r):
        target.add_argument("--work",type=Path,default=Path("build/q40-profile"))
    r.add_argument("--model",default=ALIAS)
    r.add_argument("--out",type=Path,required=True)
    c = actions.add_parser("check")
    c.add_argument("report",type=Path)
    for target in (c,r):
        target.add_argument("--lengths",type=int,nargs="+",choices=(128,256),default=[128,256])
        target.add_argument("--pairs",type=int,default=20)
        target.add_argument("--poll",type=int,default=50)
        target.add_argument("--reference",type=Path,help="Require the same token and score hashes as another report")
    a = p.parse_args()
    if a.action=="build":
        return build(a)
    need(len(a.lengths)==len(set(a.lengths)) and 2<=a.pairs<=64 and a.pairs%2==0 and 0<=a.poll<=100,
         "Use distinct lengths, an even pair count from 2 to 64 and a poll level from 0 to 100")
    data = run(a) if a.action=="run" else load(a.report)
    validate(data,a.pairs,a.poll,a.lengths)
    if a.reference:
        compare(data,load(a.reference))
    if a.action=="run":
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with a.out.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
    show(data)


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,OSError,TypeError,subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
