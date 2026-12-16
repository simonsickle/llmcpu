"""Build a pinned Linux tile test or reproduce its tables using Python alone."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess as sp

HERE = Path(__file__).resolve().parent
SIZES = (64, 22)
OUTPUT = ("native.tsv", "trace.log", "record.json", "summary.md")
SWITCHES = dict(LC_ALL="C", LLMCPU_STOCK="0", LLMCPU_TRACE="1", LLMCPU_FA512="1",
                LLMCPU_FA512_MASK="1", LLMCPU_FA512_SCORES="1")
PINS = {
    "CMakeLists.txt":"5532667e3d052c934735d7fb9614740fe3127d4d15163791fa4a4e8b64be9acc",
    "fa512.inc":"b7608dae27d338dbd98534f125ad80b2b543e2ff7bed6b88aaa5913d46095a16",
    "fa512_scores.inc":"9b1d653c5294cb1dda6ca00d5bb8ff28dc9f790c33dc22bf3bae8213826b2f73",
    "fa512_math.inc":"f367473fc7cba0dcf4d3c2d2d5023a8d7b4e9db0ea6f918fde5d0bee02dc0906",
    "fa512_max.inc":"fb4e3fd3263c37dac0f9b1ab120a3e6b369602dd4f69e6dda72db65266588cd2",
    "fa512_softmax.inc":"858ede3bcc10b420adb74a6b578399f6eaadac79e058a5479ca75a828c8ab5bf",
    "fa512_external.h":"0ceb4aff6cb869c8ce46963bf686622ee060b4b19beb59232e7ce3a42ab257ee",
    "vec.h":"438716d27a30d8229ce6107ee0bd25741ed146fb4b7fdb8cf9e29cac03b3212a",
    "vec.cpp":"2e47f9b781d8b708282655a57a8b8b5e575146ecd524af0420d24ac461bb705b",
    "ops.cpp":"dfd01f07a87fa0d49264917d1adf9a3665c459231cc4aafd4743d238ba066de8",
}
LIBS = {
    "libggml-cpu.a":"7f80c45aecd6fd35eb79a4996654d9b55930c60dd9394826efdf9e1d9315e5db",
    "libggml.a":"1806a376b42007008cdde61769a444856bded3c7820c0e6c811cabb73fda14b0",
    "libggml-base.a":"d49ab7522cac2536f0381b27bd27ed0a5c26bb182c6c0247e8ac0ec9fb820eb2",
}


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def scripts():
    return {k:digest(HERE/k) for k in ("README.md","bench.cpp","run.py")}


def build(source,build_dir,out):
    cpu, = os.sched_getaffinity(0)
    desktop = source/"src/desktop"
    ggml = Path(".deps/llama.cpp/ggml").resolve()
    libraries = build_dir/"llama/ggml/src"
    paths = {k:(ggml/"src/ggml-cpu" if k in ("vec.h","vec.cpp","ops.cpp") else desktop)/k for k in PINS}
    paths.update({k:libraries/k for k in LIBS})
    def inputs():
        return {k:digest(p) for k,p in paths.items()} | scripts()
    before = inputs()
    need(all(before[k]==v for k,v in PINS.items()),"Operator or GGML source mismatch")
    out.mkdir()
    exe = out/"bench"
    args = ["g++","-O3","-DNDEBUG","-std=c++17","-march=x86-64-v3","-DGGML_USE_CPU",
            "-DGGML_SCHED_MAX_COPIES=4",*("-I"+str(p) for p in
              (desktop,ggml/"include",ggml/"src",ggml/"src/ggml-cpu")),str(HERE/"bench.cpp"),
            "-Wl,-z,noexecstack","-Wl,--start-group",*(str(paths[k]) for k in LIBS),
            "-Wl,--end-group","-pthread","-ldl","-lm","-o",str(exe)]
    compiler = sp.check_output(["g++","--version"],text=True).splitlines()[0]
    sp.run(args,check=True)
    binary = digest(exe)
    with (out/"native.tsv").open("xb") as data, (out/"trace.log").open("xb") as trace:
        sp.run([exe],stdout=data,stderr=trace,env=SWITCHES,check=True,timeout=45)
    need(os.sched_getaffinity(0)=={cpu} and digest(exe)==binary and inputs()==before,"Inputs changed")
    info = dict(cpu=cpu,command=args,compiler=compiler,inputs=before,controls=SWITCHES,binary=binary,
                data=digest(out/"native.tsv"),trace=digest(out/"trace.log"))
    (out/"record.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")


def audit(out,original):
    rec = json.loads((out/"record.json").read_bytes())
    cpu = rec["cpu"]
    need(rec["controls"]==SWITCHES and type(cpu) is int and cpu>=0,"Controls")
    need(rec["data"]==digest(out/"native.tsv") and rec["trace"]==digest(out/"trace.log"),"Capture")
    need(rec["command"][:5]==["g++","-O3","-DNDEBUG","-std=c++17","-march=x86-64-v3"],"Flags")
    need(bool(re.fullmatch("[0-9a-f]{64}",rec["binary"])),"Executable hash")
    want = PINS | scripts()
    if original:
        need(cpu==2,"Original CPU")
        want.update(LIBS)
    need(all(rec["inputs"][k]==v for k,v in want.items()),"Source or library hashes")
    if (out/"bench").exists():
        need(rec["binary"]==digest(out/"bench"),"Executable changed")
    trace = (out/"trace.log").read_text().splitlines()
    for mark in ("llmcpu F32 AVX2-FMA","llmcpu tiled attention AVX-512","llmcpu tiled attention scores AVX-512"):
        need(trace.count(mark)==1,"Missing or repeated "+mark)
    header,*rows = (out/"native.tsv").read_text().splitlines()
    need(header=="cpu\trows\tround\tarm\ttiles\tbegin_ns\tend_ns\tchecksum" and len(rows)==36,"Table shape")
    counts,checks = {},{}
    samples = {n:[] for n in SIZES}
    end = 0
    for r in range(-1,8):
        for pos in range(2):
            s = pos if r<0 else pos^((r//2)%2)
            n = SIZES[s]
            order = "BA" if (s ^ (r>=0 and r%4 in (1,2))) else "AB"
            pair = {}
            for arm in order:
                c,size,round_id,label,count,start,stop,h = rows.pop(0).split("\t")
                count,start,stop = map(int,(count,start,stop))
                need((int(c),int(size),int(round_id),label)==(cpu,n,r+1,arm),"CPU, size or order")
                need(count==counts.get(n,1024) and stop>start>end,"Timing or calibration")
                need(re.fullmatch("[0-9a-f]{16}",h) and h==checks.setdefault(n,h),"Changed scores")
                end = stop
                pair[arm] = end-start
            if r<0:
                counts[n] = min(131072,max(256,350000000*1024//sum(pair.values())))//8*8
            else:
                samples[n].append((order,pair["A"],pair["B"]))
    need(len(set(checks.values()))==2,"Identical shapes")
    lines = ["# Fully visible score tiles on one logical CPU","",
             "[Method](README.md) · [Raw timings](native.tsv) · [Compiler and hashes](record.json)","",
             f"Linux CPU {cpu}. Times are median nanoseconds per tile. Ratios divide A by B. "
             "A performs the original clear, product, scale and zero-mask addition. B uses the fused score operation. "
             "The order columns divide total times in each launch order. The calibration intervals are excluded.","",
             "| Rows | Tiles per arm per pair | A ns | B ns | Median paired | B wins | A first | B first | Overall |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for n,pairs in samples.items():
        med = lambda i: median(t[i] for t in pairs)/counts[n]
        def ratio(order):
            group = [t for t in pairs if order is None or t[0]==order]
            need(len(group)==(4 if order else 8),"Order balance")
            return sum(t[1] for t in group)/sum(t[2] for t in group)
        speed = [a/b for _,a,b in pairs]
        lines.append(f"| {n} | {counts[n]:,} | {med(1):,.1f} | {med(2):,.1f} | {median(speed):.4f}× | "
                     f"{sum(x>1 for x in speed)}/8 | {ratio('AB'):.4f}× | {ratio('BA'):.4f}× | {ratio(None):.4f}× |")
    return ("\n".join(lines)+"\n").encode()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--build",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--original",action="store_true",help="Require the original CPU number and library hashes")
    args = cli.parse_args()
    out = args.out.resolve()
    need(bool(args.source)==bool(args.build),"Use --source and --build together")
    if args.source:
        build(args.source.resolve(),args.build.resolve(),out)
    table = audit(out,args.original)
    if args.source:
        (out/"summary.md").write_bytes(table)
    need((out/"summary.md").read_bytes()==table,"Summary")
    sums = "".join(digest(out/k)+"  "+k+"\n" for k in OUTPUT).encode()
    if args.source:
        (out/"SHA256SUMS").write_bytes(sums)
    need((out/"SHA256SUMS").read_bytes()==sums,"Checksums")
    print(table.decode(),end="")


if __name__=="__main__":
    main()
