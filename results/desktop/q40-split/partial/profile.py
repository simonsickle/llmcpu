"""Paired Q4_0 tail study using the published in-process clocks and fixed prompt suffixes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/q40-split/profile.cpp").is_file())
PUBLIC = ROOT/"results/desktop/q40-split/boundary"
BASE = Path(os.getenv("Q40_BOUNDARY", PUBLIC if PUBLIC.is_dir() else HERE.parent/"split-boundary53"))
sys.path.insert(0, str(BASE))
import generate as gen
from experiment import LIBS, MODEL, ALIAS, digest, identity, load, need, show, summarize, unique

PINS = load(HERE/"sources.json")
FIELDS = ("projections","smalls","gates","eligible","small_hit","x1","x2","pad1","pad2","capacity")
WRAPS = ("llmcpu_dense_packed","llmcpu_q40_prompt512","llmcpu_q40_tail512","llmcpu_q40_tail_mode")
DEFAULT = (11,12,15,16,27,28,31,32,47,63)
PREFIX = "llmcpu Q4_0 "
MARKERS = {"small":PREFIX+"padded prompt AVX-512 VNNI",
           "pad1":PREFIX+"padded x1 AVX-512 VNNI","pad2":PREFIX+"padded x2 AVX-512 VNNI"}
VERSION = "71fe0055898e5f7e8dfc3611264e104dc4ec2e009a6a04865669854471b038f4"


def source():
    original = gen.source()
    need(sha256(original).hexdigest()==VERSION, "Wrong parent profiler")
    cpp = original.decode()

    def replace(start, new, end=None):
        nonlocal cpp
        need(cpp.count(start)==1, "Profiler site "+start)
        i = cpp.index(start)
        j = cpp.index(end, i) if end else i+len(start)
        cpp = cpp[:i]+new+cpp[j:]

    replace("// Included by the boundary profiler only.", (HERE/"panels.inc").read_text()+"\n",
            "namespace {\nusing ns=")
    replace("    target.store(n);",'''    const auto * flag=std::getenv("LLMCPU_Q40_TAIL");
    require(flag && (!std::strcmp(flag,"1") || !std::strcmp(flag,"2") || !std::strcmp(flag,"3")),
            "select tail mode 1, 2 or 3");
    bits=flag[0]-'0';
    require(llmcpu_q40_tail_mode()==bits,"unavailable Q4_0 tail mode");
    target.store(n);''')
    replace(" || ".join(f"n=={n}" for n in gen.LENGTHS), "n>=2 && n<=128")
    replace("        int projections=0,gates=0", "        int "+",".join(f+"=0" for f in FIELDS)+";\n"+
            '''        for (auto & c:counters) {
            require(c.projections==n_down && c.smalls>0 && c.eligible>=c.smalls,
                    "missing Q4_0 worker coverage");
'''+"".join("            "+f+"+=c."+f+";\n" for f in FIELDS)+"        }\n",
            "        auto * row=llama_get_logits_ith")
    for pattern, sep in (("%s{0}",", "),("c.%s=0;"," "),("s.%s",","),(r'\"%s\":%%d',",")):
        replace(sep.join(pattern%name for name in gen.COUNTERS),
                sep.join(pattern%name for name in FIELDS))
    previous = ",".join(gen.COUNTERS)
    replace("    int "+previous+";", "    int "+",".join(FIELDS)+";")
    replace("majflt,"+previous+"});","majflt,"+",".join(FIELDS)+"});")
    return cpp.encode()


def code():
    return dict(candidate=PINS["candidate_sha256"],base=PINS["base"],parent=VERSION,
                driver=digest(HERE/"profile.py"),panels=digest(HERE/"panels.inc"),
                generated=sha256(source()).hexdigest(),wraps=list(WRAPS))


def build(args):
    need(digest(HERE/"candidate.patch")==PINS["candidate_sha256"],"Candidate changed")
    for name, info in PINS["files"].items():
        if name.startswith("src/"):
            need(digest(args.source/name)==info["after"],"Wrong candidate source "+name)
    llama = args.source/".deps/llama.cpp"
    if not llama.is_dir():
        llama=ROOT/".deps/llama.cpp"
    dirs = [args.source/"src/desktop",llama/"include",llama/"ggml/include",
            llama/"ggml/src",llama/"ggml/src/ggml-cpu"]
    libs = [args.desktop/"llama"/("src" if name=="libllama.a" else "ggml/src")/name for name in LIBS]
    if (args.desktop/"libllama.a").is_file():
        libs=[args.desktop/name for name in LIBS]
    before = [identity(p) for p in libs]
    args.work.mkdir(parents=True,exist_ok=False)
    src = args.work/"profile.cpp"
    binary = args.work/"profile"
    src.write_bytes(source())
    cmd = [os.getenv("CXX","g++"), "-O3", "-DNDEBUG","-std=c++17","-DGGML_USE_CPU","-pthread",
           *("-I"+str(p) for p in dirs), *("-Wl,--wrap="+s for s in WRAPS),
           src,*libs[:2],"-ldl",*libs[2:],"-lm","-lcrypto","-o",binary]
    subprocess.run(cmd,check=True)
    syms={line.split()[-1] for line in subprocess.check_output(
        ["nm","-g","--defined-only",binary],text=True).splitlines() if line.split()}
    need(all(s in syms and "__wrap_"+s in syms for s in WRAPS),"Link wrapper contract")
    info = dict(source=code(),binary=digest(binary),archives={p.name:digest(p) for p in libs})
    need(before==[identity(p) for p in libs] and digest(src)==info["source"]["generated"],"Changed inputs")
    (args.work/"manifest.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Verified Q4_0 candidate postimages, link wrappers and static archives")


def required(n,bits):
    result = {"llmcpu Q4_0 raw GEMV AVX-512 VNNI","llmcpu Q6_K dot AVX-512 VNNI",
              "llmcpu Q8_K quantize AVX-512 VNNI"}
    if n>=16:
        result.add(PREFIX+"raw prompt AVX-512 VNNI")
    if n%32>=16:
        result.add(PREFIX+"split prompt x1 AVX-512 VNNI")
    if n>=32:
        result.add(PREFIX+"split prompt x2 AVX-512 VNNI")
    if n%16>=12:
        if bits & 1:
            result.add(MARKERS["small"])
        if bits & 2:
            result.add(MARKERS["pad2" if n%32>=28 else "pad1"])
    return sorted(result)


def sha_ids(tokens):
    return sha256(json.dumps(tokens,separators=(",",":")).encode()).hexdigest()


def validate(doc, n, bits, pairs):
    need(set(doc)=={"settings","build","profile"} and doc["settings"]==settings(bits),"Settings")
    info = doc["build"]
    need(info["source"]==code() and set(info["archives"])==set(LIBS),"Source or ABI mismatch")
    need(all(re.fullmatch("[0-9a-f]{64}",x) for x in [info["binary"],*info["archives"].values()]),"Digest")
    p = doc["profile"]
    need([p[k] for k in ("n","pairs","poll","context","batch","ubatch","width")]==
         [n,pairs,50,256,n,n,151936] and p["evidence"]==required(n,bits),"Dispatch")
    need(sha_ids(p["basis"])==gen.old.INPUTS[128] and p["input_sha256"]==sha_ids(p["basis"][-n:]),
         "Changed prompt")
    need(type(p["top"]) is int and 0<=p["top"]<151936 and
         re.fullmatch("[0-9a-f]{64}",p["logits_sha256"]),"Score identity")
    rows=p["samples"]
    need(len(rows)==2*pairs,"Pair count")
    m, slots = rows[0]["smalls"], rows[0]["eligible"]
    need(slots>=m>0 and m%3==0,"Ordinary worker visits")
    for i,r in enumerate(rows):
        on = "ABBABAAB"[i%8]=="B"
        tail = on and n%16>=12
        one = int(tail and bool(bits&2) and n%32<16)
        two = int(tail and bool(bits&2) and n%32>=28)
        expected=dict(projections=81,smalls=m,gates=(m+81)*int(n%16>=12),eligible=slots,
                      small_hit=slots*int(tail and bool(bits&1)),x1=729*int(n%32>=16 and not two),
                      x2=729*(n//32),pad1=729*one,pad2=729*two)
        need(r["on"] is on and all(r[k]==v for k,v in expected.items()),"Coverage or order")
        need(r["capacity"]>=0 and (tail or r["capacity"]==0),"Unexpected panel capacity event")
        for k in (*FIELDS,"wall_ns","cpu_ns","minor","major","voluntary","involuntary","runqueue_ns"):
            if k=="runqueue_ns" and r[k] is None:
                continue
            need(type(r[k]) is int and r[k]>=int(k in ("wall_ns","cpu_ns")),"Invalid "+k)
    need(p["summary"]==summarize(rows,n),"Summary arithmetic")
    return p


def settings(bits):
    return dict(**gen.old.META, baseline="unchanged production schedule", tail_mask=bits,
                model_sha256=MODEL, basis=128, poll=50, regular_split=True)


def measure(args, model, binary, n):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_Q40_TAIL=str(args.mode),LLMCPU_TRACE="1",LLMCPU_STOCK="0",LLMCPU_AVX512="512")
    proc=subprocess.run([binary,model,str(n),str(args.pairs),"50"],env=env,capture_output=True)
    lines=proc.stderr.decode(errors="replace").splitlines()
    need(proc.returncode==0,"Profiler failed\n"+"\n".join(lines[-16:]))
    keep = sorted({line for line in lines if line in required(n,args.mode) or
                   line.startswith((PREFIX+"split",PREFIX+"padded",PREFIX+"raw prompt"))})
    need(keep==required(n,args.mode),f"Wrong dispatch pp{n} {keep}")
    obj=json.loads(proc.stdout,object_pairs_hook=unique)
    obj.update(evidence=keep,summary=summarize(obj["samples"],n))
    return obj


def main():
    p=ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest="action",required=True)
    b=actions.add_parser("build")
    b.add_argument("--source",required=True,type=Path)
    b.add_argument("--desktop",required=True,type=Path)
    r=actions.add_parser("run")
    r.add_argument("--model",default=ALIAS)
    c=actions.add_parser("check")
    for a in (b,r):
        a.add_argument("--work",type=Path,default=Path("build/q40tails54-profile"))
    for a in (r,c):
        a.add_argument("--mode",type=int,choices=(1,2,3),required=True)
        a.add_argument("--pairs",type=int,default=8)
        a.add_argument("--lengths",nargs="+",type=int,default=DEFAULT)
        a.add_argument("--output",type=Path,required=True)
        a.add_argument("--reference",type=Path,help="Require matching final logits at all supplied lengths")
    args=p.parse_args()
    if args.action=="build":
        build(args)
        return
    need(2<=args.pairs<=64 and not args.pairs%2 and len(set(args.lengths))==len(args.lengths) and
         all(2<=n<=128 for n in args.lengths),"Invalid lengths or pair count")
    if args.action=="run":
        need(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
        sys.path.insert(0,str(ROOT/"scripts"))
        from local import resolve_model
        model=resolve_model(args.model)
        binary=args.work/"profile"
        stamp=[identity(p) for p in (model,binary)]
        info=load(args.work/"manifest.json")
        need(info["source"]==code() and digest(binary)==info["binary"] and digest(model)==MODEL,
             "Source, binary or model changed")
        args.output.mkdir(parents=True,exist_ok=True)
        need(all(not (args.output/f"pp{n}.json").exists() for n in args.lengths),"Fresh output names required")
    else:
        info=None
    for n in args.lengths:
        path=args.output/f"pp{n}.json"
        if args.action=="run":
            doc=dict(settings=settings(args.mode),build=info,profile=measure(args,model,binary,n))
            need(stamp==[identity(p) for p in (model,binary)],"File changed")
        else:
            doc=load(path)
            if info is None:
                info=doc["build"]
            need(info==doc["build"],"Mixed builds")
        record=validate(doc,n,args.mode,args.pairs)
        if args.reference:
            ref=load(args.reference/path.name)["profile"]
            need(all(record[k]==ref[k] for k in ("input_sha256","top","logits_sha256","width")),
                 "Baseline logit mismatch")
        if args.action=="run":
            with path.open("x") as f:
                json.dump(doc,f,indent=2,allow_nan=False)
                f.write("\n")
        show(dict(lengths={str(n):record}))
        sys.stdout.flush()


if __name__=="__main__":
    main()
