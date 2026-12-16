"""Link the verified prompt and queue libraries together after reproducing three server controls."""
from argparse import ArgumentParser
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import shlex
import subprocess as sp

HERE = Path(__file__).resolve().parent
BASE = next(p/"results/desktop" for p in HERE.parents if (p/"results/desktop/kv-wide/long").is_dir())
PROMPT = BASE/"avx512/prompt-attention/windows"
DENSE = BASE/"batching/prefix-blocks/dense/combined"
PINS = {
    PROMPT/"graphs/native.json.gz":"70f2f5c236d39dbb318acf3bf020c5473a19ff5d7355b71cee2dc391de41222c",
    PROMPT/"build.json":"4a5efd0336b7f758e4456e7d9a84582c9daa43648cfa6f31fc134ae04f6b5f1f",
    DENSE/"native.json.gz":"54641930f358e5c336511422222874df712f3f91c536cebaa40320e26e56f9b5",
    DENSE/"after.sha256":"31bdeb88cba68f0ad797cc19117d2e5e4ad5a2f7be917f6da33c650eea5ea918",
}
BUILD = "build/linux"
SERVER = "bin/llama-server"
CPU = "llama/ggml/src/libggml-cpu.a"
OP = "llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o"
LINK = ["/usr/bin/c++","-O3","-DNDEBUG","-o"]
ROOTS = {"clean":"/dev/shm/full95/src","prompt":"/dev/shm/prompt99/src",
         "dense":"/dev/shm/dense98/src","operator":"/dev/shm/prompt99/ops/normal"}


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2)+"\n").encode()


def parents():
    for p,h in PINS.items():
        need(sha(p)==h,"Changed parent "+str(p))
    report = json.loads(json.loads(gzip.decompress((PROMPT/"graphs/native.json.gz").read_bytes()))["report.json"])
    queue = json.loads(gzip.decompress((DENSE/"native.json.gz").read_bytes()))["link"]
    ctrl,wide = report["controls"]["linux"],report["builds"]["normal"]
    keys = [k for k in queue["link"] if not k.startswith("-")]
    clean = {k:queue["control"][k] for k in keys}
    need(ctrl["link"]==queue["link"] and all(ctrl["inputs"][k]==h for k,h in clean.items()),
         "Control library mismatch")
    need(ctrl["inputs"][SERVER]==queue["control"][SERVER]==queue["baseline"],"Original binary")
    swaps = {k:queue["candidate"][k] for k in queue["members"]}
    libs = {"clean":clean,"prompt":clean|{CPU:wide["libraries"][CPU]},"dense":clean|swaps}
    libs["combined"] = libs["prompt"]|swaps
    expected = {"clean":queue["baseline"],"prompt":wide["server"]["sha256"],"dense":queue["candidate"][SERVER]}
    generated = {k:queue["candidate"][k] for k in ("desktop-server.cpp","desktop-context.cpp")}
    generated["desktop-ops.cpp"], = [v for k,v in report["sources"].items() if k.endswith("/"+BUILD+"/desktop-ops.cpp")]
    pins = json.loads((PROMPT/"build.json").read_bytes())["sources"]
    pins.update({k:h for h,k in (s.split("  ") for s in (DENSE/"after.sha256").read_text().splitlines())})
    native = {k:h for k,h in pins.items() if k.startswith("src/")}
    # The standalone operator command replaces Ninja's output name and omits its depfile arguments.
    cmd = wide["compile"].copy()
    src = str(Path(cmd[-1]).parents[2])
    i = cmd.index("-o")
    cmd[i:i+2] = ["-MD","-MT",OP,"-MF",OP+".d","-o",OP]
    options = {k:shlex.split(v) for k,v in queue["compile"].items()}
    options[OP] = [s.replace(src+"/","SOURCE/") for s in cmd]
    return dict(link=queue["link"],compile=options,inputs=libs,controls=expected,generated=generated,
                native_sha256=sha256(encode(native)).hexdigest()),native


def recipe(roots,plan):
    roots = {k:Path(v) for k,v in roots.items()}
    result = {}
    for mode,libs in plan["inputs"].items():
        dest = roots["source"]/BUILD/SERVER if mode=="combined" else roots["out"]/mode
        cmd = [*LINK,str(dest)]
        for k in plan["link"]:
            if k.startswith("-"):
                cmd.append(k)
                continue
            folder = roots["clean"]/BUILD
            if libs[k]!=plan["inputs"]["clean"][k]:
                folder = roots["operator"] if k==CPU else roots["dense"]/BUILD
            cmd.append(str(folder/k))
        result[mode] = cmd
    return result


def flags(folder,key):
    raw = sp.check_output(["ninja","-t","commands",key],cwd=folder/BUILD,text=True)
    return shlex.split(raw.splitlines()[-1].replace(str(folder)+"/","SOURCE/"))


def sources(src,plan,native):
    actual = {str(p.relative_to(src)):sha(p) for p in (src/"src").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    need(actual==native,"Native source differs from the merged parent manifests")
    for k,cmd in plan["compile"].items():
        need(flags(src,k)==cmd,"Compiler options for "+k)
    command = flags(src,"llama-server")
    need(command[:5]==[":","&&",*LINK[:3]] and command[5].startswith("-Wl,--dependency-file=")
         and command[6:]==[plan["link"][0],"-o",SERVER,*plan["link"][1:],"&&",":"],"Link flags")
    digests = {}
    for k,h in plan["generated"].items():
        key = "prompt" if k=="desktop-ops.cpp" else "dense"
        data = (src/BUILD/k).read_bytes()
        normalized = data.replace((str(src)+"/").encode(),b"@SOURCE@/")
        need(normalized!=data and sha256(normalized.replace(b"@SOURCE@/",(ROOTS[key]+"/").encode())).hexdigest()==h,
             "Generated source "+k)
        digests[k] = sha256(normalized).hexdigest()
    return digests


def build(src,out,plan,native):
    roots = ROOTS|dict(source=str(src),out=str(out))
    commands = recipe(roots,plan)
    normalized = sources(src,plan,native)
    for key in ("clean","prompt","dense"):
        base = Path(roots[key])
        need((base/".deps/llama.cpp").samefile(src/".deps/llama.cpp"),"Different llama.cpp dependency")
        for obj,cmd in plan["compile"].items():
            need(flags(base,obj)==cmd,"Parent compiler options "+obj)
        need(flags(base,"llama-server")==flags(src,"llama-server"),"Parent link options")
    for k,h in plan["generated"].items():
        origin = "prompt" if k=="desktop-ops.cpp" else "dense"
        need(sha(Path(roots[origin])/BUILD/k)==h,"Original generated file "+k)
    paths = {}
    for mode,cmd in commands.items():
        for k,path in zip(plan["link"],cmd[5:],strict=True):
            if not k.startswith("-"):
                paths[Path(path)] = plan["inputs"][mode][k]
    need(all(sha(p)==h for p,h in paths.items()),"Archive input identity")
    need(not (src/BUILD/SERVER).exists() and not (src/BUILD/SERVER).is_symlink(),"Fresh server path required")
    out.mkdir()
    (src/BUILD/SERVER).parent.mkdir(exist_ok=True)
    seen = {}
    for name,cmd in commands.items():
        dest = Path(cmd[4])
        print(shlex.join(cmd),flush=True)
        sp.run(cmd,check=True)
        seen[name] = sha(dest)
        if name in plan["controls"]:
            need(seen[name]==plan["controls"][name],"Replayed "+name)
        body = dest.read_bytes()
        need((b"llmcpu_prefix_dense" in body)==(name in ("dense","combined")) and
             (b"llmcpu tiled attention mask AVX-512" in body)==(name in ("prompt","combined")),
             "Unexpected operator markers "+name)
        print("PASS",name,seen[name])
    need(all(sha(p)==h for p,h in paths.items()),"Link input changed")
    record = dict(roots=roots,plan=plan,normalized=normalized,commands=commands,
                  controls={k:seen[k] for k in plan["controls"]},binary=seen["combined"],driver=sha(Path(__file__)))
    with (out/"link.json").open("xb") as f:
        f.write(encode(record))
    return out/"link.json"


def verify(path,src=None):
    plan,native = parents()
    raw = path.read_bytes()
    receipt = json.loads(raw)
    need(raw==encode(receipt) and receipt["driver"]==sha(Path(__file__)),"Changed receipt or driver")
    need(receipt["plan"]==plan and receipt["controls"]==plan["controls"],"Different parent controls")
    need(set(receipt["roots"])==set(ROOTS)|{"source","out"} and receipt["commands"]==recipe(receipt["roots"],plan),
         "Link commands")
    binary = receipt["binary"]
    need(re.fullmatch("[0-9a-f]{64}",binary) and binary not in plan["controls"].values(),"Combined binary")
    need(set(receipt["normalized"])==set(plan["generated"])
         and all(re.fullmatch("[0-9a-f]{64}",h) for h in receipt["normalized"].values()),"Generated source hashes")
    if src:
        need(receipt["normalized"]==sources(src,plan,native) and sha(src/BUILD/SERVER)==binary,
             "Source or executable mismatch")
    print("PASS clean, prompt and dense controls and integrated server",binary)
    return receipt


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--build",type=Path,help="Source export with a fresh Ninja build/linux configuration")
    cli.add_argument("--out",type=Path,help="New directory for three control links and link.json")
    cli.add_argument("--receipt",type=Path,default=HERE/"link.json")
    cli.add_argument("--source",type=Path,help="Also compare generated sources and the installed Linux server")
    args = cli.parse_args()
    if args.build:
        need(args.out and not args.source,"Supply --out for the build")
        args.source = args.build.resolve()
        args.receipt = build(args.source,args.out.resolve(),*parents())
    verify(args.receipt,args.source.resolve() if args.source else None)
