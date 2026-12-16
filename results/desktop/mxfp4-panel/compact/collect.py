"""Verify or append unmodified MXFP4 compact-panel checks and paired sweeps."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import summarize
from summarize import require

HERE = Path(__file__).resolve().parent
REBUILD = Path("results/desktop/kv-wide/four/rebuild/build.json")
ROOT = next(p for p in HERE.parents if (p/REBUILD).is_file())
REBUILD_SHA = "321f6518dd64b3946b6660d4941cb6353714e594e30fc389888341861de6e729"
EXE = "ff5124bd00bbcd35d8d94375d1e8a336cf43b6c8633c8bf4d71d8e6750f33da2"
BINARY = {
    "probe": EXE,
    "kquants_vl.S": "81e663558e8d037ee45770db94d8b41727d4b8301a017192b96e43f150e46959",
    "mxrows_512.inc": "fbaeb87636120b8da64a3e90850ceffb4517b581f3db50c8198acfa275e60bdd",
    "test.o": "f63e17c32eb8fdd86678231fd74534527d3b81252061719f4d1e985316e7d8b0",
    "test.obj": "e0f12a8649eb65d10fe39d10b5e2e613dfaa3659984118eacbc6897ffded3140",
}
PROBE = {
    "build.sh": "f19d3f0370ca01b1638df6cd5914b4801cc15cf1c5366a94bd890d633c1e40c8",
    "compact.inc": "d34031489aad84d4265d1bf518fb64a0dd083b57dd682f547ce3f77ae6cc66d6",
    "compact.hpp": "8612b5cd4fd11c63c92d11c3e7dba2bfbcf902ede4c16e68ad3a820d5fa41c0c",
    "probe.cpp": "56143480bcc36527f8feb1de2a8630bc8c26eb91a3102bf41705292325791a0a",
    "sweep.sh": "a539166ef2f85121af68ab8607cf865a80fd8938694f7ea20603a6340e62bc7b",
    "summarize.py": "a33cc71ba76f6f28b2a2d40afa9ecf08884535561d0fb5d82684ecbbf3648279",
}
COMMON = ("binary.sha256", "guards.sha256", "probe.sha256")
GUARDS = ("normal","stock","AVX512=0","AVX512=256","NO_MXFP4=1","NO_PAIRS=1","VNNI=0")
LOGS = tuple("guards/"+k+".log" for k in GUARDS)
NATIVE = (*COMMON, "source.sha256", "includes.sha256", "static.sha256", *LOGS)
INC = "src/desktop/mxrows_512.inc"
ORIGINAL = "88a52b6488ff9ab61545deaa0b9131c8e48e6f841b3a20719f1802a7bbc6423e"
BASE = "/dev/shm/full95/src/build/linux/"
LIBRARIES = ("libggml-cpu.a","libggml.a","libggml-base.a")
FIXED = (*PROBE, "README.md","collect.py","test_collect.py")
STAGES = ("quick","stream","confirm")
GENERATED = ("build.json","captures.json","summary.md","SHA256SUMS")
FIRST = "native.json.gz"


def digest(data):
    return sha256(data).hexdigest()


def encode(obj):
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)+"\n").encode()


def content(path):
    return path.read_bytes().decode()


def ledger(items):
    return "".join(h+"  "+k+"\n" for k,h in items.items())


def entries(text):
    lines = text.splitlines()
    require(all(re.fullmatch(r"[0-9a-f]{64}  [\w./=-]+",line) for line in lines), "bad digest")
    result = {line[66:]:line[:64] for line in lines}
    require(bool(result) and ledger(result)==text, "duplicate or malformed ledger")
    return result


def plans(mode):
    if mode=="quick":
        return [(2880,128,n,b,12,128,step,seed+n) for n in (8,5,7,6)
                for b,step,seed in ((1,1,9700),(16,4,9711))]
    if mode=="stream":
        return [(2880,128,n,512,12,512,1,9773+n) for n in (8,5,7,6)]
    require(mode=="confirm","unknown sweep")
    return [(2880,m,8,b,24,512,s,9813+b+m+s) for m in (128,64) for s in (1,4) for b in (1,512)]


def samples(mode):
    return ["-".join(map(str,case))+".jsonl" for case in plans(mode)]


def native_capture(native, log):
    require({p.name for p in (native/"guards").iterdir()}=={Path(k).name for k in LOGS}, "guard files")
    require({k:digest((native/k).read_bytes()) for k in BINARY}==BINARY, "built objects")
    data = {name:content(native/name) for name in NATIVE}
    data["build.log"] = content(log)
    merged = content(native/"mxrows_512.inc")
    line = '#include "compact.inc"\n'
    require(merged.count(line)==1 and line+".purgem mxrows_weights\n" in merged,"include position")
    data["original.inc"] = merged.replace(line,"")
    return data


def sweep_capture(mode, folder, log):
    files = {*COMMON, *samples(mode), "SHA256SUMS"}
    require({k.name for k in folder.iterdir()}==files,"unexpected or missing sweep file")
    return {k:content(folder/k) for k in files} | {"console.txt":content(log)}


def supply(folder, data, files):
    for k in files:
        target=folder/k
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_bytes(data[k].encode())


def check_native(data, source=None):
    require(set(data)=={*NATIVE,"build.log","original.inc"}, "native record set")
    require(ledger(BINARY)==data["binary.sha256"] and ledger(PROBE)==data["probe.sha256"],"build identity")
    require({k:digest((HERE/k).read_bytes()) for k in PROBE}==PROBE,"probe changed")
    src,inc = entries(data["source.sha256"]),entries(data["includes.sha256"])
    ggml = ".deps/llama.cpp/ggml/"
    expected = ["src/desktop/"+k for k in ("kquants.S","kquants_vl.S","mxrows_512.inc",
                                           "mxrows_512.hpp","rows.h","cpu.hpp","dispatch.cpp")]
    require(list(src)==expected+[ggml+"src/ggml-cpu/arch/x86/quants.c"],"source names")
    require(src["src/desktop/kquants_vl.S"]==BINARY["kquants_vl.S"] and src[INC]==inc[INC]==ORIGINAL,
            "original assembly")
    headers = [ggml+"include/"+k for k in ("ggml.h","ggml-cpu.h","ggml-backend.h")]
    parts = list(inc)[:-3]
    require(len(parts)>=30 and parts==sorted(parts) and list(inc)[-3:]==headers and
            all(re.fullmatch(r"src/desktop/\w+\.inc",k) for k in parts),"include names")
    if source:
        for k,h in (src|inc).items():
            require(digest((source/k).read_bytes())==h,"different input "+k)
    marker=".purgem mxrows_weights\n"
    merged=data["original.inc"].replace(marker,'#include "compact.inc"\n'+marker)
    require(digest(data["original.inc"].encode())==ORIGINAL and
            digest(merged.encode())==BINARY["mxrows_512.inc"],"assembly insertion")
    base=(ROOT/REBUILD).read_bytes()
    require(digest(base)==REBUILD_SHA,"different build manifest")
    build=json.loads(base)["builds"]["normal"]
    target={"llama/ggml/src/"+k:build["outputs"]["llama/ggml/src/"+k] for k in LIBRARIES}
    require(build["features"]["VNNI_512"]==1 and
            ledger({BASE+k:h for k,h in target.items()})==data["static.sha256"],"wrong GGML archives")
    with TemporaryDirectory() as path:
        supply(Path(path),data,(*LOGS,"guards.sha256"))
        summarize.guards(Path(path))
    transcript = '#include "compact.inc"\n'+"".join(data[k] for k in LOGS)
    transcript += data["binary.sha256"]+"PASS mxcompact build and guards\n"
    require(data["build.log"]==transcript,"native console")
    return dict(source="58985ff", rebuild_sha256=REBUILD_SHA, objects=BINARY, linked=target, drivers=PROBE,
                sources=src, includes=inc, cases=224, comparisons=52416, rejected=1736, disabled_controls=6,
                native_sha256=digest(encode(data)))


def check_sweep(mode, data, native):
    names=samples(mode)
    require(set(data)=={*COMMON,"SHA256SUMS","console.txt",*names},"sweep contents")
    require(all(data[k]==native[k] for k in COMMON),"different binary, guards or driver")
    console, pairs, checked = "", 0, 0
    for k in names:
        rows=[json.loads(line) for line in data[k].splitlines()]
        require(all(type(row) is dict and all(type(v) in (int,str) for v in row.values()) for row in rows),
                "invalid timing types")
        require("".join(json.dumps(row,separators=(",",":"))+"\n" for row in rows)==data[k],
                "changed probe formatting")
        require(rows and rows[0].get("cpu")==1 and rows[0].get("kind")=="plan" and
                rows[-1].get("kind")=="pass", "CPU or final check")
        console+=data[k].splitlines(keepends=True)[-1]
        pairs+=len(rows)-2
        checked+=rows[-1]["checked_scores"]
    # Use the same verifier and table code with temporary copies of the raw reports.
    with TemporaryDirectory() as path:
        folder=Path(path)
        supply(folder,data,(*COMMON,"SHA256SUMS",*names))
        buf=StringIO()
        previous=sys.argv
        try:
            sys.argv=["summarize.py",str(folder)]
            with redirect_stdout(buf):
                summarize.main()
        finally:
            sys.argv=previous
    table=buf.getvalue()
    require(console+table==data["console.txt"],"different timing console")
    return dict(cpu=1, cases=len(names), pairs=pairs, checked=checked, sha256=digest(encode(data))), table


def compressed(data):
    return gzip.compress(encode(data),mtime=0)


def unpack(blob):
    raw=gzip.decompress(blob)
    data=json.loads(raw)
    require(raw==encode(data),"noncanonical archived input")
    return data


def rawname(mode):
    return "raw/"+mode+".json.gz"


def generate(blobs,source=None):
    require(FIRST in blobs and set(blobs)<={FIRST,*(rawname(k) for k in STAGES)}, "archive members")
    native=unpack(blobs[FIRST])
    build=check_native(native,source)
    tables=[]
    captures={}
    for mode in STAGES:
        if rawname(mode) in blobs:
            info,table=check_sweep(mode,unpack(blobs[rawname(mode)]),native)
            captures[mode]=info
            tables.append(f"## {mode.capitalize()}\n\n[Original JSON Lines and console]({rawname(mode)})\n\n"+table)
    heading = """# AVX-512 MXFP4 panel checks

[Protocol](README.md) · [Native build](build.json) · [Native logs](native.json.gz) · [Sweep records](captures.json)

Both assembly paths reproduced the GGML row dot in 224 guarded cases. There were **52,416 FP32 comparisons** across the two paths, with 26,208 per path. Six software controls kept the compact kernel off. Zig assembled a Windows x64 object. Runtime checks used Linux only.
"""
    if tables:
        heading += """
The columns in microseconds give median time per strip on one logical CPU. Ratios divide original time by compact time within each pair. Higher than one favors compact. The two order columns split the pairs by which arm went first. Each sweep uses synthetic data and includes activation preparation. These figures do not measure full-model speed.
"""
    else:
        heading += "\nThis record contains correctness checks only. It gives no timing result.\n"
    derived = {"build.json":encode(build), "captures.json":encode(captures),
               "summary.md":(heading+"\n"+"\n".join(tables)).rstrip().encode()+b"\n"}
    files = {k:(HERE/k).read_bytes() for k in FIXED} | blobs | derived
    derived["SHA256SUMS"]=ledger({k:digest(v) for k,v in sorted(files.items())}).encode()
    return derived


def load():
    paths = [FIRST] + [rawname(k) for k in STAGES if (HERE/rawname(k)).exists()]
    if (HERE/"raw").exists():
        require({p.name for p in (HERE/"raw").iterdir()}=={Path(k).name for k in paths[1:]},"unexpected raw data")
    blobs={k:(HERE/k).read_bytes() for k in paths}
    require(all((HERE/k).read_bytes()==v for k,v in generate(blobs).items()),"stale evidence or report")
    return blobs


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--native",type=Path)
    cli.add_argument("--log",type=Path)
    cli.add_argument("--source",type=Path,help="Also check the original build source and headers")
    cli.add_argument("--add",nargs=2,metavar=("MODE","DIRECTORY"))
    cli.add_argument("--transcript",type=Path)
    cli.add_argument("--compare",type=Path,help="Check all original native and sweep directories")
    cli.add_argument("--logs",type=Path,default=ROOT/"local-runs/slot97")
    cli.add_argument("--require",choices=STAGES,action="append",default=[])
    cli.add_argument("--complete",action="store_true")
    args=cli.parse_args()
    require(not (args.transcript and not args.add),"--transcript requires --add")
    if args.initialize:
        require(args.native and args.log and args.source and not args.add,"initial build inputs required")
        require(not any((HERE/k).exists() or (HERE/k).is_symlink() for k in (*GENERATED,FIRST,"raw")),
                "initial directory not empty")
        old={}
        blobs={FIRST:compressed(native_capture(args.native,args.log))}
    else:
        require(not (args.native or args.log),"native inputs only for initialization")
        old=load()
        blobs=old.copy()
    if args.add:
        mode,folder=args.add
        require(mode in STAGES,"unknown sweep")
        log=args.transcript or args.logs/("mx"+mode+".log")
        data=sweep_capture(mode,Path(folder),log)
        name=rawname(mode)
        if name in blobs:
            require(unpack(blobs[name])==data,"cannot replace "+mode)
        else:
            blobs[name]=compressed(data)
    for mode in (STAGES if args.complete else args.require):
        require(rawname(mode) in blobs,"missing "+mode)
    derived=generate(blobs,args.source)
    if args.compare:
        require(native_capture(args.compare/"native",args.logs/"mxbuild.log")==unpack(blobs[FIRST]),
                "native originals")
        for mode in STAGES:
            name=rawname(mode)
            if name in blobs:
                raw=sweep_capture(mode,args.compare/mode,args.logs/("mx"+mode+".log"))
                require(raw==unpack(blobs[name]),"different "+mode+" originals")
    if old!=blobs:
        for name in blobs.keys()-old.keys():
            path=HERE/name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(blobs[name])
        for k,v in derived.items():
            (HERE/k).write_bytes(v)
        require(load()==blobs,"post-write comparison")
    print("PASS compact MXFP4 guards and native identity", EXE, "sweeps", sorted(json.loads(derived["captures.json"])))


if __name__=="__main__":
    main()
