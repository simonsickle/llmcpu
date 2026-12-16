"""Verify original native graph evidence and fresh local reruns without fetching weights."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"results/desktop/granite-routing/pipeline/v3/guard.cpp").is_file())
DESKTOP=ROOT/"results/desktop"
V3=DESKTOP/"granite-routing/pipeline/v3"
sys.path.insert(0,str(DESKTOP/"batching/eight/gaps"))
from native import read, need, digest, patch_bytes, check_export
from trees import reproduce, apply

PIN="520aba2a672a264f27cbae6f1d49f41a4d758ad7c07dcff80ec656faa35210ce"
PIPE="src/desktop/granite_pipe.inc"
STEPS=("python hash park sync compile version guard wide-marker pipeline-marker window-build window "
       "blocks-build blocks ungrouped kv512 binaries complete").split()
DISABLED=("GRANITE_PIPE=0 GRANITE_PIPE=01 GRANITE_ROWS=0 STOCK=1 AVX512=0 AVX512=256 VNNI=0 "
          "NO_PAIRS=1 DIRECT_Q4=1 DIRECT_RAW=1 RAW_Q4=0 PREFETCH=0 PREFETCH=1").split()
GRAPH="PASS Granite pipeline graphs=112 fused=48 experts=384 rejects=42 fp32=3104768 q8k_bytes=672768"
GUARD_PATH="results/desktop/granite-routing/pipeline/v3/guard.cpp"
STAGE="local-runs/index-check/raw17/build/stage"
EXPORTED="local-runs/index-check/pipe73"
LIBS=("llama/src/libllama.a","llama/ggml/src/libggml-cpu.a","llama/ggml/src/libggml.a",
      "llama/ggml/src/libggml-base.a")
NATIVE=("CMakeLists.txt","granite_pipe.inc","dispatch.cpp","rows.h","granite_rows.inc")


def expand(meta,key):
    spec=meta[key]
    payload=read(HERE/(key+".json.gz"),spec["gzip_sha256"])
    data=json.loads(gzip.decompress(payload))
    need({k:digest(v.encode()) for k,v in data.items()}==spec["files"],"Changed "+key+" bundle")
    return data


def checksum(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
    return h.hexdigest()


def ledger(data):
    result={}
    for line in data.splitlines():
        h,filename=line.split("  ",1)
        need(re.fullmatch("[a-f0-9]{64}",h) and filename and filename not in result,"Invalid SHA-256 ledger")
        result[filename]=h
    return result


def sections(patch):
    chunks=patch.split(b"diff --git ")
    need(chunks[0]==b"","Unexpected patch header")
    out={}
    for entry in chunks[1:]:
        name=entry.split(b" ",1)[0][2:].decode()
        need(name not in out,"Repeated patch file")
        entry=re.sub(rb"(?m)^index [a-f0-9]+\.\.[a-f0-9]+(?: 100644)?\n",b"",entry)
        entry=re.sub(rb"(?m)^(@@ -\d+,\d+ \+\d+,\d+ @@).*$",rb"\1",entry)
        out[name]=entry
    return out


def check_delta(meta,scripts,patch):
    author=scripts["server.patch"].encode()
    need(digest(author)==meta["author"] and sections(author)==sections(patch),"Different staged patch")
    measured=sections(read(V3/"candidate.patch",meta["v3"]))
    proposed=sections(author)
    original=measured.pop(PIPE)
    updated=proposed.pop(PIPE)
    need(measured==proposed,"A hook outside the pipeline changed")
    def source(part):
        lines=part.split(b"@@\n",1)[1].splitlines(keepends=True)
        need(all(x.startswith(b"+") for x in lines),"Expected only new code")
        return b"".join(x[1:] for x in lines)
    old,new=source(original),source(updated)
    change=f"diff --git a/{PIPE} b/{PIPE}\n".encode()+scripts["delta.diff"].encode()
    delta=dict(before={PIPE:digest(old)},after={PIPE:meta["after"][PIPE]})
    need(apply(delta,change,{PIPE:old})[PIPE]==new,"Dispatch delta mismatch")


def check_graph(logs):
    expected={"guards/"+x+".log" for x in ["normal",*DISABLED]}
    need({name for name in logs if name.startswith("guards/")}==expected,"Guard file coverage")
    rows=logs["guards/normal.log"].splitlines()
    need(len(rows)==2 and re.fullmatch(r"Graph peak arena=[1-9]\d* work=[1-9]\d*",rows[0]) and
         rows[1]==GRAPH,"Graph observer coverage")
    for flag in DISABLED:
        need(logs[f"guards/{flag}.log"]=="PASS Granite pipeline disabled\n","Fallback "+flag)


def check_regression(a,b):
    off="Paired KV matched all 33 chunks, 0 used AVX-512."
    on="Paired KV matched all 33 chunks, 12 used AVX-512."
    need(a.count(off)==b.count(on)==1 and a.replace(off,on)==b and
         "Grouped attention, 832 partial and output tests passed." in a and
         "including signed extremes and output guards.\n" in a,"Native regression logs")


def check_session(meta,logs,inputs,scripts):
    need(logs["base"]==meta["base"]+"\n" and logs["tree"]==meta["tree"]+"\n","Stage identity")
    names=("check-desktop-logits","llama-server")
    need(ledger(logs["binaries.sha256"])==dict(zip(("build/pipe73/"+k for k in names),
         (meta["checker"],meta["server"]),strict=True)),"Runtime identities")
    need(logs["binaries.log"]=="".join(f"build/pipe73/{k}: OK\n" for k in names) and
         ledger(logs["checker.sha256"])=={STAGE+"/bin/check-kquants":meta["native"]},"Checked outputs")
    need("build 13171, commit "+meta["upstream"][:9] in logs["version.log"] and
         "GNU 14.2.0 for Linux x86_64" in logs["version.log"],"CPU build version")
    need(logs["suite.log"].endswith(logs["python.log"]) and
         re.search(r"Ran 353 tests in [\d.]+s\n\nOK \(skipped=4\)\n\Z",logs["python.log"]),"Python suite")
    need(len(inputs)==335 and logs["hash.log"]=="Verified 335 private export files for pipe73\n" and
         set(meta["after"])<=set(logs["sync.log"].splitlines()),"Staged source comparison")
    need(all(inputs[k]==h for k,h in meta["after"].items()),"Postimage hashes")
    for token in ("CMAKE_BUILD_TYPE=Release","Including CPU backend","ggml commit:  88405c1",
                  "desktop/dispatch.cpp.o","desktop-matmul.c.o",
                  *("Linking CXX executable bin/"+name for name in (*names,"check-kquants"))):
        need(token in logs["compile.log"],"Missing build entry "+token)
    need(logs["wide-marker.log"].splitlines()==["LLMCPU_KV512","llmcpu paired KV AVX-512"] and
         logs["pipeline-marker.log"].splitlines()==["LLMCPU_GRANITE_PIPE","LLMCPU_TEST_GRANITE_LAYERS",
          "llmcpu Granite mapped pipeline AVX-512 VNNI %d %s %s","llmcpu Granite mapped pipeline AVX-512 VNNI %d %s"],
          "Server dispatch markers")
    need(not logs["window-build.log"] and not logs["blocks-build.log"] and
         logs["window.log"]=="window checks passed\n" and logs["blocks.log"]=="9261 prompt cut tests passed\n",
         "Window and prefix tests")
    check_regression(logs["ungrouped.log"],logs["kv512.log"])
    it=iter(logs["stage.log"].splitlines())
    for step in STEPS:
        need(re.fullmatch(r"\d\d:\d\d:\d\d pipe73 "+step,next(it,"")),"Stage "+step)
        if step!="complete":
            for tail in logs[step+".log"].splitlines()[-2:]:
                need(next(it,None)==tail[:153],"Stage output "+step)
    need(next(it,None) is None,"Unexpected stage output")

    check_graph(logs)
    linked=ledger(logs["linked.sha256"])
    need(linked==meta["linked"] and linked[GUARD_PATH]==meta["guard"],"Guard or linked files")
    need(list(linked)==[GUARD_PATH,*(EXPORTED+"/src/desktop/"+k for k in NATIVE),
         *(STAGE+"/"+k for k in ("desktop-matmul.c",*LIBS))],"Link order")
    for k in NATIVE:
        name="src/desktop/"+k
        need(linked[EXPORTED+"/"+name]==inputs[name],"Linked source "+name)
    guards={k:digest(v.encode()) for k,v in logs.items() if k.startswith("guards/")}
    need(ledger(logs["evidence.sha256"])=={"guard":meta["observer"],**guards},"Graph check identities")
    need(scripts["guard.sh"]==(HERE/"guard.sh").read_text(),"Original guard driver")
    console=[GRAPH]+["PASS Granite pipeline disabled"]*len(DISABLED)+[f"{k}: OK" for k in linked]
    need(logs["native-guard.log"].splitlines()==console+["Granite hidden-state and fallback checks passed."],
         "Graph run console")
    pre=logs["pipepre.log"]
    need(pre.startswith(logs["binaries.log"]) and "Ran 5 tests in " in pre and "\nOK\n" in pre and
         "PASS 26 checked inputs" in pre,"Server preflight")
    refs=ledger("\n".join(x for x in pre.splitlines() if re.match(r"^[a-f0-9]{64}  ",x)))
    need(len(refs)==26 and refs["server"]==meta["server"] and refs["checker"]==meta["checker"] and
         all(h==inputs[k] for k,h in refs.items() if k.startswith(("scripts/","tests/","src/"))),
         "Server and checker preflight identities")
    return refs



def normalized(path,repo):
    source=str(repo.resolve()).encode()+b"/src/desktop/"
    raw=path.read_bytes()
    need(raw.count(source)==5 and raw.count(b"llmcpu_granite_pipe(cgraph, node_n, params)")==1,
         "The generated CPU source must reference the expected private tree and hook")
    return digest(raw.replace(source,b"@source/src/desktop/"))


def cmake_settings(path):
    result={}
    for line in path.read_text().splitlines():
        m=re.fullmatch(r"(CMAKE_BUILD_TYPE|CMAKE_GENERATOR|GGML_(?:AVX2|AVX512|FMA|F16C|CPU_REPACK|LLAMAFILE|NATIVE|OPENMP)|LLMCPU_(?:TEST_AVX2_ONLY|REFERENCE_ONLY|PROFILE)):[^=]+=(.+)",line)
        if m:
            result[m[1]]=m[2]
    return result


def fresh(meta,inputs,work):
    work=work.resolve(strict=True)
    stage=work/"build"
    source=work/"source"
    out=work/"observer"
    check_export(source,inputs)
    need(cmake_settings(stage/"CMakeCache.txt")==meta["config"],"Fresh build configuration")
    need(normalized(stage/"desktop-matmul.c",source)==meta["normalized_matmul"],"Generated fusion hook")
    check_regression((work/"ungrouped.log").read_text(),(work/"kv512.log").read_text())
    expected=[GUARD_PATH,*(str(source/"src/desktop"/k) for k in NATIVE),
              *(str(stage/k) for k in ("desktop-matmul.c",*LIBS))]
    linked=ledger((out/"linked.sha256").read_text())
    need(list(linked)==expected,"Rebuilt link paths")
    for k,h in linked.items():
        path=ROOT/k if k==GUARD_PATH else Path(k)
        need(checksum(path)==h,"Changed linked input "+k)
    records=ledger((out/"evidence.sha256").read_text())
    logs={str(k.relative_to(out)):k.read_text() for k in (out/"guards").glob("*.log")}
    check_graph(logs)
    need(set(records)==set(logs)|{"guard"},"Wrong graph receipts")
    for key,h in records.items():
        need(checksum(out/key)==h,"New graph evidence mismatch "+key)
    checks=ledger((work/"build.sha256").read_text())
    need(set(checks)=={"bin/"+k for k in ("llama-server","check-desktop-logits","check-kquants")},
         "Release executable coverage")
    for name,h in checks.items():
        need(checksum(stage/name)==h,"Changed release executable "+name)
        if name!="bin/check-kquants":
            raw=(stage/name).read_bytes()
            for event in (b"LLMCPU_GRANITE_PIPE",b"LLMCPU_TEST_GRANITE_LAYERS",
                          b"llmcpu Granite mapped pipeline AVX-512 VNNI %d %s %s",
                          b"llmcpu Granite mapped pipeline AVX-512 VNNI %d %s\n"):
                need(event in raw,"Missing pipeline marker "+name)
            need(b"llmcpu_test_granite_hidden" not in raw,"Test observer linked into "+name)
    print("Fresh build and guard results verified",checks["bin/llama-server"])


def check(history=None,source=None,work=None):
    meta=json.loads(read(HERE/"build.json",PIN))
    patch=patch_bytes(HERE/"release.patch.gz",meta["patch_gzip_sha256"],meta["release"],meta)
    inputs=json.loads(gzip.decompress(read(HERE/"export.json.gz",meta["inputs"])))
    scripts=expand(meta,"scripts")
    logs=expand(meta,"logs")
    read(V3/"guard.cpp",meta["guard"])
    read(DESKTOP/"batching/prefix-blocks/limit.cpp",meta["limit"])
    check_delta(meta,scripts,patch)
    check_session(meta,logs,inputs,scripts)
    if history:
        reproduce(history,meta,patch,{})
    if source:
        check_export(source,inputs)
    if work:
        fresh(meta,inputs,work)
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,help="Local Git checkout containing the recorded base commit")
    parser.add_argument("--source",type=Path,help="The 335 archived inputs after applying release.patch")
    parser.add_argument("--fresh",type=Path,help="New build folder created by rebuild.sh")
    args=parser.parse_args()
    result=check(args.history,args.source,args.fresh)
    print("PASS",result["tag"],result["tree"],result["server"])
