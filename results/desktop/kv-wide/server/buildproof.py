"""Read-only checks of the experimental patch, source ancestry and exact native test receipts."""
import argparse
import gzip
from pathlib import Path
import re
import sys

import protocol as p
from protocol import HERE,need,eq,sha,digest

DESKTOP=p.STAFF.parent.parent
sys.path.insert(0,str(DESKTOP/"batching/eight/gaps"))
from native import read as checked, patch_bytes, check_export
from trees import reproduce

PIN="28bd22ae1ae97a3104a1680976e11ac1f6396a88577e3aa7203f73c6aae064ad"
STEPS="python hash park sync compile version guard wide-marker window-build window blocks-build blocks ungrouped kv512 binaries complete".split()


def expand(meta,name):
    info=meta[name]
    packed=checked(HERE/(name+".json.gz"),info["gzip_sha256"])
    logs=p.read(gzip.decompress(packed))
    eq({k:sha(v.encode()) for k,v in logs.items()},info["files"],"Changed "+name)
    return logs


def check_logs(meta,logs):
    need(logs["base"]==meta["base"]+"\n" and logs["tree"]==meta["tree"]+"\n","Tree mismatch")
    need(logs["binaries.sha256"]==meta["binary"]+"  build/kvserver68/llama-server\n" and
         logs["binaries.log"]=="build/kvserver68/llama-server: OK\n" and
         logs["checker.sha256"]==meta["checker"]+"  local-runs/index-check/raw17/build/stage/bin/check-kquants\n",
         "Wrong binary")
    need("build 13171, commit "+meta["upstream"][:9] in logs["version.log"] and
         "GNU 14.2.0 for Linux x86_64" in logs["version.log"],"Wrong platform")
    need(logs["suite.log"].endswith(logs["python.log"]) and
         re.search(r"Ran 353 tests in [0-9.]+s\n\nOK \(skipped=4\)\n\Z",logs["python.log"]),"Offline tests")
    need(logs["hash.log"]=="Verified 333 private export files for kvserver68\n" and
         set(meta["after"])<=set(logs["sync.log"].splitlines()),"Export verification")
    need(all(s in logs["compile.log"] for s in ("CMAKE_BUILD_TYPE=Release","Including CPU backend",
         "desktop-ops.cpp.o","Linking CXX executable bin/check-kquants","Linking CXX executable bin/llama-server")),
         "Native targets")
    need(logs["wide-marker.log"].splitlines()==["LLMCPU_KV512",p.MARK] and
         logs["guard.log"].splitlines()==["llmcpu_prefix_block","llmcpu prefix blocks %d %d %d %d"],
         "Unexpected server strings")
    need(not logs["window-build.log"] and not logs["blocks-build.log"] and logs["window.log"]=="window checks passed\n"
         and logs["blocks.log"]=="9261 prompt cut tests passed\n","Window or prompt-block tests")
    need(logs["kv512.log"]==logs["ungrouped.log"] and "Grouped attention, 832 partial and output tests passed."
         in logs["kv512.log"] and logs["kv512.log"].endswith("including signed extremes and output guards.\n"),
         "Native regression checks")
    it=iter(logs["driver.log"].splitlines())
    for step in STEPS:
        need(re.fullmatch(r"\d\d:\d\d:\d\d kvserver68 "+step,next(it,"")),"Missing step "+step)
        if step!="complete":
            for line in logs[step+".log"].splitlines()[-2:]:
                need(next(it,None)==line[:153],"Build transcript mismatch "+step)
    need(next(it,None) is None,"Unexpected driver output")


def check_kernel(meta,patch):
    scripts=expand(meta,"scripts")
    kernel=checked(DESKTOP/"kv-wide/native/kvwide.cpp",meta["kernel"]).decode()
    # The probe transported a byte packet. The runtime already has a typed step array.
    body=kernel[kernel.index("#define WIDE"):kernel.index("#undef WIDE")+len("#undef WIDE")]
    body=body.replace("Step step;","const kv_step & step=steps[i];")
    body=body.replace("        std::memcpy(&step,steps+i*sizeof(step),sizeof(step));\n","")
    body=body.replace("const char * __restrict steps","const kv_step * __restrict steps")
    body=body.replace("WIDE","LLMCPU_ATTN_TARGET")
    prefix="local-runs/kvserver68/"
    code=scripts[prefix+"guard.inc"]+body+"\n"+scripts[prefix+"fallback.inc"]
    name="src/desktop/kv512.inc"
    after=patch.split(("+++ b/"+name+"\n").encode(),1)[1].split(b"\n",1)[1]
    need(sha(code.encode())==meta["after"][name] and
         b"".join(line[1:] for line in after.splitlines(keepends=True))==code.encode(),"Different kernel")


UNIT_PIN="9055b7f7260975a2b592d4199c473aa35fbac33155ef6492cc01298564dd6f8d"
UNIT_BINARY="2b6405edc810716d7635fe2f4382d932b6b9c776ae1ba47e93bf781700d9479b"
UNIT_LIB="3799113d2ec8b901470b1a708d43a699cfd25a11df157eed990cf60a4df94820"


def check_unit():
    base=HERE/"unit"
    data=p.read(gzip.decompress(checked(base/"session.json.gz",UNIT_PIN)))
    files={"local-runs/kvtest68/"+name:digest(base/name) for name in ("unit.cpp","paired_attention.inc")}
    files["local-runs/kvtest68/check.sh"]=sha(data["check.sh"].encode())
    files["local-runs/index-check/raw17/build/stage/llama/ggml/src/libggml-cpu.a"]=UNIT_LIB
    need(data["sources.sha256"]=="".join(h+"  "+k+"\n" for k,h in files.items()) and
         data["binary.sha256"]==UNIT_BINARY+"  build/kvtest68/check\n","Different standalone guard")
    cases=("default","enabled","other","VNNI=0","AVX512=0","AVX512=256","STOCK=1","NO_F32=1")
    results=[]
    for case in cases:
        lines=data[case+".log"].splitlines()
        total=12 if case=="enabled" else 0
        need(lines[-1]==f"Paired KV matched all 33 chunks, {total} used AVX-512." and
             lines.count(p.MARK)==int(bool(total)),"Wrong standalone dispatch "+case)
        results.append(lines[-1])
    expected=results+[k+": OK" for k in (*files,"build/kvtest68/check")]
    need(data["unit.log"].splitlines()[-len(expected):]==expected,"Different standalone output")
    return files["local-runs/kvtest68/paired_attention.inc"]


KERNEL="src/desktop/kv512.inc"
CLANG19="1654fd0bea9a9455230b3dc0b97078da7f24940db28ae4004bc7563c45f1651e"
ORIGINAL=b'#define LLMCPU_ATTN_TARGET __attribute__((target("avx512f,avx512dq,avx512bw,avx512vl,fma,f16c")))\n'
BRANCH=(b"#if defined(__clang__) && __clang_major__ >= 19\n"
        b"// Recent Clang headers explicitly require 512-bit EVEX for ZMM intrinsics.\n"+
        ORIGINAL.replace(b"f16c",b"f16c,evex512")+b"#else\n"+ORIGINAL+b"#endif\n")


def kernel_form(meta,data):
    measured=meta["after"][KERNEL]
    if p.sha(data)==measured:
        return "measured"
    need(p.sha(data)==CLANG19 and data.count(BRANCH)==1 and
         p.sha(data.replace(BRANCH,ORIGINAL))==measured,"Different KV kernel")
    return "clang19-evex512"



COMPILER_PIN="23bcb7b29410c0fd79ef529e7a67b9fb20577b445e6bd7348685151d0b223e8b"


def check_compilers(meta,repo=None):
    data=p.read(gzip.decompress(checked(HERE/"unit/compilers.json.gz",COMPILER_PIN)))
    files=data["files"]
    for tag in ("68","69"):
        stage=data[tag]
        patch=stage["patch"].encode()
        need(sha(patch)==stage["release"] and stage["base"]==data["68"]["base"] and
             stage["before"]==data["68"]["before"],"Wrong integration parent")
        expected=meta["after"]|{"tests/paired_attention.inc":check_unit(),
            "tests/kquants.cpp":"b02363e49d933eeb474fa4ac3d6229e89a6f0934158cefcda8f4e53cad8a24f4"}
        if tag=="69":
            expected[KERNEL]=CLANG19
        eq(stage["after"],expected,"Integrated files")
        piece=patch.split(("+++ b/"+KERNEL+"\n").encode(),1)[1].split(b"diff --git ",1)[0]
        body=b"".join(line[1:] for line in piece.splitlines(keepends=True)[1:])
        need(sha(body)==expected[KERNEL] and kernel_form(meta,body)==("measured" if tag=="68" else "clang19-evex512"),
             "Kernel changed")
        need(stage["hashes"]==f"Verified 334 private export files for kvrelease{tag}\n" and
             re.search(r"Ran 353 tests in [0-9.]+s\n\nOK \(skipped=4\)\n\Z",stage["python"]),"Candidate suite")
        if repo:
            reproduce(repo,stage,patch,{})
    checker=files["slot68/kqtest.log"]
    need(re.search(r"(?m)^checker sha256 [a-f0-9]{64}$",checker),"Missing integrated checker")
    for flag,count in ((0,0),(1,12)):
        output=files[f"slot68/kq-full-{flag}.log"]
        line=f"Paired KV matched all 33 chunks, {count} used AVX-512."
        need(output.splitlines().count(line)==1 and
             f"LLMCPU_KV512 {flag} PASS {sha(output.encode())} {output.splitlines()[-1]}" in checker,
             "Integrated guard failed")
    first=files["slot68/windows.log"]
    need("requires target feature 'evex512'" in first and "CalledProcessError" in first,"Missing Clang rejection")
    final=files["slot69/compiler.log"]
    need(re.search(r"(?m)^Identical GCC preprocessed source [a-f0-9]{64}$",final) and
         re.search(r"(?m)^GCC b13171 desktop-ops\.cpp\.o ([a-f0-9]{64}) Clang guard build \1$",final) and
         "Identical complete Linux object" in final and "clang version 20.1.2" in final and
         "ZMM FP16 to FP32 conversions found" in final,"Different compiler output")
    for target in ("desktop-ops.cpp","kquants.cpp"):
        need(re.search(r"(?m)^Windows COFF "+re.escape(target)+r" [1-9]\d* [a-f0-9]{64}$",final),
             "Missing Windows object "+target)
    for log in (final,checker):
        for path in ("build/kvserver68/llama-server","local-runs/kvtest68/paired_attention.inc",
                     "local-runs/index-check/raw17/build/stage/llama/ggml/src/libggml-cpu.a"):
            need(log.splitlines().count(path+": OK")==2,"Pre/post compile identity "+path)
    return data["69"]

def check(repo=None,source=None):
    meta=p.read(checked(HERE/"build.json",PIN))
    patch=patch_bytes(HERE/"release.patch.gz",meta["patch_gzip_sha256"],meta["release"],meta)
    check_logs(meta,expand(meta,"logs"))
    check_kernel(meta,patch)
    check_compilers(meta,repo)
    eq(meta["tools"],p.tools(),"Measured driver mismatch")
    need(all(meta["sources"][k]==v for k,v in (p.PINS|meta["after"]).items()),"Native inputs")
    checked(DESKTOP/"batching/prefix-blocks/limit.cpp",meta["limits"])
    if repo:
        reproduce(repo,meta,patch,{})
    if source:
        check_export(source,meta["sources"]|meta["guard_source"])
    return meta


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history",type=Path,help="Reconstruct the measured Git tree from a local checkout")
    parser.add_argument("--source",type=Path,help="Check the original patched export")
    parser.add_argument("--write-production-patch",type=Path,help="Extract the corrected integration diff for 47f806a")
    args=parser.parse_args()
    result=check(args.history,args.source)
    if args.write_production_patch:
        updated=check_compilers(result)
        with args.write_production_patch.open("xb") as target:
            target.write(updated["patch"].encode())
    print("Verified",result["tag"],result["tree"],result["binary"])
