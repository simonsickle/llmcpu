"""Verify the four-input Q4_K dispatcher and both narrow fallbacks on Linux."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

HERE=Path(__file__).resolve().parent
SCREEN=Path("results/desktop/avx512/q4-decode/four-inputs/check.cpp")
NARROW=Path("results/desktop/avx2/q4-shared/two")
FLAG="LLMCPU_Q4_FOUR"
ON={FLAG:"1"}
BATCH={"LLMCPU_Q4_RAW_BATCH":"1"}
BOTH=ON|BATCH
AVX2={"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"}
VL={"LLMCPU_AVX512":"256"}
OFF,A2,VNNI,ROWS,SPLIT=range(5)
NAMES=("off","AVX2","AVX-VNNI","x1","split")
CONTROLS={
    "unset":(ROWS,{}),
    "zero":(ROWS,{FLAG:"0"}),
    "empty":(ROWS,{FLAG:""}),
    "invalid":(ROWS,{FLAG:"01"}),
    "suffix":(ROWS,{FLAG:"1 "}),
    "raw-batch-only":(ROWS,BATCH),
    "one":(SPLIT,ON),
    "silent":(SPLIT,ON|{"LLMCPU_TRACE":"0"}),
    "both":(SPLIT,BOTH),
    "siblings":(SPLIT,BOTH|{"LLMCPU_RAW_Q4":"1","LLMCPU_Q4_TWO":"split","LLMCPU_Q4_GEMV4":"1"}),
    "groups-off":(SPLIT,ON|{"LLMCPU_NO_GROUPS":"1","LLMCPU_NO_OFFSETS":"1"}),
    "stock":(OFF,BOTH|{"LLMCPU_STOCK":"1"}),
    "raw-off":(OFF,BOTH|{"LLMCPU_RAW_Q4":"0"}),
    "raw-invalid":(OFF,BOTH|{"LLMCPU_RAW_Q4":"01"}),
    "pairs-off":(OFF,BOTH|{"LLMCPU_NO_PAIRS":"1"}),
    "sgemm-off":(OFF,BOTH|{"LLMCPU_NO_SGEMM":"1"}),
    "narrow":(OFF,ON|{"LLMCPU_AVX512":"0"}),
    "vnni-off":(OFF,ON|{"LLMCPU_VNNI":"0"}),
    "avx2":(OFF,ON|AVX2),
    "vl":(OFF,ON|VL),
    "avx2-both":(A2,BOTH|AVX2),
    "vl-both":(VNNI,BOTH|VL),
    "vl-silent":(VNNI,BOTH|VL|{"LLMCPU_TRACE":"0"}),
    "avx2-pairs-off":(OFF,BOTH|AVX2|{"LLMCPU_NO_PAIRS":"1"}),
    "vl-sgemm-off":(OFF,BOTH|VL|{"LLMCPU_NO_SGEMM":"1"}),
    "vnni-off-both":(A2,BOTH|VL|{"LLMCPU_VNNI":"0"}),
}
SYMBOLS=("llmcpu_q4rows_pack4","llmcpu_q4rows_4","llmcpu_q4quad_split")
TRAP="PASS AVX2-only dispatcher excludes the four-input kernel and selector, 40 graphs with trap assembly"
PAGES="PASS 686 protected four-input cases, 80016 scores per product"
DIRECT="PASS four-input gate, 144 guarded strips and 38 dense projections"
GRAPHS="PASS 20 dense and routed GGML graphs with linked stock Q4_K outputs"
FINAL=f"PASS {len(CONTROLS)} controls and {20*(len(CONTROLS)+2)} GGML graphs including restricted runs"


def line(label):
    return f"PASS {label} selected={NAMES[CONTROLS[label][0]]}"


def expected():
    return "\n".join([TRAP,PAGES,*map(line,CONTROLS),FINAL,""]).encode()


def pinned(path,digest):
    source=next(base/path for base in (*HERE.parents,Path.cwd()) if (base/path).is_file())
    data=source.read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError("Changed fixture "+str(source))
    return source,data


def fixtures():
    # Keep the protected screen's exact dimensions, data and x1 reference.
    # Only split was integrated. Use the product's descriptor definition.
    _,data=pinned(SCREEN,"ade8c4551373eaa7ac902f87956dd34beeb1258c3833a4a4b33f197999d615f4")
    data=data.replace(b"struct llmcpu_row { const char *input; float *output; };",b"")
    data=data.replace(b', {"word",llmcpu_q4quad_word}',b'')
    data=data.replace(b"int main() {",b"static void pages() {")
    screen=data[:data.index(b"    std::puts(")]+b"}\n"
    # Reuse the checked AVX2/VNNI wrappers, byte-level panel checks,
    # expected call counter and stock dot helper from the narrow study.
    _,data=pinned(NARROW/"check.cpp","35c675d36e19580d8929274cd2f326c9a87ae5fb118976354da07884003f4f5f")
    headers=data[:data.index(b"#define CHECK")]
    wrappers=data[data.index(b"namespace {"):data.index(b"// Verify the exposed gate")]
    return screen+headers+wrappers+b"}\n"


def verify(binary,mode,env,path):
    result=sp.run([binary,mode,str(path)],env=env,capture_output=True,text=True,timeout=120)
    traces=[s for s in result.stderr.splitlines() if "Q4_K four" in s or "Q4_K raw rows" in s]
    markers=[]
    if env["LLMCPU_TRACE"]=="1":
        if path==SPLIT:
            markers=["llmcpu Q4_K four split AVX-512 VNNI"]
        if path in (A2,VNNI):
            markers=[f"llmcpu Q4_K raw rows {NAMES[path]}"]
    proof={"pages":PAGES,"direct":DIRECT,"graphs":GRAPHS}[mode]
    if result.returncode or result.stdout!=proof+"\n" or traces!=markers:
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{binary.name} {mode} failed with status {result.returncode}, expected {markers}")


def check(root,build):
    path,source=pinned(NARROW/"native.py","cfd53e0442204ab39dfb7a92e516f24e8495be98115c0018ce69e2520cbc0307")
    narrow=ModuleType("narrow")
    narrow.__file__=str(path)
    exec(compile(source,str(path),"exec"),narrow.__dict__)
    recipe=narrow.recipe()
    records=json.loads((build/"compile_commands.json").read_bytes())
    cc=recipe(root,build,records,"src/desktop/dispatch.cpp")
    cxx=recipe(root,build,records,"tests/kquants.cpp")
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_STOCK="0",LC_ALL="C")
    lib=build/"llama/ggml/src"
    archives=[lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory(prefix="q4-four-") as temp:
        tmp=Path(temp)
        def run(*cmd,cwd=build):
            return sp.run(cmd,cwd=cwd,env=env,stdout=sp.PIPE,text=True,check=True).stdout
        def link(name,*objects):
            exe=tmp/name
            run(cxx[0],*objects,*("-Wl,--wrap="+s for s in SYMBOLS+narrow.SYMBOLS),
                "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",exe)
            return exe
        (tmp/"fixtures.inc").write_bytes(fixtures())
        obj=tmp/"check.o"
        run(*cxx,"-std=c++17","-march=x86-64-v3","-I",tmp,"-c",HERE/"check.cpp","-o",obj)
        restricted=tmp/"restricted.o"
        run(*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted)
        raw=restricted.read_bytes()
        names={s.split()[-1] for s in run("nm","-u",restricted).splitlines() if s}
        if (any(s.encode() in raw for s in (*SYMBOLS,FLAG,"Q4_K four")) or
                not set(narrow.A2)<=names or set(narrow.VNNI)&names):
            raise ValueError("Unexpected symbols or selector in AVX2-only dispatcher")
        harness,isolated=narrow.trap_objects(root/"src/desktop",tmp,obj,run)
        fallback=link("restricted",harness,restricted,isolated)
        verify(fallback,"graphs",env|ON,OFF)
        verify(fallback,"graphs",env|BOTH,A2)
        print(TRAP,flush=True)
        checker=link("normal",obj)
        verify(checker,"pages",env,ROWS)
        print(PAGES,flush=True)
        for label,(path,settings) in CONTROLS.items():
            if path in (ROWS,SPLIT):
                verify(checker,"direct",env|settings,path)
            verify(checker,"graphs",env|settings,path)
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    root=args.source.resolve(strict=True)
    check(root,(args.build or root/"build/linux").resolve(strict=True))
