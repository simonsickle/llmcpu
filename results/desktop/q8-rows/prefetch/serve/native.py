"""Exercise actual eight-row Q8_0 dispatch, protected streams and GGML graphs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

HERE = Path(__file__).resolve().parent
SCREEN = Path("results/desktop/q8-rows/prefetch")
PRIOR = Path("results/desktop/avx512/q4-decode/four/native.py")
FLAG = "LLMCPU_Q8_PREFETCH"
NAMES = ("","t0_8","t1_16","unroll")
SYMBOLS = ["llmcpu_rows8_1"+("_"+s if s else "") for s in NAMES]
WIDE = {
    "unset":{},
    "zero":{FLAG:"0"},
    "empty":{FLAG:""},
    "invalid":{FLAG:"t0_16"},
    "suffix":{FLAG:"t0_8 "},
    "t0_8":{FLAG:"t0_8"},
    "t1_16":{FLAG:"t1_16"},
    "unroll":{FLAG:"unroll"},
}
BYPASS = {
    "stock":{FLAG:"t0_8","LLMCPU_STOCK":"1"},
    "vl":{FLAG:"t1_16","LLMCPU_AVX512":"256"},
    "vnni-off":{FLAG:"unroll","LLMCPU_VNNI":"0"},
    "pairs-off":{FLAG:"t1_16","LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":{FLAG:"t0_8","LLMCPU_NO_SGEMM":"1"},
    "offsets-off":{FLAG:"t1_16","LLMCPU_NO_OFFSETS":"1"},
    "groups-off":{FLAG:"unroll","LLMCPU_NO_GROUPS":"1"},
    "stream":{FLAG:"t0_8","LLMCPU_STREAM_ROWS":"1"},
    **{"avx2-"+s:{FLAG:s,"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"} for s in NAMES[1:]},
}
CONTROLS = WIDE|BYPASS
FIRST = "PASS AVX2-only dispatch omits all Q8_0 prefetch symbols and controls"
PAGES = "PASS 165 guarded views with bounded final calls"
DIRECT = "PASS dense, routed, padded, signed and tail checks"
GRAPHS = "PASS 6 GGML graphs with exact singleton counts"
FINAL = "PASS 19 controls, 114 GGML graphs and 4032 guarded dispatch comparisons"


def line(label):
    return f"PASS {label} x8={int(label in WIDE)} selected={label if label in NAMES else 'off'}"


def expected():
    return "\n".join([FIRST,PAGES,*map(line,CONTROLS),FINAL,""]).encode()


def pinned(path,digest):
    source=next(base/path for base in HERE.parents if (base/path).is_file())
    data=source.read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError("Unexpected prior source "+str(path))
    return data


def fixtures():
    text=pinned(SCREEN/"check.cpp","570eaf3e7a7aa587a32be73ff42fa46787531c2ccc581c3b02e3933a348b77fa")
    # Use rows.h for the ABI. Exercise the two selected distances and
    # the unroll-only control with the original page-protected views.
    text=text.split(b"int main() {",1)[0]
    text=text.replace(b"struct llmcpu_row { const char *input; float *output; };",b"")
    text=text.replace(b"Kernel llmcpu_rows8_1;",b"Kernel llmcpu_rows8_1,llmcpu_rows8_1_unroll;")
    return (text[:text.index(b"constexpr Arm arms[]")] + b"""constexpr Arm arms[]={
    {llmcpu_rows8_1_t0_8,8},{llmcpu_rows8_1_t1_16,16},{llmcpu_rows8_1_unroll,8}
};

""" + text[text.index(b"void check("):])


def verify(binary,mode,env,selected,wide):
    result=sp.run([binary,mode,str(selected),str(int(wide))],env=env,
                  capture_output=True,text=True,timeout=120)
    trace=[s for s in result.stderr.splitlines() if "Q8_0 prefetch" in s]
    marker=[f"llmcpu Q8_0 prefetch {NAMES[selected]} AVX-512 VNNI"] if selected else []
    proof={"pages":PAGES,"direct":DIRECT,"graphs":GRAPHS}[mode]
    if result.returncode or result.stdout!=proof+"\n" or trace!=marker:
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{mode} failed with status {result.returncode}, selected={selected}")


def check(root,build):
    old=ModuleType("linux_recipe")
    old.__file__=str(PRIOR)
    exec(compile(pinned(PRIOR,"5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684"),
                 str(PRIOR),"exec"),old.__dict__)
    records=json.loads((build/"compile_commands.json").read_bytes())
    cc=old.recipe(root,build,records,"src/desktop/dispatch.cpp")
    cxx=old.recipe(root,build,records,"tests/kquants.cpp")
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_STOCK="0")
    lib=build/"llama/ggml/src"
    archives=[lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory(prefix="q8-prefetch-") as temp:
        tmp=Path(temp)
        restricted=tmp/"restricted.o"
        sp.run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted],
               cwd=build,env=env,check=True)
        raw=restricted.read_bytes()
        if any(s.encode() in raw for s in [*SYMBOLS,FLAG,"Q8_0 prefetch"]):
            raise ValueError("Q8_0 prefetch still present in AVX2-only dispatcher")
        print(FIRST,flush=True)
        (tmp/"fixtures.inc").write_bytes(fixtures())
        checker=tmp/"mapped"
        sp.run([*cxx,"-std=c++17","-march=x86-64-v3","-I",tmp,HERE/"check.cpp",
                *("-Wl,--wrap="+name for name in SYMBOLS),
                "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",checker],
               cwd=build,env=env,check=True)
        verify(checker,"pages",env,0,True)
        print(PAGES,flush=True)
        for label,settings in CONTROLS.items():
            selected=NAMES.index(label) if label in NAMES else 0
            wide=label in WIDE
            # Direct strips are an internal entry point for enabled
            # kernels. Exercise disabled routes from GGML's public graph.
            if wide:
                verify(checker,"direct",env|settings,selected,wide)
            verify(checker,"graphs",env|settings,selected,wide)
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    root=args.source.resolve(strict=True)
    check(root,(args.build or root/"build/linux").resolve(strict=True))
