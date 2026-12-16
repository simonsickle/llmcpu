"""Verify Q4_K two-position dispatch against linked stock dots and GGML graphs."""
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
BASE = Path("results/desktop/avx512/q4-decode")
SCREEN = BASE/"two/streams/check.cpp"
PRIOR = BASE/"four/native.py"
FLAG = "LLMCPU_Q4_TWO"
NAMES = ("off","split","t0_2")
SYMBOLS = ("llmcpu_q4rows_pack2","llmcpu_q4rows_2","llmcpu_q4dual_split","llmcpu_q4dual_t0_2")
WIDE = {
    "unset":{},
    "zero":{FLAG:"0"},
    "empty":{FLAG:""},
    "invalid":{FLAG:"t1_4"},
    "suffix":{FLAG:"split "},
    "split":{FLAG:"split"},
    "t0_2":{FLAG:"t0_2"},
    "silent":{FLAG:"split","LLMCPU_TRACE":"0"},
    "raw-on":{FLAG:"t0_2","LLMCPU_RAW_Q4":"1"},
    "groups-off":{FLAG:"split","LLMCPU_NO_GROUPS":"1","LLMCPU_NO_OFFSETS":"1"},
}
BYPASS = {
    "stock":{FLAG:"split","LLMCPU_STOCK":"1"},
    "raw-off":{FLAG:"t0_2","LLMCPU_RAW_Q4":"0"},
    "raw-invalid":{FLAG:"split","LLMCPU_RAW_Q4":"01"},
    "pairs-off":{FLAG:"t0_2","LLMCPU_NO_PAIRS":"1"},
    "sgemm-off":{FLAG:"split","LLMCPU_NO_SGEMM":"1"},
    "vl":{FLAG:"t0_2","LLMCPU_AVX512":"256"},
    "narrow":{FLAG:"split","LLMCPU_AVX512":"0"},
    "vnni-off":{FLAG:"t0_2","LLMCPU_VNNI":"0"},
    **{"avx2-"+s:{FLAG:s,"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"} for s in NAMES[1:]},
}
CONTROLS = WIDE|BYPASS
FIRST = "PASS AVX2-only dispatcher excludes both kernels and the selector, verified both fallbacks"
PAGES = "PASS 805 protected Q4_K views for split and t0_2"
DIRECT = "PASS guarded two-position helper, unselected rows and dense projection boundaries"
GRAPHS = "PASS 12 GGML graphs with stock Q4_K outputs and checked two-position calls"
FINAL = "PASS 20 controls and 264 GGML graphs including two restricted-dispatch runs"


def selected(label):
    name=WIDE.get(label,{}).get(FLAG)
    return NAMES.index(name) if name in NAMES else 0


def line(label):
    return f"PASS {label} selected={NAMES[selected(label)]}"


def expected():
    return "\n".join([FIRST,PAGES,*map(line,CONTROLS),FINAL,""]).encode()


def pinned(path,digest):
    source=next(base/path for base in HERE.parents if (base/path).is_file())
    data=source.read_bytes()
    if sha256(data).hexdigest()!=digest:
        raise ValueError("Unexpected prior source "+str(path))
    return data


def fixtures():
    # Reuse the original screen's two-sided protected inputs, independent
    # outputs, extreme codes and panel limits for the selected kernels.
    data=pinned(SCREEN,"72e8563da1d59fd6fc4fa505bbd1d6868d45733efa5a7139dc74e80dc4c27ecc")
    data=data.replace(b"struct llmcpu_row { const char * input; float * output; };",b"")
    start=data.index(b'        {"dual",llmcpu_q4dual_512}')
    end=data.index(b"    };",start)
    data=data[:start]+b'        {"split",llmcpu_q4dual_split}, {"t0_2",llmcpu_q4dual_t0_2}\n'+data[end:]
    data=data.replace(b"int main() {",b"static void pages() {")
    return data[:data.index(b"    std::puts(")]+b"}\n"


def verify(binary,mode,env,index,wide):
    result=sp.run([binary,mode,str(index),str(int(wide))],env=env,
                  capture_output=True,text=True,timeout=120)
    trace=[s for s in result.stderr.splitlines() if "Q4_K two" in s]
    marker=[f"llmcpu Q4_K two {NAMES[index]} AVX-512 VNNI"] if index and env["LLMCPU_TRACE"]=="1" else []
    proof={"pages":PAGES,"direct":DIRECT,"graphs":GRAPHS}[mode]
    if result.returncode or result.stdout!=proof+"\n" or trace!=marker:
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{mode} failed with status {result.returncode}, expected trace {marker}")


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
    with TemporaryDirectory(prefix="q4-two-") as temp:
        tmp=Path(temp)
        def run(*cmd):
            sp.run(cmd,cwd=build,env=env,check=True)
        restricted=tmp/"restricted.o"
        run(*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted)
        raw=restricted.read_bytes()
        if any(s.encode() in raw for s in [*SYMBOLS,FLAG,"Q4_K two"]):
            raise ValueError("Q4_K two-position kernels still present in AVX2-only dispatcher")
        (tmp/"fixtures.inc").write_bytes(fixtures())
        obj=tmp/"check.o"
        run(*cxx,"-std=c++17","-march=x86-64-v3","-I",tmp,"-c",HERE/"check.cpp","-o",obj)
        def link(name,*objects):
            exe=tmp/name
            run(cxx[0],obj,*objects,*("-Wl,--wrap="+s for s in SYMBOLS),
                "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",exe)
            return exe
        # Replace only the dispatcher. The rest of the ordinary release
        # archive stays linked so an unexpected wide call is observable.
        fallback=link("restricted",restricted)
        for name in NAMES[1:]:
            verify(fallback,"graphs",env|{FLAG:name},0,False)
        print(FIRST,flush=True)
        checker=link("mapped")
        verify(checker,"pages",env,0,True)
        print(PAGES,flush=True)
        for label,settings in CONTROLS.items():
            wide=label in WIDE
            if wide:
                verify(checker,"direct",env|settings,selected(label),wide)
            verify(checker,"graphs",env|settings,selected(label),wide)
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--build",type=Path)
    args=parser.parse_args()
    root=args.source.resolve(strict=True)
    check(root,(args.build or root/"build/linux").resolve(strict=True))
