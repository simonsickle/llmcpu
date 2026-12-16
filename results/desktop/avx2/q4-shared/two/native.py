"""Check the narrow raw Q4_K products and dispatched GGML operations on Linux."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

HERE=Path(__file__).resolve().parent
PRIOR=Path("results/desktop/avx512/q4-decode/four/native.py")
FLAG="LLMCPU_Q4_RAW_BATCH"
AVX2={"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"}
VL={"LLMCPU_AVX512":"256"}
ON={FLAG:"1"}
NAMES=("off","AVX2","AVX-VNNI")
CONTROLS={
    "avx2-default":(0,AVX2),
    "vl-default":(0,VL),
    "avx2":(1,AVX2|ON),
    "vl":(2,VL|ON),
    "vnni-off":(1,VL|ON|{"LLMCPU_VNNI":"0"}),
    "raw-on":(2,VL|ON|{"LLMCPU_RAW_Q4":"1"}),
    "silent":(1,AVX2|ON|{"LLMCPU_TRACE":"0"}),
    "wide":(0,ON),
    "stock":(0,VL|ON|{"LLMCPU_STOCK":"1"}),
    "raw-off":(0,AVX2|ON|{"LLMCPU_RAW_Q4":"0"}),
    "raw-invalid":(0,VL|ON|{"LLMCPU_RAW_Q4":"01"}),
    "no-pairs":(0,VL|ON|{"LLMCPU_NO_PAIRS":"1"}),
    "no-sgemm":(0,AVX2|ON|{"LLMCPU_NO_SGEMM":"1"}),
    "zero":(0,AVX2|{FLAG:"0"}),
    "empty":(0,VL|{FLAG:""}),
    "invalid":(0,AVX2|{FLAG:"01"}),
    "suffix":(0,VL|{FLAG:"1 "}),
}
PREP="llmcpu_q4m_prepare"
A2=(PREP,*(f"llmcpu_q4m_avx2_{n}" for n in (2,3,4)),"llmcpu_q4raw_strip_avx2")
VNNI=(*(f"llmcpu_q4m_vnni_{n}" for n in (2,3,4)),"llmcpu_q4raw_strip_vnni")
SYMBOLS=A2+VNNI
DIRECT="PASS 374 guarded Q4_K shapes, panel bytes, row tails and rounding"
GRAPHS="PASS 16 dense and routed GGML graphs with linked stock Q4_K outputs"
TRAP="PASS restricted dispatcher and CMake AVX2 trap kernels, 374 guarded shapes and 32 graphs"
FINAL=f"PASS {len(CONTROLS)} controls and {16*(2+len(CONTROLS))} GGML graphs including restricted runs"


def line(label):
    return f"PASS {label} selected={NAMES[CONTROLS[label][0]]}"


def expected():
    return "\n".join([TRAP,*map(line,CONTROLS),FINAL,""]).encode()


def recipe():
    path=next(base/PRIOR for base in (*HERE.parents,Path.cwd()) if (base/PRIOR).is_file())
    source=path.read_bytes()
    if sha256(source).hexdigest()!="5189b3258102201c76a8c1254f9f2338d843d0fa91388e36af9a6ea436d19684":
        raise ValueError("Changed desktop compile recipe")
    mod=ModuleType("four_native")
    mod.__file__=str(path)
    exec(compile(source,str(path),"exec"),mod.__dict__)
    return mod.recipe


def verify(binary,mode,env,index):
    result=sp.run([binary,mode,str(index)],env=env,capture_output=True,text=True,timeout=120)
    trace=[s for s in result.stderr.splitlines() if "Q4_K raw rows" in s]
    marker=[f"llmcpu Q4_K raw rows {NAMES[index]}"] if index and env["LLMCPU_TRACE"]=="1" else []
    proof={"direct":DIRECT,"graphs":GRAPHS}[mode]
    if result.returncode or result.stdout!=proof+"\n" or trace!=marker:
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{binary.name} {mode} failed with status {result.returncode}, expected trace {marker}")


def trap_script(path):
    # Run the production substitutions in CMake script mode. No project
    # configuration or checkout is required for this isolated assembly.
    text=path.read_text()
    fn=text.index("function(replace_once ")
    end=text.index("endfunction()",fn)+len("endfunction()")
    start=text.index('    set(FOLD4_ASM "')
    stop=text.index('    set_source_files_properties(',start)
    body=text[start:stop]
    body="\n".join(s for s in body.splitlines() if not s.strip().startswith("set_property("))
    return (text[fn:end]+'\nset(ASM_SOURCE "${DESKTOP}/kquants.S")\n'+
            body.replace('${CMAKE_CURRENT_SOURCE_DIR}','${DESKTOP}')+"\n")


def trap_objects(desktop,tmp,checker,run):
    # Keep the ordinary stock GGML archives. Rename all definitions in
    # the separate trap object to avoid colliding with ordinary assembly,
    # then redirect only the wrappers' five AVX2 callees to that object.
    script=tmp/"trap.cmake"
    script.write_text(trap_script(desktop/"CMakeLists.txt"))
    run("cmake",f"-DDESKTOP={desktop}","-P",script,cwd=tmp)
    src=tmp/"avx2-only.S"
    trap=tmp/"avx2-only.o"
    if not src.read_bytes().startswith(b"#define LLMCPU_TEST_AVX2_ONLY\n"):
        raise ValueError("Unexpected trap source")
    run("cc","-I",desktop,"-c",src,"-o",trap)
    symbols={s.split()[0] for s in run("nm","-g","--defined-only","-P",trap).splitlines() if s}
    if not set(A2)<=symbols or any(s.startswith("llmcpu_q4m_vnni_") for s in symbols):
        raise ValueError("Unexpected trap symbols")
    asm=run("objdump","-d","-w","-M","intel",trap)
    if "ud2" not in asm or re.search(r"^\s*[0-9a-f]+:\s+62\s|\bvpdp\w+",asm,re.M):
        raise ValueError("Expected trapped AVX2 assembly without EVEX or VNNI")
    table=tmp/"trap.names"
    table.write_text("".join(f"{s} guard_{s}\n" for s in sorted(symbols)))
    isolated=tmp/"isolated.o"
    run("objcopy","--redefine-syms="+str(table),trap,isolated)
    wrapper=tmp/"wrapper.names"
    wrapper.write_text("".join(f"__real_{s} guard_{s}\n" for s in A2))
    harness=tmp/"restricted-check.o"
    run("objcopy","--redefine-syms="+str(wrapper),checker,harness)
    refs={s.split()[-1] for s in run("nm","-u",harness).splitlines() if s}
    if any("guard_"+s not in refs or "__real_"+s in refs for s in A2):
        raise ValueError("Restricted wrappers did not bind to the trap object")
    return harness,isolated


def check(root,build):
    compile_recipe=recipe()
    records=json.loads((build/"compile_commands.json").read_bytes())
    cc=compile_recipe(root,build,records,"src/desktop/dispatch.cpp")
    cxx=compile_recipe(root,build,records,"tests/kquants.cpp")
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LLMCPU_TRACE="1",LLMCPU_STOCK="0",LC_ALL="C")
    lib=build/"llama/ggml/src"
    archives=[lib/("libggml"+tag+".a") for tag in ("-cpu","","-base")]
    with TemporaryDirectory(prefix="raw-q4-batch-") as temp:
        tmp=Path(temp)
        def run(*cmd,cwd=build):
            return sp.run(cmd,cwd=cwd,env=env,stdout=sp.PIPE,text=True,check=True).stdout
        def link(name,*objects):
            exe=tmp/name
            run(cxx[0],*objects,*("-Wl,--wrap="+s for s in SYMBOLS),
                "-Wl,--start-group",*archives,"-Wl,--end-group","-lm","-pthread","-ldl","-o",exe)
            return exe
        obj=tmp/"check.o"
        run(*cxx,"-std=c++17","-march=x86-64-v3","-c",HERE/"check.cpp","-o",obj)
        restricted=tmp/"restricted.o"
        run(*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted)
        names={s.split()[-1] for s in run("nm","-u",restricted).splitlines() if s}
        if not set(A2)<=names or any("llmcpu_q4m_vnni_" in s for s in names):
            raise ValueError("Unexpected narrow symbols in AVX2-only dispatch")
        harness,isolated=trap_objects(root/"src/desktop",tmp,obj,run)
        fallback=link("restricted",harness,restricted,isolated)
        verify(fallback,"direct",env|ON,1)
        verify(fallback,"graphs",env|ON,1)
        verify(fallback,"graphs",env,0)
        print(TRAP,flush=True)
        checker=link("normal",obj)
        for label,(index,settings) in CONTROLS.items():
            if label in ("avx2","vl"):
                verify(checker,"direct",env|settings,index)
            verify(checker,"graphs",env|settings,index)
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    root=args.source.resolve(strict=True)
    check(root,(args.build or root/"build/linux").resolve(strict=True))
