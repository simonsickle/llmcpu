"""Exercise the staged MXFP4 x16 kernel and full mapped expert dispatch."""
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
TRIPLE = Path("results/desktop/mxfp4-panel/triple")
PRIOR = Path("results/desktop/avx512/q4-decode/four/native.py")
FLAG = "LLMCPU_MX_TRIPLE"
ON = {FLAG:"1"}
CONTROLS = {
    "unset":{},
    "zero":{FLAG:"0"},
    "empty":{FLAG:""},
    "invalid":{FLAG:"01"},
    "suffix":{FLAG:"1 "},
    "enabled":ON,
    "vl":ON|{"LLMCPU_AVX512":"256"},
    "avx2":ON|{"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"},
    "vnni-off":ON|{"LLMCPU_VNNI":"0"},
    "stock":ON|{"LLMCPU_STOCK":"1"},
    "mx-off":ON|{"LLMCPU_NO_MXFP4":"1"},
    "pairs-off":ON|{"LLMCPU_NO_PAIRS":"1"},
}
MARKER = "llmcpu MXFP4 triple AVX-512 VNNI"
FIRST = "PASS AVX2-only dispatch omits the triple flag and assembly references"
PAGES = "PASS mxtriple enabled=1 cases=240 checked=387072 declined=4172"
DIRECT = "PASS 4 direct views and 64 signed-byte declines"
GRAPHS = "PASS 9 expert graphs and 103680 scaled scores"
FINAL = "PASS 12 controls, exact dispatch counts, signed fallback and 108 GGML expert graphs"


def line(label):
    return f"PASS {label} triple={int(label=='enabled')} direct and expert dispatch"


def expected():
    return "\n".join([FIRST,PAGES,*map(line,CONTROLS),FINAL,""]).encode()


def pinned(path,digest):
    source=next(base/path for base in HERE.parents if (base/path).is_file())
    raw=source.read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError("Unexpected prior source "+str(path))
    return raw


def fixtures(root):
    for ext,h in [("hpp","b81c160666e60f7261ed044b747e091713abd4cd5b71baa28195c28fb65e285d"),
                  ("inc","e1370117270df86c8fb13f4d2e268cf6ed9fb9d600c33bdc3e180ee9c44ceb51")]:
        original=pinned(TRIPLE/("triple."+ext),h)
        if original!=(root/"src/desktop"/("mxtriple_512."+ext)).read_bytes():
            raise ValueError("Changed triple kernel "+ext)
    text=pinned(TRIPLE/"probe.cpp","41469a767f63565e74a824edcdca2a13e78c8c4a459b5f41d64c94ca7df3166e")
    # Retain the complete guard implementation. Omit all timing code and
    # exercise the exact header and assembly in this build.
    body=text.split(b"int number(",1)[0]
    return body.replace(b'#include "triple.hpp"',b'#include "mxtriple_512.hpp"')+b"} // namespace\n"


def verify(binary,mode,env,on,proof):
    result=sp.run([binary,mode,str(int(on))],env=env,capture_output=True,text=True,timeout=120)
    trace=[s for s in result.stderr.splitlines() if "MXFP4 triple" in s]
    if result.returncode or result.stdout!=proof+"\n" or trace!=([MARKER] if on else []):
        sys.stderr.write(result.stdout+result.stderr)
        raise RuntimeError(f"{mode} failed with status {result.returncode}, triple={int(on)}")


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
    with TemporaryDirectory(prefix="mx-triple-") as temp:
        tmp=Path(temp)
        restricted=tmp/"restricted.o"
        sp.run([*cc,"-DLLMCPU_TEST_AVX2_ONLY","-c",root/"src/desktop/dispatch.cpp","-o",restricted],
               cwd=build,env=env,check=True)
        data=restricted.read_bytes()
        if any(s in data for s in (b"llmcpu_mxt_",FLAG.encode(),MARKER.encode())):
            raise ValueError("Triple kernel or flag in AVX2-only dispatch")
        print(FIRST,flush=True)
        (tmp/"fixtures.inc").write_bytes(fixtures(root))
        checker=tmp/"mapped"
        sp.run([*cxx,"-std=c++17","-march=x86-64-v3","-I",tmp,HERE/"check.cpp",
                "-Wl,--wrap=llmcpu_mxt_dot","-Wl,--start-group",*archives,"-Wl,--end-group",
                "-lm","-pthread","-ldl","-o",checker],cwd=build,env=env,check=True)
        verify(checker,"pages",env,False,PAGES)
        print(PAGES,flush=True)
        for label,settings in CONTROLS.items():
            verify(checker,"direct",env|settings,label=="enabled",DIRECT)
            verify(checker,"graphs",env|settings,label=="enabled",GRAPHS)
            print(line(label),flush=True)
        print(FINAL,flush=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--build",type=Path)
    args=cli.parse_args()
    root=args.source.resolve(strict=True)
    check(root,(args.build or root/"build/linux").resolve(strict=True))
