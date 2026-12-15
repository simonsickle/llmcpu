"""Compile the candidate for Windows targets. Do not link or launch a Windows binary."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import coff
from patches import require
from verify import build, TARGETS

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("source",type=Path)
parser.add_argument("build",type=Path)
parser.add_argument("output",type=Path)
args=parser.parse_args()
root=args.source.resolve()
build(candidate=root)
out=args.output.resolve()
out.mkdir()
cmd=[sys.executable,"-B","-m","ziglang"]
entries=json.loads((args.build/"compile_commands.json").read_text())

for stem in ("kquants","kquants_vl"):
    subprocess.run([*cmd,"cc","-target","x86_64-windows-msvc","-Isrc/desktop","-c",
                    "src/desktop/"+stem+".S","-o",out/(stem+".obj")],cwd=root,check=True)
info=coff.scan(out)
(out/"coff.json").write_text(json.dumps(info,indent=2,sort_keys=True)+"\n")
for name in TARGETS:
    target=root/("tests" if name=="kquants.cpp" else "src/desktop")/name
    matches=[e for e in entries if Path(e["file"]).resolve()==target]
    require(len(matches)==1,"Expected one standalone CMake command for "+name)
    entry=matches[0]
    original=entry["arguments"] if "arguments" in entry else shlex.split(entry["command"])
    flags=[f for f in original if f.startswith(("-I","-D","-m"))
           and not f.startswith(("-D_GNU_SOURCE","-D_XOPEN_SOURCE","-march"))]
    result=subprocess.run([*cmd,"c++","-target","x86_64-windows-gnu","-std=c++17","-DNOMINMAX",
                           "-DWIN32_LEAN_AND_MEAN","-D_WIN32_WINNT=0x0A00","-Wno-macro-redefined",
                           "-c","-o",out/(name+".obj"),"-O1",*flags,target],cwd=entry["directory"])
    print(name,result.returncode,flush=True)
    result.check_returncode()
