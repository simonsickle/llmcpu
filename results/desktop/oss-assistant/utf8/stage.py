"""Build a second isolated source variant, retaining the original ASCII arm."""
from pathlib import Path
import argparse
import shutil

D=Path(__file__).resolve().parent
A=D.parent


def one(s,old,new):
    if s.count(old)!=1:
        raise ValueError(f"Unknown source fragment {old!r}")
    return s.replace(old,new)


def render(source):
    begin=source.index("// Only ordinary ASCII")
    end=source.index("\nstruct draft {",begin)
    source=source[:begin]+'#include "utf8.hpp"\n'+source[end:]
    source=one(source,"bool valid=true;","bool valid=true, halted=false;")
    source=one(source,
        "if (!supported(p) || text.size()+p.size()>8192) valid=false;\n        if (valid) {",
        "if (p.empty() || text.size()+p.size()>8192) halted=true;\n        if (!halted) {")
    source=one(source,"known.push_back(token);\n        }",
               "known.push_back(token);\n        }\n        valid=!halted && supported(text);")
    source=one(source,"        valid=true;\n","        valid=true;\n        halted=false;\n")
    source=one(source,"            auto result=encode(target,left+suffix,false);",
               "            if (!supported(left)) continue;\n            auto result=encode(target,left+suffix,false);")
    source=one(source,"                if (!supported(p)) return {};",
               "                if (p.empty()) return {};")
    return source


def stage(out):
    names=("integrated.cpp","integrated.sh","build.sh")
    draft=render((A/"draft.cpp").read_text())
    out.mkdir()
    (out/"draft.cpp").write_text(draft)
    shutil.copyfile(D/"utf8.hpp",out/"utf8.hpp")
    for name in names:
        shutil.copyfile(A/name,out/name)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    stage(p.parse_args().out)
