"""Check that the Linux generated operator still compiles to the original object on the same toolchain."""
from argparse import ArgumentParser
from pathlib import Path
import json
import shlex
import subprocess as sp
from hashlib import sha256


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def args_of(src,tag):
    build=src/"build"/tag
    db=json.loads((build/"compile_commands.json").read_bytes())
    row,=[r for r in db if r["file"]==str(build/"desktop-ops.cpp")]
    return shlex.split(row["command"]),Path(row["output"])


def normalized(value,root):
    return value.replace(str(root)+"/","@ROOT@/")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for field in ("source","prior","out"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    source,prior,out=map(lambda p:p.resolve(),(args.source,args.prior,args.out))
    out.mkdir()
    pins=json.loads(Path("results/desktop/avx512/prompt-attention/reductions/both/build.json").read_bytes())
    for tag,key in (("linux","normal"),("desktop-avx2","restricted")):
        now,_=args_of(source,tag)
        old,obj=args_of(prior,tag)
        need(digest(obj)==pins["builds"][key]["operator"],"Different reference object")
        need([normalized(s,source) for s in now]==[normalized(s,prior) for s in old],"Different options")
        need(normalized(Path(now[-1]).read_text(),source)==normalized(Path(old[-1]).read_text(),prior),
             "Different generated file")
        target=out/(tag+".o")
        now[now.index("-o")+1]=str(target)
        now.insert(1,f"-fmacro-prefix-map={source}={prior}")
        print(shlex.join(now),flush=True)
        sp.run(now,cwd=source/"build"/tag,check=True)
        print(tag,"prior",digest(obj),"new",digest(target),flush=True)
        need(target.read_bytes()==obj.read_bytes(),"Object differs, inspect disassembly before promotion")
        print("PASS",tag,"same Linux GCC object after normalizing source paths")
