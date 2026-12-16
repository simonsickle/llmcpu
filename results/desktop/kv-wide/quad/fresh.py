"""Rebuild on independent local binaries with the same kernels and a separate digest set."""
import argparse
from pathlib import Path
import subprocess as sp
import sys

import archive as a
from archive import c, r, HERE, eq, need

BASE = Path("results/desktop/kv-wide")
D = BASE/"quad"
P = BASE/"probe"
G = Path("build/kvwide65")
B = Path("build/kvquad73")
UPSTREAM = Path("build/upstream/bin/check-desktop-logits")


def replace(raw, old, new):
    need(raw.count(old.encode())==1,"Changed source near "+old)
    return raw.replace(old.encode(),new.encode())


def manifest(files):
    return "".join(f"{digest}  {key}\n" for key,digest in files.items()).encode()


def stage():
    need(Path.cwd().resolve()!=c.gen.ROOT,"Run in a new exported tree")
    native,_,_=a.existing()
    old = native["inputs"]
    for key,digest in r.hashes(c.gen.BASE/"source.sha256").items():
        eq(r.digest(Path(key)),digest,"Original source "+key)
    for key,digest in r.hashes(G/"drivers.sha256").items():
        eq(r.digest(c.gen.BASE.parent/"native"/key),digest,"Pair driver "+key)
    for key,digest in r.hashes(G/"binary.sha256").items():
        eq(r.digest(G/key),digest,"Pair binary "+key)
    guard_inputs=r.hashes(G/"inputs.sha256")
    for key,digest in guard_inputs.items():
        eq(r.digest(Path(key)),digest,"Pair input "+key)
    for log in (c.gen.BASE.parent/"receipts/guard").glob("*.log"):
        if log.name!="session.log":
            eq(r.digest(log),r.digest(G/log.name),"Pair guard "+log.name)
    libraries={name:guard_inputs[name] for name in native["static"]}
    upstream=r.digest(UPSTREAM)
    program=(c.gen.BASE/"run.py").read_bytes()
    program=replace(program,r.PINS["static.sha256"],r.sha(manifest(libraries)))
    program=replace(program,r.UPSTREAM,upstream)
    payload={P/"static.sha256":manifest(libraries),P/"run.py":program}
    for key in ("probe.cpp","source.sha256"):
        payload[P/key]=(c.gen.BASE/key).read_bytes()
    replacements={str(P/"static.sha256"),str(P/"run.py"),str(G/"kvwide.o"),"build/linux/desktop-ops.cpp"}
    inputs={}
    for key,digest in old.items():
        path=Path(key)
        data=payload[path] if path in payload else path.read_bytes()
        if key not in replacements:
            eq(r.sha(data),digest,"Changed local input "+key)
        elif key=="build/linux/desktop-ops.cpp":
            # CMake embeds the original absolute include directory.
            root=str(Path.cwd().resolve()/"src/desktop")+"/"
            eq(r.sha(data.replace(root.encode(),b"/workspace/llmcpu/src/desktop/")),digest,
               "Unexpected generated operator change")
        inputs[key]=r.sha(data)
    for name in c.FILES:
        payload[D/name]=(HERE/name).read_bytes()
    payload[D/"inputs.sha256"]=manifest(inputs)
    return payload


def pinned():
    payload=stage()
    for path,data in payload.items():
        need(path.read_bytes()==data,"Modified replay source "+str(path))
    receipt=r.hashes(B/"binary.sha256")
    need(set(receipt)==set(c.BINARY),"Expected local build receipts")
    program=(HERE/"compare.py").read_bytes()
    for name,old in c.BINARY.items():
        eq(r.digest(B/name),receipt[name],"Local binary "+name)
        if name in ("bridge.o","quad"):
            program=replace(program,old,receipt[name])
        else:
            eq(receipt[name],old,"Changed generated source "+name)
    return program


def create(path,data):
    need(not path.exists() and not path.is_symlink(),"Refusing existing file "+str(path))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as out:
        out.write(data)


def replay(check,timing):
    need((D/"compare.py").read_bytes()==pinned(),"Different replay driver")
    args=[sys.executable,"-BS",D/"compare.py"]
    sp.run(args+["preflight","--work",B],check=True)
    if check is None:
        need(timing is None,"Missing check for local timing")
        return
    sp.run(args+["audit","--out",check],check=True)
    doc=r.read(check.read_bytes())
    need(doc["settings"]["check"] is True and doc["primary_sha256"] is None,
         "Require fresh upstream references")
    if timing:
        sp.run(args+["audit","--out",timing,"--proof",check],check=True)
    _,_,reports=a.existing()
    matched=0
    for label,old in reports.items():
        if not old["settings"]["check"] or old["settings"]["lengths"]!=doc["settings"]["lengths"]:
            continue
        net=doc["process"]
        prior=old["process"]
        eq(net["header"],prior["header"],"Changed prompt")
        eq(net["rows"],prior["rows"],"Changed score fingerprints, IDs, masks or row counts")
        expected=[{**row,"binary":r.digest(UPSTREAM)} for row in old["upstream"]]
        eq(doc["upstream"],expected,"Different continuation scores")
        print("Matched archived input, positions, every output and all scores",label)
        matched+=1
    need(matched>0,"No archived control for these lengths")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","pin","compare"))
    p.add_argument("--check",type=Path)
    p.add_argument("--time",type=Path)
    args=p.parse_args()
    if args.action=="prepare":
        need(not D.exists() and not P.exists(),"Use a fresh export")
        for path,data in stage().items():
            create(path,data)
        print("Prepared",D)
    elif args.action=="pin":
        create(D/"compare.py",pinned())
        replay(None,None)
    else:
        replay(args.check,args.time)


if __name__=="__main__":
    main()
