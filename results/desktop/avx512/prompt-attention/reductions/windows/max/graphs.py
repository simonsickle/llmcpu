"""Link the three graph variants from the retained GGML libraries, without changing parent builds."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys

ROOT=Path.cwd()
P=ROOT/"results/desktop/avx512/prompt-attention"
OLD=P/"windows/probe/integration.py"
GUARD=P/"reductions/max/graph.py"
NATIVE=P/"reductions/both/native.json.gz"


def need(ok,why):
    if not ok:
        raise ValueError(why)


def read(path,digest):
    data=path.read_bytes()
    need(sha256(data).hexdigest()==digest,"Changed parent "+str(path))
    return data


def module(name,path,digest):
    read(path,digest)
    spec=spec_from_file_location(name,path)
    obj=module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


i=module("windows_integration",OLD,"2cf0862caea00143617e859528ee64f4aff09a6e66a484f34197afb40048f22f")
g=module("max_graph",GUARD,"db9e98cbd2e1663963989bbc7b8d2011d7ac54221267420555a66c2780ea723d")
prior=json.loads(gzip.decompress(read(NATIVE,"8a62c6401c9eb09717c266769667a2cd9c5c9de1ebbc510f8bd4851abe56b3ca")))


def control(old,new,tag,dest):
    variant="normal" if tag=="linux" else "restricted"
    pins=json.loads(prior["links"][variant])["control"]
    original=old/"build"/tag
    build=new/"build"/tag
    def command(tree):
        raw=i.ninja(tree/"build"/tag,"commands",i.OBJECT).splitlines()[-1]
        return raw.replace(str(tree)+"/","@ROOT@/")
    need(command(old)==command(new),"Changed generated operator command")
    flags=i.compile_flags(build,new)
    need(("LLMCPU_TEST_AVX2_ONLY" in " ".join(flags))==(tag=="desktop-avx2"),"Restricted flags")
    # The old object can be recovered from the archive, including on
    # machines that no longer have the original loose object on disk.
    (dest/i.LIB).mkdir(parents=True)
    for name in sorted(i.GGML):
        need(i.sha(original/name)==pins[name],"Changed reference "+name)
        shutil.copyfile(original/name,dest/name)
    obj=dest/i.OBJECT
    obj.parent.mkdir(parents=True,exist_ok=True)
    data=sp.check_output(["ar","p",dest/i.CPU,obj.name])
    need(sha256(data).hexdigest()==pins[i.OBJECT],"Original archive member")
    with obj.open("xb") as f:
        f.write(data)
    return flags,{k:pins[k] for k in sorted(i.GGML)}


def run(source,parent,work):
    # Only the five-name reader is new. The archive and linked code
    # checks are those of the previous Windows operator comparison.
    i.HERE=work/"checks"
    members={"kv512":i.leaf("kv512",work/"kv/external.o"),
             "fa512":i.leaf("fa512",work/"direct/external.o")}
    need(len(members["kv512"][0].NAMES)==4 and len(members["fa512"][0].NAMES)==5,
         "Expected four decode functions and five prompt functions")
    out=work/"graphs"
    out.mkdir()
    fixtures={}
    report=dict(builds={},objects={k:m[2] for k,m in members.items()})
    for tag in ("linux","desktop-avx2"):
        before=out/("control-"+tag)
        flags,pins=control(parent,source,tag,before)
        fixtures[tag]=before,flags,pins
    for mode in ("normal","external","restricted"):
        narrow=mode=="restricted"
        tag="desktop-avx2" if narrow else "linux"
        before,flags,pins=fixtures[tag]
        leaves=members if mode=="external" else {}
        folder=out/mode
        record=i.operator(before,folder,flags,mode,leaves)
        need(len(record["references"])==(9 if leaves else 0),"Unexpected consumer symbols")
        trial=folder/"guard"
        i.command(sys.executable,"-BuS",GUARD,"run",folder,before,trial,"restricted" if narrow else "wide","--pack")
        path=trial/"proof.json"
        i.command(sys.executable,"-BS",GUARD,"audit","--files",path)
        data=json.loads(path.read_bytes())
        for arm,root,identity in (("previous",before,pins),("candidate",folder,record["libraries"])):
            files=data["links"][arm]["files"]
            need(all(files[str(root/k)]==identity[k] for k in i.GGML),"Graph link")
        for test in data["cases"]:
            need("llmcpu tiled attention softmax AVX-512" not in test["candidate"]["trace"],"Unexpected softmax")
        if mode=="normal":
            reference=data
        elif leaves:
            binary=(trial/"candidate").read_bytes()
            for parser,obj,_ in members.values():
                parser.caller(binary,*parser.elf(obj.read_bytes()))
            for a,b in zip(reference["cases"],data["cases"],strict=True):
                need(a["test"]==b["test"] and all(a["candidate"][k]==b["candidate"][k]
                     for k in ("inputs","outputs")),"Changed external graph")
        # Request both switches for the visible tile. Ordinary Linux
        # must use both, the external caller only maximum, AVX2 neither.
        visible,=[r for r in data["cases"] if r["test"]["name"]=="mask-visible"]
        case=visible["test"]
        extra=case|dict(env=case["env"]|{"LLMCPU_FA512_SOFTMAX":"1"})
        raw,actual=g.guard.execute(trial/"candidate",extra)
        baseline,_=g.guard.execute(trial/"previous",extra)
        need(raw==baseline,"Different result with both switches")
        trace=actual["trace"]
        need(trace.count(g.MAX)==int(not narrow) and
             trace.count("llmcpu tiled attention softmax AVX-512")==int(mode=="normal"),"Mixed switch dispatch")
        record.update(both=actual,graph_sha256=i.sha(path))
        report["builds"][mode]=record
        print("PASS",mode,record["evex"],len(record["references"]),len(data["cases"]),flush=True)
    with (out/"report.json").open("xb") as f:
        f.write(i.encode(report))
    print("PASS 198 graph pairs plus three independent softmax dispatch checks")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for field in ("source","parent","work"):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    os.environ.update(LC_ALL="C",PYTHONDONTWRITEBYTECODE="1")
    run(args.source.resolve(),args.parent.resolve(),args.work.resolve())
