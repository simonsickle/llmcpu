"""Reproduce joint105, then use the two exact Linux CPU archives from the Windows graph study."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import re
import shutil
import subprocess as sp


HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/avx512/prompt-attention")
ROOT = next(p for p in HERE.parents if (p/REL/"variants/control.json").is_file())
V = ROOT/REL/"variants"
W = ROOT/REL/"reductions/windows/both"
TMP = Path("/dev/shm/abi119")
GRAPH = Path("/dev/shm/final114-proof/graphs")
SOURCE = Path("/dev/shm/final114/src")
MODES = ("normal","external")
KEYS = ("control",*MODES)
BASE = "b16a9a56c9cf64bbf06283fd81c5a985f199777c36a4fa2b82c5ed6da146d561"
spec = spec_from_file_location("cpu_variants",V/"variants.py")
v = module_from_spec(spec)
spec.loader.exec_module(v)
need, digest, encode, sha = v.need, v.digest, v.encode, v.sha


def pinned(path,h):
    body = path.read_bytes()
    need(digest(body)==h,"Unexpected parent "+str(path))
    return body


def prior():
    pinned(V/"variants.py","d1a5219f6cfd6b7f604267183848e359bdea6a266289aff7575781ec5c54d7d4")
    old = json.loads(pinned(V/"control.json","b1e4a35833e53865518c93f01f898e26dfcea9d73318cba4b572aefd447af50a"))
    graph = json.loads(pinned(W/"build.json","20d14e4f3c1efca82b9d9d002628cc2ffddcf675def1cc5f3e1cbbe51a368e3b"))
    original = v.hashes(pinned(V/"source.sha256","fadfe908272666e1afbf0cccc92724d5f0e3d61594e508da15176adb518f4177"))
    change = v.hashes(pinned(W.parent/"max/after.sha256","6cb0929a92ecc40148c44944c7cb19152032ff1a3ba51575b680f98f2be4b7c4"))
    change.update(v.hashes(pinned(W/"after.sha256","aaf67a033923fb007f128520c2a22119821e1e2eef3e7245fa2890dc63e21970")))
    files = original | change
    ledger = "".join(h+"  "+k+"\n" for k,h in sorted(files.items())).encode()
    need(len(change)==6 and len(original)==len(files)==351 and digest(ledger)==graph["source"]["manifest"],
         "Different six-file Windows change")
    parent = v.history("abi119")
    need(graph["original"]==parent["root"] and old["binaries"]["joint"]==parent["baseline"]==BASE and
         parent["base_inputs"][v.CPU]==old["library"],"Different control")
    return old,graph,files,parent | dict(source=digest(ledger),changed=change,driver=sha(Path(__file__)),
                                       graph=sha(W/"build.json"),joint=sha(V/"control.json"))


def command(old,parent,key):
    args = old["commands"]["joint"].copy()
    args[4] = str(TMP/"control" if key=="control" else TMP/key/"src/build/linux"/v.SERVER)
    if key!="control":
        args[5+parent["order"].index(v.CPU)] = str(GRAPH/key/v.CPU)
    if key=="external":
        args.insert(5,"-Wl,-z,noexecstack")
    return args


def expected(old,graph,parent):
    builds = graph["builds"]
    objects = graph["objects"]
    names = sorted(k for obj in objects.values() for k in obj["offsets"])
    need(len(names)==10 and builds["external"]["references"]==names and not builds["normal"]["references"],
         "Unexpected functions")
    records = {}
    for key in KEYS:
        leaves = key=="external"
        records[key] = dict(command=command(old,parent,key),stack="RW",symbols=names if leaves else [],
                            cpu=parent["base_inputs"][v.CPU] if key=="control" else builds[key]["libraries"][v.CPU],
                            spans=objects if leaves else {})
    return records


def verify(doc):
    old,graph,_,parent = prior()
    products = doc["products"]
    need(set(products)==set(KEYS) and products["control"]==BASE and
         all(re.fullmatch("[0-9a-f]{64}",h) for h in products.values()) and
         products["external"] not in (BASE,products["normal"]),"Invalid server identities")
    need(doc==parent | dict(products=products,links=expected(old,graph,parent)),"Different server link record")


def archives(old,graph,parent):
    """Check complete member contents, including duplicate quants.c.o members."""
    inputs = v.inputs(parent,old)
    base = Path(inputs[v.CPU])
    need(sha(Path(old["commands"]["joint"][4]))==BASE,"Changed retained control")
    members = v.read(["ar","t",base],text=True).splitlines()
    before = v.read(["ar","p",base])
    original = v.read(["ar","p",base,v.OP])
    need(members.count(v.OP)==before.count(original)==1,"Ambiguous old operator")
    for key in MODES:
        b = graph["builds"][key]
        lib = GRAPH/key/v.CPU
        need(sha(lib)==b["libraries"][v.CPU] and sha(GRAPH/key/v.OP)==b["operator"],"Graph object or library")
        extra = ["kv512-windows.o","fa512-windows.o"] if key=="external" else []
        need(v.read(["ar","t",lib],text=True).splitlines()==members+extra,"Archive member order")
        stream = before.replace(original,(GRAPH/key/v.OP).read_bytes(),1)
        for file in extra:
            body = pinned(GRAPH/key/file,graph["objects"][file.split("-")[0]]["elf_sha256"])
            stream += body
        need(v.read(["ar","p",lib])==stream,"Unrelated CPU archive changes")


def export(key,files,create):
    root = TMP/key/"src"
    for name,h in files.items():
        src,dest = SOURCE/name,root/name
        need(sha(src)==h,"Original source "+name)
        if create and not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest)
        need(dest.is_file() and dest.resolve()==dest and sha(dest)==h,"Export "+name)
    for name in ("README.md","DESKTOP.md","models",".deps","results"):
        path = root/name
        target = (SOURCE if name.endswith(".md") else ROOT)/name
        if create and not os.path.lexists(path):
            path.symlink_to(target)
        need(path.is_symlink() and path.samefile(target),"Source link "+str(path))


def executable(path,link):
    line, = (s for s in v.read(["readelf","-Wl",path],text=True).splitlines() if "GNU_STACK" in s)
    need(line.split()[-2]==link["stack"],"Executable stack")
    symbols = v.read(["nm","--defined-only",path],text=True)
    entries = re.findall(r"^([0-9a-f]+)\s+[Tt]\s+(llmcpu_(?:kv|fa)512_\w+)$",symbols,re.M)
    need(sorted(name for _,name in entries)==link["symbols"],"Different Windows entries in server")
    if entries:
        text = v.read(["readelf","-WS",path],text=True)
        a,b,c = re.search(r"\]\s+\.text\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+",text).groups()
        start,offset,length = (int(x,16) for x in (a,b,c))
        data = path.read_bytes()[offset:offset+length]
        positions = {name:int(value,16)-start for value,name in entries}
        for name,obj in link["spans"].items():
            # Each symbol in the linked executable independently identifies the
            # beginning of the COFF text via its original relative offset.
            pos, = {positions[k]-n for k,n in obj["offsets"].items()}
            end = pos+obj["bytes"]
            need(0<=pos<end<=len(data) and digest(data[pos:end])==obj["text_sha256"],
                 "Wrong linked instructions for "+name)
    return sha(path)


def record(create,resume=False):
    old,graph,files,parent = prior()
    links = expected(old,graph,parent)
    archives(old,graph,parent)
    if create:
        TMP.mkdir(mode=0o700,exist_ok=resume)
    need(TMP.resolve()==TMP and TMP.is_dir(),"Wrong output root")
    for key in MODES:
        export(key,files,create)
    products = {}
    for key in KEYS:
        link = links[key]
        cmd = link["command"]
        target = Path(cmd[4])
        need(target.resolve()==target,"Unexpected server path")
        if create:
            target.parent.mkdir(parents=True,exist_ok=True)
            if os.path.lexists(target):
                need(resume and target.is_file(),"Refusing to overwrite server")
                with TemporaryDirectory(dir=TMP) as tmp:
                    copy = Path(tmp)/"verify"
                    v.run([*cmd[:4],str(copy),*cmd[5:]])
                    need(sha(copy)==sha(target),"Resumed server differs")
            else:
                v.run(cmd)
        products[key] = executable(target,link)
        if key=="control":
            need(products[key]==BASE,"Control does not reproduce")
        print("PASS",key,products[key],len(link["symbols"]),"Windows entries",flush=True)
    archives(old,graph,parent)
    return parent | dict(links=links,products=products)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    for key in ("create","resume","compare"):
        group.add_argument("--"+key,action="store_true")
    cli.add_argument("file",type=Path)
    args = cli.parse_args()
    if args.create or args.resume:
        need(not os.path.lexists(args.file),"Fresh manifest required")
        doc = record(True,args.resume)
        verify(doc)
        args.file.parent.mkdir(parents=True,exist_ok=True)
        with args.file.open("xb") as f:
            f.write(encode(doc))
    data = args.file.read_bytes()
    doc = json.loads(data)
    verify(doc)
    need(encode(doc)==data,"Link manifest encoding")
    if args.compare:
        need(encode(record(False))==data,"Different original files")
    print("PASS original control and two prompt attention server link records")
