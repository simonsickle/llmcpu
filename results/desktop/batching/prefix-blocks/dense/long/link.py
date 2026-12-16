"""Relink the two dense prefix units for 4K, preserving the 2K build and controls."""
from argparse import ArgumentParser
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT=next(p for p in Path(__file__).resolve().parents
          if (p/"results/desktop/batching/prefix-blocks/dense/partial/link.py").is_file())
D=ROOT/"results/desktop/batching/prefix-blocks/dense/partial"
spec=spec_from_file_location("dense_partial_link",D/"link.py")
p=module_from_spec(spec)
spec.loader.exec_module(p)
v,need,SERVER=p.v,p.need,p.SERVER
SRC=Path("/dev/shm/long120/src")
BUILD=SRC/"build/linux"
RECORD=ROOT/"local-runs/slot120/long120"
FILES={"scripts/batch_prompts.py","scripts/local.py","src/desktop/prefix_blocks.cmake",
       "src/desktop/slot_context.inc","tests/test_prefix_blocks.py"}
BASE="1a5b3644a58c050cb09259d04a4e526864b79b2311316cc0f5dc79fa7132f5ed"


def previous():
    old=json.loads((D/"link.json").read_bytes())
    p.verify(old)
    pins=v.hashes((D/"launch.sha256").read_bytes())
    files={k:h for k,h in pins.items() if not k.startswith(("driver/","build/"))}
    need(old["products"][SERVER]==BASE==pins["build/linux/"+SERVER] and
         len(files)==352 and v.digest(p.ledger(files))==old["source"],"Different 2K release")
    return old,files


def recipe(old):
    libraries=old["base_inputs"].copy()
    commands={}
    for key in ("control",SERVER):
        cmd=old["commands"][SERVER].copy()
        cmd[4]=str(SRC.parent/"control" if key=="control" else BUILD/SERVER)
        if key==SERVER:
            for lib in p.LIBS:
                libraries[lib]=old["archives"][lib]["after"]
                cmd[5+old["order"].index(lib)]=str(BUILD/lib)
        commands[key]=cmd
    return dict(candidate="long120",parent=v.sha(D/"link.json"),launch=v.sha(D/"launch.sha256"),baseline=BASE,
                driver=v.sha(Path(__file__)),variants=v.sha(Path(v.__file__)),order=old["order"],
                base_inputs=libraries,commands=commands)


def compiler(old,name):
    return [a.replace(str(p.SRC)+"/",str(SRC)+"/") for a in old["objects"][name]["command"]]


def verify(proof,old,files):
    expected=recipe(old)
    need(set(proof)==set(expected)|{"root","patch","source","changed","objects","archives","generated","products"}
         and all(proof[k]==value for k,value in expected.items()),"Parent link, options or inputs")
    changed=proof["changed"]
    need(set(changed)==FILES and all(p.valid(h) and h!=files[k] for k,h in changed.items()) and
         p.valid(proof["root"]) and p.valid(proof["patch"]) and
         proof["source"]==v.digest(p.ledger(files|changed)),"Five-file change over the 2K release")
    a,b=old["generated"]["trial"],proof["generated"]["trial"]
    need(proof["generated"]==dict(control=a,trial=b) and a.keys()==b.keys() and
         {k for k in a if a[k]!=b[k]}=={"desktop-server.cpp"} and
         p.valid(b["desktop-server.cpp"]),"Generated source delta")
    need(proof["archives"].keys()==p.LIBS.keys() and proof["objects"].keys()==old["objects"].keys(),
         "Different archive or object set")
    for lib,path in p.LIBS.items():
        name=Path(path).name
        obj,arc=proof["objects"][name],proof["archives"][lib]
        before=old["objects"][name]["sha256"]
        need(obj["command"]==compiler(old,name) and obj["path"]==path and p.valid(obj["file"]) and
             p.valid(obj["sha256"]) and obj["sha256"]!=before,"Object "+name)
        need(arc["before"]==expected["base_inputs"][lib] and arc["members"]==old["archives"][lib]["members"]
             and arc["old"]=={name:before} and p.valid(arc["after"]) and arc["after"]!=arc["before"],
             "Archive "+lib)
    products=proof["products"]
    need(set(products)=={"control",SERVER} and products["control"]==BASE and
         p.valid(products[SERVER]) and products[SERVER]!=BASE,"Control or candidate identity")
    print("PASS reproduced 2K server and isolated 4K link",products[SERVER])


def build(cmd,resume):
    target=Path(cmd[4])
    need(not target.is_symlink(),"Unexpected executable link")
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        need(resume and target.is_file(),"Use --resume to check an existing product")
        with TemporaryDirectory(dir=target.parent) as tmp:
            check=Path(tmp)/target.name
            v.run(cmd[:4]+[str(check)]+cmd[5:])
            need(v.sha(check)==v.sha(target),"Product does not reproduce "+target.name)
    else:
        v.run(cmd)
    return v.sha(target)


def create(out,old,files,resume):
    need(not out.is_symlink() and (resume or not out.exists()),"Fresh link record required")
    root=(RECORD/"base").read_text().strip()
    tree=(RECORD/"tree").read_text().strip()
    changed=v.hashes((RECORD/"after.sha256").read_bytes())
    source=(RECORD/"source.sha256").read_bytes()
    patch=(RECORD/"release.patch").read_bytes()
    need(set(changed)==FILES and source==p.ledger(files|changed) and
         v.hashes((RECORD/"before.sha256").read_bytes())=={k:files[k] for k in FILES},"Release inputs")
    need(p.valid(root) and p.valid(tree),"Revision and tree")
    v.run(["git","merge-base","--is-ancestor",root,"origin/main"],cwd=ROOT)
    need(all(v.digest(v.read(["git","show",root+":"+k],cwd=ROOT))==files[k] for k in FILES)
         and v.read(["git","diff","--binary",root,tree,"--","src","scripts","tests"],cwd=ROOT)==patch,
         "Patch over the released sources")
    def sources():
        need(v.sha(p.BUILD/SERVER)==BASE and all(v.sha(p.SRC/k)==h for k,h in files.items()) and
             all(v.sha(SRC/k)==h for k,h in (files|changed).items()),"Different control or candidate")
    sources()
    proof=recipe(old)
    proof.update(root=root,changed=changed,source=v.digest(source),patch=v.digest(patch),
                 generated=dict(control=p.generated(p.SRC),trial=p.generated(SRC)))
    need(v.link_args(SRC,"llama-server")==v.link_args(p.SRC,"llama-server")==proof["order"],"Link order")
    text=v.normalized(SRC,"desktop-server.cpp")
    need(b"slot.n_ctx == 2048 || slot.n_ctx == 4096" in text and
         b"llmcpu_prefix::dense_partial(common, prior, current)" in text,"4K and 2K server hooks")
    unity=p.LIBS[v.CORE][:-2]
    need(v.normalized(SRC,unity)==v.normalized(p.SRC,unity) and
         b"SOURCE/src/desktop/slot_context.inc" in v.normalized(SRC,"desktop-context.cpp"),"Context hooks")
    proof["objects"]=objects=v.objects(SRC,list(old["objects"]))
    bindings={"commands":{"joint":old["commands"][SERVER]}}
    paths=v.inputs(proof,bindings)
    proof["archives"]={}
    for lib,path in p.LIBS.items():
        name=Path(path).name
        need(objects[name]["command"]==compiler(old,name),"Different compiler flags for "+name)
        need(not (BUILD/lib).is_symlink() and (resume or not (BUILD/lib).exists()),"Fresh archive required")
        proof["archives"][lib]=v.archive(paths[lib],BUILD,lib,{name:BUILD/path})
    proof["products"]={k:build(cmd,resume) for k,cmd in proof["commands"].items()}
    sources()
    need(v.inputs(proof,bindings)==paths,"Changed inputs")
    verify(proof,old,files)
    if out.exists():
        need(out.read_bytes()==v.encode(proof),"Different existing link record")
    else:
        with out.open("xb") as f:
            f.write(v.encode(proof))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--create",action="store_true")
    group.add_argument("--resume",action="store_true")
    args=cli.parse_args()
    old,files=previous()
    if args.create or args.resume:
        create(args.manifest,old,files,args.resume)
    raw=args.manifest.read_bytes()
    doc=json.loads(raw)
    need(raw==v.encode(doc),"Link record encoding")
    verify(doc,old,files)
