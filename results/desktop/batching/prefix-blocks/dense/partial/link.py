"""Verify the two-member Linux build for dense partial prompt reuse."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import sys

ROOT=next(p for p in Path(__file__).resolve().parents
          if (p/"results/desktop/avx512/prompt-attention/variants/variants.py").is_file())
D=ROOT/"results/desktop"
sys.path.insert(0,str(D/"avx512/prompt-attention/variants"))
import variants as v
from variants import digest, encode, need, sha, SERVER

PARENT=D/"grammar-qwen/forecast/fence/link.json"
PINS=D/"qwen-commands/launch.sha256"
SRC=Path("/dev/shm/partial116/src")
CONTROL=Path("/dev/shm/schema111/src")
BUILD=SRC/"build/linux"
RECORD=ROOT/"local-runs/slot116/partial116"
FILES=("scripts/batch_prompts.py","scripts/local.py","src/desktop/prefix_blocks.cmake",
       "src/desktop/prefix_blocks.hpp","src/desktop/slot_context.inc",
       "tests/test_partial_prefix.py","tests/test_prefix_blocks.py")
LIBS={v.CORE:"llama/src/CMakeFiles/llama.dir/Unity/unity_12_cxx.cxx.o",
      "llama/tools/server/libserver-context.a":"llama/tools/server/CMakeFiles/server-context.dir/__/__/__/desktop-server.cpp.o"}
BASE="b6dde57afc969b2bd4d84fc03cd9e94af3925bc843212868ff7256f82a1d4f55"


def ledger(table):
    return "".join(f"{value}  {key}\n" for key,value in sorted(table.items())).encode()


def previous():
    old=json.loads(PARENT.read_bytes())
    for table in (v.CHANGES,v.GENERATED,v.MARKERS):
        table["schema111"]=table["schema108"]
    v.verify(old)
    pins=v.hashes(PINS.read_bytes())
    need(old["candidate"]=="schema111" and old["products"][SERVER]==BASE==pins["build/linux/"+SERVER],
         "Different parent binary")
    files={k:h for k,h in pins.items() if not k.startswith(("driver/","build/"))}
    need(len(files)==352 and all(files[k]==h for k,h in old["changed"].items()),"Different parent source")
    return old,files


def history(old):
    # The schema link replaced llama-common. Preserve its resulting archive
    # and every other link input, including the earlier CPU attention work.
    libraries=old["base_inputs"].copy()
    libraries[v.COMMON]=old["archives"][v.COMMON]["after"]
    return dict(candidate="partial116",parent=sha(PARENT),launch=sha(PINS),baseline=BASE,
                order=old["order"],base_inputs=libraries,driver=sha(Path(__file__)),variants=sha(Path(v.__file__)))


def command(old,control):
    cmd=old["commands"][SERVER].copy()
    cmd[4]=str(SRC.parent/"control" if control else BUILD/SERVER)
    if not control:
        for lib in LIBS:
            cmd[5+old["order"].index(lib)]=str(BUILD/lib)
    return cmd


def compiler(path):
    # The CMake database omits the Ninja dependency-file flags.
    plan=json.loads((v.I/"link.json").read_bytes())["plan"]["compile"][path]
    i=plan.index("-MD")
    need(plan[i:i+5]==["-MD","-MT",path,"-MF",path+".d"],"Unknown dependency flags")
    return [arg.replace("SOURCE/",str(SRC)+"/") for arg in plan[:i]+plan[i+5:]]


def valid(h):
    return isinstance(h,str) and bool(re.fullmatch("[0-9a-f]{64}",h))


def verify(proof):
    old,files=previous()
    parent=history(old)
    need(set(proof)==set(parent)|{"root","changed","patch","source","objects","archives",
                                 "generated","products","commands"},"Unexpected link record keys")
    need(all(proof[k]==value for k,value in parent.items()),"Parent link")
    need(valid(proof["root"]) and valid(proof["patch"]),"Revision and patch")
    changed=proof["changed"]
    need(set(changed)==set(FILES) and all(valid(h) and h!=files[k] for k,h in changed.items()),
         "Expected edits to seven files")
    need(digest(ledger(files|changed))==proof["source"],"Source identity")
    generated=proof["generated"]
    need(set(generated)=={"control","trial"} and generated["control"].keys()==generated["trial"].keys(),
         "Generated source inventories")
    a,b=generated["control"],generated["trial"]
    need("desktop-context.cpp" in a and {k for k in a if a[k]!=b[k]}=={"desktop-server.cpp"} and
         all(valid(h) for table in (a,b) for h in table.values()),"Generated server source")
    need(set(proof["archives"])==set(LIBS) and set(proof["objects"])=={Path(k).name for k in LIBS.values()},
         "Exact library and member sets")
    for lib,path in LIBS.items():
        name=Path(path).name
        obj=proof["objects"][name]
        arc=proof["archives"][lib]
        need(obj["path"]==path and obj["command"]==compiler(path),"Different compiler options for "+name)
        need(valid(obj["file"]) and valid(obj["sha256"]) and set(arc["old"])=={name} and
             valid(arc["old"][name]) and arc["old"][name]!=obj["sha256"],"Archive member "+name)
        need(arc["before"]==parent["base_inputs"][lib] and valid(arc["members"]) and
             valid(arc["after"]) and arc["after"]!=arc["before"],"Archive "+lib)
    need(proof["commands"]=={"control":command(old,True),SERVER:command(old,False)},"Link commands")
    products=proof["products"]
    need(set(products)=={"control",SERVER} and products["control"]==BASE and
         valid(products[SERVER]) and products[SERVER]!=BASE,"Programs")
    print("PASS complete-block server reproduced, two archive members replaced",products[SERVER])


def generated(src):
    b=src/"build/linux"
    return {p.name:digest(v.normalized(src,p.name)) for p in b.glob("desktop-*") if p.suffix in (".cpp",".c")}


def create(out):
    need(not out.exists(),"Fresh build record required")
    old,files=previous()
    proof=history(old)
    root=(RECORD/"base").read_text().strip()
    tree=(RECORD/"tree").read_text().strip()
    changed=v.hashes((RECORD/"after.sha256").read_bytes())
    need(set(changed)==set(FILES) and v.hashes((RECORD/"before.sha256").read_bytes())==
         {k:files[k] for k in FILES},"Changed file set or base")
    source=(RECORD/"source.sha256").read_bytes()
    need(source==ledger(files|changed),"Different source ledger")
    patch=(RECORD/"release.patch").read_bytes()
    need(v.read(["git","diff","--binary",root,tree,"--","src","scripts","tests"],cwd=ROOT)==patch,
         "Build does not match Git delta")
    def check_source():
        need(all(sha(SRC/k)==h for k,h in (files|changed).items()),"Changed source")
        need(sha(CONTROL/"build/linux"/SERVER)==BASE,"Different reference program")
        need(all(sha(CONTROL/k)==h for k,h in files.items() if k.startswith("src/")),"Different native parent")
    check_source()
    proof.update(root=root,changed=changed,patch=digest(patch),source=digest(source))
    need(v.link_args(SRC,"llama-server")==v.link_args(CONTROL,"llama-server")==proof["order"],"Link order")
    proof["generated"]={"control":generated(CONTROL),"trial":generated(SRC)}
    server=v.normalized(SRC,"desktop-server.cpp")
    need(b"llmcpu_prefix::dense_partial(common, prior, current)" in server and
         b"llmcpu_prefix::dense_step" in server,"Generated server lacks partial credit")
    unity=v.normalized(SRC,LIBS[v.CORE][:-2])
    need(unity==v.normalized(CONTROL,LIBS[v.CORE][:-2]) and b'"/' not in unity and
         b'SOURCE/build/linux/desktop-context.cpp"' in unity,"Context unity inclusion")
    need(b"SOURCE/src/desktop/slot_context.inc" in v.normalized(SRC,"desktop-context.cpp"),"Context hooks")
    proof["objects"]=objects=v.objects(SRC,[Path(p).name for p in LIBS.values()])
    bindings={"commands":{"joint":old["commands"][SERVER]}}
    paths=v.inputs(proof,bindings)
    proof["archives"]={}
    for lib,path in LIBS.items():
        name=Path(path).name
        need(objects[name]["command"]==compiler(path),"Unrecognized compiler command for "+name)
        proof["archives"][lib]=v.archive(paths[lib],BUILD,lib,{name:BUILD/path})
    proof["commands"]={}
    proof["products"]={}
    for key in ("control",SERVER):
        cmd=command(old,key=="control")
        target=Path(cmd[4])
        need(not target.exists() and not target.is_symlink(),"Fresh output required for "+key)
        target.parent.mkdir(parents=True,exist_ok=True)
        v.run(cmd)
        proof["commands"][key]=cmd
        proof["products"][key]=sha(target)
        if key=="control":
            need(proof["products"][key]==BASE,"Control no longer reproduces")
        print("PASS",key,proof["products"][key],flush=True)
    check_source()
    need(paths==v.inputs(proof,bindings),"Changed link inputs")
    verify(proof)
    with out.open("xb") as f:
        f.write(encode(proof))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("manifest",type=Path)
    cli.add_argument("--create",action="store_true")
    args=cli.parse_args()
    if args.create:
        create(args.manifest)
    data=args.manifest.read_bytes()
    proof=json.loads(data)
    need(data==encode(proof),"Link record encoding")
    verify(proof)
