"""Reproduce one linked control and test a bounded archive substitution on b13171."""
import json, os, shlex, sys, subprocess as sp, re, gzip
from argparse import ArgumentParser
from pathlib import Path
from hashlib import file_digest, sha256
from importlib.util import spec_from_file_location, module_from_spec

ROOT=next(p for p in Path(__file__).resolve().parents if (p/"src/desktop/fa512.inc").is_file())
D=ROOT/"results/desktop"
I=D/"batching/prefix-blocks/dense/combined/integrated"
J=D/"avx512/prompt-attention/reductions/both"
BASE="546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
REFERENCE="b16a9a56c9cf64bbf06283fd81c5a985f199777c36a4fa2b82c5ed6da146d561"
CPU="llama/ggml/src/libggml-cpu.a"
CORE="llama/src/libllama.a"
COMMON="llama/common/libllama-common.a"
SERVER="bin/llama-server"
CHECKER="bin/check-desktop-logits"
OP="desktop-ops.cpp.o"
CHANGES={
    "team106":{CPU:("desktop-matmul.c.o","dispatch.cpp.o"),CORE:("weights.cpp.o","unity_12_cxx.cxx.o")},
    "score107":{CPU:(OP,)},
    "schema108":{COMMON:("desktop-speculative.cpp.o","suffix.cpp.o")},
}
GENERATED={"team106":("desktop-matmul.c","desktop-context.cpp"),
           "score107":("desktop-ops.cpp",),"schema108":("desktop-speculative.cpp",)}
MARKERS={"team106":"raw GGUF team routes","score107":"tiled attention scores AVX-512","schema108":"schema seed"}
CHECK_LINK=[CORE,"llama/ggml/src/libggml.a","-ldl",CPU,"llama/ggml/src/libggml-base.a","-lm"]


def need(ok,msg):
    if not ok: raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()


def sha(p):
    with p.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def encode(x):
    return (json.dumps(x,sort_keys=True,indent=2)+"\n").encode()


def hashes(raw):
    data={k:h for h,k in (s.split("  ") for s in raw.decode().splitlines())}
    need(len(data)==len(raw.splitlines()) and all(re.fullmatch("[0-9a-f]{64}",v) for v in data.values()),"Manifest")
    return data


def history(key):
    study=json.loads((I/"link.json").read_bytes())
    raw=json.loads(gzip.decompress((J/"native.json.gz").read_bytes()))
    math=json.loads(raw["links"]["normal"])
    libraries=study["plan"]["inputs"]["combined"].copy()
    libraries[CPU]=math["candidate"][CPU]
    need(math["control"][SERVER]==study["controls"]["clean"] and math["link"]==study["plan"]["link"],
         "Parent library order")
    return dict(root=BASE,candidate=key,baseline=REFERENCE,base_inputs=libraries,order=math["link"],
                parent=sha(I/"link.json"),arithmetic=sha(J/"native.json.gz"))


def read(cmd,**kwargs):
    return sp.check_output(cmd,**kwargs)


def run(cmd,**kwargs):
    sp.run(cmd,check=True,**kwargs)


def normalized(s,key):
    raw=(s/"build/linux"/key).read_bytes()
    return raw.replace((str(s)+"/").encode(),b"SOURCE/")


def link_args(root,target):
    raw=read(["ninja","-C",root/"build/linux","-t","commands",target],text=True)
    line=shlex.split(raw.splitlines()[-1])
    need(line[:5]==[":","&&","/usr/bin/c++","-O3","-DNDEBUG"] and
         line[5].startswith("-Wl,--dependency-file=") and line[7:9]==["-o","bin/"+target]
         and line[-2:]==["&&",":"],"Link options")
    return [line[6],*line[9:-2]]


def objects(src,names):
    b=src/"build/linux"
    steps=json.loads((b/"compile_commands.json").read_bytes())
    result={}
    for name in names:
        row,=[r for r in steps if Path(r["output"]).name==name]
        cmd=shlex.split(row["command"])
        pos=cmd.index("-o")
        need(cmd[pos+2:]==["-c",row["file"]],"Compile option layout")
        out=Path(row["output"])
        result[name]=dict(command=cmd,sha256=sha(out),file=sha(Path(row["file"])),path=str(out.relative_to(b)))
    return result


def inputs(baseline,old):
    files={}
    for path,name in zip(old["commands"]["joint"][5:],baseline["order"],strict=True):
        if name.startswith("-"): need(path==name,"Link switch")
        else:
            need(path.endswith("/"+name) and sha(Path(path))==baseline["base_inputs"][name],"Control "+name)
            files[name]=path
    return files


def archive(base,folder,key,objects):
    src=Path(base)
    out=folder/key
    members=read(["ar","t",src]).decode().splitlines()
    names=list(objects)
    need(all(members.count(k)==1 for k in names),"Unambiguous archive members")
    if not out.exists():
        out.parent.mkdir(exist_ok=True,parents=True)
        run(["cp","-p",src,out])
        run(["ar","rs",out,*objects.values()])
    need(read(["ar","t",out]).decode().splitlines()==members,"Member order")
    # b13171 has two unrelated quants.c.o members. Neither is a
    # substitution. Compare the full object stream in archive order,
    # including these two, without extracting them by their shared name.
    duplicates={m for m in members if members.count(m)>1}
    need(duplicates<=({"quants.c.o"} if key==CPU else set()),"Unexpected repeated member")
    for name in names:
        need(digest(read(["ar","p",out,name]))==sha(objects[name]),"Object replacement "+name)
    stream=read(["ar","p",out])
    expected=read(["ar","p",src])
    replaced={}
    for name in names:
        original=read(["ar","p",src,name])
        need(expected.count(original)==1 and original,"Original range")
        expected=expected.replace(original,objects[name].read_bytes(),1)
        replaced[name]=digest(original)
    need(expected==stream,"Extra member changes")
    return dict(before=sha(src),after=sha(out),old=replaced,members=digest(encode(members)))


def create(key,source,out):
    control=Path("/dev/shm/joint105/src")
    proof=history(key)
    records=ROOT/"local-runs"/("slot"+key[-3:])/key
    previous=json.loads((ROOT/"local-runs/slot105/joint105/link.json").read_bytes())
    changed=hashes((records/"after.sha256").read_bytes())
    src_manifest=hashes((records/"source.sha256").read_bytes())
    native={k:h for k,h in src_manifest.items() if k.startswith(("src/","scripts/","tests/"))}
    base=hashes((ROOT/"local-runs/slot105/joint105/source.sha256").read_bytes())
    need({k:sha(control/k) for k in base}==base and base|changed==src_manifest,"Source export")
    need(all(sha(source/k)==v for k,v in src_manifest.items()),"Candidate files")
    patch=read(["git","diff","--binary",BASE,(records/"tree").read_text().strip(),"--","src","scripts","tests"])
    need(patch==(records/"release.patch").read_bytes(),"Delta against checked main")
    proof.update(patch=digest(patch),changed=changed,source=digest(encode(native)),driver=sha(Path(__file__)))
    b=source/"build/linux"
    original=control/"build/linux"
    need(link_args(source,"llama-server")==link_args(control,"llama-server")==proof["order"],"Server link")
    need(sha(original/SERVER)==proof["baseline"]==previous["binaries"]["joint"],"Control identity")
    paths=inputs(proof,previous)
    cname=set(GENERATED[key])
    generated={p.name:sha(p) for p in b.glob("desktop-*") if p.suffix in (".c",".cpp")}
    need(cname=={k for k in generated if normalized(source,k)!=normalized(control,k)},"Changed generated sources")
    proof["generated"]=generated
    names=[f for files in CHANGES[key].values() for f in files]
    if key=="team106": names.append("desktop_logits.cpp.o")
    proof["objects"]=objs=objects(source,names)
    proof["archives"]={}
    trial=paths.copy()
    for lib,members in CHANGES[key].items():
        replacements={n:b/objs[n]["path"] for n in members}
        proof["archives"][lib]=archive(paths[lib],b,lib,replacements)
        trial[lib]=str(b/lib)
    proof["commands"]={}
    proof["products"]={}
    def build(name,output,order,selection):
        cmd=["/usr/bin/c++","-O3","-DNDEBUG","-o",str(output),*(selection.get(k,k) for k in order)]
        need(not output.exists() and not output.is_symlink(),"Fresh link destination "+str(output))
        run(cmd)
        marker=("llmcpu "+MARKERS[key]).encode()
        need((marker in output.read_bytes())==(name!="control"),"Expected marker "+name)
        proof["products"][name]=sha(output)
        proof["commands"][name]=cmd
        print("PASS",name,sha(output),flush=True)
    build("control",source.parent/"control",proof["order"],paths)
    need(proof["products"]["control"]==REFERENCE,"Identical combined build")
    build(SERVER,b/SERVER,proof["order"],trial)
    if key=="team106":
        obj=objs["desktop_logits.cpp.o"]["path"]
        need(link_args(source,"check-desktop-logits")==[obj,*CHECK_LINK],"Checker link")
        build(CHECKER,b/CHECKER,[str(b/obj),*CHECK_LINK],trial)
    need(paths==inputs(proof,previous) and all(sha(source/k)==v for k,v in src_manifest.items()),"Changed inputs")
    verify(proof)
    with out.open("xb") as f: f.write(encode(proof))


def verify(proof):
    key=proof["candidate"]
    need(all(proof[k]==v for k,v in history(key).items()),"Different parent")
    need(proof["driver"]==sha(Path(__file__)),"Driver")
    need(set(proof["archives"])==set(CHANGES[key]),"Changed library set")
    libs=proof["base_inputs"].copy()
    for lib,items in CHANGES[key].items():
        archive=proof["archives"][lib]
        need(archive["before"]==libs[lib] and set(archive["old"])==set(items),"Archive input")
        need(archive["after"]!=libs[lib] and all(proof["objects"][k]["sha256"]!=archive["old"][k] for k in items),
             "Archive delta")
        libs[lib]=archive["after"]
    expected={"control",SERVER}|({CHECKER} if key=="team106" else set())
    need(set(proof["commands"])==set(proof["products"])==expected and proof["products"]["control"]==REFERENCE,
         "Linked programs")
    for name,cmd in proof["commands"].items():
        need(cmd[:4]==["/usr/bin/c++","-O3","-DNDEBUG","-o"],"Link flags")
        order=proof["order"]
        args=cmd[5:]
        if name==CHECKER:
            need(args[0].endswith("/"+proof["objects"]["desktop_logits.cpp.o"]["path"]),"Checker")
            args=args[1:]
            order=CHECK_LINK
        for k,p in zip(order,args,strict=True):
            need(p==k if k.startswith("-") else p.endswith("/"+k),"Link order")
        if name!= "control":
            need(proof["products"][name]!=REFERENCE and re.fullmatch("[0-9a-f]{64}",proof["products"][name]),
                 "Candidate digest")
            for path,k in zip(args,order,strict=True):
                if not k.startswith("-"):
                    before=proof["commands"]["control"][5+proof["order"].index(k)]
                    need((path!=before)==(k in CHANGES[key]),"Different selected libraries")
    print("PASS",key,len(proof["objects"]),"objects",len(proof["archives"]),"substituted libraries")


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--create",choices=CHANGES)
    cli.add_argument("file",type=Path)
    args=cli.parse_args()
    if args.create:
        create(args.create,Path("/dev/shm")/args.create/"src",args.file)
    doc=json.loads(args.file.read_bytes())
    need(args.file.read_bytes()==encode(doc),"Ledger bytes")
    verify(doc)
