"""Check the four-queries-per-KV-head change and all three linked operators."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import re
import shlex
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/avx512/windows-paired/check.py").exists())
BASE = ROOT/"results/desktop/avx512/windows-paired"
spec=importlib.util.spec_from_file_location("windows_paired",BASE/"check.py")
win=importlib.util.module_from_spec(spec)
spec.loader.exec_module(win)
from archive import digest, hashes, ledger, encode, need, patched, files

TREE = "4a346588e87569a40554d6891fc0087d3d3fb292b1293a5cae4efffc7261db03"
PATCH = "086029fa1b00dd598fc838a59fbea127b1fd2cfa0b271fbaba5b5474554dbbab"
FILES = ("README.md check.py pack.py before.sha256 after.sha256 guard.sh partial.cpp "
         "build.json native.json.gz release.patch.gz").split()
MODES = ("normal","external","restricted")
FOUR = "llmcpu paired KV four queries AVX-512"
PROBES = ("ordinary hinted other layout-0 layout-1 layout-2 layout-3 invalid-hint alone "
          "KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1").split()


def sums():
    return ledger({k:digest((HERE/k).read_bytes()) for k in FILES})


def receipt(group,paths):
    seal=hashes(group["receipts.sha256"])
    need(seal=={k:digest(t.encode()) for k,t in group.items() if k!="receipts.sha256"},"Probe hashes")
    need(set(seal)=={"linked.sha256",*(name+".log" for name in paths)},"Probe set")
    return {Path(k).name:h for k,h in hashes(group["linked.sha256"]).items()}


def selection(raw,expected,build,prior):
    controls={}
    for mode in MODES:
        active=mode!="restricted"
        case=raw["checks"][mode]
        old=raw["base"][mode]
        current=receipt(case,PROBES)
        baseline=receipt(old,win.parent.CASES)
        for k in ("libggml.a","libggml-cpu.a","libggml-base.a"):
            need(current[k]==baseline[k],"Different libraries")
        for k in ("paired_attention.inc","prefetch_attention.inc"):
            need(current[k]==expected["tests/"+k],"Changed fixture")
        for k in ("partial.cpp","guard.sh"):
            need(current[k]==digest((HERE/k).read_bytes()),"Guard driver")
        for k in win.parent.CASES:
            need(old[k+".log"]==prior[mode][k+".log"],"Changed 16-head control "+k)
        chunks=hits=0
        for i,name in enumerate(PROBES):
            rows=case[name+".log"].splitlines()
            selected=int(active and i in (0,1,3,4,5,6,7))
            switches=["llmcpu paired KV AVX-512"] if selected else []
            if selected and i in (1,3):
                switches.append("llmcpu paired KV prefetch AVX-512")
            if selected:
                switches.append(FOUR)
            need([x for x in rows if x.startswith(("llmcpu paired KV","llmcpu grouped KV"))]==switches,
                 "Dispatch "+mode+" "+name)
            if i<2:
                n=300
                used=selected*24
                end=[f"Four-query KV matched all {n} chunks, {used} used AVX-512."]
            elif i==2:
                n=45
                used=0
                end=[f"{shape} KV layout 0 matched all 15 chunks, 0 used AVX-512."
                     for shape in ("32/4","32/16","64/8")]
            else:
                n=15
                used=selected*3
                layout=i-3 if i<=6 else 0
                end=[f"32/8 KV layout {layout} matched all {n} chunks, {used} used AVX-512."]
            need(rows[-len(end):]==end,"Output "+mode+" "+name)
            chunks+=n
            hits+=used
        need(chunks==840 and hits==63*active,"Four-query coverage")
        need("Checking new "+mode in build and "Checking previous "+mode in build and
             current["libggml-cpu.a"]+" /dev/shm/four95/"+mode+"/llama/ggml/src/libggml-cpu.a" in build,
             "Library check")
        controls[mode]=dict(cpu=current["libggml-cpu.a"],guard=current["partial"],previous=baseline["partial"],
                            original_chunks=1650,additional_chunks=chunks,selected=hits)
    return controls


def links(log,controls):
    lines=log.splitlines()
    commands=[shlex.split(s) for s in lines if s.startswith("/usr/bin/c++ ")]
    servers={name:h for name,h in re.findall(r"^PASS (\w+) ([a-f0-9]{64}) \d external entry points$",log,re.M)}
    names=("original","prior","external","normal")
    need(len(commands)==4 and tuple(servers)==names,"Four servers")
    need(servers["original"]==win.LINKS["original"] and servers["prior"]==win.LINKS["prior"],
         "Controls changed")
    for i,name in enumerate(names):
        need(commands[i][4]==f"/dev/shm/four95/link/{name}/bin/llama-server","Link destination")
        if i<2:
            continue
        old="/dev/shm/llmcpu-long91/linux/llama/ggml/src/libggml-cpu.a"
        lib=f"/dev/shm/four95/{name}/llama/ggml/src/libggml-cpu.a"
        need(controls[name]["cpu"]+" "+lib in lines and commands[i].count(lib)==1,"Link input")
        flags=["-Wl,-z,noexecstack"] if name=="external" else []
        need(commands[i][5:]==flags+[lib if x==old else x for x in commands[1][5:]],"Different input")
        need(f"PASS {name} {servers[name]} {4 if name=='external' else 0} external entry points" in lines,
             "Entry count")
    return servers


def inspect(data,patch):
    parent=win.verify()
    need(digest(patch)==PATCH and data["tree"]==TREE and data["base_tree"]==parent["tree"],"Patch receipt")
    prev=win.parent.verify()["sources"]|hashes((BASE/"after.sha256").read_text())
    need(digest(ledger(prev))==parent["sources_sha256"],"Parent sources")
    before,after=[hashes((HERE/k).read_text()) for k in ("before.sha256","after.sha256")]
    need({k:digest(text.encode()) for k,text in data["originals"].items()}==before and
         len(before)==8 and all(prev[k]==v for k,v in before.items()),"Original hashes")
    need(patched(data["originals"],patch)==after,"Wrong patch results")
    need({k for k in before if before[k]!=after[k]}=={"src/desktop/grouped_attention.inc",
         "src/desktop/kv512.inc","tests/paired_attention.inc","tests/prefetch_attention.inc"},"Change scope")
    prior=json.loads(gzip.decompress((BASE/"native.json.gz").read_bytes()))
    need("Ran 385 tests" in data["prepare"] and "OK (skipped=4)" in data["prepare"] and
         PATCH in data["prepare"] and TREE in data["prepare"],"Staging")
    compile_log=data["compile"]
    need(compile_log.count("PASS 20 isolated processes, 1650 worker chunks")==3 and
         compile_log.count("PASS 16 isolated processes, 840 worker chunks")==3 and
         "PASS all three operator variants, both previous servers, 7,470 chunks" in compile_log,
         "Native tests")
    controls=selection(data,after,compile_log,prior["guards"])
    servers=links(data["link"],controls)
    need(servers["normal"]==data["server"],"Server mismatch")
    return dict(tree=TREE,base=parent["tree"],release=PATCH,binary=servers["normal"],servers=servers,
                controls=controls,sources_sha256=digest(ledger(prev|after)),receipts=digest(encode(data)))


def verify():
    need(sums()==(HERE/"SHA256SUMS").read_bytes(),"Archive checksums")
    info=inspect(json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes())),
                 gzip.decompress((HERE/"release.patch.gz").read_bytes()))
    need((HERE/"build.json").read_bytes()==encode(info),"Build manifest")
    return info


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    args=cli.parse_args()
    info=verify()
    if args.source:
        need(digest(ledger(files(args.source)))==info["sources_sha256"],"Different source export")
    print("PASS four-file change, 108 isolated processes, 7,470 chunks, Linux server",info["binary"])
