"""Select the MXFP4 and ABI records from verbose check-kquants output."""
from pathlib import Path
import argparse
import json
import re

from patches import digest, require, sha
from coff import TARGETS

CASES = ("prior","zero","malformed","stock","width","novnni","nomx","nopairs","vbmi")
RUNS = {"stock":"default","opt":"enabled","avx2":"avx2","abi":"win64"}


def selected(data):
    lines=re.findall(rb"(?m)^(?:[^\n]*MXFP4|Checking Win64 calls|Detected the deliberate XMM6|"
                     rb"Entered [0-9]+ of [0-9]+ Win64|Skipped VNNI kernels|Stock dispatch and single-column|"
                     rb"Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match)[^\n]*$",data)
    require(lines,"No MXFP4 records in test output")
    return b"\n".join(lines)+b"\n"


def adapters(path):
    names=(path/"names").read_text().splitlines()
    bridge=(path/"bridge.s").read_text()
    require(names==sorted(set(names)),"Win64 symbol table order")
    info={}
    for name in TARGETS:
        index=names.index(name+" win_"+name)
        chunk=bridge.split(".globl "+name+"\n",1)[1].split(".size "+name+",",1)[0]
        require(f"lock or byte ptr [rip+coverage+{index}],1" in chunk and
                "lea r10,[rip+win_"+name+"]" in chunk and "jmp .Lenter" in chunk,"Wrong ABI adapter")
        info[name]=dict(index=index,body=chunk.strip().splitlines())
    return dict(count=len(names),names_sha256=sha(path/"names"),bridge_sha256=sha(path/"bridge.s"),targets=info)


def collect(folder,guard,bridge,out):
    out.mkdir(parents=True,exist_ok=True)
    (out/"guard").mkdir(exist_ok=True)
    hashes={}
    for old,new in RUNS.items():
        raw=(folder/(old+".log")).read_bytes()
        hashes[new]=dict(bytes=len(raw),sha256=digest(raw))
        (out/(new+".txt")).write_bytes(selected(raw))
    (out/"logs.json").write_text(json.dumps(hashes,indent=2,sort_keys=True)+"\n")
    (out/"adapters.json").write_text(json.dumps(adapters(bridge),indent=2,sort_keys=True)+"\n")
    for name in CASES:
        (out/"guard"/(name+".txt")).write_bytes((guard/(name+".log")).read_bytes())
    for name in ("haswell","haswell-mx","haswell-mx2","cross"):
        p=folder/(name+".log")
        if p.is_file():
            (out/(name+".txt")).write_bytes(p.read_bytes())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    collect(a.folder,a.folder/"checks",a.folder/"abi",a.out)
