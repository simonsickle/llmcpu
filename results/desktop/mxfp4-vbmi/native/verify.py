"""Audit the MXFP4 VBMI native tests, guard controls, Win64 bridge and compiler records."""
from collections import Counter
from pathlib import Path
import argparse
import json
import re

import coff
import patches
from patches import ROOT, require, sha
from records import CASES

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/"evidence"
BUILD="acde99057ff363802a4ff5112a2ca838d051432cbc8dd32c9944b13ad60de200"
MARKS=[f"llmcpu MXFP4 VBMI x{n} AVX-512 VNNI" for n in (1,2)]
OLD="llmcpu MXFP4 rows AVX-512 VNNI"
GENERIC="llmcpu MXFP4 AVX-VNNI"
ENCODING="llmcpu VNNI encoding AVX-512VL"
DIRECT="MXFP4 VBMI single and paired direct products match stock."
ROWS="MXFP4 row-major products match stock, including signed fallback and padded rows."
GRAPHS="MXFP4 expert graphs match stock for all 72 layouts and worker counts."
AVX2="Skipped VNNI kernels. AVX2 dispatch checks passed."
TARGETS=("dispatch.cpp","matrix.cpp","weights.cpp","kquants.cpp")


def load(path):
    def unique(items):
        result=dict(items)
        require(len(items)==len(result),"Duplicate JSON key")
        return result
    return json.loads(path.read_bytes(),object_pairs_hook=unique)


def files(root,expected):
    for name,checksum in expected.items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,"Invalid source path")
        require(sha(root/name)==checksum,"Fingerprint mismatch "+name)


def recipe(clean):
    """Check the permutation indices and the scale formula on every E8M0 code."""
    added="\n".join(s[1:] for s in clean.splitlines() if s.startswith("+"))
    require("mov eax,0x1ffff" in added and "kmovd k1,eax" in added,"Expected 17-word mask")
    def table(label):
        src=added.split(".Lmxvbmi_"+label+":\n",1)[1]
        rows=re.findall(r"\.rept (\d+)\s+\.byte ([\d,]+)\s+\.endr",src)
        return [int(v) for n,row in rows[:2] for _ in range(int(n)) for v in row.split(",")]
    require(table("codes")==list(range(1,17))*2+list(range(18,34))*2,"Payload permutation")
    require(table("exps")==[0,34,34,34,64,34,34,34]*4+[17,34,34,34,81,34,34,34]*4,"Exponent permutation")
    expected=("vpsubd zmm21,zmm20,zmm\\one","vpaddd zmm20,zmm20,zmm\\one",
              "vpslld zmm21,zmm21,23","vpslld zmm20,zmm20,21","vpmaxsd zmm20,zmm21,zmm20")
    require("\n    ".join(expected) in added,"Scale implementation")
    for e in range(256):
        reference=(0x00200000<<e) if e<2 else (e-1)<<23
        require(max((e-1)<<23,(e+1)<<21)==reference,"E8M0 scale "+str(e))


def build(base=None,candidate=None):
    require(sha(ROOT/"build.json")==BUILD,"Wrong build record")
    data=load(ROOT/"build.json")
    patches.validate()
    recipe((ROOT/"candidate.patch").read_text())
    if base:
        files(base,data["original"])
    if candidate:
        files(candidate,data["candidate"])
        files(candidate,data["unchanged"])
    return data


def guard(name,lines):
    require(name in CASES,"Unknown control")
    active=name=="vbmi"
    modes=16 if active else 1
    cases=2*2*12*modes
    stock=20*(1+2)*2*9*modes
    prior=20*(1+2)*2*10*modes if active else 0
    declined=cases if name in ("width","novnni") else 2*2*2*modes
    expected=f"PASS vbmi={int(active)} cases={cases} stock={stock} prior={prior} declines={declined} exponents={256 if active else 0}"
    require(lines and lines[-1]==expected,"Invalid coverage in "+name)
    markers=[]
    if name not in ("novnni","width"):
        markers.append(OLD)
        if name=="stock":
            markers.append("llmcpu MXFP4 stock")
        elif name!="nomx":
            markers.extend((GENERIC,OLD))
            if ENCODING in lines:
                markers.append(ENCODING)
    if active:
        markers.extend(MARKS*2)
    require(Counter(lines[:-1])==Counter(markers),"Guard dispatch "+name)
    return dict(cases=cases,stock=stock,prior=prior,declined=declined)


def kernels(name,lines):
    require(lines.count(GRAPHS)==1,"Missing GGML expert graph checks in "+name)
    for marker in MARKS:
        require(lines.count(marker)==(2 if name=="enabled" else 0),"Wrong dispatch "+name)
    require(lines.count(DIRECT)==lines.count(ROWS)==int(name in ("default","enabled")),
            "Missing direct products or unexpected wide call in "+name)
    require(lines.count(AVX2)==int(name=="avx2"),"AVX2 control "+name)
    require(not any(line.startswith("llmcpu MXFP4 VBMI ") and line not in MARKS for line in lines),
            "Unexpected VBMI marker")


def bridge(lines,targets,strict=True):
    require(lines and lines[0]=="Detected the deliberate XMM6 clobber","Missing XMM6 control")
    require(targets["count"]==479 and set(targets["targets"])==set(coff.TARGETS),"Assembly inventory")
    for i,name in enumerate(coff.TARGETS,115):
        entry=targets["targets"][name]
        body=[s.strip() for s in entry["body"]]
        require(entry["index"]==i and f"lock or byte ptr [rip+coverage+{i}],1" in body
                and f"lea r10,[rip+win_{name}]" in body and body[-1]=="jmp .Lenter",
                "Wrong Win64 adapter")
    titles=("default","256-bit","AVX2","stock")
    heads=[f"Checking Win64 calls with {s} dispatch" for s in titles]
    spots=[i for i,s in enumerate(lines) if s.startswith("Checking Win64 calls with ")]
    require([lines[i] for i in spots]==heads and spots[0]==1,"Bridge mode order")
    spots.append(len(lines))
    counts=[]
    for i,mode in enumerate(("enabled","256-bit","avx2","stock")):
        part=lines[spots[i]+1:spots[i+1]]
        kernels(mode,part)
        found=[re.fullmatch(r"Entered (\d+) of 479 Win64 assembly wrappers",s)
               for s in part if s.startswith("Entered ")]
        require(len(found)==1 and found[0] and 0<int(found[0][1])<=479,"Bridge coverage "+mode)
        counts.append(int(found[0][1]))
    if strict:
        require(counts==[273,198,88,21],"Archived Win64 totals changed")
    require("Stock dispatch and single-column replay references passed." in part,"Missing stock mode")
    return counts


def cross(lines):
    require(lines==[name+" 0" for name in TARGETS],"Unexpected Windows C++ build outcome")


def check(folder,strict=True):
    for key in ("default","enabled","avx2"):
        kernels(key,(folder/(key+".txt")).read_text().splitlines())
    cases={n:guard(n,(folder/"guard"/(n+".txt")).read_text().splitlines()) for n in CASES}
    counts=bridge((folder/"win64.txt").read_text().splitlines(),load(folder/"adapters.json"),strict)
    if strict or (folder/"cross.txt").exists():
        cross((folder/"cross.txt").read_text().splitlines())
        coff.validate(load(folder/"coff.json"))
    if strict or any(folder.glob("haswell*.txt")):
        for n in ("haswell-mx","haswell-mx2"):
            guard("novnni",(folder/(n+".txt")).read_text().splitlines())
        extra((folder/"haswell.txt").read_text())
    return cases,counts


def extra(data):
    """The original Haswell smoke test did not cover MXFP4."""
    require("MXFP4 VBMI" not in data and
            "Q4_0 256-bit prompt, padded SGEMM tails, -128 and directed rounding match." in data,
            "Haswell Q4_0 control")


def inventory():
    entries=load(HERE/"manifest.json")
    names={str(f.relative_to(ROOT)) for f in HERE.rglob("*")
           if f.is_file() and "__pycache__" not in f.parts and f.name!="manifest.json"}
    names.update(("build.json","base.sha256","candidate.sha256","candidate.patch"))
    require(set(entries["sha256"])==names,"Missing or unexpected native artifact")
    files(ROOT,entries["sha256"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path)
    parser.add_argument("--candidate",type=Path)
    parser.add_argument("--fresh",type=Path,help="Also validate evidence from a new build")
    args=parser.parse_args()
    inventory()
    build(args.base,args.candidate)
    cases,counts=check(EVIDENCE)
    print("Verified",len(cases),"guard modes, both COFF entries, two emulated MXFP4 controls and Win64 counts",counts)
    if args.fresh:
        now,new_counts=check(args.fresh,strict=False)
        require(now==cases,"Fresh guard counts differ")
        print("Fresh guards and bridge verified",new_counts)


if __name__=="__main__":
    main()
