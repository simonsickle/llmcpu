"""Audit the six Windows entry points, both source changes and all three GGML graph runs."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import re
import subprocess as sp

import checks
from graphs import P, g, i, need, prior, read
from source import (BASE, FIRST, FIRST_OBJ, HERE, PARENT, RELOCATION, SRC, WORK, digest, hashes,
                    ledger, sources)

DRIVERS = ("checks.py","final.py","patch.py","direct.sh","graphs.py","graphs.sh")
SEALED = (*DRIVERS,"README.md","record.py","source.py","verify.py","after.sha256","release.patch.gz",
          "all.patch.gz","native.json.gz","build.json")
MODES = ("normal","external","restricted")
CALLERS = {"direct":"probe","maximum":"maximum","softmax":"softmax"}


def sums():
    return ledger({k:digest((HERE/k).read_bytes()) for k in SEALED})


def callers(raw, objects, physical):
    fa, kv = objects["fa512"],objects["kv512"]
    need(set(objects)=={"fa512","kv512"}, "Object set")
    names = ("scores","values","pack","classify","maxima","softmax")
    need(set(fa["offsets"])=={"llmcpu_fa512_"+k for k in names}, "Six prompt functions")
    offsets = set(fa["offsets"].values())
    need(len(offsets)==6 and min(offsets)==0 and max(offsets)<fa["bytes"], "Entry point offsets")
    prior_kv = json.loads((PARENT/"build.json").read_bytes())["objects"]["kv512"]
    # Offset four is the 32-bit TimeDateStamp in the COFF file header.
    # Reconstruct both original file hashes and require identical ELF and text.
    obj = bytes.fromhex(raw["decode_coff"]["object"])
    stamp = bytes.fromhex(raw["decode_coff"]["prior_timestamp"])
    need(obj[:2]==b"\x64\x86" and len(obj)>20 and len(stamp)==4, "Decode COFF header")
    need(digest(obj)==kv["coff_sha256"] and digest(obj[:4]+stamp+obj[8:])==prior_kv["coff_sha256"]
         and kv==prior_kv | {"coff_sha256":digest(obj)}, "Decode instructions or metadata changed")
    need(fa["text_relocations"]==0 and fa["imports"]==[] and fa["metadata"]==["_fltused"],
         "COFF dependencies")
    for key in ("coff_sha256","text_sha256","elf_sha256"):
        need(re.fullmatch("[a-f0-9]{64}",fa[key]), "Missing object identity "+key)
    leaf = raw["leaf.log"]
    section = leaf.split("RELOCATION RECORDS FOR [.text]:\n")[1].split("\n\n")[0].splitlines()
    need(section[1:]==[RELOCATION] and FIRST_OBJ+"  /dev/shm/soft114-leaf/fa512_external.obj" in leaf,
         "Initial constant relocation")
    lines = raw["cross.log"].splitlines()
    need("PASS generated six-entry checks 10" in lines and "PASS baseline 6 prompt references" in lines,
         "Six-entry driver")
    for flag in ("-mavx512f","-mno-avx2","-mno-fma","-mno-f16c","-D__FAST_MATH__=1","-D_M_FP_FAST=1",
                 "-ULLMCPU_FA512_EXTERNAL","-DLLMCPU_TEST_AVX2_ONLY"):
        need(f"PASS {flag} 0 prompt references" in lines, "Caller exclusion "+flag)
    results = {}
    for mode in ("OFF","ON"):
        narrow = mode=="ON"
        prompt, decode = ([],[]) if narrow else (sorted(fa["offsets"]),sorted(kv["offsets"]))
        suffix = "zero EVEX or vpdp, prompt symbols "+str(prompt)
        entry, = [s for s in lines if s.startswith("PASS consumer ") and s.endswith(suffix)]
        h,n = re.fullmatch(r"PASS consumer ([a-f0-9]{64}) instructions ([1-9][0-9]*) "+re.escape(suffix),entry).groups()
        need(f"PASS generated build graph restricted {narrow} external {not narrow}" in lines and
             f"PASS Windows x64 consumer {h} {n} instructions, zero EVEX and vpdp, external symbols {decode}" in lines,
             mode+" caller graph")
        if physical:
            read(WORK/mode/"desktop-ops-consumer.obj",h)
        results[mode] = dict(sha256=h,instructions=int(n),prompt=prompt,decode=decode)
    need("PASS Windows prompt maximum and softmax, build graphs, ABI and arithmetic" in lines, "Direct run")
    return results


def probes(raw, pins, fa, physical):
    generated = {k:digest(v.encode()) for k,v in checks.inputs().items()}
    maximum = json.loads(gzip.decompress((PARENT/"native.json.gz").read_bytes()))
    direct = maximum["direct"]["run.log"].replace("six Windows register checks on five entries",
                                                  "eight Windows register checks on six entries")
    need(raw["direct"]["run.log"]==direct and raw["maximum"]["run.log"]==maximum["maximum"]["run.log"],
         "Direct and maximum results")
    soft = raw["softmax"]["run.log"]
    match, = re.finditer(r"^PASS softmax ABI leaf (\d+) accepted, (\d+) unchanged on fallback\n",soft,re.M)
    accepted,rejected = map(int,match.groups())
    need(accepted>0 and rejected>0 and accepted+rejected==1148432, "Softmax decisions")
    need(soft.replace(match.group(),"")==prior["direct"]["softmax"]["run.log"], "Softmax values and MXCSR")
    libs = json.loads(prior["links"]["normal"])["control"]
    for name,binary in CALLERS.items():
        trial = raw[name]
        need(trial["run.log"] in raw["cross.log"] and trial["objects.json"] in raw["cross.log"],
             name+" transcript")
        info = json.loads(trial["objects.json"])
        need(info==fa | dict(caller_sha256=info["caller_sha256"],reference_sha256=fa["coff_sha256"]),
             name+" instructions")
        receipts = {k:digest(trial[k].encode()) for k in ("inputs.sha256","run.log")}
        if name=="direct":
            files = ("run.sh","objects.py","probe.cpp","registers.S","reader.py")
            units = ("fa512_external.cpp","fa512_max.inc","fa512_softmax.inc")
            inputs = {str(WORK/"OFF/fa512_external.obj"):fa["coff_sha256"]}
            receipts.update({"objects.json":digest(trial["objects.json"].encode()),
                             "external.obj":fa["coff_sha256"],"external.o":fa["elf_sha256"],
                             binary:info["caller_sha256"]})
        else:
            files = (name+".cpp",name+".sh")
            units = ("fa512.inc","CMakeLists.txt","fa512_max.inc" if name=="maximum" else "fa512_softmax.inc")
            upstream = hashes(prior["direct"]["max" if name=="maximum" else name]["inputs.sha256"])
            inputs = {k:h for k,h in upstream.items() if k.startswith(".deps/llama.cpp/ggml/src/")}
            need(len(inputs)==3, "Original GGML headers")
            inputs.update({str(WORK/name/binary):info["caller_sha256"],str(WORK/"direct/external.o"):fa["elf_sha256"]})
            inputs.update({str(Path("/dev/shm/full95/src/build/linux")/k):libs[k] for k in i.GGML})
        inputs.update({str(WORK/"checks"/k):generated[k] for k in files})
        for k in (*units,"fa512_external.h","fa512_math.inc"):
            inputs[str(SRC/"src/desktop"/k)] = pins["src/desktop/"+k]
        need(hashes(trial["inputs.sha256"])==inputs, name+" inputs")
        need(hashes(trial["receipts.sha256"])==receipts, name+" checksums")
        if physical:
            for k,h in inputs.items():
                read(Path(k),h)
            for k,h in receipts.items():
                read(WORK/name/k,h)
    return dict(accepted=accepted,fallback=rejected)


def graphs(raw, report, physical):
    need(set(report["builds"])==set(raw["proofs"])==set(MODES), "Graph variants")
    names = sorted(k for obj in report["objects"].values() for k in obj["offsets"])
    root = WORK/"graphs"
    for mode in MODES:
        narrow, external = mode=="restricted",mode=="external"
        tag = "desktop-avx2" if narrow else "linux"
        control = "restricted" if narrow else "normal"
        record = report["builds"][mode]
        flags = record["compile"]
        need(record["references"]==(names if external else []) and
             (record["evex"]>0 if mode=="normal" else record["evex"]==0), mode+" instructions")
        need(("-DLLMCPU_TEST_AVX2_ONLY" in flags)==narrow and all((k in flags)==external for k in i.DEFINES),
             mode+" flags")
        proof = raw["proofs"][mode]
        need(digest(proof.encode())==record["graph_sha256"], mode+" graph identity")
        data = json.loads(proof)
        need(data["wide"]==(not narrow) and data["pack"] is True, mode+" graph options")
        g.audit(data,files=physical)
        base = json.loads(prior["links"][control])["control"]
        for arm,where,libs in (("previous",root/("control-"+tag),base),("candidate",root/mode,record["libraries"])):
            files = data["links"][arm]["files"]
            need(all(files[str(where/k)]==libs[k] for k in i.GGML), mode+" "+arm+" libraries")
        need(all(record["libraries"][k]==base[k] for k in i.GGML-{i.CPU}), mode+" common libraries")
        previous = json.loads(prior["graphs"][control])
        for row,saved in zip(data["cases"],previous["cases"],strict=True):
            need(row["test"]==saved["test"] and all(row["candidate"][k]==saved["candidate"][k]
                 for k in ("inputs","outputs")), mode+" changed combined graph")
        counts = {k:sum(r["candidate"]["trace"].count(marker) for r in data["cases"])
                  for k,marker in (("maximum",g.MAX),("softmax",g.SOFTMAX))}
        need(counts==record["hits"], mode+" dispatch summary")
        need(f'PASS {mode} {record["evex"]} {len(record["references"])} 78' in raw["graphs.log"].splitlines(),
             mode+" graph transcript")
        if physical:
            expected = {Path(i.OBJECT).name:record["operator"]}
            if external:
                expected.update({name+"-windows.o":o["elf_sha256"] for name,o in report["objects"].items()})
            for k,h in expected.items():
                need(sp.check_output(["ar","p",root/mode/i.CPU,k])==read(root/mode/k,h), mode+" member "+k)
    need("PASS 234 graph pairs including all switch controls" in raw["graphs.log"], "Completed graphs")


def linux(raw,physical):
    builds = json.loads((P/"reductions/both/build.json").read_bytes())["builds"]
    result = {}
    for tag,mode in (("linux","normal"),("desktop-avx2","restricted")):
        h = builds[mode]["operator"]
        need(f"{tag} prior {h} new {h}\nPASS {tag} same Linux GCC object after normalizing source paths"
             in raw["linux.log"], "GCC identity "+tag)
        if physical:
            read(Path("/dev/shm/final114-unchanged")/(tag+".o"),h)
        result[tag] = h
    return result


def inspect(raw, release, joint, after, historical=False, source=None, physical=False):
    pins = sources(raw,release,joint,after,historical,source)
    report = json.loads(raw["report.json"])
    consumers = callers(raw,report["objects"],physical)
    decisions = probes(raw,pins,report["objects"]["fa512"],physical)
    graphs(raw,report,physical)
    return dict(original=BASE,source=raw["source"],changed=after,consumers=consumers,
                rejected=dict(tree=FIRST,coff_sha256=FIRST_OBJ,relocation=RELOCATION),
                softmax=decisions,linux=linux(raw,physical),**report)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--source",type=Path)
    args = cli.parse_args()
    need((HERE/"SHA256SUMS").read_bytes()==sums(), "Archive checksums")
    native = json.loads(gzip.decompress((HERE/"native.json.gz").read_bytes()))
    delta = gzip.decompress((HERE/"release.patch.gz").read_bytes())
    joint = gzip.decompress((HERE/"all.patch.gz").read_bytes())
    changed = hashes((HERE/"after.sha256").read_text())
    report = inspect(native,delta,joint,changed,args.history,args.source)
    need(i.encode(report)==(HERE/"build.json").read_bytes(), "Build summary")
    print("PASS six Windows prompt entries, 234 graph pairs and both Linux operators",report["softmax"])
