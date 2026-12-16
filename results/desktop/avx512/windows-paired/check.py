"""Audit the portable Windows x64 paired-attention change without a model or binary."""
import argparse
import gzip
import json
from pathlib import Path
import re
import shlex
import subprocess as sp
import sys
import tempfile

D = Path(__file__).resolve().parent
ROOT = next(p for p in D.parents if (p/"results/desktop/kv-wide/long/link.py").exists())
OLD = ROOT/"results/desktop/kv-wide/long"
sys.path.insert(0,str(OLD))
import archive as parent
from archive import digest, need, hashes, ledger, encode

PATCH = "cbf9f57fb1e9475a65fed0b614a2248937b63bc4411f87f29b9be29754cc282a"
TREE = "d11e31a5ba60ce40ef4cced6a50fa6d9705682bc6828d0400e516120021bfdaf"
TEXT = "6945c996abcb2982858573e18054c805f30282fe1f772326dbc795c9ed312d70"
ELF = "d726b4793bcf10c01d659c90fdf9b113e93930c4cdbcdfd36f816f3b1001ad40"
SYMBOLS = {"llmcpu_kv512_"+op:i for op,i in zip(("scores","scores_hint","values","values_hint"),
                                               (0,336,752,1328))}
LINKS = dict(original=parent.CONTROL,prior=parent.SERVER,
             external="389d94f735e7bc1f7b58e97032dd29ed5dee06a96bb2cc9630b9949501207730",
             normal="e6a70e20185776d7425b56a5e7d78a17b27d0ce1305ab475ff3aeb7905575bad")
FILES = ("README.md before.sha256 after.sha256 release.patch.gz native.json.gz build.json check.py pack.py "
         "probe/probe.cpp probe/objects.py leaf.sh cross.sh consumer.py baseline.py run-dispatch.sh "
         "dispatch.py relink.py linked.py").split()
MODES = ("external","normal","restricted")


def sums():
    return ledger({k:digest((D/k).read_bytes()) for k in FILES})


def inputs(data,patch,prior):
    need(digest(patch)==PATCH,"Patch checksum")
    before=hashes((D/"before.sha256").read_text())
    after=hashes((D/"after.sha256").read_text())
    need(digest((D/"after.sha256").read_bytes())==
         "9a9524ffe3b8cde0ce81c856aed4d4d6f91013edfab1eaec2d5e98a6de3aa9fa","Candidate receipt")
    need(len(before)==3 and len(after)==6 and before.keys()<=after.keys(),"Source changes")
    need(all(prior["sources"].get(k)==before.get(k) for k in after),"Prior hashes")
    need({k:digest(text.encode()) for k,text in data["before"].items()}==before,"Original bytes")
    with tempfile.TemporaryDirectory() as folder:
        src=Path(folder)
        for k,text in data["before"].items():
            f=src/k
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(text.encode())
        sp.run(["patch","-p1","-F0","--batch","--forward","-s"],input=patch,check=True,cwd=src)
        got={str(f.relative_to(src)):digest(f.read_bytes()) for f in src.rglob("*") if f.is_file()}
        need(got==after,"Patch result")
    logs=data["logs"]
    need(logs["base"]==prior["tree"]+"\n" and logs["tree"]==TREE+"\n","Stage trees")
    prep=logs["prepare"]
    need(TREE+"\n"+PATCH in prep and "Ran 385 tests" in prep and "OK (skipped=4)" in prep and
         "Verified 346 private export files" in prep and prep.endswith("COFF source ready\n"),"Source tests")
    return prior["sources"] | after


def objects(logs):
    leaf=logs["leaf"].splitlines()
    need(len(leaf)==3 and leaf[-1]=="PASS Windows x64 ABI: 1152 cases, 351360 FP32 results plus surrounding guards",
         "ABI comparison")
    a,b=map(json.loads,leaf[:2])
    cross=logs["cross-check"].splitlines()
    c=json.loads(cross[0])
    def expected(rec):
        return dict(coff_sha256=rec["coff_sha256"],bytes=1945,text_sha256=TEXT,offsets=SYMBOLS,
                    metadata=["_fltused"],imports=[],text_relocations=0)
    need(a==expected(a) and b==a|dict(elf_sha256=ELF) and c==expected(c)|dict(elf_sha256=ELF),
         "Converted code")
    need(c["coff_sha256"]+"  /dev/shm/win94/OFF/kv512_external.obj" in logs["cmake-OFF"],"CMake object")
    flags=["baseline","-mavx512f","-mno-avx2","-mno-fma","-mno-f16c","-DLLMCPU_TEST_AVX2_ONLY"]
    need(logs["baseline"].splitlines()==[f"PASS {flag} {4 if i==0 else 0} external references"
                                         for i,flag in enumerate(flags)],"Compiler selection")
    need("ValueError: -mavx512f unexpectedly selected "+repr(sorted(SYMBOLS)) in logs["oldbaseline"],
         "Missing initial rejection")
    consumers={}
    for i,mode in enumerate(("OFF","ON")):
        graph,command,result=logs["consumer-"+mode].splitlines()
        need(graph==f"PASS generated build graph restricted {bool(i)} external {not i}","Ninja selection")
        args=shlex.split(command)
        need(("-DLLMCPU_KV512_EXTERNAL" in args)==(not i) and ("-DLLMCPU_TEST_AVX2_ONLY" in args)==bool(i) and
             "x86_64-windows-gnu" in args and "-mavx2" in args,"Windows consumer options")
        count=(80410,78503)[i]
        sha=result.split()[4]
        expected_syms=[] if i else sorted(SYMBOLS)
        need(re.fullmatch("[0-9a-f]{64}",sha) and result==cross[i+1]==
             f"PASS Windows x64 consumer {sha} {count} instructions, zero EVEX and vpdp, external symbols {expected_syms}",
             "Generated Windows consumer")
        consumers[mode]=dict(sha256=sha,instructions=count,external=expected_syms)
    return dict(standalone=b,cmake=c,consumers=consumers)


def guards(data,prior,sources):
    reference=json.loads(gzip.decompress((OLD/"native.json.gz").read_bytes()))["guard"]
    probe=(OLD/"guard.sh").read_bytes().replace(b"-Wl,--start-group",b"-Wl,-z,noexecstack -Wl,--start-group")
    transcript=data["logs"]["dispatch1"]
    need(transcript.count("PASS 20 isolated processes, 1650 worker chunks")==3 and ELF+" " in transcript,
         "Dispatch driver")
    out={}
    for i,mode in enumerate(MODES):
        guard=data["guards"][mode]
        refmode="restricted" if mode=="restricted" else "wide"
        need(set(guard)==set(reference[refmode]),"Control inventory")
        for k in parent.CASES:
            need(guard[k+".log"]==reference[refmode][k+".log"],mode+" "+k)
        need(hashes(guard["receipts.sha256"])=={k:digest(v.encode()) for k,v in guard.items()
                                                if k!="receipts.sha256"},"Control hashes")
        linked={Path(k).name:h for k,h in hashes(guard["linked.sha256"]).items()}
        for k,h in prior["checks"][refmode].items():
            if k.endswith(".a") and not k.endswith("-cpu.a"):
                need(linked[Path(k).name]==h,k)
        need(linked["partial.cpp"]==digest((OLD/"partial.cpp").read_bytes()) and
             linked["guard.sh"]==digest(probe) and linked["after.sha256"]==digest((D/"after.sha256").read_bytes())
             and linked["prefetch_attention.inc"]==sources["tests/prefetch_attention.inc"],"Guard sources")
        code=(0,268,0)[i]
        extern=sorted(SYMBOLS) if i==0 else []
        library=linked["libggml-cpu.a"]
        want=(f"EVEX {code} external {extern}\n{library} /dev/shm/win94/dispatch1/{mode}/llama/ggml/src/"
              f"libggml-cpu.a\nPASS {mode} archive {37-i}\n")
        need(want in transcript and ("Checking "+mode+"\n") in transcript,"Caller symbols")
        out[mode]=dict(cpu=library,guard=linked["partial"],evex=code,external=extern,processes=20,chunks=1650)
    return out


def links(text,checks):
    lines=text.splitlines()
    commands=[shlex.split(s) for s in lines if s.startswith("/usr/bin/c++")]
    need(len(commands)==4,"Four links required")
    for i,(name,sha) in enumerate(LINKS.items()):
        need("PASS "+name+" "+sha+f" {4 if name=='external' else 0} external entry points" in lines,name)
        cmd=commands[i]
        need(cmd[:4]==["/usr/bin/c++","-O3","-DNDEBUG","-o"] and
             cmd[4]==f"/dev/shm/win94/relink2/{name}/bin/llama-server","Link outputs")
        if i>=2:
            base="/dev/shm/llmcpu-long91/linux/llama/ggml/src/libggml-cpu.a"
            new=f"/dev/shm/win94/dispatch1/{name}/llama/ggml/src/libggml-cpu.a"
            need(checks[name]["cpu"]+" "+new in lines,"Unchecked library")
            opts=["-Wl,-z,noexecstack"] if name=="external" else []
            need(cmd[5:]==opts+[new if x==base else x for x in commands[1][5:]] and cmd.count(new)==1,
                 "Other link inputs changed")


def inspect(data,patch):
    prior=parent.verify()
    sources=inputs(data,patch,prior)
    obj=objects(data["logs"])
    checks=guards(data,prior,sources)
    links(data["logs"]["relink2"],checks)
    return dict(base=prior["tree"],tree=TREE,release=PATCH,servers=LINKS,objects=obj,controls=checks,
                sources_sha256=digest(ledger(sources)),receipts=digest(encode(data)))


def verify():
    need(sums()==(D/"SHA256SUMS").read_bytes(),"Archive checksums")
    info=inspect(json.loads(gzip.decompress((D/"native.json.gz").read_bytes())),
                 gzip.decompress((D/"release.patch.gz").read_bytes()))
    need((D/"build.json").read_bytes()==encode(info),"Build record")
    return info


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,help="Exact export with the patch applied")
    args=cli.parse_args()
    info=verify()
    if args.source:
        need(digest(ledger(parent.files(args.source)))==info["sources_sha256"],"Unexpected export")
    print("PASS six changed files, four equivalent Windows entry points, 60 processes, 4,950 chunks, four links")
