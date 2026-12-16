"""Audit the paired traversal experiment, including inactive controls and previous logs."""
import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import re
import shlex

D=Path(__file__).resolve().parent
ROOT=next(x for x in D.parents if (x/"results/desktop/kv-wide/four/build.json").exists())
P=ROOT/"results/desktop/kv-wide/four"
spec=importlib.util.spec_from_file_location("four95",P/"check.py")
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
from archive import need, digest, encode, files, hashes, ledger, patched

TREE="973d4ae6957328767bbb51100508c7d6ad5004a1ceb7a2eb773691aee961fd37"
PATCH="bbf1ac641e51195d60f59d824c6a266dc98ad3d8e96d08b8daa1493b4512699b"
FILE="src/desktop/grouped_attention.inc"
NAMES=("README.md check.py pack.py before.sha256 after.sha256 guard.sh release.patch.gz native.json.gz build.json").split()
CASES=("baseline tiled hinted other layout-0 layout-1 layout-2 layout-3 invalid-hint earlier extended "
       "interleave-0 interleave-01 interleave-true alone KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1").split()
MARK="llmcpu paired KV interleaved AVX-512"


def sums():
    return ledger({k:digest((D/k).read_bytes()) for k in NAMES})


def verify_guard(group,mode):
    seal=hashes(group["receipts.sha256"])
    need(set(seal)=={"linked.sha256",*(name+".log" for name in CASES)},"Case inventory")
    need(seal=={k:digest(v.encode()) for k,v in group.items() if k!="receipts.sha256"},"Guard checksum")
    active=mode!="restricted"
    n=hits=interleaved=0
    for i,k in enumerate(CASES):
        rows=group[k+".log"].splitlines()
        paired=active and i<14 and i!=3
        hints=paired and i in (0,2,4,9,10,11,12,13)
        tiled=paired and i in (1,2,4,5,6,7,8)
        expected=["llmcpu paired KV AVX-512"] if paired else []
        if hints:expected.append("llmcpu paired KV prefetch AVX-512")
        if paired and i not in (9,10):expected.append(parent.FOUR)
        if paired and i==10:expected.append("llmcpu paired KV long AVX-512")
        if tiled:expected.append(MARK)
        need([r for r in rows if r.startswith(("llmcpu paired KV","llmcpu grouped KV"))]==expected,
             f"{mode} {k} trace")
        if i==3:
            expected=[f"{s} KV layout 0 matched all 15 chunks, 0 used AVX-512." for s in ("32/4","32/16","64/8")]
            need(rows[-3:]==expected,"Other shapes")
            n+=45
            continue
        if i in (1,2): name,chunks,selected="Four-query KV",300,24
        elif i==9: name,chunks,selected="Paired KV",180,50
        elif i==10: name,chunks,selected="Long KV",270,100
        else: name,chunks,selected=f"32/8 KV layout {i-4 if 4<=i<=7 else 0}",15,3
        need(rows[-1]==f"{name} matched all {chunks} chunks, {selected*paired} used AVX-512.",k)
        n+=chunks
        hits+=selected*paired
        interleaved+=selected*tiled
    need((n,hits,interleaved)==(1350,225*active,63*active),"Coverage")
    return dict(processes=22,chunks=n,paired=hits,interleaved=interleaved)


def inspect(raw,patch):
    before=hashes((D/"before.sha256").read_text())
    after=hashes((D/"after.sha256").read_text())
    prev=parent.verify()
    need((D/"before.sha256").read_bytes()==(P/"after.sha256").read_bytes(),"Earlier receipt")
    need(before.keys()==after.keys() and [k for k in before if before[k]!=after[k]]==[FILE],"Changed scope")
    need(digest(patch)==PATCH and digest(raw["original"].encode())==before[FILE],"Patch")
    need(patched({FILE:raw["original"]},patch)=={FILE:after[FILE]},"Patch result")
    need(raw["tree"]==TREE and raw["base"]==prev["tree"],"Git trees")
    earlier=json.loads(gzip.decompress((P/"native.json.gz").read_bytes()))
    coverage={}
    for mode in parent.MODES:
        groups=raw["guards"][mode]
        verified=verify_guard(groups["test"],mode)
        libs={}
        for name in ("test","base","check"):
            group=groups[name]
            previous="checks" if name=="check" else name
            if name!="test":
                ref=earlier[previous][mode]
                need(set(group)==set(ref),"Earlier control list")
                for k in ref:
                    if k.endswith(".log"):need(group[k]==ref[k],"Regression "+k)
                need(hashes(group["receipts.sha256"])=={k:digest(v.encode()) for k,v in group.items()
                                                   if k!="receipts.sha256"},"Receipt hashes")
            linked=hashes(group["linked.sha256"])
            libs[name]={k:h for k,h in linked.items() if k.endswith(".a")}
            if name=="test":
                need(digest((D/"guard.sh").read_bytes()) in linked.values() and
                     after[FILE] in linked.values(),"Probe inputs")
        need(libs["test"]==libs["base"]==libs["check"] and len(libs["test"])==3,"Libraries differ")
        path,=[p for p in libs["test"] if p.endswith("/libggml-cpu.a")]
        digest_cpu=libs["test"][path]
        entry=f"{digest_cpu} {path}"
        need(entry in raw["build"] and (mode=="restricted" or entry in raw["link"]),"Operator identity")
        coverage[mode]=verified|dict(cpu=digest_cpu,regression_chunks=2490)
    args=[shlex.split(line) for line in raw["link"].splitlines() if line.startswith("/usr/bin/c++ ")]
    identities={name:h for name,h in re.findall(r"^PASS (\w+) ([0-9a-f]{64}) \d external entry points$",
                                               raw["link"],re.M)}
    need(len(args)==4 and identities["original"]==prev["servers"]["original"] and
         identities["prior"]==prev["servers"]["prior"],"Control relinks")
    for name,index in [("external",2),("normal",3)]:
        original="/dev/shm/llmcpu-long91/linux/llama/ggml/src/libggml-cpu.a"
        candidate=f"/dev/shm/tile96/lib/{name}/llama/ggml/src/libggml-cpu.a"
        extra=["-Wl,-z,noexecstack"] if name=="external" else []
        need(args[index].count(candidate)==1 and
             args[index][5:]==extra+[candidate if path==original else path for path in args[1][5:]],
             "Link command")
    need("PASS original 58 normal logs and linked input digests" in raw["build"],"Root-relative inputs")
    need(raw["server"]==identities["normal"] and "PASS 174 isolated processes, 11520 chunks" in raw["build"],
         "Incomplete suite")
    return dict(base=prev["tree"],tree=TREE,binary=identities["normal"],servers=identities,release=PATCH,
                checks=coverage,prior_sources=prev["sources_sha256"],receipts=digest(encode(raw)))


def source(src,info):
    current=files(src)
    expected=hashes((D/"after.sha256").read_text())
    need(all(current[k]==v for k,v in expected.items()),"Unexpected files")
    current.update(hashes((D/"before.sha256").read_text()))
    need(digest(ledger(current))==info["prior_sources"],"Source changes outside the operator")


def verify():
    need(sums()==(D/"SHA256SUMS").read_bytes(),"File identity")
    result=inspect(json.loads(gzip.decompress((D/"native.json.gz").read_bytes())),
                   gzip.decompress((D/"release.patch.gz").read_bytes()))
    need(encode(result)==(D/"build.json").read_bytes(),"Incorrect manifest")
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path)
    args=cli.parse_args()
    info=verify()
    if args.source:source(args.source,info)
    print("PASS interleaved traversal, 174 isolated processes, 11,520 worker chunks",info["binary"])
