"""Verify the native Granite guard and both its active and disabled transcripts offline."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
MANIFEST_SHA="cf8dc362d29c50698f6aa83fe47af219836efbafd2daa113a7fbd11fb61ee160"
CANDIDATE=HERE.parent/"candidate.patch.gz"
SOURCE=("granite_rows.inc","dispatch.cpp","rows.h","routes.hpp")
PROGRAM=("build.sh","guard.cpp","check.sh")
LIBRARIES=("libggml-cpu.a","libggml.a","libggml-base.a")
FILES=("inputs.sha256","guard.sha256","active.log","guard.log")
FLAGS=("STOCK=1","AVX512=0","AVX512=256","VNNI=0","NO_PAIRS=1",
       "DIRECT_Q4=1","DIRECT_RAW=1","GRANITE_ROWS=0","GRANITE_ROWS=01",
       "GRANITE_ROWS=1x","GRANITE_ROWS=")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def read_manifest():
    raw=(HERE/"manifest.json").read_bytes()
    need(digest(raw)==MANIFEST_SHA,"Changed manifest")
    return json.loads(raw)


def inputs(manifest,patch=CANDIDATE,source=None):
    body=gzip.decompress(patch.read_bytes())
    need(digest(body)==manifest["patch_sha256"],"Unexpected candidate patch")
    touched=re.findall(r"^diff --git a/(\S+) b/(\S+)$",body.decode(),re.M)
    expected=["src/desktop/dispatch.cpp","src/desktop/granite_rows.inc"]
    need(touched==[(f,f) for f in expected],"Wrong source changes")
    addition=body.split(b"+++ b/src/desktop/granite_rows.inc\n",1)[1].splitlines(keepends=True)
    need(addition[0].startswith(b"@@ -0,0 ") and all(x.startswith(b"+") for x in addition[1:]),
         "Unexpected candidate include")
    need(digest(b"".join(x[1:] for x in addition[1:]))==manifest["inputs"][SOURCE[0]],"Changed include")
    for name in PROGRAM:
        need(digest((HERE/name).read_bytes())==manifest["inputs"][name],"Changed guard "+name)
    if source is not None:
        for name in SOURCE:
            need(digest((source/"src/desktop"/name).read_bytes())==manifest["inputs"][name],
                 "Source mismatch "+name)


def load(manifest):
    folder=HERE/"raw"
    need({f.name for f in folder.iterdir()}=={n+".gz" for n in FILES},"Archived file set")
    data={}
    for name in FILES:
        encoded=(folder/(name+".gz")).read_bytes()
        row=manifest["files"][name]
        need(digest(encoded)==row["gzip_sha256"],"Changed gzip "+name)
        raw=gzip.decompress(encoded)
        need(len(raw)==row["bytes"] and digest(raw)==row["sha256"],"Changed raw "+name)
        data[name]=raw
    return data


def evidence(data,names):
    lines=data.decode().splitlines()
    need(len(lines)==len(names),"Incorrect fingerprint count")
    result={}
    for line,name in zip(lines,names,strict=True):
        m=re.fullmatch(r"([0-9a-f]{64})  (.+)",line)
        need(m and Path(m[2]).name==name,"Build input order or name")
        result[name]=(m[1],m[2])
    return result


def verdict(active):
    shapes=8
    routes=6 if active else 0
    ranks=8
    workers=3
    rows=ranks*routes*(3*512+5*1024)
    cases=routes*shapes
    # Each shape has 26 invalid ID lists, 35 other metadata / context
    # cases, and 17 bad worker invocations. Six raw shapes test extra too.
    negative=shapes*((26+35)*workers+17)+6*workers if active else shapes*workers
    return (f"PASS Granite enabled={int(active)} shapes={shapes} cases={cases} scores={rows} "
            f"pieces={cases*10} positive_workers={cases*2*workers} declined_workers={negative} "
            f"hints={2*cases}")


def verify(data,manifest,fresh=None):
    need(set(data)==set(FILES),"Incomplete transcript")
    linked=evidence(data["inputs.sha256"],SOURCE+PROGRAM+LIBRARIES)
    binary,path=evidence(data["guard.sha256"],("guard",))["guard"]
    for name in SOURCE+PROGRAM:
        need(linked[name][0]==manifest["inputs"][name],"Input fingerprint "+name)
    if fresh is None:
        need(binary==manifest["executable"],"Changed guard executable")
        need({k:v[0] for k,v in linked.items()}==manifest["inputs"],"Archived library fingerprints")
    else:
        with (fresh/"guard").open("rb") as stream:
            need(digest(stream.read())==binary,"New executable fingerprint")
    active=data["active.log"].decode().splitlines()
    need(active and active[-1]==verdict(True) and sum(l.startswith("PASS ") for l in active)==1,
         "Active totals")
    markers=["llmcpu Granite "+name+" rows AVX-512 VNNI" for name in ("Q4_K","Q6_K","Q4_Kx8")]
    need([l for l in active if l.startswith("llmcpu Granite ")]==markers,"Kernel coverage or order")
    for name in ("gate","down"):
        event="repack: repack tensor blk.0.ffn_"+name+"_exps.weight with q4_K_8x8"
        need(event in active,"Missing real repack "+name)
    expected=[p+": OK" for _,p in linked.values()]+[path+": OK"]+active
    for key in FLAGS:
        expected.extend(("LLMCPU_"+key,verdict(False)))
    # The original script runs two final controls without printing labels.
    expected.extend([verdict(False),verdict(False),path+": OK"])
    need(data["guard.log"]==("\n".join(expected)+"\n").encode(),"Control or transcript mismatch")
    return (len(FLAGS)+2)*8*3


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,help="Check patched files in a separate checkout")
    p.add_argument("--fresh",type=Path,help="Also check the binary and transcripts from a new guard run")
    p.add_argument("--patch",type=Path,default=CANDIDATE)
    a=p.parse_args()
    manifest=read_manifest()
    inputs(manifest,a.patch,a.source)
    disabled=verify(load(manifest),manifest)
    if a.fresh:
        verify({n:(a.fresh/n).read_bytes() for n in FILES},manifest,a.fresh)
        print("Verified new guard and controls")
    print(verdict(True))
    print(f"{len(FLAGS)+2} disabled launches, {disabled} additional worker declines")


if __name__=="__main__":
    main()
