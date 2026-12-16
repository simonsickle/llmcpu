"""Verify Qwen3 4B server captures or append new check, fallback and timing reports."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys

import four
from four import need

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parent
HASHES="SHA256SUMS"
INDEX="captures.json"
TABLE="summary.md"
PINS="after.sha256"
FIXED=("four.py","test_four.py","collect.py","test_collect.py","README.md")
LABELS={"check":"tile96-mapped-check","avx2":"tile96-mapped-avx2-check","time":"tile96-mapped-time"}


def digest(data):
    return sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def names(key):
    return tuple("raw/"+LABELS[key]+"."+ext+".gz" for ext in ("json","log"))


def native():
    data=(NATIVE/"build.json").read_bytes()
    server=json.loads(data)["binary"]
    need(re.fullmatch("[0-9a-f]{64}",server),"Native Linux server digest")
    pins=(NATIVE/PINS).read_bytes()
    need(len(four.read_pins(NATIVE/PINS))==8,"Native source inventory")
    return dict(binary=server,build_sha256=digest(data),pins_sha256=digest(pins)),pins


def validate(p,serve,anchors,key,raw,console,server,proof):
    doc=p.read(raw)
    phase="time" if key=="time" else "check"
    four.verify(p,doc,server,phase,anchors,proof,key=="avx2")
    with redirect_stdout(StringIO()) as out:
        four.show(p,serve,doc,raw)
    need(console==out.getvalue().encode(),"Different original console for "+key)
    return doc


def summary(docs):
    out=["# Qwen3 4B interleaved KV traversal on three CPU workers","",
         "[Method](README.md) · [Build](../build.json) · [Capture identities](captures.json)","",
         "The score run includes ordinary attention. The four paired variants cross traversal order "
         "with software prefetch on the same mapped GGUF and server executable.","",
         "| Check | Requests per path | FP32 values per path | Pair markers | Hint markers | Four-query markers | Tile markers |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,label in (("check","Automatic"),("avx2","AVX2 control")):
        if key not in docs:
            continue
        doc=docs[key]
        counts=doc["summary"]
        logs=[doc["launches"][arm]["events"] for arm in four.ARMS]
        markers=[" / ".join(str(log.count(m)) for log in logs)
                 for m in ("llmcpu paired KV AVX-512",four.h.HINT,four.FOUR,four.INTERLEAVE)]
        out.append(f'| [{label}]({names(key)[0]}) | {counts["requests_per_arm"]} | '
                   f'{counts["compared_fp32"]:,} | '+" | ".join(markers)+" |")
    out.extend(["","Marker counts follow control / pair / hint / tile / both order. Each marker logs the first selection. "
                "The automatic check reproduced 34 score vectors per path from the "
                "[earlier plain 4B run](../../../raw/kvbench65-check-qwen3-4b.json.gz), including 32 independently "
                "checked singleton steps. The other vectors cover the two one-token branches.",""])
    if "time" in docs:
        out.extend([f"[Timed requests]({names('time')[0]}) · [Transcript]({names('time')[1]})","",
                    "Each interval covers 16 streamed singleton steps after the first token. The two time columns "
                    "give separate medians in milliseconds. Ratios divide A by B within a round. Above one favors B. "
                    "Each order split has four rounds. Combined divides the two total times.","",
                    "Pair versus Tile isolates interleaving with hints disabled. Hint versus Both compares "
                    "the same policies with prefetch enabled. Tile versus Both isolates prefetch for the new traversal.","",
                    "| Prompt IDs | A | B | A ms | B ms | Median ratio | B wins | A first | B first | Combined | Server ratio | Whole request ratio |",
                    "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        labels=dict(wide="Pair",hint="Hint",tile="Tile",both="Both")
        for length in (2049,3585):
            pairs=docs["time"]["summary"][str(length)]
            for a,b in four.PAIRS:
                measures=pairs[a+"_over_"+b]
                r=measures["decode"]
                out.append(f'| {length:,} | {labels[a]} | {labels[b]} | {r["base_ms"]:.2f} | '
                           f'{r["candidate_ms"]:.2f} | {r["median"]:.4f}× | {r["wins"]}/8 | '
                           f'{r["base_first"]:.4f}× | {r["candidate_first"]:.4f}× | {r["combined"]:.4f}× | '
                           f'{measures["server"]["median"]:.4f}× | {measures["overall"]["median"]:.4f}× |')
        out.append("")
    return "\n".join(out).encode()


def generate(info,pins,entries):
    need("check" in entries and set(entries)<=set(LABELS),"Supply the automatic check first")
    fixed={name:(HERE/name).read_bytes() for name in FIXED}
    fixed[PINS]=pins
    documents={}
    records={}
    proof=None
    with four.driver(four.read_pins(NATIVE/PINS)) as (p,serve,_,anchors):
        for key in LABELS:
            if key not in entries:
                continue
            payloads=entries[key]
            raw,log=map(gzip.decompress,payloads)
            doc=validate(p,serve,anchors,key,raw,log,info["binary"],proof if key=="time" else None)
            if key=="check":
                proof=raw
            records[key]=dict(files={path:dict(sha256=digest(body),bytes=len(body))
                              for path,body in zip(names(key),(raw,log),strict=True)},
                              proof_sha256=doc["proof_sha256"])
            documents[key]=doc
            fixed.update(zip(names(key),payloads,strict=True))
    changed={INDEX:canonical(dict(native=info,captures=records)),TABLE:summary(documents)}
    contents=fixed|changed
    changed[HASHES]="".join(f"{digest(body)}  {name}\n" for name,body in sorted(contents.items())).encode()
    return changed,documents


def previous(info,pins):
    need((HERE/PINS).read_bytes()==pins,"Changed native source inventory")
    files={p.relative_to(HERE).as_posix() for p in (HERE/"raw").iterdir()}
    entries={}
    for key in LABELS:
        items=names(key)
        if items[0] in files:
            entries[key]=tuple((HERE/path).read_bytes() for path in items)
    need(files=={name for key in entries for name in names(key)},"Unexpected or incomplete raw capture")
    expected,documents=generate(info,pins,entries)
    for name,body in expected.items():
        need((HERE/name).read_bytes()==body,"Changed archive "+name)
    return entries,documents


def ingest(entries,path):
    keys=[key for key,stem in LABELS.items() if path.name==stem+".json"]
    need(len(keys)==1,"Unknown capture name "+path.name)
    key=keys[0]
    need(not path.with_suffix(".rejected.json").exists(),"Unresolved rejection for "+key)
    data=(path.read_bytes(),path.with_suffix(".log").read_bytes())
    if key in entries:
        need(tuple(map(gzip.decompress,entries[key]))==data,"Cannot overwrite "+key)
    else:
        entries[key]=tuple(gzip.compress(raw,mtime=0) for raw in data)


def require(entries,complete,extra):
    wanted={"check",*extra}
    if complete:
        wanted.add("time")
    need(wanted<=entries.keys(),"Missing "+str(sorted(wanted-entries.keys())))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--initialize",action="store_true",help="Create a new archive from its first score check")
    parser.add_argument("--add",nargs="+",type=Path,help="Exact capture JSON paths with adjacent console logs")
    parser.add_argument("--server-sha",help="Also require this binary SHA-256 from the native record")
    parser.add_argument("--pins",type=Path,help="Also compare the exact eight-file native source list")
    parser.add_argument("--compare",type=Path,help="Match every archived capture against its original raw directory")
    parser.add_argument("--complete",action="store_true",help="Require automatic score and timing proofs")
    parser.add_argument("--require",choices=tuple(LABELS),action="append",default=[],help="Require a specific label")
    opts=parser.parse_args()
    info,pins=native()
    if opts.server_sha:
        need(opts.server_sha==info["binary"],"Wrong server SHA-256")
    if opts.pins:
        need(opts.pins.read_bytes()==pins,"Changed source manifest")
    if opts.initialize:
        need(opts.add and all(not (HERE/k).exists() and not (HERE/k).is_symlink()
                              for k in ("raw",PINS,INDEX,TABLE,HASHES)),"Require empty archive and --add")
        old={}
    else:
        old,_=previous(info,pins)
    entries=old.copy()
    for path in opts.add or []:
        ingest(entries,path)
    require(entries,opts.complete,opts.require)
    if opts.compare:
        for key in entries:
            ingest(entries,opts.compare/(LABELS[key]+".json"))
    if entries!=old:
        generated,_=generate(info,pins,entries)
        if opts.initialize:
            (HERE/"raw").mkdir()
            with (HERE/PINS).open("xb") as out:
                out.write(pins)
        for key in entries.keys()-old.keys():
            for path,data in zip(names(key),entries[key],strict=True):
                with (HERE/path).open("xb") as out:
                    out.write(data)
        for path,data in generated.items():
            (HERE/path).write_bytes(data)
    verified,docs=previous(info,pins)
    need(verified==entries,"Archive comparison")
    print("PASS",sorted(docs),info["binary"])


if __name__=="__main__":
    main()
