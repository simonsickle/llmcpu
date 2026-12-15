"""Archive each eight-slot launch with its original stdout and score proof."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from guard import (BASE_FILES, HERE, MODELS, PILOT, PILOT_FILES, SLOTS, digest, require,
                   source_files, validate)

ALIASES={"q3":"qwen3-0.6b","granite":"granite-moe"}
SCORES=("queue","widths","natural","queueavx2","widthsavx2")
TIMES=("time3","time6")
CASES=(*SCORES,"cli",*TIMES)
BASE="16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517"
PIN="88405c1afe4557e6e90e078650d94d61a3a568aa"
RAW=HERE/"raw"
INDEX=HERE/"captures.json"
BUILD=HERE/"build.json"
BUILD_SHA="b3761c10d12388f3c2dc286ac6bdb9c476e740c13420b65dc556317add709092"
CODE=("study.py","guard.py","test_study.py")


def name(key,tag):
    require(key in CASES and tag in ALIASES,"Unknown evidence name")
    return f"eight60-{key}-{tag}"


def split(stem):
    match=re.fullmatch(r"eight60-([a-z0-9]+)-(granite|q3)",stem)
    require(match and match[1] in CASES,"Unrecognized report "+stem)
    return match[1],match[2]


def proof_id(stem):
    key,tag=split(stem)
    return name("queue",tag) if key in TIMES else None


def command(stem):
    key,tag=split(stem)
    args=[ALIASES[tag],"--scenario","queue" if key in TIMES else key.removesuffix("avx2")]
    if key in TIMES:
        args+=["--proof",proof_id(stem)+".json","--rounds",key[-1]]
    elif key in SCORES:
        args+=["--scores"]
        if key.endswith("avx2"):
            args+=["--avx2"]
    return args


def compressed(data):
    return gzip.compress(data,compresslevel=9,mtime=0)


def receipt(data,packed):
    return dict(bytes=len(data),sha256=digest(data),gzip_sha256=digest(packed))


def expand(path,record):
    packed=path.read_bytes()
    require(digest(packed)==record["gzip_sha256"],"Changed compressed input "+path.name)
    raw=gzip.decompress(packed)
    require(receipt(raw,packed)==record,"Changed data "+path.name)
    return raw


def read_build():
    raw=BUILD.read_bytes()
    require(digest(raw)==BUILD_SHA,"Build manifest changed")
    info=json.loads(raw)
    require(info["base"]==BASE and info["upstream"]==PIN,"Build revision")
    for path,h in info["harness"].items():
        require(path in CODE and digest((HERE/path).read_bytes())==h,"Changed runtime checker "+path)
    require(set(info["harness"])==set(CODE),"Missing checker files")
    require({k:digest((PILOT/k).read_bytes()) for k in PILOT_FILES}==PILOT_FILES,"Changed pilot helpers")
    patch=expand(HERE/"candidate.patch.gz",info["patch"])
    touched=re.findall(r"^diff --git a/(\S+) b/(\S+)$",patch.decode(),re.M)
    require(touched==[(s,s) for s in sorted(info["after"])],"Changed candidate file set")
    for key,h in BASE_FILES.items():
        require(info["source"][key]==h,"Changed tested sources")
        if key in info["after"]:
            require(info["after"][key]==h,"Changed postimage")
    require({p.name for p in (HERE/"build").iterdir()}=={p+".gz" for p in info["logs"]},"Build logs")
    for filename,rec in info["logs"].items():
        raw=expand(HERE/"build"/(filename+".gz"),rec)
        if filename=="binaries.sha256":
            require(raw.decode().split()==[info["server_sha256"],"build/eight60/llama-server"],"Executable")
        elif filename=="guard.log":
            require({"pool8","llmcpu independent eight rows"}<=set(raw.decode().splitlines()),"Server markers")
        elif filename=="version.log":
            require("13171" in raw.decode() and PIN[:9] in raw.decode(),"Build provenance")
        elif filename=="window.log":
            require(raw.strip()==b"window checks passed","Window guard")
        elif filename=="python.log":
            require(b"Ran 353 tests in " in raw and raw.strip().endswith(b"OK (skipped=4)"),"Offline tests")
    return info


def check_tree(info,folder,stage):
    for path,h in info[stage].items():
        p=folder/path
        if h is None:
            require(not p.exists(),"New file already present "+path)
        else:
            require(digest(p.read_bytes())==h,"Changed "+stage+" file "+path)
    if stage=="after":
        require(source_files(folder)==info["source"],"Release helper hashes")


def replay(doc):
    lines=[]
    if doc["kind"]=="cli":
        lines.extend(f"CLI {r['arm']} {r['output_sha256']}" for r in doc["commands"])
    else:
        for j,group in enumerate(doc["rounds"],1):
            for arm,r in group.items():
                if doc["kind"]=="scores":
                    detail=f"trace widths {r['widths']} live {r['active_refills']}"
                else:
                    detail=f"wall {r['wall_s']:.6f} s live {r['refills']}"
                lines.append(f"round {j} {arm} outputs {r['output_ids']} calls {r['calls']} "
                             f"eight {int(r['eight_graph'])} {detail}")
    lines.append(json.dumps(doc["summary"],allow_nan=False,sort_keys=True))
    return ("\n".join(lines)+"\n").encode()


def verify(stem,raw,log,proof,build):
    key,tag=split(stem)
    doc=json.loads(raw)
    require(doc["model"]==ALIASES[tag] and doc["source"]==build["source"] and
            doc["server_sha256"]==build["server_sha256"],"Source or executable mismatch "+stem)
    expected_kind="time" if key in TIMES else "cli" if key=="cli" else "scores"
    require(doc["kind"]==expected_kind and doc["scenario"]==("queue" if key in TIMES else key.removesuffix("avx2"))
            and doc["avx2"]==key.endswith("avx2"),"Wrong report category")
    if key in TIMES:
        require(len(doc["rounds"])==int(key[-1]),"Wrong timing rotation count")
    validate(doc,proof)
    require(log==replay(doc),"Console transcript mismatch "+stem)
    # Compare every warm and reset probe as well as all scheduled requests.
    if doc["kind"]!="cli":
        for g in doc["rounds"]:
            for arm,r in g.items():
                require(type(r["ordered"]) is bool and r["ordered"]==(arm!="solo"),"Order marker")
                previous=[-1]*SLOTS[arm]
                for row in r["rows"]:
                    position=r["submitted"].index(row["case"])
                    slot=row["slot"]
                    require(position>previous[slot],"Reversed work order in one client")
                    previous[slot]=position
                require(all(type(t) is int and 0<=t<MODELS[doc["model"]][0] for t in r["delivered"]),
                        "Invalid delivered token")
                if doc["kind"]=="scores":
                    require(all(type(v) is int and v>0 for v in r["widths"].values()),"Invalid width count")
                for row in r["warm"]+r["rows"]+r["reset"]:
                    if row["case"]=="probe":
                        require(row["stop"]=="limit","Unexpected probe termination")
    else:
        require(all(type(r["slots"]) is int for r in doc["commands"]),"Invalid CLI slots")
    return doc


def read_record(stem,entry):
    require(entry["replay"]==command(stem) and entry["proof"]==proof_id(stem),"Incorrect replay command")
    return tuple(expand(RAW/f"{stem}.{suffix}.gz",entry[suffix]) for suffix in ("json","log"))


def collect(index,build,tags,complete,scores):
    for stem in index:
        split(stem)
    expected={f"{stem}.{suffix}.gz" for stem in index for suffix in ("json","log")}
    require(expected=={p.name for p in RAW.iterdir()},"Unknown or missing raw files")
    results={}
    for tag in tags:
        for key in CASES:
            stem=name(key,tag)
            if stem not in index:
                if ((complete or scores) and key in SCORES) or (complete and (
                     key=="cli" or (key=="time6" and name("time3",tag) not in index))):
                    raise ValueError("Missing "+stem)
                continue
            raw,log=read_record(stem,index[stem])
            proof=read_record(proof_id(stem),index[proof_id(stem)])[0] if key in TIMES else None
            results[stem]=verify(stem,raw,log,proof,build)
    return results


def add(index,build,paths):
    for f in paths:
        stem=f.stem
        require(f.suffix==".json" and stem not in index,"Reports are immutable, choose a fresh capture")
        source=proof_id(stem)
        proof=read_record(source,index[source])[0] if source else None
        raw=f.read_bytes()
        log=f.with_suffix(".log").read_bytes()
        verify(stem,raw,log,proof,build)
        row=dict(proof=source,replay=command(stem))
        for suffix,content in (("json",raw),("log",log)):
            packed=compressed(content)
            with (RAW/f"{stem}.{suffix}.gz").open("xb") as out:
                out.write(packed)
            row[suffix]=receipt(content,packed)
        index[stem]=row
        INDEX.write_text(json.dumps(index,indent=2,sort_keys=True)+"\n")
        print("Added",stem,flush=True)


def seal():
    # Independent follow-ups in subdirectories have their own checksums.
    paths=[p for directory in (HERE,RAW,HERE/"build") for p in directory.iterdir()
           if p.is_file() and p.name!="SHA256SUMS"]
    body="".join(digest(p.read_bytes())+"  "+str(p.relative_to(HERE))+"\n" for p in sorted(paths))
    (HERE/"SHA256SUMS").write_text(body)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--add",type=Path,nargs="+")
    p.add_argument("--base",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--model",choices=ALIASES)
    p.add_argument("--complete",action="store_true")
    p.add_argument("--scores",action="store_true",help="Require all ten score captures")
    p.add_argument("--table",action="store_true")
    p.add_argument("--seal",action="store_true",help="Refresh checksums after full validation")
    a=p.parse_args()
    require(not (a.seal and (a.add or a.model)),"Seal only after all reports are present")
    build=read_build()
    if a.base:
        check_tree(build,a.base,"before")
    if a.source:
        check_tree(build,a.source,"after")
    idx=json.loads(INDEX.read_bytes()) if INDEX.is_file() else {}
    if a.add:
        add(idx,build,a.add)
        return
    results=collect(idx,build,[a.model] if a.model else ALIASES,a.complete,a.scores)
    if not a.model:
        from table import report
        text=report(results)
        if a.table:
            (HERE/"summary.md").write_text(text)
        else:
            require((HERE/"summary.md").read_text()==text,"Changed summary")
        if a.seal:
            seal()
    print("Validated",len(results),"reports",dict(Counter(d["kind"] for d in results.values())))


if __name__=="__main__":
    main()
