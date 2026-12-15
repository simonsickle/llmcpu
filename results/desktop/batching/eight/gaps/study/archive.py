"""Verify score and clock evidence against each exact native build and its own controller."""
import argparse
import gzip
import json
from pathlib import Path
import re

import cases as c
from cases import HERE,need
import clockcheck as ck
import render
import verify as v

# Both rows builds call their native trace "rows". Distinguish them by
# the entire source and binary receipt, even when the output is identical.
PINS={
    "strides62":"c57ff7677136c3be6bb17e892475f27139d2fe53025e43329444b0d151c01c7d",
    "gaprows62":"e7a3489063e21747607895bec1c98ce4c58ecbe25edaa1260d5e8609d3b822da",
    "gapsafe62":"04722ef1518bced994c1eb2c4d5a4af7e3e862c2e848a9960cbc1fbbb5059fd7",
}
TOOLS={
    "cases.py":"0fa4dcb9ed363075cb5fbbb6af1e82166bcb153db23e6e160341b44950df27b9",
    "verify.py":"87dae59229a557c201b816ee1db4b08b1d118f3ba32aa569dad43d903458b0dd",
    "run.py":"d7657dc40f761fd35bd8e772935a93d75b6b8cd09b4e59b4cb57cbbd81e2eba4",
    "clockcheck.py":"e4ffc25220cd4c7bc526927aa5401ddcffd185cec1a3f16c7a8bb4419e326f10",
    "timing.py":"d01e07fcaa87f822574172532c482c44b0dc542b1d2dc872ddfbdbe77418e40e",
}
FILES=(*TOOLS,"archive.py","render.py","README.md","test_gap.py","test_clock.py","test_injection.py","test_archive.py")
PREFIX={"qwen3-0.6b":"q3","granite-moe":"granite"}
KEYS=("base","tree","binary","release","before","after","sources")


def read(path):
    need(path.is_file() and not path.is_symlink(),"Expected a regular file "+str(path))
    return path.read_bytes()


def canonical(doc):
    return (json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def native(root):
    builds={}
    for name,pin in PINS.items():
        raw=v.read(read(root/name/"build.json"))
        info={k:raw[k] for k in KEYS}
        need(raw["tag"]==name and c.sha(canonical(info)[:-1])==pin,"Changed build receipt "+name)
        need(c.sha(gzip.decompress(read(root/name/"release.patch.gz")))==raw["release"],"Changed release patch")
        builds[raw["binary"]]=dict(tag=name,**info)
    need(len(builds)==3,"Reused executable identity")
    return builds


def validate_label(label):
    need(type(label) is str and re.fullmatch(r"gap62-[a-z0-9-]{3,90}",label),"Invalid capture label")


def label_for(tag,m):
    alias=PREFIX[m["alias"]]
    suffix="-v3" if tag=="gapsafe62" else ""
    return f'gap62-{m["variant"]}-{alias}-{m["profile"]}'+suffix+("-avx2" if m["avx2"] else "")


def source_info(builds,label,m):
    validate_label(label)
    b=builds[m["server_sha256"]]
    tag=b["tag"]
    need(m["variant"]==("stride" if tag=="strides62" else "rows") and m["source"]==b["sources"],
         "Mixed native or launcher versions")
    return dict(tag=tag,model=m["alias"],avx2=m["avx2"])


def proof(label,raw,log,builds):
    doc=v.read(raw)
    need(set(doc)=={"meta","launches","tokenization","result"},"Incomplete proof")
    m=doc["meta"]
    index=source_info(builds,label,m)
    need(label==label_for(index["tag"],m),"Filename conflicts with the build or model")
    result=v.evaluate(doc)
    v.equal(result,doc["result"],"Score comparison changed")
    lines=[]
    for launch in doc["launches"]:
        arm=launch["arm"]
        for phase,tasks in c.waves(m["profile"]).items():
            lines.append(f"{arm} {phase} prompts {sum(t[2] for t in tasks)} outputs {sum(t[3] for t in tasks)}")
        lines.append(f"{arm} validated "+json.dumps(result["stats"][arm],sort_keys=True))
    verdict="PASS" if result["passed"] else "REJECT"
    lines.append(f"{verdict} {label}.json {c.sha(raw)} "+json.dumps(result,sort_keys=True))
    need(("\n".join(lines)+"\n").encode()==log,"Changed console transcript")
    stats=result["stats"]
    g=stats["gaps"]
    reference=doc["launches"][0]
    fingerprint=c.digest([reference["rows"],reference["trace"]])
    index.update(kind=m["profile"],verdict=verdict,solo_digest=fingerprint,
                 fp32=g["fp32"],tokens=g["rows"],max_position=g["max_position"],
                 calls=[stats[k]["calls"] for k in c.ARMS],gap_widths=g["gap_widths"],
                 masks=g["masks"],refill=g["live_replacement"],coverage=result["coverage"],
                 differences=result["differences"])
    return index,doc


def timed(label,raw,log,builds,linked):
    doc=v.read(raw)
    m=doc["meta"]["profile"]
    index=source_info(builds,label,m)
    ref=label_for(index["tag"],m)
    need(label==ref.replace("-full",f'-time{doc["meta"]["pairs"]}') and index["tag"]!="gaprows62",
         "Wrong clock label, variant or pair count")
    digest,score=linked(ref)
    need(score["result"]["passed"] and score["meta"]["profile"]=="full","Rejected or incomplete score gate")
    v.equal(m,score["meta"],"Timing belongs to a different proof")
    rows={r["case"]:r for r in score["launches"][0]["rows"]}
    checked=ck.verify(doc,digest,m,rows)
    lines=[]
    for e in doc["launches"]:
        clocks=" ".join(f'{name} {p["wall_ns"]}ns/{p["calls"]}' for name,p in e["phases"].items())
        lines.append(f'{e["pair"]} {e["arm"]} {clocks}')
    lines.append(f"Verified {label}.json {c.sha(raw)} "+json.dumps(ck.brief(checked),sort_keys=True))
    need(("\n".join(lines)+"\n").encode()==log,"Timing transcript changed")
    index.update(kind="timing",pairs=doc["meta"]["pairs"],proof=ref,proof_sha256=digest,
                 eight=checked["eight_row_launches"],
                 intervals={name:{metric:work[metric] for metric in ("requests","tokens","wall_s","calls",
                            "first_ms","finish_ms","p95_first_ms","p95_finish_ms")}
                            for name,work in checked["workloads"].items()})
    return index


def contents(label):
    validate_label(label)
    return tuple(gzip.decompress(read(HERE/"raw"/(label+ext))) for ext in (".json.gz",".log.gz"))


def records(labels,builds,loader):
    verified={}
    def linked(key):
        if key not in verified:
            raw,log=loader(key)
            _,score=proof(key,raw,log,builds)
            verified[key]=(c.sha(raw),score)
        return verified[key]
    result={}
    for label in labels:
        raw,log=loader(label)
        doc=v.read(raw)
        need(raw==(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode(),"Changed report bytes")
        if doc["meta"]["format"]=="gap62-1":
            r,score=proof(label,raw,log,builds)
            verified[label]=(c.sha(raw),score)
        else:
            r=timed(label,raw,log,builds,linked)
        result[label]=dict(r,sha256=c.sha(raw),log_sha256=c.sha(log))
    return result


def coverage(index,complete):
    observed=set()
    clocks=set()
    for key,entry in index.items():
        validate_label(key)
        if entry["kind"]=="timing":
            ref=index[entry["proof"]]
            need(ref["sha256"]==entry["proof_sha256"] and ref["verdict"]=="PASS","Unlinked timing")
            clocks.add((entry["tag"],entry["model"],entry["avx2"]))
        else:
            observed.add((entry["tag"],entry["model"],entry["kind"],entry["avx2"]))
    if complete:
        want={(tag,model,p,False) for tag in PINS for model in PREFIX for p in c.SETS}
        want.update(("gapsafe62",model,"full",True) for model in PREFIX)
        need(want<=observed,"Missing score comparisons")
        need({(tag,model,False) for model in PREFIX for tag in ("gapsafe62","strides62")}<=clocks,
             "Missing paired clocks")


def generate(index):
    docs={"summary.md":render.table(index),"captures.json":canonical(index)}
    data={**docs,**{name:read(HERE/name) for name in FILES}}
    folder=HERE/"raw"
    need(folder.is_dir() and not folder.is_symlink(),"Missing captures folder")
    expected={key+ext for key in index for ext in (".json.gz",".log.gz")}
    need({p.name for p in folder.iterdir()}==expected,"Unexpected or missing raw stream")
    for name in expected:
        data["raw/"+name]=read(folder/name)
    docs["SHA256SUMS"]="".join(f'{c.sha(blob)}  {k}\n' for k,blob in sorted(data.items())).encode()
    return docs


def hashes(index):
    for name,data in generate(index).items():
        need(read(HERE/name)==data,"Changed "+name)


def add(index,paths,builds,complete):
    incoming={}
    for path in paths:
        key=path.stem
        validate_label(key)
        need(path.suffix==".json" and key not in incoming,"Expected unique JSON reports")
        pending=read(path),read(path.with_suffix(".log"))
        if key in index:
            need(contents(key)==pending,"Different original "+key)
        else:
            incoming[key]=pending
    checked=records(incoming,builds,lambda key:incoming[key] if key in incoming else contents(key))
    new={**index,**checked}
    need(new,"Empty archive")
    coverage(new,complete)
    folder=HERE/"raw"
    folder.mkdir(exist_ok=True)
    need(not folder.is_symlink(),"Unexpected archive folder")
    for key,payload in incoming.items():
        for ext,body in zip((".json.gz",".log.gz"),payload):
            raw=gzip.compress(body,compresslevel=4,mtime=0)
            need(gzip.decompress(raw)==body,"Lossy import")
            with (folder/(key+ext)).open("xb") as f: f.write(raw)
    for name,body in generate(new).items():
        need(not (HERE/name).is_symlink(),name)
        (HERE/name).write_bytes(body)
    return new


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--native",default=HERE.parent,type=Path,help="Parent directory with native patch receipts")
    p.add_argument("--complete",action="store_true")
    g=p.add_mutually_exclusive_group()
    g.add_argument("--add",nargs="+",type=Path,help="Import original JSON and adjacent console logs")
    g.add_argument("--only",nargs="+",help="Recheck selected records and linked proofs")
    args=p.parse_args()
    for k,h in TOOLS.items(): need(c.sha(read(HERE/k))==h,"Changed driver "+k)
    builds=native(args.native)
    index={}
    if (HERE/"captures.json").exists():
        index=v.read(read(HERE/"captures.json"))
        hashes(index)
    if args.add:
        index=add(index,args.add,builds,args.complete)
        hashes(index)
    else:
        need(index,"No captures")
        coverage(index,args.complete)
        labels=args.only or sorted(index)
        checked=records(labels,builds,contents)
        v.equal(checked,{k:index[k] for k in labels},"Capture summary differs")
    print("Verified",len(index),"indexed captures",len(args.only or args.add or index),"selected")


if __name__=="__main__":
    main()
