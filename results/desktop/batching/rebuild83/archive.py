"""Append and independently replay launch proofs. Offline checks require only Python 3.11+."""
from argparse import ArgumentParser
from functools import lru_cache
from gzip import decompress
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys

import provenance as p
from provenance import HERE,DRIVER,DRIVERS,SERVER,PINS,c,verify,eq,need,read,sha,encode,put,zipped

RAW=HERE/"raw"
INPUTS=HERE/"inputs"
TABLE=HERE/"summary.md"
INDEX=HERE/"captures.jsonl"
SEAL=HERE/"SHA256SUMS"
ALIASES={c.Q:"q3", c.G:"granite", c.D:"q25", c.O:"oss"}
HEADER="""# Combined CPU launcher verification

[Method](README.md) · [Build identities](build.json) · [Machine-readable captures](captures.jsonl)

Each row compares the same model, weight layout, CPU feature settings and input IDs.
The FP32 count is per arm, including the first sampled token on every request.
The CLI column counts unmodified launcher processes whose entire JSONL stdout
matched their own score-instrumented run. Each process answers the same full queue.
The old server is the score reference. It uses direct, uncached replay for long
contexts and GPT-OSS, which the prior queue did not support.

Evaluated prompt IDs are shown in arm order. **P** is the prior server,
**F** is the combined server with recomputation, **B** uses full blocks, **T**
adds aligned partial tiles. **1**, **4** and **8** are short queue slot counts.
The final column links the command log. Its label is the first 12 hexadecimal
digits of the shared SHA-256 of the launcher output. No generated text is included.

| Evidence | Dispatch | Requests | Generated IDs | FP32 per arm | CLI | Evaluated prompt IDs | Output SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
"""
SHORT={"prior":"P","fresh":"F","blocks":"B","partial":"T","single":"1","four":"4","eight":"8"}


def base_label(model,case,width):
    if case=="smoke":
        need(model==c.Q and width==1,"smoke selector")
        return "bundle83-smoke"
    return f"bundle83-{ALIASES[model]}-{case}-{width}"


def profiles():
    records={}
    lines=p.source()[2]["slot83/profiles.log"].splitlines()
    # The original shell also ran the ordinary GPT-OSS parser checks and
    # printed a count after completing the fixture preflights.
    eq(lines[-2:],["PASS 18 archived responses and 153 truncated prefixes",
                   "verified 22 profiles"],"profile verification footer")
    for line in lines[:-2]:
        need(len(line.split())==6,"profile field count")
        marker,model,case,w,n,h=line.split()
        label=base_label(model,case,int(w))
        need(marker=="PREFLIGHT" and c.valid(h) and label not in records,"profile line")
        records[label]=dict(model=model,case=case,window=int(w),count=int(n),input=h)
    need(len(records)==22,"profile count")
    return records


def config(name):
    base=name.removesuffix("-avx2")
    profiles_map=profiles()
    need(base in profiles_map,"unrecognized label "+name)
    row=profiles_map[base]
    return c.options(row["model"],row["case"],row["window"],name!=base)


def checked_fixture(profile,raw):
    need(raw.endswith(b"\n") and sha(raw)==profile["input"],"input digest")
    items=[read(s) for s in raw.splitlines()]
    need(len(items)==profile["count"] and all(type(i.get("prompt")) is str and i["prompt"] for i in items),
         "input fixture")
    return items


def fixture_name(h):
    return h[:16]+".jsonl.gz"


def regenerate(write=False):
    # Run public fixture generators only when explicitly requested. The
    # normal verification path works with just an extracted archive.
    import replay
    need(Path(replay.__file__).resolve()==DRIVER/"replay.py","wrong launcher collector")
    unique={}
    result={}
    for name,row in profiles().items():
        cfg=config(name)
        key=(cfg["case"],cfg["window"]>1)
        if key not in unique:
            unique[key]=replay.fixture(cfg)
        raw,driver_sha=unique[key]
        checked_fixture(row,raw)
        file=fixture_name(row["input"])
        if write:
            put(INPUTS/file,zipped(raw))
        else:
            need(decompress((INPUTS/file).read_bytes())==raw,"fixture drift "+name)
        result[name]=dict(row,file=file,generator=driver_sha)
    body=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    if write:
        put(HERE/"fixtures.json",body)
    else:
        need((HERE/"fixtures.json").read_bytes()==body,"fixture generator drift")
    print("FIXTURES",len(result),"profiles",len({r["input"] for r in result.values()}),"distinct streams")


@lru_cache(maxsize=1)
def fixtures():
    index=read((HERE/"fixtures.json").read_bytes())
    expected=profiles()
    need(set(index)==set(expected),"profile manifest")
    files={}
    for name,meta in index.items():
        h=expected[name]["input"]
        path=fixture_name(h)
        need(c.valid(meta["generator"]),"generator identity")
        eq(meta,dict(expected[name],file=path,generator=meta["generator"]),"profile "+name)
        if path not in files:
            files[path]=decompress((INPUTS/path).read_bytes())
        checked_fixture(expected[name],files[path])
    need(set(files)=={f.name for f in INPUTS.iterdir()},"fixture inventory")
    return {k:(files[v["file"]],v["generator"]) for k,v in index.items()}


def expected_meta(name):
    cfg=config(name)
    data,driver=fixtures()[name.removesuffix("-avx2")]
    return dict(cfg=cfg,input=sha(data),fixture=driver,launcher_patch=c.CHAT_PATCH,
                drivers={k:DRIVERS[k] for k in ("contract.py","observe.py","replay.py","verify.py")},
                binaries=dict(bundle=SERVER,prior=c.PRIOR),model_sha=c.MODELS[cfg["model"]][-1],
                sources=PINS)


def console(doc,data):
    # Long and GPT-OSS need the new launcher's exact prompt arrays before
    # the original server can be asked for a direct uncached reference.
    order=doc["cfg"]["arms"][:]
    if c.direct(doc["cfg"],"prior"):
        order[0],order[1]=order[1],order[0]
    lines=[]
    for pos,arm in enumerate(order):
        counts=doc["result"][arm]
        row=["REFERENCE" if pos==0 else "MATCH",arm,str(counts["evaluated"]),
             str(counts["fp32"]),str(counts["widths"])]
        lines.append(" ".join(row))
    lines.append("PASS "+sha(data)+" "+json.dumps(doc["result"],sort_keys=True))
    return ("\n".join(lines)+"\n").encode()


def inspect(name,data,log):
    meta=expected_meta(name)
    doc=read(data)
    need("failed" not in doc and data==encode(doc)+b"\n","invalid or noncanonical report "+name)
    eq({k:v for k,v in doc.items() if k not in ("ids","runs","result")},meta,"job, binary or source mismatch "+name)
    stdin,_=fixtures()[name.removesuffix("-avx2")]
    result=verify.audit(doc,stdin)
    eq(result,doc["result"],"wrong counters "+name)
    need(console(doc,data)==log,"original console mismatch "+name)
    rows,streams,hashes={},[],{}
    for run in doc["runs"]:
        arm=run["arm"]
        ordered=sorted(run["rows"],key=lambda r:r["i"])
        values=[[r[k] for k in ("i","samples","scores","response","count","stop")] for r in ordered]
        hashes[arm]=c.digest(values)
        if "stdout" in run:
            streams.append(run["stdout"])
        if arm!="prior":
            eq(run["smoke"],run["stdout"],"raw CLI mismatch "+name)
        row=result[arm]
        rows[arm]={"evaluated":row["evaluated"],"widths":row["widths"],
                   "score_and_reply_sha256":hashes[arm],"instrumented_stdout":run.get("stdout"),
                   "command_stdout":run.get("smoke")}
    need(len(set(hashes.values()))==1 and len(set(streams))==1,"arm agreement "+name)
    cfg=doc["cfg"]
    return dict(cfg=cfg,input_sha256=doc["input"],prompt_ids_sha256=c.digest(doc["ids"]),
                requests=len(doc["ids"]),outputs=result["prior"]["outputs"],fp32=result["prior"]["fp32"],
                cli=len(rows)-1,stdout=streams[0],arms=rows)


def table_row(name,result):
    cfg=result["cfg"]
    arm_ids=", ".join(f'{SHORT[k]} {result["arms"][k]["evaluated"]:,}' for k in cfg["arms"])
    dispatch="AVX2 restriction" if cfg["avx2"] else "Automatic"
    caption=f'{cfg["model"]} · {cfg["case"]} · {cfg["window"]}'
    return (f'| [{caption}](raw/{name}.json.gz) | {dispatch} | {result["requests"]} | '
            f'{result["outputs"]} | {result["fp32"]:,} | {result["cli"]} | {arm_ids} | '
            f'[{result["stdout"][:12]}](raw/{name}.log) |\n')


def item(name,previous,raw,packed,log,result):
    return dict(name=name,previous=previous,bytes=len(raw),json_sha256=sha(raw),
                gzip_sha256=sha(packed),console_sha256=sha(log),result=result)


def available(only=None,extract=None):
    original=INDEX.read_bytes()
    entries=[]
    prior=None
    names=set()
    table=HEADER
    for line in original.splitlines(keepends=True):
        record=read(line)
        name=record["name"]
        config(name)
        need(line==encode(record)+b"\n" and name not in names,"duplicate or edited index")
        packed=(RAW/(name+".json.gz")).read_bytes()
        log=(RAW/(name+".log")).read_bytes()
        raw=decompress(packed)
        result=record["result"]
        if not only or name==only:
            result=inspect(name,raw,log)
            print("VERIFIED",name,sha(raw),result["fp32"],"FP32 per arm")
            if extract:
                put(extract/(name+".json"),raw)
                put(extract/(name+".log"),log)
        eq(record,item(name,prior,raw,packed,log,result),"broken hash chain "+name)
        prior=sha(line)
        entries.append(record)
        table+=table_row(name,result)
        names.add(name)
    need(not only or only in names,"missing requested report")
    need({f.name for f in RAW.iterdir()}=={n+ext for n in names for ext in (".json.gz",".log")},"unexpected raw file")
    need(TABLE.read_bytes()==table.encode(),"table was modified")
    return names,prior


def append(files,names,prior):
    pending=[]
    for path in files:
        name=path.stem
        need(path.suffix==".json" and name not in names and not path.with_suffix(".rejected.json").exists(),
             "existing, invalid or rejected report "+name)
        config(name)
        raw=path.read_bytes()
        log=path.with_suffix(".log").read_bytes()
        result=inspect(name,raw,log)
        packed=zipped(raw)
        line=encode(item(name,prior,raw,packed,log,result))+b"\n"
        pending.append((name,packed,log,line,table_row(name,result).encode()))
        prior=sha(line)
        names.add(name)
    # Check the entire batch before recording the first item. Original
    # reports and earlier manifest and table entries are never rewritten.
    for name,packed,log,line,table in pending:
        put(RAW/(name+".json.gz"),packed)
        put(RAW/(name+".log"),log)
        with INDEX.open("ab") as index:
            index.write(line)
        with TABLE.open("ab") as md:
            md.write(table)
        print("ADDED",name,sha(line))


def seal(write=False):
    files=sorted(x for x in HERE.rglob("*") if x.is_file() and x.name!="SHA256SUMS" and "__pycache__" not in x.parts)
    need(all(not x.is_symlink() for x in files),"unexpected symlink")
    text="".join(f"{sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in files).encode()
    path=HERE/"SHA256SUMS"
    if write:
        with NamedTemporaryFile("wb",dir=HERE,delete=False) as file:
            file.write(text)
        Path(file.name).replace(path)
    need(path.read_bytes()==text,"checksum inventory mismatch")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--initialize",type=Path,help="Private capture root containing slot76, slot82 and slot83")
    parser.add_argument("--add",type=Path,nargs="+",help="Completed original bundle83 reports with console files")
    parser.add_argument("--history",type=Path,help="Validate original objects against this SHA-256 Git repository")
    parser.add_argument("--prior",type=Path)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--bundle",type=Path)
    parser.add_argument("--index-export",action="store_true",help="Allow missing top-level examples only")
    parser.add_argument("--recreate-fixtures",action="store_true",help="Regenerate JSONL from the published study drivers")
    parser.add_argument("--complete",action="store_true",help="Require the full set of 22 automatic-dispatch profiles")
    parser.add_argument("--require",nargs="+",help="Also require these exact labels")
    parser.add_argument("--only")
    parser.add_argument("--extract",type=Path)
    args=parser.parse_args()
    need(not (args.only and (args.add or args.initialize or args.complete or args.require)),
         "single-capture validation is separate from appends and coverage checks")
    if args.initialize:
        need(not SEAL.exists() and not INDEX.exists(),"refuse existing archive")
        p.materialize(args.initialize)
        regenerate(write=True)
        RAW.mkdir(exist_ok=True)
        put(TABLE,HEADER.encode())
        put(INDEX,b"")
        seal(write=True)
    seal()
    info,trees,_=p.source()
    fixtures()
    for root,tree in zip((args.prior,args.native,args.bundle),trees,strict=True):
        if root:
            p.check_files(root,tree,args.index_export)
    if args.history:
        p.history(args.history,trees)
    if args.recreate_fixtures:
        regenerate()
    if args.extract:
        args.extract.mkdir()
    names,prior=available(args.only,args.extract)
    if args.add:
        append(args.add,names,prior)
        names,prior=available()
        seal(write=True)
    need(names or args.initialize,"empty archive")
    if args.complete:
        need(set(profiles())<=names,"automatic profile coverage "+str(sorted(set(profiles())-names)))
    if args.require:
        need(set(args.require)<=names,"missing required capture")
    print("CAPTURES",len(names),"automatic",len(set(profiles())&names),"restricted",
          len(names-set(profiles())),"ledger",prior)


if __name__=="__main__":
    try:
        main()
    except c.Invalid as exc:
        sys.exit("INVALID "+str(exc))
