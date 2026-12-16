"""Check and time ordinary GPT-OSS chat with and without longer ring rewinds."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from functools import lru_cache
import gzip
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
OLD = Path("results/desktop/batching/prefix-blocks/gpt-oss/layer-queue")
ROOT = next(p for p in HERE.parents if (p/OLD/"reads.py").is_file())
PARENT = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
PREVIOUS = "f2765e0c24899d9709ecba78cbf332b6068bd6853f4d1cf31091ae686c8a4535"
DRIVER = "driver/rewind.py"
# The historical driver already checks CPU flags, slot identity, input pieces,
# score graph positions, every delivered ID and final-only JSON output.
r = ModuleType("layer_queue")
r.__file__ = str(ROOT/OLD/"reads.py")
src = Path(r.__file__).read_bytes()
if sha256(src).hexdigest()!="268da177a916fd6adf60a581daddce5e94134f84d8a85f13b2aed3a06395dfc3":
    raise ValueError("Changed queue driver")
exec(compile(src,r.__file__,"exec"),r.__dict__)
digest,need,table,ledger,encode = r.digest,r.need,r.table,r.ledger,r.encode
a,WIDTH,BINARY,CPUS = r.a,r.WIDTH,r.BINARY,r.CPUS
ORDER = [["plain","reuse"],["extend","reuse"]]
ARMS = dict(check=ORDER,avx2=ORDER,time=ORDER+ORDER[::-1]+ORDER[::-1]+ORDER)
OLD_COMMAND,OLD_META,OLD_REFERENCE = r.command,r.metadata,r.reference
BEFORE = {
    "scripts/batch_prompts.py":"f20b1b9e3d8df585f009b61f13dce2f6e5ab9cef37c6e1773c1334e3a87149dc",
    "scripts/local.py":"0031ac7303c6e0392a6f95ee08d9585bfeb28d2d6bd2f2f1e682d7784a914660",
    "src/desktop/prefix_blocks.cmake":"2c96aac17ac2752d1615df9f40ec432e3543995da032a2663b6c23c1319fbcfa",
    "src/desktop/prefix_oss.inc":"16f53e43eac923f392a6099c18911750bc25742676f74ceac1bdfabbf1b35f6c",
    "src/desktop/slots.hpp":"5a57fe11c72d9c9d61068f77bdf3fe1c88d55df62eb043ce0171404acd245682",
    "tests/test_prefix_oss.py":"f5a7ab81e538ec49278cf4bcb7c302ed6f10d52fe619fa511dbad494d4c41a51",
}


def identity(pins):
    items = table(pins)
    server,driver = items.pop(BINARY),items.pop(DRIVER)
    need(len(items)==358 and digest(ledger(items|BEFORE))==PARENT and all(items[k]!=h for k,h in BEFORE.items())
         and driver==digest(Path(__file__).read_bytes()),"Changed launcher or source inventory")
    return dict(server_sha256=server,driver_sha256=driver,pins_sha256=digest(pins),source_sha256=digest(ledger(items)))


def snapshot(root,pins):
    with patch.multiple(r,identity=identity,DRIVER=DRIVER):
        return r.snapshot(root,pins)


def prepare(root,folder,server):
    before,after,delta = [table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after")]
    need(digest(ledger(before))==PARENT and before.keys()==after.keys() and BEFORE.keys()==delta.keys()
         and before|delta==after,"Unexpected changes")
    pins = ledger(after|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


@lru_cache(None)
def originals():
    raw = (ROOT/OLD/"raw/oss132-check.json.gz").read_bytes()
    need(digest(raw)==PREVIOUS,"Changed public prompt archive")
    data = a.parse(gzip.decompress(raw))["launches"][0]["inputs"]
    with patch.object(r,"reference",OLD_REFERENCE):
        r.prompts(data)
    return data


def expansion(parts):
    """Retain the first twenty staff rows. Reassign cities for 35 more rows."""
    starts = [i+1 for i in range(85,327) if parts[i]["piece"] in ("\n","\n\n")]
    rows = [parts[i:j] for i,j in zip(starts,starts[1:])]
    need(len(rows)==20 and starts[0]==86 and starts[-1]==327,"Directory boundaries")
    cities = [*range(1,20),0,2,3,10,12,13,14,16,18,1,2,3,14,16,1,0]
    def edges(row):
        x,y,_ = [i for i,t in enumerate(row) if t["piece"]==";"]
        return x+1,y
    extra = []
    for i,j in enumerate(cities):
        name,city = rows[i%20], rows[j]
        x,y = edges(name)
        s,t = edges(city)
        extra.extend(name[:x]+city[s:t]+name[y:-1]+[parts[85]])
    need(len(extra)==428,"Unexpected extra token count")
    # Keep one blank line before the question.
    return parts[:326]+[parts[85]]+extra[:-1]+parts[326:]


@lru_cache(None)
def reference():
    original = originals()
    inputs = [dict(date=x["date"],pieces=expansion(x["pieces"]) if i else x["pieces"])
              for i,x in enumerate(original)]
    lines = []
    for line,item in zip(original_data.splitlines(),inputs,strict=True):
        rendered = "".join(p["piece"] for p in item["pieces"])
        body = rendered.split("<|start|>user<|message|>")[1].split("<|end|>")[0]
        lines.append(encode(dict(id=a.parse(line)["id"],prompt=body)))
    return b"".join(lines),inputs,PREVIOUS


original_data = r.reference()[0]


def prompts(inputs):
    day = inputs[0]["date"]
    need(datetime.fromisoformat(day).date().isoformat()==day and len(inputs)==4,"Changed date or row count")
    ids,vocab = [],{}
    for entry,origin in zip(inputs,reference()[1],strict=True):
        a.keys(entry,"date pieces")
        parts = entry["pieces"]
        text = "".join(x["piece"] for x in parts)
        expected = "".join(x["piece"] for x in origin["pieces"])
        need(entry["date"]==day and text==expected.replace("Current date: "+origin["date"],"Current date: "+day),
             "Ordinary chat template or model input changed")
        a.equal(r.outside_date(parts),r.outside_date(origin["pieces"]),"Changed ID outside date")
        if day==origin["date"]:
            a.equal(parts,origin["pieces"],"Original dated IDs changed")
        for part in parts:
            a.keys(part,"id piece")
            token,piece = part["id"],part["piece"]
            need(a.valid_token(token) and type(piece) is str and piece and vocab.setdefault(token,piece)==piece,
                 "Unexpected token or decoding")
        ids.append([x["id"] for x in parts])
    a.equal(list(map(len,ids)),[85,767,767,767],"Unexpected prompt length")
    return day,ids


def prefix(ids,rows,arm):
    events,cuts,rewinds = [],[0],[]
    for i in range(1,4):
        x,y = ids[i-1],ids[i]
        shared = next(j for j,(u,v) in enumerate(zip(x,y)) if u!=v)
        cut = shared//256*256
        gap = len(x)+rows[i-1]["generated"]-1-cut
        if i>1:
            need(cut==512 and 257<=gap<=384 and len(x)-cut==255,"No extended rewind")
            rewinds.append(gap)
        if gap>256 and (arm!="extend" or cut%512 or gap>384 or len(x)-cut>256):
            cut = 0
        events.append(f"{r.gate.MARK}{shared} {len(x)} {len(y)} {cut}")
        cuts.append(cut)
    a.equal(cuts,[0,0,512,512] if arm=="extend" else [0]*4,"Unexpected prefix plan")
    return events,cuts,rewinds


def command(arm,mode):
    return OLD_COMMAND("mapped",mode)+(["--extend-rewind"] if arm=="extend" else [])


def metadata(arm,mode,timed,avx2=False):
    meta = OLD_META("mapped",mode,timed)
    meta["command"] = command(arm,mode)
    if arm=="extend":
        meta["controls"]["LLMCPU_PREFIX_REWIND"] = "384"
        meta["slot"]["llmcpu_prefix_rewind"] = "even-384"
    if avx2:
        meta["controls"].update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
        meta["ops"] = [x for x in meta["ops"] if "VNNI" not in x]
    return meta


def config(phase,pins):
    return dict(phase=phase,build=identity(pins),model=r.v.FILENAME,model_bytes=a.BYTES,model_sha256=a.MODEL,
                source_chat_sha256=PREVIOUS,stdin_sha256=digest(reference()[0]),cpu=CPUS,order=ARMS[phase],width=WIDTH,
                evict_owned_gguf=False,page_bytes=4096,steps=96,ctx=2048,block=256,zone="UTC")


def output(rows):
    with patch.object(r,"reference",reference):
        return r.output(rows)


def inspect_launch(entry,phase,index,first):
    timed = phase=="time"
    arm,mode = ARMS[phase][index]
    a.keys(entry,"arm mode resident metadata date inputs prefix dense reads rows stdout clocks")
    need(entry["arm"]==arm and entry["mode"]==mode,"Unexpected comparison order")
    a.equal(entry["metadata"],metadata(arm,mode,timed,phase=="avx2"),"Different launcher or processor path")
    pages = entry["resident"]
    need(type(pages) is int and 0<=pages<=(a.BYTES+4095)//4096,"Initial GGUF residency")
    need(entry["dense"] is False and entry["reads"]==[],"Unexpected selected expert hints")
    if timed:
        r.phases(entry)
    else:
        need(entry["clocks"] is None,"Unexpected clocks")
    day,ids = prompts(first["inputs"])
    need(entry["date"]==day,"Changed calendar day")
    a.equal(entry["inputs"],None if timed else first["inputs"],"Prompt IDs changed")
    events,cuts,_ = prefix(ids,entry["rows"],arm)
    # The inherited comparison covers tokens, scores, stop conditions, final
    # answer text, counts and the serialized command output for all four rows.
    with patch.multiple(r,prefix=lambda *args:(events,cuts),reference=reference):
        r.compare(entry,first["rows"],ids,timed)


def metrics(launches):
    intervals = [r.phases(x) for x in launches]
    result = {}
    for k in intervals[0]:
        x,y = [[row[k] for row,l in zip(intervals,launches,strict=True) if l["arm"]==arm]
               for arm in ("plain","extend")]
        ratios = [u/v for u,v in zip(x,y,strict=True)]
        result[k] = dict(plain_s=median(x)/1e9,extend_s=median(y)/1e9,ratios=ratios,paired=median(ratios),
                         wins=sum(t>1 for t in ratios),plain_first=median(ratios[::3]),extend_first=median(ratios[1:3]))
    return result


def summary(doc):
    first,last = doc["launches"][0],doc["launches"][-1]
    if doc["phase"]=="time":
        return dict(date=first["date"],pairs=4,metrics=metrics(doc["launches"]))
    day,ids = prompts(first["inputs"])
    rows = first["rows"]
    _,cached,rewinds = prefix(ids,rows,"extend")
    count = sum(row["generated"] for row in rows)
    return dict(date=day,generated=count,fp32=count*WIDTH,fresh=sum(row["evaluated"] for row in rows),
                reused=sum(row["evaluated"] for row in last["rows"]),cached=cached,rewinds=rewinds,
                answers=[row["answer"].strip() for row in rows])


def pair(proof,fallback,pins):
    left,right = validate(proof,pins),validate(fallback,pins)
    need((left["phase"],right["phase"])==("check","avx2"),"Expected ordinary and AVX2 proofs")
    a.equal(left["launches"][0]["inputs"],right["launches"][0]["inputs"],"Different diagnostic inputs")
    return left,right


def gate(proof,fallback,pins):
    docs = pair(proof,fallback,pins)
    return all(d["summary"]["cached"]==[0,0,512,512] and
               d["summary"]["fresh"]-d["summary"]["reused"]==1024 for d in docs)


def validate(raw,pins,proof=None,fallback=None):
    doc = a.parse(raw)
    need(encode(doc)==raw,"Noncanonical report")
    a.keys(doc,"phase config launches proof_sha256 fallback_sha256 summary")
    phase = doc["phase"]
    need(phase in ARMS and (phase=="time")==(proof is not None)==(fallback is not None),"Missing or extraneous proofs")
    a.equal([doc["proof_sha256"],doc["fallback_sha256"]],
            [digest(x) if x is not None else None for x in (proof,fallback)],"Changed proof links")
    a.equal(doc["config"],config(phase,pins),"Changed configuration")
    launches = doc["launches"]
    need(len(launches)==len(ARMS[phase]),"Missing launches")
    first = pair(proof,fallback,pins)[0]["launches"][0] if proof is not None else launches[0]
    for index,entry in enumerate(launches):
        inspect_launch(entry,phase,index,first)
    a.equal(doc["summary"],summary(doc),"Changed summary")
    return doc


def progress(index,entry):
    counts = [x["cached"] for x in entry["rows"]]
    generated = sum(x["generated"] for x in entry["rows"])
    line = f"{index+1} {entry['arm']} cached {counts} generated {generated}"
    if entry["clocks"] is None:
        return line+f" scores {generated*WIDTH}"
    return line+f" through exit {entry['clocks']['whole_ns']/1e9:.3f} s"


def console(doc):
    rows = [progress(i,entry) for i,entry in enumerate(doc["launches"])]
    return ("\n".join(rows+["PASS "+doc["phase"]+" "+digest(encode(doc))])+"\n").encode()


def instructions(lines,phase):
    if phase=="avx2":
        need(not any("VNNI" in x or "AVX-512" in x for x in lines),"Wider operator on AVX2")


def launch(root,runtime,phase,index,resident,dry=False,partial=None):
    bp,_,_ = runtime
    cli,trace = bp.main,r.read_trace

    def main():
        # The native chat template includes the current date. Fix the zone
        # across independent launches, leaving the actual clock unchanged.
        os.environ["TZ"] = "UTC"
        if phase=="avx2":
            os.environ.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
        return cli()

    def read(entry,lines,tokens):
        instructions(lines,phase)
        trace(entry,lines,tokens)

    def meta(arm,mode,timed):
        return metadata(arm,mode,timed,phase=="avx2")

    with (patch.object(bp,"main",main),patch.multiple(r,metadata=meta,ARMS=ARMS,read_trace=read,
                                                       command=command,reference=reference)):
        return r.launch(root,runtime,phase,index,resident,dry,partial)


def calendar(day,remaining):
    now = datetime.now(timezone.utc)
    need(now.date().isoformat()==day,"The GPT-OSS template day changed")
    seconds = 86400-(now.hour*3600+now.minute*60+now.second)
    need(seconds>remaining,"Start earlier in the UTC day to keep a single chat template")


def collect(root,pins,phase,out,proof=None,fallback=None):
    timed = phase=="time"
    first = pair(proof,fallback,pins)[0]["launches"][0] if timed else None
    day = first["date"] if first else datetime.now(timezone.utc).date().isoformat()
    if phase=="avx2" and out.name.endswith("-avx2.json"):
        # The standard file names let us refuse an overnight comparison
        # before hashing the model or launching the AVX2 fallback.
        sibling = out.with_name(out.name.removesuffix("-avx2.json")+"-check.json")
        if sibling.is_file():
            earlier = validate(sibling.read_bytes(),pins)
            need(earlier["phase"]=="check" and earlier["summary"]["date"]==day,"Different diagnostic day")
    budget = dict(check=5400,avx2=4200,time=2400)[phase]
    calendar(day,budget)
    snapshot(root,pins)
    doc = dict(phase=phase,config=config(phase,pins),launches=[],summary={},
               proof_sha256=digest(proof) if timed else None,fallback_sha256=digest(fallback) if timed else None)
    runtime = r.helpers(root)
    _,b,model = runtime
    need(sys.platform=="linux" and os.sysconf("SC_PAGE_SIZE")==4096,"Linux with a 4096-byte page size required")
    files = [model,Path(__file__),Path(r.__file__),*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,files)]

    before = state()
    partial = {}
    try:
        # Warm file pages are allowed. Never ask Linux to evict any pages.
        with b.owned_gguf(model,a.MODEL,a.BYTES,False) as ready:
            for index in range(len(ARMS[phase])):
                calendar(day,300)
                need(state()==before,"Changed input before launch")
                entry = launch(root,runtime,phase,index,ready(),partial=partial)
                doc["launches"].append(entry)
                partial.clear()
                need(entry["date"]==day,"Unexpected native template day")
                need(state()==before,"Changed input during launch")
                if first is None:
                    first = entry
                inspect_launch(entry,phase,index,first)
                print(progress(index,entry),flush=True)
        snapshot(root,pins)
        doc["summary"] = summary(doc)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except Exception as exc:
        doc["rejection"] = type(exc).__name__
        if partial:
            doc["interrupted"] = partial
        with out.with_suffix(".rejected.json").open("xb") as f:
            f.write(encode(doc))
        raise
    with out.open("xb") as f:
        f.write(raw)
    need(out.read_bytes()==raw,"Incomplete capture")
    print(console(doc).decode().splitlines()[-1],flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(dest="action",required=True)
    verbs.add_parser("questions")
    for name in ("prepare","preflight","check","gate","time","audit"):
        cmd = verbs.add_parser(name)
        cmd.add_argument("--pins",type=Path,required=True)
        if name not in ("audit","gate"):
            cmd.add_argument("--source",type=Path,required=True)
        if name in ("prepare","preflight"):
            cmd.add_argument("--server-sha",required=True)
        else:
            cmd.add_argument("--out",type=Path,required=True)
            if name=="check":
                cmd.add_argument("--avx2",action="store_true")
            if name in ("time","audit"):
                cmd.add_argument("--proof",type=Path,required=name=="time")
            if name in ("time","audit","gate"):
                cmd.add_argument("--fallback",type=Path,required=name!="audit")
    args = cli.parse_args()
    os.umask(0o077)
    if args.action=="questions":
        sys.stdout.buffer.write(reference()[0])
        return
    root = args.source.resolve(strict=True) if hasattr(args,"source") else None
    if args.action in ("prepare","preflight"):
        pins = prepare(root,args.pins.parent,args.server_sha)
        if args.action=="prepare":
            with args.pins.open("xb") as f:
                f.write(pins)
        else:
            need(args.pins.read_bytes()==pins,"Changed launch inventory")
            runtime = r.helpers(root)
            prompts(reference()[1])
            for phase in ARMS:
                config(phase,pins)
                for index in range(2):
                    launch(root,runtime,phase,index,None,dry=True)
        print("Verified",args.action,digest(pins))
        return
    pins = args.pins.read_bytes()
    proof = args.proof.read_bytes() if getattr(args,"proof",None) else None
    fallback = args.fallback.read_bytes() if getattr(args,"fallback",None) else None
    if args.action=="gate":
        print("OPEN" if gate(args.out.read_bytes(),fallback,pins) else "CLOSED")
        return
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,proof,fallback)))
        return
    need(args.out.suffix==".json" and args.out.parent.is_dir() and not os.path.lexists(args.out) and
         not os.path.lexists(args.out.with_suffix(".rejected.json")),"Use a fresh capture name")
    collect(root,pins,"avx2" if getattr(args,"avx2",False) else args.action,args.out,proof,fallback)


if __name__=="__main__":
    main()
