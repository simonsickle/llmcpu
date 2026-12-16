"""Compare the three Linux Qwen3 servers with both row-bound controls. Preserve the original captures."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess as sp
import sys

import windows

HERE = Path(__file__).resolve().parent
BASE = next(p/"results/desktop/avx512/prompt-attention" for p in HERE.parents
            if (p/"results/desktop/avx512/prompt-attention/verify.py").is_file())
BUILD = BASE/"windows"
CONTROL = BASE/"mask/rows/serve"
HOSTS = {"normal":"GCC", "external":"Microsoft x64 functions", "restricted":"Restricted GCC"}
FIXED = ("README.md","collect.py","test_collect.py","windows.py","test_windows.py")
TABLE, INDEX, SEAL = "summary.md","captures.json","SHA256SUMS"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(data):
    return (json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()


def names(key):
    return tuple(f"win100-{key}-check.{ext}" for ext in ("json","log"))


def native():
    """Recheck both native archives before trusting server and source hashes."""
    for script in (BUILD/"verify.py",BUILD/"graphs/check.py"):
        sp.run([sys.executable,"-BS",script],check=True,stdout=sp.DEVNULL)
    sources,graphs = [(BUILD/k).read_bytes() for k in ("build.json","graphs/build.json")]
    pins = windows.read_pins(BUILD/"after.sha256")
    manifest = json.loads(sources)["sources"]
    need(pins == windows.PINS and all(manifest[k]==h for k,h in pins.items()),"Changed Windows source")
    servers = json.loads(graphs)["servers"]
    need(servers == windows.SERVERS and set(servers) == set(HOSTS) and len(set(servers.values())) == 3,
         "Changed graph servers")
    return dict(sources=pins,servers=servers,build_sha256=digest(sources),graphs_sha256=digest(graphs))


def trajectory(doc):
    """Keep work, IDs, text, complete score trace and result. Exclude dispatch flags and clocks."""
    requests = []
    for row in doc["rows"]:
        item = {k:row[k] for k in ("case","input_sha256","tokens","text","finish","truncated")}
        item.update({k:row["timings"][k] for k in ("cache_n","prompt_n","predicted_n")})
        requests.append(item)
    logs = {}
    for arm,launch in doc["launches"].items():
        scores = [s for s in launch["events"] if s.startswith("llmcpu slots scores ")]
        need(len(scores)==12,"Expected 12 complete score digests per path")
        logs[arm] = dict(counts=launch["counts"],scores=scores)
    return encode(dict(settings={k:v for k,v in doc["settings"].items() if k!="avx2"},
                       bank=doc["bank"],requests=requests,logs=logs,summary=doc["summary"]))


def controls():
    sp.run([sys.executable,"-BS",CONTROL/"collect.py","--require","avx2"],check=True,stdout=sp.DEVNULL)
    captures = json.loads((CONTROL/INDEX).read_bytes())["captures"]
    references = {}
    for key,stem in [("check","rows98-mapped-check"),("avx2","rows98-mapped-avx2-check")]:
        name = f"raw/{stem}.json.gz"
        raw = gzip.decompress((CONTROL/name).read_bytes())
        need(captures[key]["files"][name]["sha256"]==digest(raw),"Changed row-bound reference")
        doc = json.loads(raw)
        need(doc["settings"]["avx2"] is (key=="avx2"),"Wrong row-bound dispatch")
        references[key] = (digest(raw),trajectory(doc))
    need(references["check"][1] == references["avx2"][1],"Row-bound references disagree")
    return references


def inspect(key, info, raw, log):
    with windows.driver(info["sources"]) as (p,_,_,anchors):
        doc = p.read(raw)
        windows.check(p,doc,info["servers"][key],anchors)
        with redirect_stdout(StringIO()) as console:
            windows.show(p,doc,raw)
    need(doc["settings"]["avx2"] is (key=="restricted"),"Wrong dispatch for "+key)
    need(console.getvalue().encode()==log,"Different console for "+key)
    return doc


def summary(docs):
    lines = ["# Qwen3 0.6B prompt attention on Linux","",
             "[Method](README.md) · [Capture identities](captures.json) · [Graph builds](../graphs/graphs.md)","",
             "Each build ran two servers. A used ordinary attention. B requested the three prompt optimizations. "
             "Counts of requests and FP32 scores are per server. The last three columns count first-use markers in A / B.","",
             "| Linux server | Transcript | Requests | FP32 scores | Products | Key packing | Uniform masks |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key,desc in HOSTS.items():
        if key not in docs:
            continue
        report,console = names(key)
        doc = docs[key]
        s = doc["summary"]
        events = [doc["launches"][arm]["events"] for arm in ("plain","wide")]
        markers = [" / ".join(str(log.count(flag)) for log in events)
                   for flag in (windows.rows.MARK,windows.rows.PACK,windows.rows.MASK)]
        lines.append(f"| [{desc}](raw/{report}.gz) | [Log](raw/{console}.gz) | "
                     f"{s['requests_per_arm']} | {s['compared_fp32']:,} | "+" | ".join(markers)+" |")
    lines.extend(["","Every listed capture matched both [earlier controls](../../mask/rows/serve/summary.md) "
                  "on prompt IDs, model work, complete score digests, generated IDs, text and stop conditions. "
                  "Native Windows execution and throughput remain unmeasured.",""])
    return "\n".join(lines).encode()


def generate(folder, info, refs, blobs):
    docs,records = {},{}
    inputs = {k:(folder/k).read_bytes() for k in FIXED}
    for key,entries in blobs.items():
        report,log = map(gzip.decompress,entries)
        doc = inspect(key,info,report,log)
        match = trajectory(doc)
        need(all(match==refs[k][1] for k in ("check","avx2")),"Changed score or answer for "+key)
        files = {name:dict(bytes=len(raw),sha256=digest(raw)) for name,raw in zip(names(key),(report,log),strict=True)}
        records[key] = dict(server=doc["server_sha256"],trajectory_sha256=digest(match),files=files)
        docs[key] = doc
        for name,data in zip(names(key),entries,strict=True):
            inputs["raw/"+name+".gz"] = data
    index = dict(native=info,rows98={key:h for key,(h,_) in refs.items()},captures=records)
    out = {TABLE:summary(docs),INDEX:encode(index)}
    out[SEAL] = "".join(f"{digest(body)}  {name}\n" for name,body in sorted((inputs|out).items())).encode()
    return out


def previous(folder,info,refs):
    raw = folder/"raw"
    present = {f.name for f in raw.iterdir()}
    blobs = {k:tuple((raw/(name+".gz")).read_bytes() for name in names(k)) for k in HOSTS
             if all(name+".gz" in present for name in names(k))}
    need(blobs and present=={name+".gz" for key in blobs for name in names(key)},"Unexpected or missing files")
    for name,body in generate(folder,info,refs,blobs).items():
        need((folder/name).read_bytes()==body,"Changed archive "+name)
    return blobs


def ingest(path):
    candidates = [key for key in HOSTS if path.name==names(key)[0]]
    need(len(candidates)==1 and not path.with_suffix(".rejected.json").exists(),"Unknown or rejected "+path.name)
    return candidates[0], (path.read_bytes(),path.with_suffix(".log").read_bytes())


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--initialize",action="store_true",help="Require a fresh archive")
    cli.add_argument("--add",nargs="+",type=Path,default=[])
    cli.add_argument("--compare",type=Path,help="Compare the original reports and logs byte for byte")
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--require",choices=tuple(HOSTS),action="append",default=[])
    cli.add_argument("--complete",action="store_true",help="Require all three executables")
    args = cli.parse_args(argv)
    info,refs = native(),controls()
    if args.pins:
        need(windows.read_pins(args.pins)==info["sources"],"Changed pins")
    raw = folder/"raw"
    if raw.exists():
        need(not args.initialize,"Archive already exists")
        old = previous(folder,info,refs)
    else:
        need(args.add and all(not (folder/k).exists() for k in (INDEX,TABLE,SEAL)),"Missing captures")
        old = {}
    blobs = old.copy()
    for path in args.add:
        key,pair = ingest(path)
        if key in blobs:
            need(tuple(map(gzip.decompress,blobs[key]))==pair,"Cannot replace "+key)
        else:
            blobs[key] = tuple(gzip.compress(data,mtime=0) for data in pair)
    wanted = set(HOSTS if args.complete else args.require)
    need(wanted<=blobs.keys(),"Missing "+str(sorted(wanted-blobs.keys())))
    if args.compare:
        for key,payload in blobs.items():
            _,source = ingest(args.compare/names(key)[0])
            need(tuple(map(gzip.decompress,payload))==source,"Different source "+key)
    if blobs!=old:
        outputs = generate(folder,info,refs,blobs)
        raw.mkdir(exist_ok=True)
        for key in blobs.keys()-old.keys():
            for name,data in zip(names(key),blobs[key],strict=True):
                with (raw/(name+".gz")).open("xb") as f:
                    f.write(data)
        for name,body in outputs.items():
            (folder/name).write_bytes(body)
        need(previous(folder,info,refs)==blobs,"Readback")
    print("PASS Linux scores, answers and original transcripts for",", ".join(sorted(blobs)))


if __name__=="__main__":
    main()
