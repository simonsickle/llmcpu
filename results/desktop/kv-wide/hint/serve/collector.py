"""Audit and append complete Qwen3 HTTP records against the archived prefetch build."""
import argparse
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
RAW = HERE/"raw"
INDEX = HERE/"captures.json"
TABLE = HERE/"summary.md"
SEALS = HERE/"SHA256SUMS"
PREFIX = "kvhint87-"
FROZEN = {
    "hint.py":"3b0f3d3e4d555ad7a65b78fa252868409e8dca979427193936880bc508f410f0",
    "test_hint.py":"41d9a731ed3fa5dd8c07cb045f30cca77d446003e4ed82c60e343cb7b61a84da",
}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


DRIVER = HERE if (HERE/"hint.py").is_file() else HERE.parent/"kvhint87-serve"
for name,pin in FROZEN.items():
    need(sha((DRIVER/name).read_bytes())==pin,"Changed original driver "+name)
sys.path.insert(0,str(DRIVER))
import hint as h
need(Path(h.__file__).resolve()==DRIVER/"hint.py","Foreign controller")


def spec(key):
    match = re.fullmatch(r"([1-4])-(mapped|repack)(-avx2)?-(check|time)",key)
    need(match,"Invalid capture name "+key)
    n,weights,restricted,phase = match.groups()
    need(not (restricted and phase=="time"),"No prefetch timing on a fallback")
    prior = key.removesuffix("-time")+"-check" if phase=="time" else None
    return dict(workers=int(n),weights=weights,avx2=bool(restricted),phase=phase,proof=prior)


def filename(key, ext):
    spec(key)
    return PREFIX+key+"."+ext+".gz"


def transcript(p, serve, doc, key, raw):
    output = StringIO()
    with redirect_stdout(output):
        print("Control",key,"CPUs",doc["settings"]["cpus"],"server",h.SERVER)
        for arm, launch in doc["launches"].items():
            print(arm,"status",launch["exit_status"],"KV",launch["events"].count(p.MARK),
                  "prefetch",launch["events"].count(h.HINT))
        serve.show(doc,raw)
    return output.getvalue().encode()


def verify(records):
    """Check originals first. A timing record must refer to those exact check bytes."""
    index, docs = {}, {}
    for key, pair in sorted(records.items()):
        args = spec(key)
        need(set(pair)=={"json","log"},"Incomplete pair "+key)
        item, files = dict(args=args), {}
        for ext, blob in pair.items():
            data = files[ext] = gzip.decompress(blob)
            item[ext] = dict(name=filename(key,ext),sha256=sha(data),bytes=len(data),gzip_sha256=sha(blob))
        earlier = args["proof"]
        need(not earlier or earlier in docs,"Missing checked score proof "+str(earlier))
        proof = gzip.decompress(records[earlier]["json"]) if earlier else None
        with h.driver(args["workers"],args["weights"],args["avx2"]) as (p,serve,control,label):
            doc = p.read(files["json"])
            cfg = p.config(args["phase"],args["weights"],args["avx2"])
            h.verified(p,control,doc,h.SERVER,cfg,proof)
            p.eq(doc["sources"],p.PINS,"Different build sources")
            p.eq(doc["server_sha256"],h.SERVER,"Different server")
            need(transcript(p,serve,doc,label,files["json"])==files["log"],"Changed log "+key)
            item["control"] = label
            item["control_sha256"] = doc["tools"]["control/"+label+".json"]
        index[key], docs[key] = item, doc
    return index, docs


def append(records, paths):
    result = records.copy()
    for path in paths:
        key = path.stem.removeprefix(PREFIX)
        spec(key)
        need(path.name==PREFIX+key+".json","Unexpected capture filename")
        pair = {ext:path.with_suffix("."+ext).read_bytes() for ext in ("json","log")}
        if key in result:
            need(all(gzip.decompress(result[key][ext])==data for ext,data in pair.items()),
                 "Refusing to replace "+key)
        else:
            result[key] = {ext:gzip.compress(data,compresslevel=9,mtime=0) for ext,data in pair.items()}
    return result


def summary(index, docs):
    lines = ["# Qwen3 0.6B paired KV prefetch", "",
             "[Method](README.md) · [Capture hashes](captures.json) · [Native build](../build.json)", "",
             "## Score checks", "",
             "Each arm used the same executable, CPU placement and layout. The checks matched the archived "
             "prompt IDs, streamed answers, cache work and every full-vocabulary FP32 digest.", "",
             "| Check | CPUs | Reference | FP32 values per arm | Cached IDs per arm | Paired markers, plain / wide / hint | Prefetch markers, plain / wide / hint |",
             "| --- | --- | --- | ---: | ---: | --- | --- |"]
    for key, doc in docs.items():
        if spec(key)["phase"]!="check":
            continue
        def markers(kind):
            return " / ".join(str(doc["launches"][arm]["events"].count(kind)) for arm in ("plain","wide","hint"))
        cpus = ", ".join(map(str,doc["settings"]["cpus"]))
        work = doc["launches"]["hint"]["counts"]["prompt_tokens_cached_total"]
        link = "raw/"+filename(key,"json")
        lines.append(f"| [{key}]({link}) | {cpus} | {index[key]['control']} | "
                     f"{doc['summary']['compared_fp32']:,} | {work:,} | "
                     f"{markers('llmcpu paired KV AVX-512')} | {markers(h.HINT)} |")
    timed = {k:d for k,d in docs.items() if spec(k)["phase"]=="time"}
    if not timed:
        lines += ["", "These checks establish score parity. No timing result is included."]
    else:
        lines += ["", "## Warm decode", "",
                  "Each interval spans 15 decode steps between the first and sixteenth streamed IDs. "
                  "Each pair divides paired AVX-512 time by paired time with prefetch. Ratios above one favor "
                  "prefetch. Each order split uses four pairs.", "",
                  "| Timing | IDs | Wide ms | Hint ms | Median ratio | Wins | Wide first | Hint first | Combined | Server ratio | Whole request ratio |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key, doc in timed.items():
            for length in ("2049","3585"):
                item = doc["summary"][length]
                data = item["decode"]
                lines.append(f"| [{key}](raw/{filename(key,'json')}) | {int(length):,} | "
                             f"{data['wide_ms']:.2f} | {data['hint_ms']:.2f} | {data['median']:.4f}× | "
                             f"{data['wins']}/8 | {data['wide_first']:.4f}× | {data['hint_first']:.4f}× | "
                             f"{data['combined']:.4f}× | {item['server']['median']:.4f}× | "
                             f"{item['overall']['median']:.4f}× |")
        lines += ["", "Milliseconds are within-arm medians. Combined divides total wide time by total hint time. "
                  "The compressed transcripts include every ratio, first-token latency and prompt processing time."]
    return ("\n".join(lines)+"\n").encode()


def seal():
    names = ["collector.py","test_collector.py","README.md","captures.json","summary.md"]
    paths = {name:HERE/name for name in names} | {name:DRIVER/name for name in FROZEN}
    paths.update({"raw/"+path.name:path for path in RAW.iterdir()})
    return "".join(f"{sha(path.read_bytes())}  {name}\n" for name,path in sorted(paths.items())).encode()


def checked(native):
    need(SEALS.read_bytes()==seal(),"Broken archive seal")
    saved = json.loads(INDEX.read_bytes())
    expected = {filename(key,ext) for key in saved["records"] for ext in ("json","log")}
    need(expected=={path.name for path in RAW.iterdir()},"Unclaimed or missing captures")
    stored = {key:{ext:(RAW/filename(key,ext)).read_bytes() for ext in ("json","log")}
              for key in saved["records"]}
    index, docs = verify(stored)
    need(INDEX.read_bytes()==encode(dict(native=native,records=index)),"Changed index or native dependency")
    need(TABLE.read_bytes()==summary(index,docs),"Stale results table")
    return stored, docs


def write(native, old, records, index, docs):
    RAW.mkdir(exist_ok=True)
    for key in sorted(records.keys()-old.keys()):
        for ext, blob in records[key].items():
            with (RAW/filename(key,ext)).open("xb") as out:
                out.write(blob)
    INDEX.write_bytes(encode(dict(native=native,records=index)))
    TABLE.write_bytes(summary(index,docs))
    SEALS.write_bytes(seal())
    need(checked(native)[0]==records,"Archive readback mismatch")


def link(meta, sources, after):
    need(meta["tree"]==h.TREE and meta["binary"]==h.SERVER,"Different candidate tree or executable")
    spread = h.WIDE/"spread/build.json"
    need(sha(spread.read_bytes())==h.HISTORY["spread"]["build.json"],"Wrong parent build")
    parent = json.loads(spread.read_bytes())["sources"]
    expected = parent | h.CHANGES
    need(sources==expected,"Wrong server source pins")
    need(meta["sources"]==expected,"Native receipt differs from the 23 controller inputs")
    paths = ("src/desktop/kv512.inc","src/desktop/grouped_attention.inc",
             "tests/paired_attention.inc","tests/prefetch_attention.inc")
    for name in paths:
        need(meta["after"][name]==after[name]==expected[name],"Prefetch source differs "+name)
        if name in parent:
            need(meta["before"][name]==parent[name],"Wrong prefetch parent "+name)


def native(folder):
    from importlib.util import module_from_spec, spec_from_file_location
    from unittest.mock import patch
    folder = folder.resolve()
    with patch.object(sys,"path",[str(folder),*sys.path]), patch.dict(sys.modules):
        for name in ("contract","verify","provenance"):
            sys.modules.pop(name,None)
        modspec = spec_from_file_location("prefetch_native",folder/"archive.py")
        api = module_from_spec(modspec)
        sys.modules[modspec.name] = api
        modspec.loader.exec_module(api)
        meta = api.verify()
    build = (folder/"build.json").read_bytes()
    need(meta==json.loads(build),"Native receipt mismatch")
    compressed = (folder/"release.patch.gz").read_bytes()
    need(sha(compressed)==meta["patch_gzip_sha256"] and
         sha(gzip.decompress(compressed))==meta["release"],"Wrong staged native patch")
    sources = (folder/"sources.sha256").read_bytes()
    need(sha(sources)=="e04af1528c3059160c1ed95fa4a88af6aeeeb26fc7a400ddf822366501b580fd","Native source inventory")
    raw_after = (folder/"after.sha256").read_bytes()
    after = {}
    for line in raw_after.decode().splitlines():
        pin,name = line.split()
        need(name not in after and re.fullmatch("[0-9a-f]{64}",pin),"Malformed source receipt")
        after[name] = pin
    with h.driver(3,"mapped",False) as (p,_,_,_):
        link(meta,p.PINS,after)
    return {"build.json":sha(build),"release.patch.gz":sha(compressed),"after.sha256":sha(raw_after),
            "sources.sha256":sha(sources),"tree":meta["tree"],"binary":meta["binary"],"release":meta["release"]}


def commands(docs):
    for key,doc in docs.items():
        args = spec(key)
        cpus = ",".join(map(str,doc["settings"]["cpus"]))
        proof = f' --proof "$out/{PREFIX}{args["proof"]}.json"' if args["proof"] else ""
        restricted = " --avx2" if args["avx2"] else ""
        print(f'taskset -c {cpus} python3 -BuS "$study/hint.py" {args["phase"]} '
              f'--server-sha {h.SERVER} --workers {args["workers"]} --weights {args["weights"]}'
              f'{restricted}{proof} --repo "$repo" --binary "$binary" '
              f'--out "$out/{PREFIX}{key}.json" >"$out/{PREFIX}{key}.log" 2>&1')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path,default=HERE.parent)
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--require",nargs="+",default=[])
    cli.add_argument("--commands",action="store_true")
    cli.add_argument("--compare",type=Path,help="Audit a separate replay directory without appending")
    args = cli.parse_args()
    need(not args.compare or not (args.add or args.initialize),"Replays are read-only")
    dependency = native(args.native)
    if args.initialize:
        need(args.add and not any(path.exists() for path in (RAW,INDEX,TABLE,SEALS)),
             "Initialize once with at least one real check")
        records = {}
    else:
        records, docs = checked(dependency)
    current = append(records,args.add)
    for name in args.require:
        key = name.removeprefix(PREFIX).removesuffix(".json")
        spec(key)
        need(key in current,"Missing required record "+key)
    if current.keys()!=records.keys():
        index, docs = verify(current)
        write(dependency,records,current,index,docs)
    if args.compare:
        fresh = append({},[args.compare/(PREFIX+key+".json") for key in docs])
        _, replay = verify(fresh)
        for key, original in docs.items():
            for field in ("settings","sources","tools","server_sha256","bank"):
                need(replay[key][field]==original[field],"Different replay "+field)
            if spec(key)["phase"]=="check":
                need(replay[key]["summary"]==original["summary"],"Different replay scores")
    if args.commands:
        commands(docs)
    else:
        print("PASS",len(docs),"Qwen3 records, score controls, native receipts, logs and table")


if __name__=="__main__":
    main()
