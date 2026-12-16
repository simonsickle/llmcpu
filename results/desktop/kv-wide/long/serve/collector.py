"""Append original long-context captures, or verify the native build and replay every sealed record."""
import argparse
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RAW = HERE/"raw"
INDEX = HERE/"captures.json"
TABLE = HERE/"summary.md"
SEALS = HERE/"SHA256SUMS"
PREFIX = "long91-3-mapped-"
SERVER = "51bce86a0c66a45c4f6a60be7e1c5a05c6bc9a7ac7cf928a46b14218ddde336b"
TREE = "ad7e84930885ed406b0fc5a0d06292c23315ee55330dea2718fd62fa60fee8a2"
DRIVERS = {"long.py":"1625bae60bd4e0be0b839a76e4be50e7ee422139cda449f0358e9634dff632d0",
           "test_long.py":"5a1566738632469bbd9dd7c0393b2d587ec67b3461adcce49a5d4c37bf42bb49"}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return sha256(data).hexdigest()


for name,pin in DRIVERS.items():
    need(sha((HERE/name).read_bytes())==pin,"Changed driver "+name)
import long as live
need(Path(live.__file__).resolve()==HERE/"long.py","Foreign driver")


def native(folder):
    folder = folder.resolve()
    with patch.object(sys,"path",[str(folder),*sys.path]),patch.dict(sys.modules):
        spec = spec_from_file_location("long_native",folder/"archive.py")
        api = module_from_spec(spec)
        sys.modules[spec.name] = api
        spec.loader.exec_module(api)
        meta = api.verify()
    raw = (folder/"build.json").read_bytes()
    need(json.loads(raw)==json.loads(json.dumps(meta)) and meta["tree"]==TREE and meta["binary"]==SERVER,"Wrong native build")
    need(meta["after"]==live.PINS,"Wrong long-context source changes")
    return dict(tree=TREE,binary=SERVER,build_sha256=sha(raw)),meta["sources"]


def filename(phase, ext):
    need(phase in ("check","time") and ext in ("json","log"),"Unexpected capture name")
    return PREFIX+phase+"."+ext+".gz"


def append(records, paths):
    result = records.copy()
    for path in paths:
        phase = path.stem.removeprefix(PREFIX)
        need(path.name+".gz"==filename(phase,"json"),"Wrong basename")
        files = {ext:path.with_suffix("."+ext).read_bytes() for ext in ("json","log")}
        if phase in result:
            need(all(gzip.decompress(result[phase][k])==v for k,v in files.items()),"Refusing to replace "+phase)
        else:
            result[phase] = {k:gzip.compress(v,mtime=0) for k,v in files.items()}
    return result


def replay(records, dependency, sources):
    need(set(records) in ({"check"},{"check","time"}),"Need check before timing")
    index, docs = {}, {}
    proof = None
    with live.driver() as (p,serve,_):
        need(all(sources[k]==v for k,v in p.PINS.items()),"Native and controller source hashes differ")
        for phase,pair in sorted(records.items()):
            item, files = {}, {}
            for ext in ("json","log"):
                blob = pair[ext]
                raw = files[ext] = gzip.decompress(blob)
                item[ext] = dict(name=filename(phase,ext),bytes=len(raw),sha256=sha(raw),gzip_sha256=sha(blob))
            raw = files["json"]
            doc = live.verify(p,p.read(raw),SERVER,phase,proof)
            output = StringIO()
            with redirect_stdout(output):
                live.show(p,serve,doc,raw)
            need(output.getvalue().encode()==files["log"],"Different console transcript "+phase)
            index[phase] = item | {"proof_sha256":doc["proof_sha256"]}
            docs[phase] = doc
            if phase=="check":
                proof = raw
    manifest = dict(native=dependency,records=index)
    return (json.dumps(manifest,sort_keys=True,indent=2,allow_nan=False)+"\n").encode(),docs


def summary(docs):
    checked = docs["check"]["summary"]
    lines = ["# Qwen3 0.6B paired AVX-512 beyond 4,096 keys","",
             "[Method](README.md) · [Hashes](captures.json) · [Native build](../build.json)","",
             f"[Score check](raw/{filename('check','json')}) matched {checked['compared_fp32']:,} FP32 values "
             "per arm, all streamed tokens, text and cache counts. Both arms enabled paired attention and "
             "prefetch at zero-based position 4,095. Only the long arm emitted the extension marker at 4,096.",""]
    if "time" in docs:
        lines += [f"[Timing record](raw/{filename('time','json')}) · [Transcript](raw/{filename('time','log')})","",
                  "Each interval covers 16 singleton steps. Times are medians in milliseconds. "
                  "Ratios divide paired time by long time, so values above one favor the extension. "
                  "Each order split contains four pairs. Combined divides the two total times.","",
                  "| IDs | Paired ms | Long ms | Median ratio | Wins | Paired first | Long first | Combined | Server ratio | Whole request ratio |",
                  "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n in ("4097","7169"):
            item = docs["time"]["summary"][n]
            d = item["decode"]
            lines.append(f"| {int(n):,} | {d['paired_ms']:.2f} | {d['long_ms']:.2f} | {d['median']:.4f}× | "
                         f"{d['wins']}/8 | {d['paired_first']:.4f}× | {d['long_first']:.4f}× | "
                         f"{d['combined']:.4f}× | {item['server']['median']:.4f}× | {item['overall']['median']:.4f}× |")
    else:
        lines.append("This archive currently contains only the numerical check.")
    return ("\n".join(lines)+"\n").encode()


def seal():
    files = [HERE/n for n in (*DRIVERS,"collector.py","README.md","summary.md","captures.json")]+list(RAW.iterdir())
    return "".join(f"{sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in sorted(files)).encode()


def checked(dep, sources):
    need(SEALS.read_bytes()==seal(),"Broken server archive seal")
    raw = INDEX.read_bytes()
    phases = json.loads(raw)["records"]
    expected = {filename(phase,ext) for phase in phases for ext in ("json","log")}
    need(expected=={f.name for f in RAW.iterdir()},"Missing or unclaimed raw records")
    records = {phase:{ext:(RAW/filename(phase,ext)).read_bytes() for ext in ("json","log")} for phase in phases}
    manifest, docs = replay(records,dep,sources)
    need(raw==manifest and TABLE.read_bytes()==summary(docs),"Changed index or table")
    return records,docs


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native",type=Path,default=HERE.parent)
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--add",nargs="+",type=Path,default=[])
    cli.add_argument("--complete",action="store_true",help="Require both the score check and timing")
    cli.add_argument("--compare",type=Path,help="Audit fresh JSON/log pairs separately")
    args = cli.parse_args()
    need(not args.compare or not (args.add or args.initialize),"Comparison is read-only")
    dep, sources = native(args.native)
    if args.initialize:
        need(args.add and not any(f.exists() for f in (RAW,INDEX,TABLE,SEALS)),"Initialize once with a real check")
        old = {}
    else:
        old, docs = checked(dep,sources)
    records = append(old,args.add)
    need(not args.complete or "time" in records,"Missing timed pairs")
    if records.keys()!=old.keys():
        manifest,docs = replay(records,dep,sources)
        RAW.mkdir(exist_ok=True)
        for phase in sorted(records.keys()-old.keys()):
            for ext,blob in records[phase].items():
                with (RAW/filename(phase,ext)).open("xb") as out:
                    out.write(blob)
        INDEX.write_bytes(manifest)
        TABLE.write_bytes(summary(docs))
        SEALS.write_bytes(seal())
        need(checked(dep,sources)[0]==records,"Changed archive on readback")
    if args.compare:
        fresh = append({},[args.compare/(PREFIX+phase+".json") for phase in docs])
        _, replayed = replay(fresh,dep,sources)
        need(replayed["check"]["summary"]==docs["check"]["summary"],"Fresh score drift")
        for phase in docs:
            def answers(report):
                return [(r["case"],r["input_sha256"],r["tokens"],r["text"]) for r in report["rows"]]
            need(answers(replayed[phase])==answers(docs[phase]),"Changed fresh answers")
    print("PASS",sorted(records),SERVER)


if __name__=="__main__":
    main()
