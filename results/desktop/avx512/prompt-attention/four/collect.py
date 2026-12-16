"""Verify original 4B prefill score captures and compare software dispatch settings."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import StringIO
from pathlib import Path
import subprocess as sp
import sys

import four

HERE = Path(__file__).resolve().parent
DESKTOP = next(p/"results/desktop" for p in HERE.parents if (p/"results/desktop/kv-wide/four").is_dir())
PRIOR = DESKTOP/"kv-wide/four/serve"
WINDOWS = DESKTOP/"avx512/prompt-attention/windows"
LABELS = {"check":"four104-mapped-check","avx2":"four104-mapped-avx2-check"}
FIXED = ("README.md","collect.py","four.py","test_collect.py","test_four.py")
GENERATED = ("captures.json","summary.md","SHA256SUMS")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


# Reuse the checked Linux link provenance and the ID and score comparison from
# the same executable's 0.6B study. The 4B driver checks its own model and traces.
path = WINDOWS/"serve/collect.py"
need(sha256(path.read_bytes()).hexdigest()=="683bb87fa583db2b8b053e0604c4750a68ae40f44dae67f1a354ff1e2fdc8bee",
     "Changed comparison helper")
spec = spec_from_file_location("prompt_receipts",path)
prior = module_from_spec(spec)
sys.path.insert(0,str(path.parent))
try:
    spec.loader.exec_module(prior)
finally:
    sys.path.pop(0)
digest,encode = prior.digest,prior.encode


def native():
    info = prior.native()
    need(info["servers"]["normal"]==four.SERVER and info["sources"]==four.windows.PINS,"Different server or source")
    sp.run([sys.executable,"-BS",PRIOR/"collect.py","--require","avx2"],check=True,stdout=sp.DEVNULL)
    return dict(server=four.SERVER,build=info["build_sha256"],graphs=info["graphs_sha256"],
                sources=info["sources"],controls=digest((PRIOR/"captures.json").read_bytes()))


def names(key):
    return tuple(LABELS[key]+"."+ext for ext in ("json","log"))


def audit(key,report,log):
    with four.driver() as (p,_,_,refs):
        doc = p.read(report)
        need(doc["settings"]["avx2"] is (key=="avx2") and doc["server_sha256"]==four.SERVER,"Wrong CPU setting or server")
        four.check(p,doc,refs,key=="avx2")
    with redirect_stdout(StringIO()) as out:
        four.show(doc,report)
    need(out.getvalue().encode()==log,"Changed console "+key)
    return doc


def summary(docs):
    lines = ["# Qwen3 4B prompt attention on three Linux workers","",
             "[Method](README.md) · [Captures](captures.json) · [Linux build](../windows/graphs/graphs.md)","",
             "A uses ordinary attention. B requests wide products, transposed keys and uniform mask handling. "
             "Both processes map the same Q4_K_M file. All three prompts start without cached input. "
             "Counts are per path. The last three columns count first-use markers in A / B order.","",
             "| CPU selection | Log | Requests | Prompt IDs | FP32 scores | Products | Pack | Mask |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,doc in docs.items():
        report,log = names(key)
        title = "Automatic" if key=="check" else "AVX2 control"
        events = [doc["launches"][k]["events"] for k in four.ARMS]
        counts = [" / ".join(str(trace.count(m)) for trace in events) for m in (four.MARK,four.PACK,four.MASK)]
        s = doc["summary"]
        lines.append(f"| [{title}](raw/{report}.gz) | [Console](raw/{log}.gz) | {s['requests_per_arm']} | "
                     f"{sum(four.LENGTHS):,} | {s['compared_fp32']:,} | "+" | ".join(counts)+" |")
    lines.extend(["","Both paths matched on inputs, score digests, generated IDs, text and prompt accounting. "
                  "The 2,048 and 3,584 token prompts also matched the first four predictions in the "
                  "[earlier 4B comparison](../../../kv-wide/four/serve/summary.md)."])
    if "avx2" in docs:
        lines.append("Both CPU settings matched across all 12 vocabulary vectors per path.")
    return ("\n".join(lines)+"\n").encode()


def generate(folder,info,entries):
    need("check" in entries and set(entries)<=LABELS.keys(),"Supply the automatic comparison first")
    files = {key:(folder/key).read_bytes() for key in FIXED}
    records,docs = {},{}
    for key in LABELS:
        if key not in entries:
            continue
        raw = tuple(map(gzip.decompress,entries[key]))
        doc = audit(key,*raw)
        match = prior.trajectory(doc)
        if key=="check":
            control = match
        need(match==control,"Scores, IDs or work differ between CPU settings")
        records[key] = dict(trajectory_sha256=digest(match),
            files={k:dict(sha256=digest(b),bytes=len(b)) for k,b in zip(names(key),raw,strict=True)})
        docs[key] = doc
        files.update({"raw/"+k+".gz":b for k,b in zip(names(key),entries[key],strict=True)})
    generated = {"captures.json":encode(dict(native=info,captures=records)), "summary.md":summary(docs)}
    generated["SHA256SUMS"] = "".join(digest(data)+"  "+k+"\n" for k,data in sorted((files|generated).items())).encode()
    return generated


def previous(folder,info):
    raw = folder/"raw"
    entries = {k:tuple((raw/(f+".gz")).read_bytes() for f in names(k)) for k in LABELS
               if (raw/(names(k)[0]+".gz")).is_file()}
    need({p.name for p in raw.iterdir()}=={f+".gz" for k in entries for f in names(k)},"Unexpected raw file")
    need(all((folder/k).read_bytes()==v for k,v in generate(folder,info,entries).items()),"Changed archive")
    return entries


def ingest(path):
    keys = [k for k in LABELS if path.name==names(k)[0]]
    need(len(keys)==1 and not path.with_suffix(".rejected.json").exists(),"Unknown or rejected file")
    return keys[0], (path.read_bytes(),path.with_suffix(".log").read_bytes())


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--add",nargs="+",type=Path,default=[])
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--complete",action="store_true",help="Require both dispatch settings")
    cli.add_argument("--require",choices=tuple(LABELS),action="append",default=[])
    args = cli.parse_args(argv)
    info = native()
    need(not args.server_sha or args.server_sha==info["server"],"Wrong executable")
    need(not args.pins or args.pins.read_bytes()==(WINDOWS/"after.sha256").read_bytes(),"Wrong source pins")
    raw = folder/"raw"
    if args.initialize:
        need(args.add and all(not (folder/k).exists() for k in (*GENERATED,"raw")),"Fresh archive required")
        old = {}
    else:
        old = previous(folder,info)
    entries = old.copy()
    for path in args.add:
        key,pair = ingest(path)
        if key in entries:
            need(tuple(map(gzip.decompress,entries[key]))==pair,"Cannot replace "+key)
        else:
            entries[key] = tuple(gzip.compress(body,mtime=0) for body in pair)
    wanted = set(LABELS if args.complete else args.require)
    need(wanted<=entries.keys(),"Missing comparison")
    if args.compare:
        for key,data in entries.items():
            _,pair = ingest(args.compare/names(key)[0])
            need(tuple(map(gzip.decompress,data))==pair,"Source mismatch "+key)
    if entries!=old:
        outputs = generate(folder,info,entries)
        raw.mkdir(exist_ok=True)
        for key in entries.keys()-old.keys():
            for name,body in zip(names(key),entries[key],strict=True):
                with (raw/(name+".gz")).open("xb") as f:
                    f.write(body)
        for name,body in outputs.items():
            (folder/name).write_bytes(body)
        need(previous(folder,info)==entries,"Readback")
    print("PASS 4B score captures and original transcripts",sorted(entries),info["server"])


if __name__=="__main__":
    main()
