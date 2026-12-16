"""Append verified dense queue captures and reproduce the paired report offline."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path

import dense
from dense import digest, need

HERE = Path(__file__).resolve().parent
MODELS = dict(zip(("q2","q4"),dense.MODELS,strict=True))
LABELS = {model+"-"+kind:(model,kind) for model in MODELS for kind in ("check","avx2-check","time")}
FIXED = ("README.md","dense.py","test_dense.py","collect.py","test_collect.py")
GENERATED = ("captures.json","summary.md","SHA256SUMS")


def paths(key):
    return tuple("raw/dense98-"+key+"."+ext+".gz" for ext in ("json","log"))


def table(records):
    rows = ["# Complete prompt blocks on mapped Qwen models","",
            "[Method](README.md) · [Native build](../build.json) · [Captures](captures.json)","",
            "Three questions share one document. Each score run compares fresh prefill, block-aware "
            "recomputation and reuse. Input IDs, all pre-sampling scores, generated IDs and text agreed "
            "within each CPU setting. Counts include the first, uncached request.","",
            "| Model | CPU | Prompt IDs | Evaluated with reuse | Reused | FP32 values per path |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    def link(key):
        report, log = paths(key)
        return f'[{MODELS[LABELS[key][0]]}]({report}) · [Log]({log})'
    for key, item in records.items():
        if LABELS[key][1]=="time":
            continue
        s = item["results"]
        isa = "AVX2" if "avx2" in key else "Automatic"
        rows.append(f'| {link(key)} | {isa} | {s["inputs"]:,} | {s["evaluated"]:,} | '
                    f'{s["cached"]:,} | {s["fp32_per_arm"]:,} |')
    timed = [k for k in records if LABELS[k][1]=="time"]
    if timed:
        rows.extend(["","## Four paired rounds","","Queue time starts on a running server. Each arm includes "
                     "the initial prompt and all three responses. Times in seconds are separate medians. "
                     "Ratios divide recomputation by reuse within each pair. Larger values favor reuse.","",
                     "| Model | Recompute s | Reuse s | Median ratio | Reuse wins | Recompute first | Reuse first | Follow-up first-token ratio |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key in timed:
            s = records[key]["results"]
            q = s["queue_s"]
            rows.append(f'| {link(key)} | {q["recompute"]:.3f} | {q["reuse"]:.3f} | {q["paired"]:.3f}× | '
                        f'{q["wins"]}/4 | {q["recompute_first"]:.3f}× | {q["reuse_first"]:.3f}× | '
                        f'{s["followup_ttft_s"]["paired"]:.3f}× |')
    return ("\n".join(rows)+"\n").encode()


def generate(folder, entries, build, manifest):
    p, _ = dense.adapter(manifest)
    binary = p.audit.decode(build)["binary"]
    p.audit.sha(binary,"Server")
    files = {k:(folder/k).read_bytes() for k in FIXED}
    files["after.sha256"] = manifest
    records = {}
    for key,(alias,kind) in LABELS.items():
        if key not in entries:
            continue
        raw, log = map(gzip.decompress,entries[key])
        need(alias+"-check" in entries, "Automatic proof required for "+alias)
        control = gzip.decompress(entries[alias+"-check"][0])
        proof = control if kind=="time" else None
        doc = dense.audit(p,raw,MODELS[alias],kind=="avx2-check",binary,manifest,proof)
        need(log == dense.transcript(p,doc), "Console mismatch "+key)
        if kind=="avx2-check":
            def inputs(item):
                return [r["ids"] for r in item["rounds"][0]["fresh"]["rows"]]
            need(inputs(doc)==inputs(p.audit.decode(control)), "Different fallback prompts")
        records[key] = dict(json_sha256=digest(raw),log_sha256=digest(log),
                            proof_sha256=doc["proof_sha256"],results=p.summarize(doc))
        files.update(zip(paths(key),entries[key],strict=True))
    need(records, "Missing captures")
    index = dict(binary=binary,build_sha256=digest(build),pins_sha256=digest(manifest),captures=records)
    out = {"captures.json":(json.dumps(index,indent=2,sort_keys=True,allow_nan=False)+"\n").encode(),
           "summary.md":table(records)}
    files.update(out)
    out["SHA256SUMS"] = "".join(f"{digest(files[k])}  {k}\n" for k in sorted(files)).encode()
    return out


def previous(folder,build,pins):
    files = {str(p.relative_to(folder)) for p in (folder/"raw").iterdir()}
    keys = {k for k in LABELS if set(paths(k))<=files}
    need(files=={s for k in keys for s in paths(k)}, "Unexpected archived file or incomplete pair")
    records = {k:tuple((folder/f).read_bytes() for f in paths(k)) for k in keys}
    need((folder/"after.sha256").read_bytes()==pins, "Native sources changed")
    for name,data in generate(folder,records,build,pins).items():
        need((folder/name).read_bytes()==data,"Changed archive "+name)
    return records


def ingest(records,path):
    key = path.stem.removeprefix("dense98-")
    need(key in LABELS and path.name == "dense98-"+key+".json" and
         not path.with_suffix(".rejected.json").exists(), "Unexpected or rejected capture")
    raw = (path.read_bytes(),path.with_suffix(".log").read_bytes())
    if key in records:
        need(tuple(map(gzip.decompress,records[key]))==raw,"Cannot replace "+key)
    else:
        records[key] = tuple(gzip.compress(x,mtime=0) for x in raw)


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--initialize",action="store_true")
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--pins",type=Path)
    cli.add_argument("--complete",action="store_true",help="Both automatic checks and both timing runs")
    cli.add_argument("--require",action="append",choices=(*LABELS,"avx2"),default=[])
    args = cli.parse_args(argv)
    build = (folder.parent/"build.json").read_bytes()
    manifest = (folder.parent/"after.sha256").read_bytes()
    if args.server_sha:
        need(json.loads(build)["binary"]==args.server_sha, "Server changed")
    if args.pins:
        need(args.pins.read_bytes()==manifest, "Source list changed")
    if args.initialize:
        need(args.add and all(not (folder/k).exists() and not (folder/k).is_symlink()
                              for k in (*GENERATED,"raw","after.sha256")), "Fresh directory required")
        old = {}
    else:
        old = previous(folder,build,manifest)
    items = old.copy()
    for path in args.add:
        ingest(items,path)
    wanted = set(args.require)
    if args.complete:
        wanted.update(a+"-"+k for a in MODELS for k in ("check","time"))
    if "avx2" in wanted:
        wanted.remove("avx2")
        wanted.update(a+"-avx2-check" for a in MODELS)
    need(wanted <= items.keys(),"Missing "+str(sorted(wanted-items.keys())))
    if args.compare:
        for key in items:
            ingest(items,args.compare/("dense98-"+key+".json"))
    if items!=old:
        data = generate(folder,items,build,manifest)
        if args.initialize:
            (folder/"raw").mkdir()
            with (folder/"after.sha256").open("xb") as f:
                f.write(manifest)
        for key in items.keys()-old.keys():
            for name,raw in zip(paths(key),items[key],strict=True):
                with (folder/name).open("xb") as f:
                    f.write(raw)
        for name,raw in data.items():
            (folder/name).write_bytes(raw)
    need(previous(folder,build,manifest)==items,"Readback mismatch")
    print("PASS dense CLI proofs and exact transcripts",sorted(items))


if __name__=="__main__":
    main()
