"""Import completed raw queue reports with exact console logs. The default check is read only."""
import argparse
import gzip
from pathlib import Path
import sys

import verify as v
from verify import HERE, need

LABELS={"raw60-q3":"qwen3-0.6b","raw60-granite":"granite-moe"}
PINS={"run.py":"d759bc735d68311a6a9c15dcd46c61c11e40059dc53efbd52db2c07cceede262",
      "verify.py":"8ebe12d73534e73534f84d81cf19f113d25da3c3d3c4d1e44e60a77ead0b62d2",
      "source.json":v.SOURCE_PIN}
FILES=(*PINS,"guard.patch.gz","archive.py","test_raw.py","README.md")


def read(p):
    need(p.is_file() and not p.is_symlink(),"Expected a regular file "+p.name)
    return p.read_bytes()


def check_source(path,guarded):
    expected={**v.SOURCE["files"],**(v.SOURCE["guarded"] if guarded else {})}
    for key,h in expected.items():
        need(v.digest(read(path/key))==h,"Source mismatch "+key)


def check_trial(label,body,log):
    doc=v.verify(body)
    need(doc["meta"]["alias"]==LABELS[label],"Different model")
    lines=[v.line(r) for r in doc["commands"]]+[f"Verified {label}.json {v.digest(body)}"]
    need(log==("\n".join(lines)+"\n").encode(),"Different command transcript")
    return doc


def table(docs):
    data,rows=v.inputs()
    lines=["# Raw queue parity","",
           "Each model used one, four and eight slots. Within each model all three commands "
           "returned the same JSON Lines, including IDs, text, stops and lengths.","",
           "| Model | Requests per launch | Repeats | Prompt tokens | Generated tokens | Limit | EOS | Word | Output bytes |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for doc in docs.values():
        s=doc["summary"]
        counts=s["stops"]
        lines.append(f'| {doc["meta"]["alias"]} | {s["requests"]} | {s["repeats"]} | {s["prompt_tokens"]} | '
                     f'{s["generated_tokens"]} | {counts["limit"]} | {counts["eos"]} | {counts["word"]} | '
                     f'{doc["commands"][0]["stdout_bytes"]} |')
    lines+=["","## SHA-256 of the exact streams","",
            f"- Standard input, {len(data)} bytes, {len(rows)} requests, `{v.digest(data)}`"]
    for doc in docs.values():
        lines.append(f'- {doc["meta"]["alias"]} standard output, `{doc["commands"][0]["stdout_sha256"]}`')
    lines+=["","[Method and replay instructions](README.md)"]
    return ("\n".join(lines)+"\n").encode()


def build(files,complete):
    for name,pin in PINS.items():
        need(v.digest(files[name])==pin,"Changed driver or source manifest")
    patch=gzip.decompress(files["guard.patch.gz"])
    need(v.digest(patch)==v.SOURCE["optional_guard_sha256"],"Changed selector patch")
    docs={}
    want=set(FILES)
    for label in LABELS:
        key="raw/"+label
        if key+".json" not in files:
            continue
        need(key+".log" in files,"Missing transcript")
        want.update((key+".json",key+".log"))
        docs[label]=check_trial(label,files[key+".json"],files[key+".log"])
    need(set(files)==want and docs,"Missing or unexpected capture")
    need(not complete or docs.keys()==LABELS.keys(),"Both models are required")
    summary=table(docs)
    checks={**files,"summary.md":summary}
    sums="".join(f"{v.digest(raw)}  {key}\n" for key,raw in sorted(checks.items())).encode()
    return docs,{"summary.md":summary,"SHA256SUMS":sums}


def current():
    files={k:read(HERE/k) for k in FILES}
    folder=HERE/"raw"
    if folder.exists():
        need(folder.is_dir() and not folder.is_symlink(),"Expected raw directory")
        files.update({"raw/"+p.name:read(p) for p in folder.iterdir()})
    return files


def verify(files,complete=False):
    docs,generated=build(files,complete)
    for key,raw in generated.items():
        need(read(HERE/key)==raw,"Unexpected "+key)
    return docs


def add(files,paths,complete):
    if any(k.startswith("raw/") for k in files) or (HERE/"SHA256SUMS").exists():
        verify(files)
    additions={}
    for p in paths:
        need(p.suffix==".json" and p.stem in LABELS,"Expected a raw queue report")
        for path in (p,p.with_suffix(".log")):
            key="raw/"+path.name
            raw=read(path)
            need(key not in additions and files.get(key,raw)==raw,"Duplicate or changed original")
            if key not in files:
                additions[key]=raw
    combined={**files,**additions}
    _,generated=build(combined,complete)
    (HERE/"raw").mkdir(exist_ok=True)
    for name,raw in additions.items():
        with (HERE/name).open("xb") as f:
            f.write(raw)
    for name,raw in generated.items():
        dest=HERE/name
        need(not dest.is_symlink(),name)
        dest.write_bytes(raw)
    return verify(current(),complete)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,help="Compare a matching source checkout")
    p.add_argument("--guarded",action="store_true",help="Expect optional guard in the supplied source")
    p.add_argument("--complete",action="store_true",help="Require both original command reports")
    opts=p.add_mutually_exclusive_group()
    opts.add_argument("--add",type=Path,nargs="+",help="Import JSON reports and adjacent .log files")
    opts.add_argument("--stdin",action="store_true",help="Reconstruct the raw input queue")
    opts.add_argument("--stdout",choices=v.MODELS,help="Reconstruct exact output for one model")
    args=p.parse_args()
    if args.guarded and not args.source:
        p.error("--guarded applies to --source")
    if args.source:
        check_source(args.source,args.guarded)
    files=current()
    docs=add(files,args.add,args.complete) if args.add else verify(files,args.complete)
    if args.stdin:
        sys.stdout.buffer.write(v.inputs()[0])
    elif args.stdout:
        label=next(k for k,t in LABELS.items() if t==args.stdout)
        need(label in docs,"No capture for this model")
        sys.stdout.buffer.write(v.answers(docs[label]["answers"])[0])
    else:
        print("Verified raw commands and transcripts for",", ".join(LABELS[k] for k in docs))


if __name__=="__main__":
    main()
