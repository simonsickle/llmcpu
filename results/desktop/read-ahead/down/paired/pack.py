"""Verify paired wall clocks with the exact proofs and append new completed pairs."""
import argparse
from contextlib import redirect_stdout
import gzip
from io import StringIO
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import protocol as p
import run
from protocol import proof,need,eq

HERE=p.HERE
RAW=HERE/"raw"
INDEX=HERE/"manifest.json"
TABLE=HERE/"summary.md"
SUMS=HERE/"SHA256SUMS"


def tag(n,question):
    return f"demand75-pairs{n}-{question}"


def paths(name):
    need(re.fullmatch(r"demand75-pairs[48]-(code|short|tiny)",name),"Unrecognized name")
    return RAW/(name+".json.gz"),RAW/(name+".log")


def console(doc):
    stream=StringIO()
    start=4 if doc["previous"] else 0
    with redirect_stdout(stream):
        for i,pair in enumerate(doc["runs"][start:],start):
            for j,row in enumerate(pair):
                print(i+1,j+1,row["arm"],f'{row["result"]["launch"]["wall_s"]:.6f}')
        run.show(doc)
    return stream.getvalue().encode()


def verify(h,captures):
    data={}
    for name,(body,log) in sorted(captures.items()):
        doc=proof.parse(body)
        q=doc["config"]["question"]
        n=doc["pairs"]
        need(name==tag(n,q),"Wrong timing name")
        cfg=p.config(h,q,args.proof_root)
        prior=None
        if doc["previous"] is not None:
            parent=tag(4,q)
            need(parent in data and n==8,"Missing original pairs")
            prior=captures[parent][0]
        elif n==8:
            need(tag(4,q) not in captures,"Independent groups must use separate archives")
        p.validate(h,cfg,doc,prior)
        need(console(doc)==log,"Console mismatch "+name)
        data[name]=dict(json_sha256=proof.sha(body),console_sha256=proof.sha(log),bytes=len(body),
                        previous=doc["previous"],pairs=n,question=q,
                        proofs=cfg["proofs"],summary=doc["summary"])
    return data


def render(records):
    lines=["# Paired CPU measurements for GPT-OSS",
           "","[Method](README.md) · [Raw captures](raw/) · [Full summaries](manifest.json)","",
           "Each comparison starts the normal layer reader and the deferred reader in separate processes. "
           "Every launch starts with zero resident model pages. The second request runs on the same server without prompt reuse. "
           "The tiny prompt serves as a no-dispatch control. The times include no internal advice clocks.","",
           "An eight-pair extension includes the first four pairs. Only the longest verified series per question appears here. "
           "The times in seconds are medians of the individual launch intervals. Ratios divide the ordinary time by the candidate time within each pair. "
           "The wins column counts shorter candidate launch-to-last intervals.","",
           "| Prompt | Pairs | Ordinary s | Deferred s | Launch to last | Wins | Ordinary first | Deferred first | Combined |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    selected=[]
    for question in p.QUESTIONS:
        for n in (8,4):
            key=tag(n,question)
            if key in records:
                s=records[key]["summary"]
                selected.append((question,s))
                m=s["launch_wall_s"]
                lines.append(f"| [{question}](raw/{key}.json.gz) | {n} | {m['layer']:.3f} | {m['split']:.3f} | "
                             f"{m['paired']:.3f}× | [{m['wins']}/{n}](raw/{key}.log) | "
                             f"{m['layer_first']:.3f}× | {m['split_first']:.3f}× | {m['combined']:.3f}× |")
                break
    lines.extend(["","## Other paired intervals","",
                  "Launch includes setup and prompt tokenization. Request times start after those steps. After-first time counts the rest of the stream.",
                  "","| Prompt | Setup | Launch to first | Request to first | Request to last | After first | Repeat to first | Repeat to last | Repeat after first |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for q,s in selected:
        ratios=[f"{s[k]['paired']:.3f}×" for k in p.CLK if k!="launch_wall_s"]
        lines.append("| "+q+" | "+" | ".join(ratios)+" |")
    lines.extend(["","## I/O costs","",
                  "Values are medians of within-pair differences, deferred minus ordinary. Reads count bytes attributed to the server. "
                  "Advice counts requested logical payload. These are different quantities. Major faults include the launch and first request.",
                  "","| Prompt | Through ready MiB | Through first MiB | First major faults | First advised MiB | Repeat reads MiB | Repeat advised MiB |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for q,s in selected:
        keys=("ready_read_bytes","launch_read_bytes","launch_major_faults","first_advised","repeat_read_bytes","repeat_advised")
        costs=[f"{s[k]['delta']/(1 if 'faults' in k else 2**20):+.2f}" for k in keys]
        lines.append("| "+q+" | "+" | ".join(costs)+" |")
    return ("\n".join(lines)+"\n").encode()


def checksum():
    checked=sorted(f for f in HERE.rglob("*") if f.is_file() and f!=SUMS and "__pycache__" not in f.parts)
    return "".join(f"{proof.sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in checked).encode()


def load(h):
    need(SUMS.read_bytes()==checksum(),"Files changed")
    index=proof.parse(INDEX.read_bytes())
    files=set()
    records={}
    for name in index:
        report,log=paths(name)
        records[name]=(gzip.decompress(report.read_bytes()),log.read_bytes())
        files.update((report,log))
    need(files==set(RAW.iterdir()),"Unexpected raw files")
    eq(verify(h,records),index,"Result drift")
    need(render(index)==TABLE.read_bytes(),"Table drift")
    return records


def update(h):
    if INDEX.exists():
        captures=load(h)
    else:
        need(args.add and not any(p.exists() for p in (RAW,SUMS,TABLE)),"Incomplete archive")
        captures={}
    if args.add:
        for f in args.add:
            paths(f.stem)
            need(f.suffix==".json" and f.stem not in captures,"Already present")
            captures[f.stem]=f.read_bytes(),f.with_suffix(".log").read_bytes()
        index=verify(h,captures)
        RAW.mkdir(exist_ok=True)
        for f in args.add:
            body,log=captures[f.stem]
            a,b=paths(f.stem)
            with a.open("xb") as out:out.write(gzip.compress(body,mtime=0))
            with b.open("xb") as out:out.write(log)
        INDEX.write_bytes(proof.encode(index))
        TABLE.write_bytes(render(index))
        SUMS.write_bytes(checksum())
        load(h)
    if args.complete:
        need(all(tag(args.complete,q) in captures for q in p.QUESTIONS),"Incomplete coverage")
    print("Verified",len(captures),"timing captures with their source, score and activation prerequisites")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--history",action="store_true")
    parser.add_argument("--proof-root",type=Path)
    parser.add_argument("--add",type=Path,nargs="+")
    parser.add_argument("--complete",type=int,choices=(4,8))
    args=parser.parse_args()
    with TemporaryDirectory() as tmp:
        h=proof.helpers(Path(tmp),args.repo.resolve(),proof.build(),args.history,None)
        update(h)
