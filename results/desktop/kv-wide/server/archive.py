"""Bind validation and paired HTTP records to the measured executable and traces."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path

import buildproof
import protocol as p
from protocol import HERE,eq,need,sha,digest
from serve import show

RAW=HERE/"raw"
INDEX=HERE/"captures.json"
TABLE=HERE/"summary.md"
NAMES=("smoke","check-mapped","check-mapped-avx2","check-repack","time-mapped","time-repack")


def label(name):
    need(name in NAMES,"Unexpected experiment")
    return "kvserver68-"+name


def command(name):
    phase=name.split("-")[0]
    layout="repack" if "repack" in name else "mapped"
    return dict(phase=phase,weights=layout,avx2=name.endswith("-avx2"),
                proof="check-"+layout if phase=="time" else None)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()


def entry(raw,packed):
    return dict(bytes=len(raw),sha256=sha(raw),gzip_sha256=sha(packed))


def unpack(index,name,ext):
    path=RAW/(label(name)+"."+ext+".gz")
    packed=path.read_bytes()
    raw=gzip.decompress(packed)
    eq(entry(raw,packed),index[name][ext],"Changed capture "+name)
    return raw


def evaluate(meta,name,raw,log,proof):
    spec=command(name)
    doc=p.verify(p.read(raw),proof)
    eq(doc["settings"],p.config(spec["phase"],spec["weights"],spec["avx2"]),"Different phase or layout")
    need(doc["server_sha256"]==meta["binary"] and doc["sources"]==meta["sources"],"Foreign executable or sources")
    out=StringIO()
    with redirect_stdout(out):
        show(doc,raw)
    need(out.getvalue().encode()==log,"Changed console "+name)
    return doc


def capture(meta,index,name):
    spec=command(name)
    eq(index[name]["args"],spec,"Wrong command")
    proof=unpack(index,spec["proof"],"json") if spec["proof"] else None
    return evaluate(meta,name,unpack(index,name,"json"),unpack(index,name,"log"),proof)


def add(meta,index,path):
    name=path.stem.removeprefix("kvserver68-")
    need(path.name==label(name)+".json","Unexpected filename")
    if name in index:
        need(all(unpack(index,name,ext)==path.with_suffix("."+ext).read_bytes() for ext in ("json","log")),
             "Cannot replace a capture")
        return
    spec=command(name)
    proof=unpack(index,spec["proof"],"json") if spec["proof"] else None
    raw=path.read_bytes()
    log=path.with_suffix(".log").read_bytes()
    evaluate(meta,name,raw,log,proof)
    record={"args":spec}
    for ext,data in (("json",raw),("log",log)):
        packed=gzip.compress(data,compresslevel=9,mtime=0)
        with (RAW/(label(name)+"."+ext+".gz")).open("xb") as f:
            f.write(packed)
        record[ext]=entry(data,packed)
    index[name]=record
    INDEX.write_bytes(encode(index))


def collect(meta,index,complete):
    need(set(index)<=set(NAMES) and "smoke" in index and "check-mapped" in index,"Missing baseline")
    need(not complete or set(index)==set(NAMES),"Incomplete study")
    expected={label(k)+"."+suffix+".gz" for k in index for suffix in ("json","log")}
    need({path.name for path in RAW.iterdir()}==expected,"Unexpected raw files")
    docs={name:capture(meta,index,name) for name in NAMES if name in index}
    for name,doc in docs.items():
        eq(doc["bank"],docs["smoke"]["bank"],"Tokenizer drift "+name)
    return docs


def summary(docs):
    page=["# Long-context Qwen3 CPU server results","",
          "[Protocol](README.md) · [Capture hashes](captures.json) · [Build](build.json)","",
          "The 257-ID smoke test matched both arms on a cold prompt and a one-token replay. "
          "Neither process emitted the paired attention marker. Its clocks are excluded.","",
          "| Full score check | FP32 values compared | First paired dispatch position | Cached IDs per arm |",
          "| --- | ---: | ---: | ---: |"]
    for name,doc in docs.items():
        if command(name)["phase"]!="check":
            continue
        expected="None" if doc["settings"]["avx2"] else "2,048"
        total=doc["summary"]["compared_fp32"]
        cached=doc["launches"]["wide"]["counts"]["prompt_tokens_cached_total"]
        page.append(f"| [{name}](raw/{label(name)}.json.gz) | {total:,} | {expected} | {cached:,} |")
    page+=["","Each row covers six distinct prompts and two cache replays. "
           "The two servers agreed on every streamed ID, response text and full-vocabulary hash within that row. "
           "No comparison across different weight layouts is implied."]
    times={k:v for k,v in docs.items() if command(k)["phase"]=="time"}
    if times:
        page+=["","## Eight paired repeats per length","",
               "The first two time columns are medians over eight requests per arm, from the first through the "
               "sixteenth streamed ID. Each includes 15 decode steps. Ratios are within-pair default times divided "
               "by the corresponding candidate times. Above one favors the candidate. Each order split has four pairs.","",
               "| Weights | Prompt IDs | Default ms | Candidate ms | Median ratio | Wins | Default first | Candidate first | Combined | Server generation ratio |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for name,doc in times.items():
            for n in p.TARGETS:
                stats=doc["summary"][str(n)]
                d=stats["decode"]
                page.append(f"| [{doc['settings']['weights']}](raw/{label(name)}.log.gz) | {n:,} | "
                            f"{d['plain_ms']:.2f} | {d['wide_ms']:.2f} | {d['median']:.3f}× | {d['wins']}/8 | "
                            f"{d['plain_first']:.3f}× | {d['wide_first']:.3f}× | {d['combined']:.3f}× | "
                            f"{stats['server']['median']:.3f}× |")
        page+=["","The server-generation column uses the server's own elapsed time. The compressed logs also "
               "report every ratio, first-token latency, prompt processing and whole-request time. "
               "Repeated requests reuse all but the final prompt ID in a warm CPU process."]
    return "\n".join(page)+"\n"


def seals():
    files=[p for p in HERE.iterdir() if p.is_file() and p.name!="SHA256SUMS"]+list(RAW.iterdir())+list((HERE/'unit').iterdir())
    return "".join(f"{digest(f)}  {f.relative_to(HERE)}\n" for f in sorted(files))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--add",nargs="+",type=Path)
    parser.add_argument("--complete",action="store_true")
    parser.add_argument("--seal",action="store_true")
    args=parser.parse_args()
    meta=buildproof.check()
    index=p.read(INDEX.read_bytes()) if INDEX.exists() else {}
    for path in args.add or []:
        add(meta,index,path)
    body=summary(collect(meta,index,args.complete))
    if args.seal:
        TABLE.write_bytes(body.encode())
        (HERE/"SHA256SUMS").write_bytes(seals().encode())
    need(TABLE.read_bytes()==body.encode(),"Stale results table")
    need((HERE/"SHA256SUMS").read_bytes()==seals().encode(),"Archive checksum mismatch")
    print("Verified",len(index),"HTTP captures, numerical proofs, process identities and logs.")
