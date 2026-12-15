"""Recheck the original reports and consoles for the final partial prefix window."""
import argparse
from gzip import decompress
import json
from pathlib import Path

import protocol as p
from protocol import need, eq, sha, HERE

PARENT = "bece96b173f187a6be86de35d84ca788edcab5fb943736e5eceebe7dbea70630"
UNRESTRICTED = {"granite-moe":"f975f8b2f18d1b1429b16186d1fa499d4eb23e1734b867299a57c27b0ec97631",
          "qwen3-0.6b":"69d1fe029b63fc45ced2e55b7ce31de3531bc4dc72f7b38bcaa5350104ed72c2"}
PREFIX = "tail63-second"
RAW = HERE/"raw"


def sources():
    parent=p.parse(p.read(p.WINDOW/"rebuild/manifest.json",PARENT))
    need(parent["binaries"]["avx512"]==p.SERVER,"Unexpected parent executable")
    manifest=p.parse((HERE/"candidate.json").read_bytes())
    eq(manifest["before"],{"scripts/batch_prompts.py":parent["client"],
                          "tests/test_prefix_tail.py":None},"Wrong preimage")
    need(manifest["after"]["scripts/batch_prompts.py"]==p.CANDIDATE,"Different queue")
    need(sha(decompress((HERE/"candidate.patch.gz").read_bytes()))==manifest["sha256"],"Patch checksum")
    for key,pin in manifest["after"].items():
        p.read(HERE/"candidate"/key,pin)
    return parent


def console(base,doc,digest):
    lines=[]
    alias=doc["meta"]["model"]
    if doc["meta"]["proof_sha256"] is None:
        for r in doc["runs"]:
            kind="fixed" if r["fixed"] else "natural"
            order=[row["original"] for row in r["rows"]]
            hits=sum(row["counts"]["cache_n"] for row in r["rows"])
            output=[read[2] for read in r["reads"]]
            lines.append(f'{alias} {kind} {r["window"]} {order} {hits} reused {output} {sha(r["stdout"].encode())}')
    else:
        for r in doc["launches"]:
            whole=round(r["elapsed_ns"]/1e9,3)
            second=round(r["arrivals_ns"][1]/1e9,3)
            lines.append(f'{alias} {r["pair"]} {r["window"]} whole {whole} second {second} {r["stdout_sha256"]}')
    lines.append(f'PASS local-runs/mx18/{base}.json {digest} '+json.dumps(doc["result"],sort_keys=True))
    return ("\n".join(lines)+"\n").encode()


def check_one(alias,parent,kind,entry,proof,unrestricted):
    name=f"{PREFIX}-{kind}-{alias}"
    blob=(RAW/(name+".json.gz")).read_bytes()
    raw=decompress(blob)
    log=(RAW/(name+".log")).read_bytes()
    meta=dict(bytes=len(raw),sha256=sha(raw),gzip_sha256=sha(blob),log_sha256=sha(log))
    eq(meta,entry,"Report or console checksum "+name)
    doc=p.parse(raw)
    need(doc["meta"]["model"]==alias,"Wrong model")
    if kind=="proof":
        result=p.proof_result(doc,p.SERVER)
        comparison=decompress((unrestricted/"raw"/f"tail63-proof-{alias}.json.gz").read_bytes())
        need(sha(comparison)==UNRESTRICTED[alias],"Different unrestricted reference")
        earlier=p.parse(comparison)
        eq(doc["runs"],earlier["runs"],"Unexpected differences from unrestricted launches")
        eq(result,earlier["result"],"Unexpected change to delivery, credit or tokens")
        # The width-eight fixed arm must match the earlier server replay
        # of the same full window, as well as the original fresh scores.
        legacy="window62-avx512-"+("granite" if alias=="granite-moe" else "q3")
        previous=decompress((p.WINDOW/"rebuild/raw"/(legacy+".json.gz")).read_bytes())
        need(sha(previous)==parent["reports"][legacy]["sha256"],"Changed earlier release report")
        baseline=p.parse(previous)["runs"]["window"]
        for field in ("trace","events"):
            eq(doc["runs"][0][field],baseline[field],"Changed full-window "+field)
    else:
        result=p.time_result(doc,p.SERVER,proof)
    eq(result,doc["result"],"Different result")
    need(log==console(name,doc,meta["sha256"]),"Changed console content")
    return doc,meta["sha256"],raw


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=p.MODELS)
    parser.add_argument("--extract",type=Path,help="Write original JSON bytes to a new directory")
    parser.add_argument("--tail",type=Path,default=p.WINDOW/"tail",help="Earlier unrestricted study directory")
    args=parser.parse_args()
    manifest=p.parse((HERE/"manifest.json").read_bytes())
    parent=sources()
    eq(manifest["rebuild_sha256"],PARENT,"Parent manifest")
    need(set(manifest["reports"])==set(UNRESTRICTED),"Missing model")
    raw_files=set()
    for model,records in manifest["reports"].items():
        need(set(records) in ({"proof"},{"proof","time"}),"Report types")
        raw_files.update(f"{PREFIX}-{kind}-{model}.{ext}" for kind in records for ext in ("json.gz","log"))
    need(raw_files=={x.name for x in RAW.iterdir()},"Unexpected archive contents")
    outputs={}
    for alias in ([args.model] if args.model else UNRESTRICTED):
        proof=None
        for kind in ("proof","time"):
            records=manifest["reports"][alias]
            if kind not in records:
                continue
            doc,pin,raw=check_one(alias,parent,kind,records[kind],proof,args.tail)
            if kind=="proof":
                proof=(doc,pin)
            name=f"{PREFIX}-{kind}-{alias}.json"
            outputs[name]=raw
            print("PASS",name,pin)
    if args.extract:
        args.extract.mkdir()
        for name,data in outputs.items():
            with (args.extract/name).open("xb") as output:
                output.write(data)


if __name__=="__main__":
    main()
