"""Offline release replay and cross-ISA checks. This does not run a model."""
import argparse
from gzip import decompress
import json
from pathlib import Path

import gate as g
from gate import need

D = Path(__file__).resolve().parent
NAMES = {(a,v):"window62-"+("avx2" if v else "avx512")+"-"+k for a,k in g.ALIASES.items()
         for v in (False,True)}
TEST = "4a04dc495a1188fd122b1ff57a176eb73357be99d7b6bbdaa129b332937f0d92"


def operator(path):
    g.read(path/"scripts/batch_prompts.py",g.CLIENT)
    g.read(path/"tests/test_prefix_window.py",TEST)
    for name,sha in g.proof.CONFIG["helper_sha256"].items():
        g.read(path/name,sha)


def transcript(doc,summary):
    return ("\n".join([g.status(doc["meta"],arm,run) for arm,run in doc["runs"].items()] +
                      [g.result(summary)]) + "\n").encode()


def record(raw,servers,log=None):
    doc=g.audit.decode(raw)
    meta=doc["meta"]
    key=meta["model"],meta["avx2"]
    need(key in NAMES and type(key[1]) is bool,"Wrong replay identity")
    summary=g.validate(doc,servers[key[1]])
    if log is not None:
        need(transcript(doc,summary)==log,"Original console transcript differs")
    return key,doc,summary


def validate(data,servers,complete):
    need(set(servers)=={False,True} and servers[False]!=servers[True],"Different binaries required")
    reports,stats={},{}
    for name,raw,log in data:
        key,doc,s=record(raw,servers,log)
        need(key not in reports,"Duplicate alias/build combination")
        if name:
            need(name==NAMES[key],"Report filename and alias or ISA disagree")
        reports[key]=doc
        stats[NAMES[key]]=s
    need(reports and (not complete or set(reports)==set(NAMES)),"Missing release replay")
    for alias in g.ALIASES:
        if (alias,False) in reports and (alias,True) in reports:
            x,y=(reports[alias,isa] for isa in (False,True))
            for arm in g.ARMS:
                for k in ("rows","order","trace"):
                    need(x["runs"][arm][k]==y["runs"][arm][k],
                         "Cross-ISA mismatch in "+alias+" "+arm+" "+k)
    return stats


def saved():
    manifest=g.audit.decode((D/"manifest.json").read_bytes())
    need(manifest["base"]==g.BASE and manifest["tree"]==g.TREE and manifest["runtime"]==g.RUNTIME,
         "Operator or backend identity changed")
    need(manifest["binaries"]=={"avx512":g.SERVER[False],"avx2":g.SERVER[True]},"Binary receipts changed")
    for key,sha in manifest["inputs"].items():
        g.read(D/key,sha)
    records=[]
    for name,p in manifest["reports"].items():
        need(name in NAMES.values(),"Unknown report")
        stem=D/"raw"/name
        stored=g.read(stem.with_suffix(".json.gz"),p["gzip_sha256"])
        need(stored[:8]==bytes.fromhex("1f8b080000000000"),"Expected timestamp-free gzip")
        raw=decompress(stored)
        need(len(raw)==p["bytes"] and g.sha(raw)==p["sha256"],"Expanded report changed")
        log=g.read(stem.with_suffix(".log"),p["log_sha256"])
        records.append((name,raw,log))
    return manifest,records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports",nargs="*",type=Path,help="Live JSON files to compare against the pinned references")
    p.add_argument("--operator",type=Path,help="Also check the client snapshot")
    p.add_argument("--complete",action="store_true",help="Require both models on both ISA builds")
    p.add_argument("--avx512-sha",default=g.SERVER[False])
    p.add_argument("--avx2-sha",default=g.SERVER[True])
    args=p.parse_args()
    if args.operator:
        operator(args.operator)
    if args.reports:
        data=[(None,f.read_bytes(),None) for f in args.reports]
        manifest=None
    else:
        manifest,data=saved()
    servers={False:args.avx512_sha,True:args.avx2_sha}
    stats=validate(data,servers,args.complete or manifest is not None)
    if manifest:
        g.same(stats,manifest["summaries"],"Changed cached or score totals")
    for s in stats.values():
        print(g.result(s))
    print("Validated",len(stats),"reports and",sum(x["fp32_per_arm"] for x in stats.values()),
          "FP32 values per policy including repeated settings.")


if __name__=="__main__":
    try:
        main()
    except (ValueError,RuntimeError,KeyError,OSError) as exc:
        raise SystemExit("DECLINED window evidence. "+str(exc)) from exc
