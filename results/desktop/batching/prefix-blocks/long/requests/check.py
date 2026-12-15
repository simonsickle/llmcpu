"""Check a raw score proof or a matching set of score and timing reports offline."""
import argparse
from gzip import decompress
import json
from pathlib import Path

import protocol as p


def load(file):
    data=file.read_bytes()
    return decompress(data) if file.suffix==".gz" else data


def check(paths,binary=None,operator=None):
    proofs={}
    reports={}
    for file in paths:
        raw=load(file)
        doc=p.audit.decode(raw)
        m=doc["meta"]
        key=(m["model"],m["context"],m["avx2"],doc["scores"])
        p.need(key not in reports,"Duplicate model, context, ISA and phase")
        if doc["scores"]:
            proofs[p.sha(raw)]=raw
        reports[key]=doc
    p.need(proofs,"Provide at least one score proof")
    results={}
    for key,doc in reports.items():
        original=None if doc["scores"] else proofs.get(doc["proof_sha256"])
        baseline=p.verify(doc,binary,operator,original)
        results[key]=p.summarize(doc)
        alias,ctx,avx2,scores=key
        other=(alias,ctx,not avx2,True)
        if scores and other in results:
            peer=reports[other]
            for a,b in zip(baseline,peer["rounds"][0]["fresh"]["rows"],strict=True):
                p.same_result(a,b,True,"Cross-ISA")
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",type=Path,nargs="+")
    parser.add_argument("--repo","--operator",dest="repo",type=Path)
    parser.add_argument("--binary-sha",help="Pin the server for a single-ISA replay")
    args=parser.parse_args()
    operator=p.sources(args.repo) if args.repo else None
    results=check(args.reports,args.binary_sha,operator)
    for key,summary in results.items():
        print("PASS","proof" if key[-1] else "time",json.dumps(summary,separators=(",",":")))


if __name__=="__main__":
    try:
        main()
    except (RuntimeError,ValueError,OSError,IndexError,KeyError,TypeError) as err:
        raise SystemExit("DECLINED long prefix evidence. "+str(err)) from err
