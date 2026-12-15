"""Audit saved dense CLI runs and bind raw prompt lengths to the exact directory score proof."""
from argparse import ArgumentParser
from pathlib import Path
import sys

from denseproof import DENSE, bind

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'cli'))
import validate as v


def verify(report, proof, server):
    data=report.read_bytes()
    doc=v.decode(data)
    meta=doc["meta"]
    v.need(meta["model"] in DENSE,"Expected a dense prefix run")
    if meta["raw"]:
        v.need(proof is not None,"Supply the matching --proof directory scores")
        bind(v,proof,meta["model"],server)
    result=v.verify(doc,server,"dense53")
    return v.digest(data),result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("reports",type=Path,nargs="+")
    p.add_argument("--proof",type=Path)
    p.add_argument("--server-sha",required=True)
    a=p.parse_args()
    for report in a.reports:
        digest,summary=verify(report,a.proof,a.server_sha)
        print(report.name,digest,summary)
