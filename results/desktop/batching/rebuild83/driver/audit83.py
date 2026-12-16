"""Offline reconstruction of the entire report and its original stdout. No model or server."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys

import contract as c
import replay


def raw(path):
    data=path.read_bytes()
    return gzip.decompress(data) if path.suffix==".gz" else data


def transcript(doc,data):
    arms=doc["cfg"]["arms"][:]
    if c.direct(doc["cfg"],"prior"):
        arms[0],arms[1]=arms[1],arms[0]
    lines=[]
    for i,arm in enumerate(arms):
        r=doc["result"][arm]
        lines.append(" ".join(map(str,("MATCH" if i else "REFERENCE",arm,r["evaluated"],r["fp32"],r["widths"]))))
    lines.append("PASS "+c.sha(data)+" "+json.dumps(doc["result"],sort_keys=True))
    return ("\n".join(lines)+"\n").encode()


def verify(data,log,candidate,prior):
    doc=c.read(data)
    c.need(data==c.encode(doc)+b"\n","noncanonical JSON")
    c.eq(doc["binaries"],dict(bundle=candidate,prior=prior),"binary pins")
    stdin,h=replay.fixture(doc["cfg"])
    replay.validate(doc,stdin,h)
    c.need(transcript(doc,data)==log,"different original stdout")
    return doc,stdin,h


def changed(value):
    return "f"*64 if value!="f"*64 else "0"*64


def mutations(doc,stdin,h):
    """Exercise the proof checks directly. The old terminal digest alone would also reject these."""
    jobs=[]
    def edit(path,value,match):
        d=deepcopy(doc)
        p=d
        for key in path[:-1]:
            p=p[key]
        old=p[path[-1]]
        p[path[-1]]=value(old)
        c.need(old!=p[path[-1]],"mutation was a no-op")
        try:
            replay.validate(d,stdin,h)
        except c.Invalid as exc:
            c.need(match in str(exc),"unexpected rejection for "+str(path)+" received "+str(exc))
            jobs.append(path)
        else:
            raise c.Invalid("accepted invalid "+str(path))
    edit(["input"],changed,"driver or source identity")
    edit(["launcher_patch"],changed,"driver or source identity")
    edit(["sources","bundle","scripts/local.py"],changed,"driver or source identity")
    for name in ("scripts/batch_prompts.py","scripts/oss_answer.py",*c.CHAT_TESTS):
        edit(["sources","bundle",name],changed,"driver or source identity")
    edit(["drivers","observe.py"],changed,"driver or source identity")
    edit(["runs",-1,"smoke"],changed,"unmodified command output")
    edit(["runs",-1,"flags",0],lambda _:"--wrong","launch flags")
    edit(["runs",-1,"controls","LLMCPU_TEST_SLOT_LOGITS"],lambda _:"0","controls")
    edit(["runs",-1,"slots",0,"n_ctx"],lambda n:n+1,"slot capability")
    edit(["runs",-1,"masks"],lambda _: [[0]],"CPU placement")
    edit(["runs",-1,"views"],lambda v:v[:-1],"missing graph")
    edit(["runs",-1,"delivery_count"],lambda n:n+1,"delivery count")
    edit(["runs",-1,"rows",0,"samples"],changed,"different samples")
    edit(["runs",-1,"rows",0,"scores",0],changed,"FP32 mismatch")
    edit(["runs",-1,"rows",-1,"response"],changed,"different response")
    if doc["cfg"]["case"]!="queue":
        edit(["runs",-1,"emitted",0,0],lambda x:x+1,"ordered output timing")
        edit(["runs",-1,"rows",0,"reuse"],lambda _:True,"cached")
    if doc["cfg"]["case"]=="final":
        edit(["runs",-1,"status",1],lambda _:"complete","final statuses")
    edit(["result","prior","fp32"],lambda n:n+1,"result")
    return len(jobs)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--log",type=Path)
    p.add_argument("--server-sha",required=True)
    p.add_argument("--prior-sha",default=c.PRIOR)
    p.add_argument("--mutations",action="store_true",help="Run separate corruption checks after validation")
    args=p.parse_args()
    log=args.log or Path(str(args.report).removesuffix(".gz")).with_suffix(".log")
    data=raw(args.report)
    doc,stdin,h=verify(data,raw(log),args.server_sha,args.prior_sha)
    cfg=doc["cfg"]
    print("VERIFIED",args.report.name,c.sha(data),cfg["model"],cfg["case"],cfg["window"],
          "restricted" if cfg["avx2"] else "auto",doc["result"]["prior"]["fp32"],"FP32 per arm")
    if args.mutations:
        print("REJECTED",mutations(doc,stdin,h),"altered observations")


if __name__=="__main__":
    try:
        main()
    except c.Invalid as exc:
        sys.exit("INVALID "+str(exc))
