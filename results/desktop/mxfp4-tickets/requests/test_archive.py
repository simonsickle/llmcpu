"""Exercise transcript checks and negative controls on in-memory fixtures only."""
import argparse
import json
from pathlib import Path

import archive as package
import audit as a
from test_audit import simulate


def reject(fun):
    try:
        fun()
    except ValueError:
        return
    raise RuntimeError("Accepted a changed fixture")


def sample(task,scored,raw=None):
    case=task["key"]
    n=len(task["output"])
    meta=dict(case=case,steps=n,server_sha256=a.SERVER,source_sha256=a.BUILD,
              control_sha256=a.PINS["control"],history_sha256=a.PINS["proof"],
              model_sha256=a.PIN,layout="mapped",context=1024,workers=[0,2,4],
              minimum=3,max_draft=1,version=2)
    if scored:
        widths=["direct","0","64"] if n==10 else ["direct","0","64","160","480"]
        rounds=[{arm:simulate(task,arm,True) for arm in widths}]
        return dict(meta=meta,scores=True,rounds=rounds,baseline=None,trial=None,proof_sha256=None,summary=None)
    widths=a.order("0","64",4)
    rounds=[{arm:simulate(task,arm,False) for arm in group} for group in widths]
    return dict(meta=meta,scores=False,rounds=rounds,baseline="0",trial="64",
                proof_sha256=package.digest(raw),summary=a.statistics(rounds,"0","64"))


def pair(name,doc):
    raw=(json.dumps(doc,allow_nan=False,indent=2)+"\n").encode()
    return raw,package.transcript(name,doc,raw)


def check(repo):
    package.links()
    package.rejection(repo)
    p=package.PREFIX
    name=p+"smoke"
    task=a.reference(repo,"database",10)
    doc=sample(task,True)
    item=pair(name,doc)
    verify=lambda data:package.check(name,data,{},repo)
    result=verify(item)
    a.need(result["lookup_calls"]==6 and result["committed_fp32_per_arm"]==2010880,"Pilot totals")
    reject(lambda:verify((item[0],item[1]+b"\n")))
    reject(lambda:package.profile(p+"scores-database",doc))
    trace=doc["rounds"][0]["64"]["events"]
    i=next(i for i,s in enumerate(trace) if "graph 32 " in s)
    trace[i]=trace[i].replace("207 9","216 0")
    reject(lambda:verify(pair(name,doc)))
    task=a.reference(repo,"weather",64)
    score=p+"scores-weather"
    data={score:pair(score,sample(task,True))}
    proof=package.check(score,data[score],data,repo)
    time=p+"time-64-weather"
    doc=sample(task,False,data[score][0])
    item=pair(time,doc)
    result=package.check(time,item,data,repo)
    a.need(proof["lookup_calls"]==50 and result["timing"]["wall_s"]["median_saved_s"]==1,
           "Weather totals")
    a.need(result["timing"]["decode_s"]["wins"]==4,"Post-first timings")
    a.need(b"1.1000" in package.render({score:proof,time:result}),"Paired ratio")
    reject(lambda:package.check(time,item,{},repo))
    reject(lambda:package.profile(p+"time-480-weather",doc))
    doc["proof_sha256"]="0"*64
    reject(lambda:package.check(time,pair(time,doc),data,repo))
    print("Rejection, crop, transcript, proof identity, labels and timing checks passed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path("."))
    check(parser.parse_args().repo)
