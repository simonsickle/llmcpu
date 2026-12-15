"""Model-free verification of live GPT-OSS width-two lookup requests."""
from hashlib import sha256
from functools import lru_cache
from pathlib import Path
import json
import math
import re
from statistics import median

HERE = Path(__file__).resolve().parent
WU = 201088
PIN = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
PINS = {"control":"0229828c82a2dcee1cc1b0423f98a2542a726f9c0b8d93180121f569a4fb473f",
        "proof":"cebab919bc9530065c29ef7b098e794af99c32fc01dd59f8167244d2414875e3"}
WIDTHS = (0,64,160,320,480,960)
BUILD_DATA = json.loads((HERE/"build.json").read_bytes())
SERVER = BUILD_DATA["outputs"]["llama-server"]
BUILD = sha256(json.dumps(BUILD_DATA,sort_keys=True,separators=(",",":")).encode()).hexdigest()
CASES = ("database","weather","merge")
MAX = {"database":64,"weather":64,"merge":96}
DELIVERY="llmcpu delivered "
BATCH="llmcpu verified batch "
GRAPH="llmcpu mxexact graph "
INPUT="llmcpu mxexact input "
VIEW="llmcpu slots view "
SCORE="llmcpu slots scores "
CONFIG="llmcpu mxexact configured "
ORDER="llmcpu verification order 15"
TRACE=(DELIVERY,BATCH,"llmcpu mxexact ","llmcpu slots ","llmcpu verification order ")
PRODUCTS={"llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI","llmcpu greedy AVX2"}


def need(ok,why):
    if not ok: raise ValueError(why)


def unique(items):
    d=dict(items)
    need(len(d)==len(items),"Duplicate field")
    return d


def parse(raw):
    def invalid(x): raise ValueError("Non-finite number "+x)
    return json.loads(raw,object_pairs_hook=unique,parse_constant=invalid)


def exact(a,b,why):
    def key(x):return json.dumps(x,sort_keys=True,allow_nan=False)
    need(key(a)==key(b),why)


def reference(root,key,n):
    need(key in CASES and type(n) is int and 4<=n<=MAX[key],"Unknown case or steps")
    docs={}
    for stem,digest in PINS.items():
        raw=(root/"results/desktop/oss-assistant/raw"/(stem+".json")).read_bytes()
        need(sha256(raw).hexdigest()==digest,"Changed fixed history "+stem)
        docs[stem]=parse(raw)
    a,b=docs["control"],docs["proof"]
    need(a["model_sha256"]==b["target"]==PIN and b["control"]==PINS["control"],"Wrong target")
    task,=[r for r in a["requests"] if r["key"]==key]
    direct,=[r for r in b["runs"] if r["mode"]=="D" and r["key"]==key]
    need(all(g["guess"]==[] and len(g["rows"])==1 for g in direct["groups"]),"Speculative oracle")
    results=[direct["first"]]+[g["rows"][0] for g in direct["groups"]]
    need([v[0] for v in results]==task["output"] and len(results)==MAX[key],"Historical target drift")
    return dict(key=key,text=task["text"],prompt=task["prompt"],output=task["output"][:n],
                scores=[v[1] for v in results[:n]])


def guess(prefix,last):
    # Independent equivalent of llmcpu::continuation with minimum 3 and one proposed token.
    best,proposal=2,None
    for pos in range(len(prefix)-1,2,-1):
        if prefix[pos-1]!=last:continue
        size=1
        while size<min(32,pos) and prefix[pos-1-size]==prefix[-size]:
            size+=1
        if size>best:
            best,proposal=size,prefix[pos]
            if size==32:break
    return proposal


def plan(task,direct):
    return planned(tuple(task["prompt"]),tuple(task["output"]),direct)


@lru_cache(maxsize=16)
def planned(prompt,output,direct):
    p,o=list(prompt),list(output)
    frames=[(p,0,True,1)]
    i=0
    while i+1<len(o):
        offer=None if direct or i+2>=len(o) else guess(p+o[:i],o[i])
        ids=[o[i]] if offer is None else [o[i],offer]
        count=1+int(offer==o[i+1])
        frames.append((ids,len(p)+i,False,count))
        i+=count
    return tuple((tuple(ids),start,pp,count) for ids,start,pp,count in frames)


def counts(frames):
    proposed=sum(len(ids)==2 and not pp for ids,_,pp,_ in frames)
    accepted=sum(count==2 for _,_,_,count in frames)
    return [proposed,accepted]


def inspect_row(row,task,arm,proof):
    direct=arm=="direct"
    width=0 if direct else int(arm)
    need(width in WIDTHS and (direct or str(width)==arm),"Bad arm")
    frames=plan(task,direct)
    sent,hits=counts(frames)
    need(direct or sent>0,"No eligible verification workload")
    need(set(row)=={"events","kernels","ids","prompt_n","offered","accepted","text_sha256",
                   "setup_s","wall_s","ttft_s","predicted_ms","prompt_ms","cache_n"},"Request fields")
    exact(row["ids"],task["output"],"Client IDs differ from independent target")
    exact([row["offered"],row["accepted"],row["prompt_n"],row["cache_n"]],
          [sent,hits,len(task["prompt"]),0],"Draft or prompt counts")
    need(row["kernels"]==sorted(PRODUCTS),"Missing CPU dispatch")
    need(re.fullmatch("[0-9a-f]{64}",row["text_sha256"]),"Response hash")
    for k in ("setup_s","wall_s","ttft_s","predicted_ms","prompt_ms"):
        need(type(row[k]) in (float,int) and 0<row[k]<math.inf,"Invalid "+k)
    need(row["wall_s"]>row["ttft_s"],"Invalid timing")
    events=row["events"]
    announcement=f"{CONFIG}{width} proof {int(proof)}"
    need(events.count(announcement)==1 and events.count(ORDER)==int(sent>0),"Selector or order marker")
    lines=[s for s in events if s not in (announcement,ORDER)]
    # The stock speculative server runs a two-zero startup sequence to test rollback.
    # That graph has no committed prefix, so every selector must keep width zero.
    if not direct and proof:
        startup=[INPUT+"0 0",INPUT+"1 0",GRAPH+"2 0 0 0 0 0 207 9"]
        need(lines[:3]==startup,("Wrong rollback probe",lines[:4]))
        lines=lines[3:]
    pos=0
    def read(want):
        nonlocal pos
        need(pos<len(lines) and lines[pos]==want,("Trace",arm,pos,want,lines[pos:pos+2]))
        pos+=1
    discarded=[]
    consumed=0
    for ids,start,pp,deliver in frames:
        size=len(ids)
        verifying=not pp and size==2
        if proof:
            read(f"{VIEW}0 {size} 0 {start} {int(pp)} {1 if pp else size} {size if pp else 0}")
            for index,token in enumerate(ids):
                read(f"{INPUT}{index} {token}")
            before=128 if size>=32 else 0
            actual=width if verifying else before
            attr=f"{start} 2 15" if verifying else "0 0 0"
            split="207 9" if pp else "216 0"
            read(f"{GRAPH}{size} {attr} {before} {actual} {split}")
        if verifying: read(BATCH+"2")
        if proof:
            for j in range(1 if pp else size):
                absolute=len(task["prompt"])-1 if pp else start+j
                head=f"{SCORE}0 {absolute} {int(pp)} {WU} "
                if j<deliver:
                    read(head+task["scores"][consumed+j])
                else:
                    need(pos<len(lines) and lines[pos].startswith(head),"Missing discarded score")
                    digest=lines[pos][len(head):]
                    need(re.fullmatch("[0-9a-f]{64}",digest),"Bad discarded digest")
                    read(head+digest)
                    discarded.append([absolute,ids[j],digest])
        for token in task["output"][consumed:consumed+deliver]:
            read(DELIVERY+str(token))
        consumed+=deliver
    need(consumed==len(task["output"]) and pos==len(lines),("Trailing evidence",lines[pos:pos+3]))
    return discarded


def order(base,trial,n):
    need(base in ("direct","0","64") and trial in tuple(map(str,WIDTHS)) and base!=trial and
         type(n) is int and n in (2,4,8),"Use two, four or eight balanced pairs")
    return [[base,trial] if i%4 in (0,3) else [trial,base] for i in range(n)]


def statistics(pairs,base,trial):
    result={}
    for metric,get in (("wall_s",lambda r:r["wall_s"]),("ttft_s",lambda r:r["ttft_s"]),
                       ("decode_s",lambda r:r["wall_s"]-r["ttft_s"])):
        before=[get(p[base]) for p in pairs]
        after=[get(p[trial]) for p in pairs]
        ratios=[a/b for a,b in zip(before,after)]
        first=[next(iter(p))==base for p in pairs]
        result[metric]=dict(base=median(before),trial=median(after),ratios=ratios,median=median(ratios),
                            wins=sum(r>1 for r in ratios),
                            base_first=median(r for r,t in zip(ratios,first) if t),
                            trial_first=median(r for r,t in zip(ratios,first) if not t))
    return result


def verify(doc,task,proof_raw=None):
    need(set(doc)=={"meta","scores","baseline","trial","proof_sha256","rounds","summary"},"Report keys")
    m=doc["meta"]
    need(set(m)=={"case","steps","server_sha256","source_sha256","model_sha256","control_sha256",
                   "history_sha256","workers","context","layout","minimum","max_draft","version"},"Metadata")
    exact([m[k] for k in ("case","steps","model_sha256","control_sha256","history_sha256","workers","context",
                          "layout","minimum","max_draft","version")],
          [task["key"],len(task["output"]),PIN,PINS["control"],PINS["proof"],[0,2,4],1024,"mapped",3,1,2],"Trial settings")
    need(m["server_sha256"]==SERVER and m["source_sha256"]==BUILD,"Build identity")
    groups=doc["rounds"]
    scored=doc["scores"]
    need(type(scored) is bool,"Report type")
    baseline=None
    if scored:
        need(doc["proof_sha256"] is doc["baseline"] is doc["trial"] is doc["summary"] is None and
             len(groups)==1 and list(groups[0])[:2]==["direct","0"] and len(groups[0])>=3,"Missing controls")
        schedule=[list(groups[0])]
    else:
        need(proof_raw and sha256(proof_raw).hexdigest()==doc["proof_sha256"],"Proof bytes")
        old=parse(proof_raw)
        need(old["scores"] and old["meta"]==m,"Changed proof identity")
        verify(old,task)
        schedule=order(doc["baseline"],doc["trial"],len(groups))
        need(all(arm in old["rounds"][0] for arm in schedule[0]),"Missing arm proof")
        baseline=old["rounds"][0]["direct"]["text_sha256"]
    stale=None
    for group,expected in zip(groups,schedule,strict=True):
        need(list(group)==expected,"Changed launch order")
        for arm,row in group.items():
            discarded=inspect_row(row,task,arm,scored)
            baseline=baseline or row["text_sha256"]
            need(row["text_sha256"]==baseline,"Response bytes changed")
            if arm!="direct" and scored:
                if stale is None: stale=discarded
                need(discarded==stale,"Discarded score or history changed")
    if not scored:
        exact(doc["summary"],statistics(groups,doc["baseline"],doc["trial"]),"Summary changed")
    return stale


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--proof",type=Path)
    p.add_argument("--repo",type=Path,default=Path("."))
    args=p.parse_args()
    doc=parse(args.report.read_bytes())
    m=doc["meta"]
    task=reference(args.repo,m["case"],m["steps"])
    discarded=verify(doc,task,args.proof.read_bytes() if args.proof else None)
    print(m["case"],counts(plan(task,False)),"offered/accepted",len(discarded or []),"discarded rows checked",
          doc["summary"] or "scores verified")
