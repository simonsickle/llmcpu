"""Verify physical owners, per-slot positions, ordinary chat replies and complete FP32 row digests."""
from argparse import ArgumentParser
from collections import Counter, deque
import json
from pathlib import Path

import work as w
from work import equal, need


def header(entry,m,arm,ctx,ids,timed):
    equal([entry["arm"],entry["ctx"],entry["input_digest"]],[arm,ctx,w.digest(ids)],"Wrong launch")
    equal(entry["controls"],w.controls(m,arm,timed),"Unexpected environment")
    equal(entry["flags"],w.flags(m,arm,ctx),"Wrong server or cache shape")
    equal(entry["ordered"],int(arm!="solo"),"Wrong projection")
    kernels=entry["kernels"]
    need(kernels==sorted(set(kernels)) and kernels and all(k.startswith("llmcpu ") for k in kernels),"Missing CPU trace")
    if m["isa"]=="auto":
        need("llmcpu greedy AVX2" in kernels and any(k.startswith("llmcpu Q") and k.endswith("AVX-512 VNNI")
              for k in kernels),"Missing VNNI or greedy marker")
    else:
        need(any("AVX2" in k for k in kernels) and not any("VNNI" in k or "AVX-512" in k for k in kernels),
             "Wrong fallback ISA")


def fields(row):
    return {k:v for k,v in row.items() if k not in ("slot","clock_ns")}


def check_rows(phase,jobs,rows,arm,m,ids,timed=False):
    count=1 if arm=="solo" else 4
    natural=phase=="natural"
    keys=[j[0] for j in jobs]
    taskmap={j[0]:j for j in jobs}
    need(len(rows)==len(jobs),"Request count in "+phase)
    if natural:
        need({r["case"] for r in rows}==set(keys),"Missing chat")
        first={}
        last=[-1]*count
        for r in rows:
            s,k=r["slot"],r["case"]
            need(type(s) is int and 0<=s<count and keys.index(k)>last[s],"Bad chat ownership")
            first.setdefault(s,k)
            last[s]=keys.index(k)
        need(first==dict(enumerate(keys[:count])),"Wrong initial queue")
        need({r["stop"] for r in rows}=={"eos","limit"},"Need both EOS and capped chats")
    else:
        equal([r["case"] for r in rows],keys,"Fixed wave order")
    for row in rows:
        k,s,n,cap=taskmap[row["case"]]
        tokens=row["tokens"]
        need(w.valid_ids(tokens,m["width"]),"Output IDs outside vocabulary")
        expected=dict(case=k,slot=row["slot"] if natural else 0 if count==1 else s,
                      prompt_n=len(ids[k]),input_sha256=w.digest(ids[k]),
                      tokens=tokens,output_n=len(tokens),output_sha256=w.digest(tokens))
        if natural:
            stop=row["stop"]
            need((len(tokens)==cap if stop=="limit" else len(tokens)<=cap) and w.valid(row["text_sha256"]),
                 "Wrong EOS, length or text for "+k)
            expected.update(cap=cap,stop=stop,text_sha256=row["text_sha256"])
        else: need(len(ids[k])==n and len(tokens)==cap,"Fixed lengths changed")
        if timed: expected["clock_ns"]=row["clock_ns"]
        equal(row,expected,"Invalid request or output for "+k)


def view(trace,arm,ctx):
    words=trace.popleft().split()
    need(len(words)==10 and words[:3]==["llmcpu","slots","view"],"Missing view")
    mode,n,first,start,prompt,outputs,pp=map(int,words[3:])
    slots=1 if arm=="solo" else 4
    need(mode==(0 if slots==1 else 2) and 0<=first<slots and prompt in (0,1),"Policy or first owner")
    owners=[first]
    sparse=False
    if prompt:
        need(0<n==pp<=ctx-2 and start==0 and outputs==1,"Split or batched prompt")
    else:
        need(0<start<ctx and 1<=n==outputs<=slots and pp==0,"Generation length or position")
        if n>1:
            need(trace,"Missing projection")
            if trace[0].startswith("llmcpu gaps "):
                sparse=True
                item=trace.popleft().split()
                need(arm=="gaps" and item[:4]==["llmcpu","gaps","rows",str(n)] and len(item)==n+4,
                     "Gap selector or width")
                owners=list(map(int,item[4:]))
                need(owners[0]==first and owners==sorted(set(owners)) and owners[-1]<slots and
                     owners[-1]-first+1>n,"Non-increasing, contiguous or invalid gap")
            else:
                need(first+n<=slots,"Contiguous graph exceeds pool")
                owners=list(range(first,first+n))
            need(trace and trace.popleft()==f"llmcpu slots order {n} 3","No ordered batch")
    return n,start,prompt,tuple(owners),sparse


def scores(entry,m,arm,ctx,ids):
    header(entry,m,arm,ctx,ids,False)
    need(set(entry)=={"arm","ctx","flags","controls","input_digest","waves","metrics","trace","ordered","kernels",
                     "delivered"},"Unexpected score launch fields")
    slots=1 if arm=="solo" else 4
    waves=w.waves(ctx)
    phases=list(waves)
    equal(list(entry["waves"]),phases,"Missing or reordered waves")
    pending=[deque() for _ in range(slots)]
    result={}
    all_ids=[]
    prompts=0
    for phase,jobs in waves.items():
        rows=entry["waves"][phase]
        check_rows(phase,jobs,rows,arm,m,ids)
        for row in rows:
            key,s=row["case"],row["slot"]
            result[key]=(fields(row),[])
            all_ids.extend(row["tokens"])
            prompts+=row["prompt_n"]
            pending[s].extend((phase,key,i) for i in range(row["output_n"]))
    actual=entry["delivered"]
    need(w.valid_ids(actual,m["width"]) and (actual==all_ids if slots==1 else Counter(actual)==Counter(all_ids)),
         "Native delivered-ID marker mismatch")
    trace=deque(entry["trace"])
    current=-1
    active=set()
    done=set()
    refills=0
    widths=Counter()
    full=Counter()
    gaps=Counter()
    late=Counter()
    crossed=set()
    sparse255=set()
    latest={}
    skipped_middle=0
    while trace:
        n,start,prompt,owners,sparse=view(trace,arm,ctx)
        widths[len(owners)]+=1
        phase=None
        for j,s in enumerate(owners):
            item=trace.popleft().split() if trace else []
            need(len(item)==8 and item[:3]==["llmcpu","slots","scores"] and w.valid(item[-1]),"Missing FP32 digest")
            owner,pos,pflag,width=map(int,item[3:7])
            need(s==owner and width==m["width"] and pending[s],"Invalid score owner or vocabulary")
            group,key,i=pending[s].popleft()
            need(phase in (None,group),"Graph crossed wave barrier")
            phase=group
            rank=phases.index(phase)
            need(rank==current or (rank==current+1 and not active),"Overlapping or reversed waves")
            current=rank
            row,vectors=result[key]
            need(prompt==pflag==int(i==0) and pos==row["prompt_n"]-1+i and 0<=pos<ctx,
                 f"{key} wrong token position {i} at {pos}")
            if prompt:
                need(n==row["prompt_n"] and s not in active,"Truncated prompt or active-slot reuse")
                if phase=="natural" and s in done and active: refills+=1
                active.add(s)
            else:
                need(s in active and (j>0 or start==pos),"Wrong continuation start")
            if phase in ("warm","reset"):
                need(len(active)==len(owners)==1,"Probe overlapped active work")
            if pos>=256:
                need(ctx==512 and len(owners)==1 and not sparse and phase in w.BOUNDARY,"Late row was grouped")
                late[key]+=1
                if pos==256: crossed.add(key)
            if sparse and pos==255: sparse255.add(key)
            if phase=="triple-023" and sparse and j==0 and owners==(0,2,3):
                need(latest.get(1,0)>=256,"Missing late unselected slot")
                skipped_middle+=1
            latest[s]=pos
            vectors.append(item[-1])
            if i+1==row["output_n"]:
                active.remove(s)
                if phase=="natural": done.add(s)
        if not prompt and owners==tuple(job[1] for job in waves[phase]): full[phase]+=1
        if sparse: gaps["".join(str(s) for s in owners)]+=1
    need(current==len(phases)-1 and not active and not any(pending),"Missing score history")
    count=sum(widths.values())
    equal(entry["metrics"],dict(prompt=prompts,tokens=len(all_ids),calls=count),"Metric mismatch")
    need(sum(n*v for n,v in widths.items())==len(all_ids),"Missing output rows")
    need((refills>0)==(slots==4),"Missing active chat refill")
    expected_late={k for phase in w.BOUNDARY for k,s,n,cap in waves.get(phase,())}
    need(set(late)==crossed==expected_late,"Boundary requests must reach 256")
    if arm=="gaps":
        need(set(w.MASKS)<=set(full),"Missed mask "+str(sorted(set(w.MASKS)-set(full))))
        if ctx==512:
            need(set(w.BOUNDARY)<=set(full) and skipped_middle>0,"Missed staggered boundary group")
            need(any(k.startswith("pair-13") for k in sparse255),"No indexed 1/3 graph reaching position 255")
    if slots==4: need(widths[4]>0,"Missing four-wide projection")
    def probe(k):
        row,vectors=result[k]
        return dict(row,case="probe"),vectors
    for phase in ("warm","reset"):
        for k,_,_,_ in waves[phase]: equal(probe(k),probe("warm-0"),"Changed isolated probe")
    return dict(**entry["metrics"],fp32=len(all_ids)*m["width"],full=dict(full),gaps=dict(gaps),
                widths={str(k):v for k,v in sorted(widths.items())},late=dict(late),sparse255=sorted(sparse255),
                skipped_middle=skipped_middle,refills=refills,eos=sum(result[k][0]["stop"]=="eos" for k in w.CHAT_KEYS)),result


def compare(rows,reference,name):
    need(rows.keys()==reference.keys(),"Missing request")
    for key,(answer,actual) in rows.items():
        original,gold=reference[key]
        equal(answer,original,name+" changed response "+key)
        if actual!=gold:
            index=next(i for i,(x,y) in enumerate(zip(actual,gold,strict=True)) if x!=y)
            raise ValueError(f"{name} changed complete score vector for {key} token {index}")


def evaluate(doc):
    m=doc["meta"]
    equal(m,w.metadata(m["alias"],m["weights"],m["isa"],m["server_sha256"],m["sources"]),"Metadata")
    ids=w.inputs(m,doc["inputs"])
    result={}
    refs={}
    order=[(ctx,a) for ctx in w.CONTEXTS for a in w.ARMS]
    for entry,(ctx,arm) in zip(doc["launches"],order,strict=True):
        stats,rows=scores(entry,m,arm,ctx,ids)
        result.setdefault(str(ctx),{})[arm]=stats
        if arm=="solo":
            if ctx==256: early=rows
            else: compare({k:rows[k] for k in early},early,"512 vs 256 solo")
            gold=rows
            refs[ctx]={k:x[0] for k,x in rows.items()}
        else:
            compare(rows,gold,f"{arm}/{ctx}")
    return result,refs


def proof(body):
    doc=w.read(body)
    need(set(doc)=={"meta","inputs","launches","result"},"Expected complete six-launch proof")
    stats,refs=evaluate(doc)
    equal(doc["result"],stats,"Different reconstructed score results")
    return w.sha(body),doc["meta"],doc["inputs"],refs,stats


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("path",type=Path)
    p.add_argument("--proof",type=Path)
    args=p.parse_args()
    body=args.path.read_bytes()
    if args.proof:
        import paired
        summary=paired.brief(paired.verify(body,args.proof.read_bytes()))
    else:
        summary={ctx:[r[k]["calls"] for k in w.ARMS] for ctx,r in proof(body)[-1].items()}
    print("Verified",args.path.name,w.sha(body),json.dumps(summary,sort_keys=True))
