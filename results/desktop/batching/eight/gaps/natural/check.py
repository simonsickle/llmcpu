"""Verify natural-stop queues, per-slot logits, EOS, work and paired client clocks offline."""
from argparse import ArgumentParser
from collections import Counter, deque
import json
from pathlib import Path
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
STUDY=next(d for d in (HERE.parent/"study",HERE.parent) if (d/"clockcheck.py").is_file())
sys.path.insert(0,str(STUDY))
import cases as c
from cases import need
import clockcheck as ck
import verify as v
from verify import equal

# First 16 match the eight-slot natural-stop set. All prompts are separate chats.
QUESTIONS=(
    ("city","Reply with one word. What is the capital of France?",32),
    ("count","Count from 1 to 100 in English words, separated by commas.",11),
    ("word","Answer with only the word OK.",32),
    ("plan","Give seven steps for planting a tomato seed.",13),
    ("math","Only return the number. What is 2 + 2?",32),
    ("names","List all months of the year in alphabetical order.",8),
    ("bool","Is water wet? Reply with yes or no.",32),
    ("days","Name the seven days of the week, then explain each name.",7),
    ("two","Reply with one word. What color is a clear daytime sky?",32),
    ("seasons","Give a paragraph about how each season differs.",15),
    ("result","What is 14 times 7? Reply with the number only.",32),
    ("spanish","Explica cómo cultivar tomates, paso por paso.",10),
    ("flag","In one word, is Paris in France?",32),
    ("poem","Write a five stanza poem about crossing a bridge.",14),
    ("say","Return only the word BLUE.",32),
    ("ideas","Suggest ten activities for a rainy day.",9),
    ("python","Python prints what? Answer only the output.\nprint(sum([4, 7, 9]))",24),
    ("french","Donne trois idées de repas sans viande.",13),
    ("japanese","日本の首都はどこですか。都市名だけで答えてください。",24),
    ("sort","Write a short Python function to sort records by date.",17),
    ("german","Wie heißt die Hauptstadt von Italien? Nur der Name.",24),
    ("sql","Give a SQL query that counts books per author.",16),
    ("emoji","Return just the emoji for a green apple.",20),
    ("portuguese","Escreva cinco maneiras de economizar água.",11),
    ("length","Answer with an integer. In Python, what is len('café')?",24),
    ("json","Return JSON with keys name, color and height for a sunflower.",15),
    ("arithmetic","Responde solo con un número. ¿Cuánto es 42 dividido por 6?",20),
    ("ideas2","Describe three ways to reduce noise in an office.",12),
    ("lang","Which language is 'bonjour'? One word.",24),
    ("chinese","列出五种常见的水果，并介绍每一种。",14),
    ("regex","Give only a regex that matches exactly three digits.",20),
    ("reorder","Put the following names in alphabetical order. Maya, Jo, Anna, Kai.",15),
)
PROBE=("probe","Answer only YES. Is 3 greater than 1?",4)
ALL=(*QUESTIONS,PROBE)
KEYS=[k for k,_,_ in QUESTIONS]
CAPS={k:n for k,_,n in ALL}
CHAT="tests/slot_natural.py"
CHAT_SHA="0139fd6489ad79d035915e86029d1ea124a6b4ce87eaa851bc955096e813dcf0"


def metadata(alias,server,source):
    m=v.metadata("rows",alias,"full",server,source,False)
    m.update(format="gapchat62-1",profile="natural",chat_sha256=CHAT_SHA,questions_sha256=c.digest(ALL))
    m["tools"].update({k:c.sha((STUDY/k).read_bytes()) for k in ("clockcheck.py","timing.py")})
    m["tools"].update({k:c.sha((HERE/k).read_bytes()) for k in ("bench.py","check.py")})
    return m


def validate_inputs(data,width):
    need(type(data) is dict and set(data)==set(CAPS),"Chat inventory")
    ids={}
    for key,text,cap in ALL:
        item=data[key]
        p=item["prompt"]
        need(set(item)=={"tokens","prompt"} and type(p) is str and text in p and p!=text,
             "Missing user text or chat template for "+key)
        values=item["tokens"]
        need(c.valid_ids(values,width) and len(values)+cap+2<=256,"Context budget for "+key)
        ids[key]=values
    need(len({tuple(a) for a in ids.values()})==len(ALL),"Repeated chat inputs")
    return ids


def tasks(pair):
    # Keep the same rotation within each pair and its opposite-order partner.
    o=5*((pair-1)//2) if pair else 0
    return KEYS[o:]+KEYS[:o]


def stripped(row):
    return {k:x for k,x in row.items() if k not in ("slot","clock_ns")}


def rows(entry,m,ids,pair=0):
    arm=entry["arm"]
    slots=1 if arm=="solo" else 8
    equal(entry["controls"],(ck.controls if pair else v.controls)(arm,False),"Environment")
    equal(entry["flags"],v.flags(arm),"Server options")
    need(entry["input_digest"]==c.digest(ids),"Tokenization mismatch")
    equal(entry["submitted"],tasks(pair),"Wrong queue")
    work=entry["rows"]
    need(len(work)==len(KEYS) and {r["case"] for r in work}==set(KEYS),"Incomplete or duplicate deliveries")
    launch=[]
    for name,group in (("warm",entry["warm"]),("queue",work),("reset",entry["reset"])):
        if name!="queue":
            slots_expected=[i%slots for i in range(8)]
            if name=="reset": slots_expected.reverse()
            equal([(r["case"],r["slot"]) for r in group],[("probe",i) for i in slots_expected],"Warm/reset ownership")
        for row in group:
            key,s,tok=row["case"],row["slot"],row["tokens"]
            need(type(s) is int and 0<=s<slots and c.valid_ids(tok,m["width"]),"Slot or tokens")
            stop=row["stop"]
            cap=CAPS[key]
            need(stop in ("eos","limit") and (len(tok)==cap if stop=="limit" else len(tok)<=cap),
                 "Stop and cap for "+key)
            need(v.valid(row["text_sha256"]),"Missing response digest")
            expected=dict(case=key,slot=s,prompt_n=len(ids[key]),output_n=len(tok),cap=cap,tokens=tok,
                          input_sha256=c.digest(ids[key]),output_sha256=c.digest(tok),
                          text_sha256=row["text_sha256"],stop=stop)
            if name=="queue" and pair: expected["clock_ns"]=row["clock_ns"]
            equal(row,expected,"Corrupt response for "+key)
            launch.append((name,row))
    first={}
    ranks=[-1]*slots
    for row in work:
        slot=row["slot"]
        rank=entry["submitted"].index(row["case"])
        first.setdefault(slot,row["case"])
        need(rank>ranks[slot],"Out of order reuse on one client")
        ranks[slot]=rank
    need(first==dict(enumerate(entry["submitted"][:slots])),"Missing initial client assignment")
    need({row["stop"] for row in work}=={"eos","limit"},"Need both natural and capped responses")
    output=sum(r["output_n"] for r in work)
    calls=entry["metrics"]["calls"]
    equal(entry["metrics"],dict(calls=calls,prompt=sum(r["prompt_n"] for r in work),tokens=output),"Token accounting")
    need(type(calls) is int and len(work)<=calls<=output<=len(work)+slots*(calls-len(work)) and
         (calls==output)==(slots==1),"Unrealistic decode counters or no batching")
    markers=entry["kernels"]
    need(markers==sorted(set(markers)) and "llmcpu greedy AVX2" in markers and
         any(x.startswith("llmcpu Q") and x.endswith("AVX-512 VNNI") for x in markers),"CPU dispatch")
    equal(entry["ordered"],int(slots==8),"Ordered projection")
    need(type(entry["eight"]) is int and entry["eight"] in (0,int(slots==8)),"Eight-row marker")
    return launch


def scores(entry,m,ids):
    need(set(entry)=={"arm","warm","rows","reset","metrics","kernels","controls","flags","submitted",
                     "ordered","eight","trace","delivered","input_digest"},"Unexpected score evidence")
    launch=rows(entry,m,ids)
    arm=entry["arm"]
    slots=1 if arm=="solo" else 8
    pending=[deque() for _ in range(slots)]
    vectors=[[] for _ in launch]
    delivered=[]
    for index,(phase,row) in enumerate(launch):
        delivered.extend(row["tokens"])
        pending[row["slot"]].extend((index,i) for i in range(row["output_n"]))
    actual=entry["delivered"]
    need(c.valid_ids(actual,m["width"]) and (actual==delivered if slots==1 else Counter(actual)==Counter(delivered)),
         "Different native deliveries")
    trace=deque(entry["trace"])
    active=set()
    done=set()
    widths=Counter()
    masks=Counter()
    completed=live=0
    while trace:
        words=trace.popleft().split()
        need(words[:3]==["llmcpu","slots","view"] and len(words)==10,"Expected graph header")
        mode,n,first,start,prompt,w,pp=map(int,words[3:])
        need(mode==(0 if slots==1 else 8) and 0<=first<slots and prompt in (0,1),"Wrong policy or slot")
        owners=[first]
        if prompt:
            need(0<n==pp<=254 and start==0 and w==1,"Fragmented prompt")
        else:
            need(0<start<256 and 1<=n==w<=slots and pp==0,"Malformed generation")
            if w>1:
                need(trace,"Missing projection")
                if trace[0].startswith("llmcpu gaps "):
                    tag=trace.popleft().split()
                    need(arm=="gaps" and tag[:4]==["llmcpu","gaps","rows",str(w)] and len(tag)==w+4,
                         "Unexpected gap marker")
                    owners=list(map(int,tag[4:]))
                    need(owners==sorted(set(owners)) and owners[0]==first and owners[-1]<slots and
                         owners[-1]-first+1>w,"Invalid gap owners")
                    masks[tuple(owners)]+=1
                else:
                    need(first+w<=slots,"Contiguous group outside pool")
                    owners=list(range(first,first+w))
                need(trace and trace.popleft()==f"llmcpu slots order {w} 3","Missing projection")
        for j,s in enumerate(owners):
            tokens=trace.popleft().split() if trace else []
            need(tokens[:3]==["llmcpu","slots","scores"] and len(tokens)==8 and v.valid(tokens[-1]),
                 "Missing FP32 digest")
            who,pos,p,vocab=map(int,tokens[3:7])
            need(who==s and p==prompt and vocab==m["width"] and pending[s],"Wrong score owner or width")
            index,i=pending[s].popleft()
            phase,row=launch[index]
            need((i==0)==bool(prompt) and pos==row["prompt_n"]-1+i and pos<256,"History or prompt position")
            if phase!="queue":
                need(index==completed and w==1,"Probe crossed queue or another probe")
            else:
                need(8<=completed<8+len(KEYS),"Queue crossed a probe")
                if j==0: widths[w]+=1
            if prompt:
                need(n==row["prompt_n"] and s not in active,"Wrong prompt size or reused active slot")
                if phase=="queue" and s in done and active: live+=1
                active.add(s)
            else:
                need(s in active and (j or pos==start),"Wrong first position or missing prompt")
            vectors[index].append(tokens[-1])
            if i+1==row["output_n"]:
                active.remove(s)
                completed+=1
                if phase=="queue": done.add(s)
    need(not active and not any(pending) and completed==len(launch),"Incomplete score history")
    need(sum(widths.values())==entry["metrics"]["calls"] and
         sum(w*n for w,n in widths.items())==entry["metrics"]["tokens"],"Graph counts")
    equal(entry["eight"],int(8 in widths),"Eight-row trace")
    need((live>0)==(slots==8),"No reuse while another request ran")
    need(bool(masks)==(arm=="gaps"),"No separated slot graph")
    by_key={}
    for (_,row),fp in zip(launch,vectors,strict=True):
        pair=(stripped(row),fp)
        equal(by_key.setdefault(row["case"],pair),pair,"Probe mismatch after reuse")
    return dict(**entry["metrics"],rows=len(delivered),fp32=len(delivered)*m["width"],refills=live,
                eos=sum(row["stop"]=="eos" for row in entry["rows"]),
                probes=len(launch)-len(KEYS),widths={str(k):n for k,n in sorted(widths.items())},
                masks={" ".join(map(str,k)):n for k,n in sorted(masks.items())}),by_key


def evaluate(doc):
    m=doc["meta"]
    equal(m,metadata(m["alias"],m["server_sha256"],m["source"]),"Metadata")
    ids=validate_inputs(doc["inputs"],m["width"])
    stats={}
    for arm,entry in zip(c.ARMS,doc["launches"],strict=True):
        need(arm==entry["arm"],"Arm order")
        stats[arm],outputs=scores(entry,m,ids)
        if arm=="solo": gold=outputs
        else:
            for key in CAPS: equal(outputs[key],gold[key],f"{arm} answer or score changed for {key}")
    return stats,{k:row for k,(row,_) in gold.items()}


def proof(body):
    doc=v.read(body)
    need(set(doc)=={"meta","launches","inputs","result"},"Missing score capture")
    stats,gold=evaluate(doc)
    equal(doc["result"],stats,"Changed score comparison")
    return c.sha(body),doc["meta"],doc["inputs"],gold,stats


def timed_meta(h,m,pairs):
    list(ck.order(pairs))
    return dict(format="gapchat-time62-1",proof_sha256=h,profile=m,pairs=pairs,clock="perf_counter")


def timed_launch(entry,m,ids,gold,pair,arm):
    equal([entry["pair"],entry["arm"]],[pair,arm],"Pair or arm order")
    need(set(entry)=={"pair","arm","warm","rows","reset","metrics","kernels","controls","flags","submitted",
                     "ordered","eight","wall_ns","input_digest"},"Unexpected timed evidence")
    for _,row in rows(entry,m,ids,pair):
        equal(stripped(row),gold[row["case"]],"Chat output changed for "+row["case"])
    durations={}
    waits=[]
    finishes=[]
    closed={}
    live=0
    prev=-1
    for row in entry["rows"]:
        key,s=row["case"],row["slot"]
        need(type(row["clock_ns"]) is list and len(row["clock_ns"])==2,"Missing request clocks")
        a,b=row["clock_ns"]
        need(type(a) is type(b) is int and 0<=a<b<10**12 and prev<=a and a>=closed.get(s,0),
             "Invalid request clock or concurrent reuse of the same slot")
        if s in closed and any(t["slot"]!=s and t["clock_ns"][0]<a<t["clock_ns"][1] for t in entry["rows"]):
            live+=1
        closed[s]=b
        prev=a
        waits.append(a)
        finishes.append(b)
        durations[key]=b-a
    wall=max(finishes)
    equal(entry["wall_ns"],wall,"Last HTTP response")
    need(live,"No concurrent refill")
    def p95(x):
        # Nearest rank 31 of 32.
        return sorted(x)[30]
    return dict(wall=wall,calls=entry["metrics"]["calls"],refills=live,
                latency=median(durations.values()),p95_latency=p95(durations.values()),wait=median(waits),
                p95_wait=p95(waits),finish=median(finishes),p95_finish=p95(finishes),by_key=durations)


def summary(entries,m,inputs,gold,pairs):
    ids=validate_inputs(inputs,m["width"])
    groups=[{} for _ in range(pairs)]
    for entry,(pair,arm,_) in zip(entries,ck.order(pairs),strict=True):
        groups[pair-1][arm]=timed_launch(entry,m,ids,gold,pair,arm)
    def rate(arm,n):
        return median(n*1e9/g[arm]["wall"] for g in groups)
    total=sum(gold[k]["output_n"] for k in KEYS)
    requests=len(KEYS)
    per_request={}
    for k in KEYS:
        paired=ck.paired([{a:r["by_key"] for a,r in group.items()} for group in groups],k,1e6)
        per_request[k]=dict(prompt=gold[k]["prompt_n"],tokens=gold[k]["output_n"],stop=gold[k]["stop"],
                            latency_ms=paired)
    # Some waits approach zero. Report ratios only for strictly positive measures.
    return dict(requests=requests,tokens=total,eos=sum(gold[k]["stop"]=="eos" for k in KEYS),
                wall_s=ck.paired(groups,"wall",1e9),calls=ck.paired(groups,"calls",1),
                rates={arm:dict(requests_s=rate(arm,requests),ids_s=rate(arm,total),
                                refills=median(g[arm]["refills"] for g in groups),
                                wait_ms=median(g[arm]["wait"] for g in groups)/1e6,
                                p95_wait_ms=median(g[arm]["p95_wait"] for g in groups)/1e6) for arm in (ck.A,ck.B)},
                **{k+"_ms":ck.paired(groups,k,1e6) for k in ("latency","p95_latency","finish","p95_finish")},
                per_request=per_request)


def check_timing(body,proof_body):
    h,m,inputs,gold,_=proof(proof_body)
    doc=v.read(body)
    need(set(doc)=={"meta","launches","summary"},"Incomplete paired timings")
    pairs=doc["meta"]["pairs"]
    equal(doc["meta"],timed_meta(h,m,pairs),"Wrong score linkage")
    data=summary(doc["launches"],m,inputs,gold,pairs)
    equal(doc["summary"],data,"Changed latency, throughput or pair arithmetic")
    return data


def brief(data):
    return {k:r for k,r in data.items() if k!="per_request"}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--proof",type=Path)
    a=p.parse_args()
    body=a.report.read_bytes()
    data=brief(check_timing(body,a.proof.read_bytes())) if a.proof else proof(body)[-1]
    print("Verified",c.sha(body),json.dumps(data,sort_keys=True))
