"""Pure record checks for the two independently enabled JSON source proposals."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


BINARY="build/linux/bin/llama-server"
MODELS={
    "qwen3-0.6b": ("Qwen3-0.6B-Q8_0.gguf",639446688,
                    "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "qwen2.5-1.5b": ("qwen2.5-1.5b-instruct-q4_k_m.gguf",1117320736,
                      "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
}
CTX=2048
VOCAB=151936
MASK="0x15"
CPUS=(0,2,4)
# seed enabled, wide enabled, configured maximum
ARMS={"direct":(0,0,15),"schema":(0,0,15),"seed":(1,0,15),"wide":(0,1,63),"both":(1,1,63)}
ORDER=(("schema","wide","both","seed"),("wide","seed","schema","both"),
       ("seed","both","wide","schema"),("both","schema","seed","wide"))
TIMED=("list","labels")
CASES=("object","list","labels","reverse","clipped")
DELIVER="llmcpu delivered "
BATCH="llmcpu verified batch "
SCHEMA="llmcpu schema "
VIEW="llmcpu slots view "
SCORE="llmcpu slots scores "
TRACE=(DELIVER,BATCH,SCHEMA,VIEW,SCORE,"llmcpu row probe ","llmcpu row forecast ","llmcpu row tokens ")
HEX=r"[0-9a-f]{64}"


def need(ok,what):
    if not ok:
        raise ValueError(what)


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()


def parse(raw):
    result=json.loads(raw)
    need(encode(result)==raw,"Unexpected JSON encoding or duplicate key")
    return result


def proof_results(runs):
    summary={}
    for key,ref in runs["direct"].items():
        arms={}
        for arm,by_case in runs.items():
            item=by_case[key]
            need(item["identity"]==ref["identity"],arm+"/"+key+" changed IDs, text or termination")
            need(item["rows"]==ref["rows"],arm+"/"+key+" changed a committed score")
            p=item["proposal"]
            arms[arm]=dict(accepted=p["accepted"],offered=p["offered"],selected=item["selected"],
                           widths=[r[3] for r in p["trace"]])
        n=len(ref["rows"])
        summary[key]=dict(strict=ref["strict"],values=ref["values"],prompt=len(ref["identity"]["prompt"]),
                          answer=n,fp32_per_arm=n*VOCAB,trajectory=digest(encode([ref["identity"],ref["rows"]])),
                          arms=arms)
    return summary


def approved(summary):
    # Count gains only on tasks answered correctly even without drafting.
    return [k for k in TIMED if summary[k]["strict"] and
            all(summary[k]["arms"][arm]["selected"][tag]>0
                for tag in ("wide","seed") for arm in (tag,"both"))]


def times(rounds,keys):
    summary={}
    for name in (*TIMED,"total"):
        cases=keys if name=="total" else [name]
        views={}
        for arm in ORDER[0]:
            requests=[[r for r in group["runs"][arm]["rows"] if r["case"] in cases] for group in rounds]
            windows=[sum(r["wall_s"] for r in batch) for batch in requests]
            first=[sum(r["visible_s"] for r in batch) for batch in requests]
            gaps=[max((r["chunk_gap_max_ms"] or 0) for r in batch) for batch in requests]
            views[arm]=dict(seconds=windows,median_s=median(windows),visible_s=median(first),
                            median_max_gap_ms=median(gaps),worst_gap_ms=max(gaps))
            if arm=="schema":
                continue
            base=views["schema"]["seconds"]
            ratios=[a/b for a,b in zip(base,windows,strict=True)]
            early=[g["order"].index("schema")<g["order"].index(arm) for g in rounds]
            split=lambda first:median(r for i,r in enumerate(ratios) if early[i]==first)
            views[arm].update(ratios=ratios,median=median(ratios),schema_first=split(True),
                              other_first=split(False),combined=sum(base)/sum(windows),wins=sum(r>1 for r in ratios))
        summary[name]=dict(cases=cases,eligible=all(k in keys for k in cases),arms=views)
    return summary


def analyze(doc,pins,proof=None):
    phase=doc["phase"]
    cfg=doc["config"]
    need(cfg==config(cfg["model"],pins),"Launch settings")
    need((phase!="proof")==bool(proof),"Reference proof")
    reference=None
    if proof:
        original=parse(proof)
        need(original["phase"]=="proof" and cfg==original["config"] and digest(proof)==doc["proof_sha256"],
             "Different model, binary or reference")
        prior,reference=analyze(original,pins)
        need(prior==original["summary"],"Reference summary")
        if phase=="time":
            need(approved(prior),"No correct trial with accepted wider and earlier guesses")
    else:
        need(doc["proof_sha256"] is None,"Unexpected reference")
    for (order,names),group in zip(schedule(phase),doc["rounds"],strict=True):
        need(group["order"]==order and group["cases"]==names and set(group["runs"])==set(order),
             "Wrong rotation")
        runs={arm:audit_run(cfg,phase,arm,group["runs"][arm],names) for arm in order}
        if phase=="time":
            for arm,tests in runs.items():
                for key,item in tests.items():
                    old=reference[arm][key]
                    need(item["identity"]==old["identity"] and item["proposal"]==old["proposal"],
                         arm+"/"+key+" changed timing workload")
        else:
            result=proof_results(runs)
            if phase=="avx2":
                for key,item in result.items():
                    need(runs["direct"][key]["identity"]["prompt"]==reference["direct"][key]["identity"]["prompt"],
                         "Control input changed")
                    item["same_as_auto"]=item["trajectory"]==prior[key]["trajectory"]
    if phase=="time":
        return times(doc["rounds"],approved(prior)),None
    return result,runs


def validate(raw,pins,proof=None):
    obj=parse(raw)
    result,_=analyze(obj,pins,proof)
    need(obj["summary"]==result,"Summary differs from original evidence")
    return obj


def console(doc):
    lines=[doc["phase"]+" "+doc["config"]["model"]+" "+doc["config"]["server_sha256"]]
    if doc["phase"]=="time":
        for k,r in doc["summary"].items():
            lines.append(f"{k} eligible {r['eligible']} "+", ".join(
                f"{arm} {a['median_s']:.4f}s" for arm,a in sorted(r["arms"].items())))
    else:
        for k,r in sorted(doc["summary"].items()):
            lines.append(f"{k} {r['fp32_per_arm']} FP32 values per arm, values {r['values']} strict {r['strict']}")
        if doc["phase"]=="proof":
            lines.append("Eligible "+str(approved(doc["summary"])))
    lines.append("PASS "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


def tasks():
    # Same names, question, grammar and line check as scripts/bench_grammar.py.
    names=("Amina Bruno Clara Daniel Elena Fatima Gabriel Hugo Ingrid Jacob Kira Liam "
           "Maya Noah Olivia Pedro Quinn Rita Samuel Talia Umar Vera Willem Xavier").split()
    labels=("archive atlas audio batch beacon bridge bucket cache catalog channel check client "
            "cluster config connection console context core database debug device document engine "
            "event export field filter format function graph history index input kernel library loader").split()
    array={"type":"array","items":{"type":"string"}}
    prompt=("Turn this list into a JSON array of strings, one string per line. Preserve spelling and order. "
            "Return only the JSON.\n\n")
    obj={"type":"object","properties":{"city":{"type":"string"},"count":{"type":"integer"}},
         "required":["city","count"],"additionalProperties":False}
    rows="\n".join(names)
    return {
        "plain":("What is the capital of France? Reply with the city name only.",None,"Paris",64),
        "object":("Extract the city and count as JSON with keys city and count. "
                  "There were 19 blue crates in Zürich. Return JSON only.",obj,{"city":"Zürich","count":19},128),
        "list":(prompt+rows,array,names,256),
        "labels":(prompt+"\n".join(labels),array,labels,256),
        "reverse":("Reverse the order of these names. Reply with a JSON array of strings, one string per line. "
                   "Return only the JSON.\n\n"+"\n".join(names[:8]),array,names[:8][::-1],128),
        "clipped":(prompt+rows,array,names,27),
    }


TASKS=tasks()


def grade(item):
    name=item["case"]
    if item["finish"]!="stop":
        return False,False
    text=item["text"]
    expected=TASKS[name][2]
    if name=="plain":
        ok=text.strip().strip(".").strip().casefold()=="paris"
        return ok,ok
    try:
        ok=encode(json.loads(text))==encode(expected)
    except (ValueError,RecursionError):
        ok=False
    strict=ok and (name=="object" or sum('"' in line for line in text.splitlines())==len(expected))
    return ok,strict


def config(model,pins):
    rows=[line.split("  ",1) for line in pins.decode().splitlines()]
    hashes={path:h for h,path in rows}
    need(len(rows)==len(hashes) and all(re.fullmatch(HEX,h) for h in hashes.values()),"Invalid manifest")
    need(all(k in hashes for k in (BINARY,"scripts/local.py","src/desktop/CMakeLists.txt",
                                   "src/desktop/schema_forecast.hpp","src/desktop/suffix.cpp",
                                   "src/desktop/row_forecast.hpp")),"Incomplete source manifest")
    for script in ("run.py","schema_protocol.py"):
        need(digest(Path(__file__).with_name(script).read_bytes())==hashes["driver/"+script],"Changed driver "+script)
    name,size,h=MODELS[model]
    return dict(model=model,filename=name,size=size,model_sha256=h,server_sha256=hashes[BINARY],
                inputs_sha256=digest(pins),cases_sha256=digest(encode(TASKS)),temperature=0,ctx=CTX,
                cpus=list(CPUS),mask=MASK,weights="mapped",cache=False,batch_threads=3,ubatch=512)


def schedule(phase):
    if phase=="time":
        return [(list(order),list(TIMED[::(-1 if i%2 else 1)])) for i,order in enumerate(ORDER)]
    if phase=="avx2":
        return [(["direct","schema","both"],["list","clipped","reverse"])]
    need(phase=="proof","Unexpected phase")
    return [(list(ARMS),list(CASES))]


def events_for(stream,count):
    result=[]
    while count:
        line=next(stream,None)
        need(line is not None,"Missing token deliveries")
        result.append(line)
        if line.startswith(DELIVER):
            count-=1
    return result


def decisions(lines,prompt,output):
    # Each rejection discards the graph suffix after the first disagreement.
    # Check all rows in that graph, but compare only the consumed score vectors.
    graphs=[]
    for line in lines:
        v=line.split()
        if line.startswith(VIEW):
            mode,n,slot,start,pp,out,count=map(int,v[3:])
            need(mode==slot==0 and pp in (0,1) and count==n*pp and 0<=out<=n,"Wrong graph")
            graphs.append(dict(n=n,start=start,pp=pp,out=out,rows=[],ids=[]))
        elif line.startswith(SCORE):
            slot,pos,pp,w=map(int,v[3:7])
            need(graphs and slot==0 and w==VOCAB and pp==graphs[-1]["pp"] and len(v)==8 and
                 re.fullmatch(HEX,v[7]),"Invalid score row")
            graphs[-1]["rows"].append((pos,v[7]))
        elif line.startswith(DELIVER):
            need(graphs,"ID without target graph")
            graphs[-1]["ids"].append(int(v[2]))
    hashes,consumed,batches=[],[],{}
    for g in graphs:
        n=len(consumed)
        width=g["out"]
        got=len(g["ids"])
        need(len(g["rows"])==width>=got,"Incomplete graph scores")
        if not width:
            need(g["pp"] and not n,"Empty decoding graph")
            continue
        need(got and bool(g["pp"])==(n==0),"Invalid graph boundary")
        if n==0:
            need(width==1,"Multiple prompt decisions")
        else:
            need(g["n"]==width and g["start"]==prompt+n-1,"Wrong decode position")
            if width>1:
                batches[n]=(width,got-1)
        for i,(pos,h) in enumerate(g["rows"]):
            need(pos==prompt-1+n+i,"Wrong vocabulary position")
            if i<got:
                hashes.append(h)
        consumed+=g["ids"]
    need(consumed==output and len(hashes)==len(output),"Missing FP32 decision")
    return hashes,batches


def proposals(trace,arm,key,batches):
    seed,wide,cap=ARMS[arm]
    # A source extension must be followed by the corresponding schema proposal
    # and the ordered, possibly clipped, target batch at exactly this position.
    posted=[]
    n=0
    for line in trace:
        if line.startswith(DELIVER):
            n+=1
        if line.startswith((SCHEMA,BATCH)):
            posted.append((n,line))
    rows=[]
    it=iter(posted)
    for n,line in it:
        source=False
        kind="literal"
        if line.startswith((SCHEMA+"seed ",SCHEMA+"wide ")):
            tag=line.split()[2]
            width=int(line.split()[3])
            need(line==SCHEMA+tag+" "+str(width),"Malformed extension")
            need((tag=="seed" and seed and 1<=width<=15 and 2<=n<=16) or
                 (tag=="wide" and wide and 16<=width<=63),"Ineligible extension")
            kind=tag
            expected=SCHEMA+"source "+str(width)
            need(next(it,None)==(n,expected),"Proposal and source trace differ")
            line=expected
        if line.startswith(SCHEMA+"source "):
            source=True
            if kind=="literal":
                kind="source"
            need(key not in ("object","plain"),"Source proposal on unrelated input")
            expected=SCHEMA+"draft "+line.split()[-1]
            need(next(it,None)==(n,expected),"Missing matching draft")
            line=expected
        match=re.fullmatch(SCHEMA+r"draft ([1-9]\d*)",line)
        need(match and arm!="direct" and key!="plain","Unexpected draft")
        offered=int(match[1])
        need(offered<=cap and (not source or offered<=15 or kind=="wide"),"Draft cap")
        at,batch=next(it,(-1,""))
        got=re.fullmatch(BATCH+r"([1-9]\d*)",batch)
        need(got and at==n and 2<=int(got[1])<=offered+1,"Missing ordered batch")
        width=int(got[1])
        need(width>=min(offered+1,TASKS[key][3]-n),"Premature draft clipping")
        rows.append([n,kind,offered,width])
    starts=[r[0] for r in rows]
    need(starts==sorted(set(starts)) and sum(r[1]=="seed" for r in rows)<=1,"Repeated trial")
    if batches is not None:
        need(starts==list(batches) and all(batches[r[0]][0]==r[3] for r in rows),"Unexpected score width")
    return rows


def audit_run(cfg,phase,arm,run,names):
    proof=phase!="time"
    need(run["arm"]==arm and run["threads"]==3 and run["mask"]==MASK,"Arm or workers")
    need(run["seed"]==ARMS[arm][0] and run["wide"]==ARMS[arm][1] and
         run["limit"]==ARMS[arm][2],"Proposal switches")
    head="llmcpu checked grammar head "+cfg["model"]
    signals=run["signals"]
    need(signals.count(head)==int(arm!="direct"),"Grammar head")
    if arm!="direct":
        need("llmcpu verification order 15" in signals,"Missing ordered verification")
    need(not any(s.startswith(("llmcpu schema rows ","llmcpu grammar ","using device CUDA")) for s in signals),
         "Unexpected grammar shortcut or device")
    if phase=="avx2":
        need(not any("VNNI" in s or "AVX-512" in s for s in signals) and
             any("AVX2" in s for s in signals),"Missing AVX2 control")
    else:
        need(any("AVX-512 VNNI" in s for s in signals),"Missing AVX-512 VNNI")
    events=run["events"]
    need(any(x.startswith(SCORE) for x in events)==proof and all(x.startswith(TRACE) for x in events),
         "Wrong score recording mode")
    stream=iter(events)
    result={}
    need([x["case"] for x in run["rows"]]==["plain",*names,"plain"],"Wrong workloads")
    for row in run["rows"]:
        key=row["case"]
        t=row["timings"]
        count=t["predicted_n"]
        prompt=row["prompt"]
        budget=TASKS[key][3]
        need(type(count) is int and 0<count<=budget and row["finish"] in ("stop","length") and
             (row["finish"]=="stop" or count==budget),"Incomplete response "+key)
        need(t["prompt_n"]==len(prompt) and 0<len(prompt)<=CTX-budget and not t.get("cache_n",0)
             and all(type(x) is int and 0<=x<VOCAB for x in prompt),"Prompt or cache mismatch")
        trace=events_for(stream,count)
        output=[int(s.split()[2]) for s in trace if s.startswith(DELIVER)]
        need(len(output)==count and all(0<=x<VOCAB for x in output),"Output IDs")
        hashes,batches=decisions(trace,len(prompt),output) if proof else (None,None)
        rows=proposals(trace,arm,key,batches)
        offered=t.get("draft_n",0)
        accepted=t.get("draft_n_accepted",0)
        need(type(offered) is int and type(accepted) is int and 0<=accepted<=min(count,offered)
             and sum(x[3]-1 for x in rows)==offered,"Bad proposal counts")
        if proof:
            need(sum(v[1] for v in batches.values())==accepted,"Accepted candidates disagree with decisions")
        values,strict=grade(row)
        need(key!="plain" or strict,"Warm-up/reset answer")
        need(key!="clipped" or row["finish"]=="length","Missing length-limit control")
        need(math.isfinite(row["wall_s"]) and 0<row["ttft_s"]<=row["visible_s"]<=row["wall_s"]
             and 0<=(row["chunk_gap_max_ms"] or 0)<=row["wall_s"]*1000,"Invalid clocks")
        identity=dict(prompt=prompt,output=output,text=row["text"],stop=row["finish"])
        proposal=dict(trace=rows,offered=offered,accepted=accepted)
        selected={kind:sum(batches[n][1] for n,k,_,_ in rows if k==kind)
                  for kind in ("wide","seed")} if proof else None
        observed=dict(identity=identity,rows=hashes,proposal=proposal,selected=selected,values=values,strict=strict)
        need(key not in result or observed==result[key],"Warm-up and reset differ")
        result[key]=observed
    need(next(stream,None) is None,"Trailing evidence")
    return result
