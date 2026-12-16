"""Model-free reconstruction of controlled HTTP prompt, decode and score evidence."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

HERE=Path(__file__).resolve().parent
STAFF=next(p/"results/desktop/document-alignment/staff.csv" for p in HERE.parents
           if (p/"results/desktop/document-alignment/staff.csv").is_file())
STAFF_SHA="b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
MODEL="qwen3-0.6b"
FILENAME="Qwen3-0.6B-Q8_0.gguf"
SIZE=639446688
GGUF="9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
PINS={
    "scripts/local.py":"ffa6aaf842d2774392fdbf267393be9fa824583ea8a8e2f9375b466716fbd59a",
    "scripts/bench_desktop.py":"96764f97ea25c5ce9e504f53b1c1c582ebfe67a834ad01686138fe56d0aaa7a4",
    "scripts/bench_answers.py":"bdc3aeae75f59bf5ec0ab1ce48353d9871f42ff6c26f3248cb24c4377f4edb4c",
    "scripts/weight_cache.py":"7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
    "scripts/fetch_desktop.py":"92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034",
    "tests/slot_replay.py":"3e4d167b9eef161c880b845c0b54e33dc70bbe849110d21806e1278529cc1c8a",
    "src/desktop/slot_proof.hpp":"2f3f614c6654f654610b810a6b072dedac80e4a56a17371bfd0ff834d001017b",
    "src/desktop/slots.cmake":"088f5cc7bec92046c4491904bea8651242aad8af03354e6362948992966aade9",
}
SOURCES=(*PINS,"src/desktop/CMakeLists.txt","src/desktop/grouped_attention.inc",
         "src/desktop/kv512.inc","src/desktop/attention.inc")
CPUS=[0,2,4]
WIDTH=151936
ARMS=("plain","wide")
TARGETS=(2049,3585)
FIRST=(0,1,1,0,1,0,0,1)
MARK="llmcpu paired KV AVX-512"
OUTPUTS=16
QUESTIONS={256:"Amina",2033:"Bruno",2034:"Clara",2048:"Daniel",3584:"Fatima"}


def need(ok,label):
    if not ok:
        raise ValueError(label)


def eq(left,right,label):
    def encode(obj):
        return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))
    need(encode(left)==encode(right),label)


def read(raw):
    def pairs(items):
        d=dict(items)
        need(len(d)==len(items),"Repeated key")
        return d
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:need(False,"Non-finite number"))


def sha(raw):
    return sha256(raw).hexdigest()


def digest(path):
    with path.open("rb") as f:
        h=sha256()
        for data in iter(lambda:f.read(1<<20),b""):
            h.update(data)
        return h.hexdigest()


def valid(h):
    return type(h) is str and bool(re.fullmatch("[a-f0-9]{64}",h))


def ids_hash(ids):
    return sha(json.dumps(ids,separators=(",",":")).encode())


def texts():
    need(digest(STAFF)==STAFF_SHA,"Fictional directory changed")
    table=STAFF.read_text(encoding="utf8").splitlines()
    rows=[row.split(";") for row in table[1:]]
    lines=["Match every employee with the correct office in this directory.",table[0]]
    branches="East West Lake Harbor North South Valley River Hill Forest Market Park Airport Central".split()
    for b,branch in enumerate(branches):
        for i,row in enumerate(rows):
            vals=[rows[(i+j*b)%len(rows)][j] for j in (1,2,3)]
            lines.append(";".join([row[0]+" "+branch,*vals]))
    questions={str(n):f"\n\nUID Q{n}. Which city and desk are listed for {name} East? Answer briefly.\nAnswer:"
               for n,name in QUESTIONS.items()}
    return dict(directory="\n".join(lines)+"\n", A="A. More records follow.\n",
                B="B. More records follow.\n", newline="\n",**questions)


def prompts(bank):
    need(set(bank)==set(texts()),"Prompt bank keys")
    for name,ids in bank.items():
        need(type(ids) is list and 0<len(ids)<=3584 and
             all(type(i) is int and 0<=i<WIDTH for i in ids),"Wrong tokenization "+name)
    doc=bank["directory"]
    need(len(doc)==3584 and len(bank["newline"])==1 and bank["A"][0]!=bank["B"][0],"Prompt geometry")
    result={}
    for n in QUESTIONS:
        suffix=bank[str(n)]
        need(len(suffix)<128,"Unbounded question")
        page=doc
        if n in (2033,2034):
            page=doc[:1792]+bank["A" if n==2033 else "B"]+doc[1792:]
        result[n]=page[:n-len(suffix)]+suffix
        if n in (256,2048,3584):
            result[n+1]=result[n]+bank["newline"]
    need(result[2033][:1792]==result[2034][:1792] and result[2033][1792]!=result[2034][1792],
         "Ambiguous threshold rollback")
    return result


def schedule(kind):
    # pair -2 is full prefill, -1 is an untimed, aligned cache replay.
    cases=[(257,0),(257,256)] if kind=="smoke" else [
        (2033,0),(2034,1792),(2048,0),(2049,0),(2049,2048),(3584,0),(3585,0),(3585,3584)]
    if kind!="time":
        for j,(n,cached) in enumerate(cases):
            for place in (0,1):
                yield n,cached,-1 if cached else -2,place,ARMS[place^(j%2)]
    else:
        for n in TARGETS:
            for pair,first in enumerate((0,1,*FIRST),-2):
                for place in (0,1):
                    yield n,0 if pair==-2 else n-1,pair,place,ARMS[place^first]


def point(n,cached,pair,place,arm):
    label="full" if pair==-2 else "reuse" if pair==-1 else f"pair{pair+1:02}"
    return dict(uid=f"{arm}-{n}-{label}",arm=arm,length=n,cached=cached,pair=pair,place=place)


def config(kind,weights,avx2):
    need(kind in ("smoke","check","time") and weights in ("mapped","repack") and type(avx2) is bool,
         "Unsupported run")
    return dict(model=MODEL,model_sha256=GGUF,vocabulary=WIDTH,cpus=CPUS,mask="0x15",threads=3,
                ctx=4096,batch=4096,ubatch=256,kv="f16",gpu_layers=0,weights=weights,avx2=avx2,
                outputs=OUTPUTS,seed=1,temperature=0,ignore_eos=True,kind=kind,staff_sha256=STAFF_SHA,
                text_sha256={k:sha(v.encode()) for k,v in texts().items()},poll=0,strict=True)


def flags(weights):
    base=("--offline --no-webui --no-mmproj --host 127.0.0.1 --port PORT --threads-http 8 --metrics --slots "
          "--parallel 1 --cont-batching --no-kv-unified -c 4096 --batch-size 4096 --ubatch-size 256 --fit off "
          "-t 3 -tb 3 --cpu-mask 0x15 --cpu-mask-batch 0x15 -ngl 0 --device none "
          "--reasoning off --cache-prompt --no-context-shift --ctx-checkpoints 0 --cache-ram 0 "
          "--no-log-prefix --no-log-timestamps").split()
    if weights=="mapped":
        base+=["--load-mode","mmap","--no-repack"]
    return base+("--no-warmup --poll 0 --poll-batch 0 --cpu-strict 1 --cpu-strict-batch 1 "
                 "--cache-type-k f16 --cache-type-v f16").split()


def controls(cfg,arm):
    env=dict(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_TEST_IDS="1",LLMCPU_GREEDY="1")
    if cfg["weights"]=="mapped":
        env["LLMCPU_DEMAND"]="1"
    if cfg["kind"]!="time":
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if cfg["avx2"]:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    if arm=="wide":
        env["LLMCPU_KV512"]="1"
    return env


def source(repo):
    return {key:digest(repo/key) for key in SOURCES}


def tools():
    return {name:digest(HERE/name) for name in ("protocol.py","serve.py")}


def check_trace(cfg,arm,events,entries):
    need(all(type(x) is str for x in events),"Bad trace")
    kernel="AVX2-FMA" if cfg["avx2"] else "AVX-512 VNNI"
    need("llmcpu Q8_0 GEMV "+kernel in events,"No expected Q8_0 dispatch")
    need(not any("llmcpu grouped KV" in x or "using device CUDA" in x for x in events),"Different attention or device")
    if cfg["avx2"]:
        need(not any("VNNI" in x or "AVX-512" in x for x in events),"Wide instruction path in AVX2 control")
    active=cfg["kind"]!="smoke" and arm=="wide" and not cfg["avx2"]
    trace=[x for x in events if x.startswith(("llmcpu slots ","llmcpu delivered ","llmcpu paired KV"))]
    need(trace.count(MARK)==int(active),"Wrong paired attention selection")
    lines=iter(trace)
    def match(line):
        got=next(lines,None)
        need(got==line,f"{arm} expected {line}, saw {got}")
    scores={}
    for row in entries:
        n=row["case"]["length"]
        cached=row["case"]["cached"]
        scores[row["case"]["uid"]]=[]
        for i,tok in enumerate(row["tokens"]):
            if cfg["kind"]!="time":
                pos=n+i-1
                prompt=int(not i)
                count=n-cached if prompt else 1
                start=cached if prompt else pos
                match(f"llmcpu slots view 0 {count} 0 {start} {prompt} 1 {count*prompt}")
                if active and n==2034 and pos==2048:
                    match(MARK)
                head=f"llmcpu slots scores 0 {pos} {prompt} {WIDTH} "
                line=next(lines,"")
                need(line.startswith(head) and valid(line[len(head):]),"Absent or changed score "+head)
                scores[row["case"]["uid"]].append(line[len(head):])
            elif active and n==2049 and row["case"]["pair"]==-2 and i==0:
                match(MARK)
            match("llmcpu delivered "+str(tok))
    need(next(lines,None) is None,"Unclaimed trace events")
    return scores


def counts(rows):
    return dict(n_decode_total=OUTPUTS*len(rows),tokens_predicted_total=OUTPUTS*len(rows),
                prompt_tokens_total=sum(x["case"]["length"]-x["case"]["cached"] for x in rows),
                prompt_tokens_cached_total=sum(x["case"]["cached"] for x in rows))


def elapsed(row):
    return dict(decode=(row["clock"][-2]-row["clock"][1])*1000,
                server=row["timings"]["predicted_ms"],prompt=row["timings"]["prompt_ms"],
                first=(row["clock"][1]-row["clock"][0])*1000,
                overall=(row["clock"][-1]-row["clock"][0])*1000)


def summary(rows):
    out={}
    for n in TARGETS:
        trials={(r["case"]["pair"],r["case"]["arm"]):elapsed(r) for r in rows
                if r["case"]["length"]==n and r["case"]["pair"]>=0}
        results={}
        for key in ("decode","server","first","overall","prompt"):
            a,b=([trials[i,arm][key] for i in range(len(FIRST))] for arm in ARMS)
            ratios=[x/y for x,y in zip(a,b)]
            results[key]=dict(plain_ms=median(a),wide_ms=median(b),ratios=ratios,
                median=median(ratios),combined=sum(a)/sum(b),wins=sum(x>1 for x in ratios),
                plain_first=median(r for r,f in zip(ratios,FIRST) if not f),
                wide_first=median(r for r,f in zip(ratios,FIRST) if f))
        out[str(n)]=results
    return out


def evaluate(doc,proof=None):
    need(set(doc)==set("settings server_sha256 sources tools bank launches rows proof_sha256 summary".split()),"Schema")
    cfg=doc["settings"]
    kind=cfg["kind"]
    eq(cfg,config(kind,cfg["weights"],cfg["avx2"]),"Settings")
    need(valid(doc["server_sha256"]) and set(doc["sources"])==set(SOURCES) and
         all(valid(v) for v in doc["sources"].values()) and
         all(doc["sources"][k]==v for k,v in PINS.items()),"Server or helper identity")
    eq(doc["tools"],tools(),"Driver mismatch")
    cases=prompts(doc["bank"])
    if kind=="time":
        need(proof and sha(proof)==doc["proof_sha256"],"Wrong proof digest")
        earlier=verify(read(proof))
        eq(earlier["settings"],dict(cfg,kind="check"),"Mismatched runtime settings")
        for k in ("server_sha256","sources","tools","bank"):
            eq(earlier[k],doc[k],"Changed "+k)
        golden={r["case"]["length"]:(r["tokens"],r["text"]) for r in earlier["rows"]}
    else:
        need(proof is None and doc["proof_sha256"] is None,"Unexpected score dependency")
        golden={}
    rows=doc["rows"]
    plan=list(schedule(kind))
    need(len(rows)==len(plan),"Incomplete request schedule")
    last=0
    for row,step in zip(rows,plan):
        n,cached,pair,_,arm=step
        eq(row["case"],point(*step),"Case identity or order")
        need(set(row)==set("case input_sha256 tokens text clock timings parked_ticks".split()),"Unexpected row")
        need(len(row["tokens"])==OUTPUTS and all(type(i) is int and 0<=i<WIDTH for i in row["tokens"]) and
             row["input_sha256"]==ids_hash(cases[n]) and type(row["text"]) is str,"ID input or output")
        answer=(row["tokens"],row["text"])
        eq(golden.setdefault(n,answer),answer,f"Answer drift on {n}")
        t=row["timings"]
        need(set(t)==set("prompt_n cache_n predicted_n prompt_ms predicted_ms".split()) and
             [t["prompt_n"],t["cache_n"],t["predicted_n"]]==[n-cached,cached,OUTPUTS] and
             all(type(t[k]) in (float,int) and math.isfinite(t[k]) and t[k]>0 for k in ("prompt_ms","predicted_ms")),
             "Wrong work or timing")
        clock=row["clock"]
        need(len(clock)==OUTPUTS+2 and all(type(v) is float and math.isfinite(v) for v in clock)
             and last<clock[0] and all(a<b for a,b in zip(clock,clock[1:])),"Overlapping or incomplete stream")
        last=clock[-1]
        need(type(row["parked_ticks"]) is int and row["parked_ticks"]>=0 and
             (pair<0 or row["parked_ticks"]<=1),"Other server busy")
    need(set(doc["launches"])==set(ARMS),"Missing process")
    scores={}
    for arm in ARMS:
        launch=doc["launches"][arm]
        need(set(launch)==set("flags env events masks counts".split()),"Launch schema")
        eq(launch["flags"],flags(cfg["weights"]),"Server flags")
        eq(launch["env"],controls(cfg,arm),"Server environment")
        masks=launch["masks"]
        need({"0","2","4"}<=set(masks) and set(masks)<={"0","2","4","0,2,4"} and
             all(type(x) is int and x>=1 for x in masks.values()),"CPU masks")
        entries=[r for r in rows if r["case"]["arm"]==arm]
        eq(launch["counts"],counts(entries),"Server counters")
        actual=check_trace(cfg,arm,launch["events"],entries)
        for row in entries:
            key=row["case"]["length"]
            seen=actual[row["case"]["uid"]]
            eq(scores.setdefault(key,seen),seen,f"Score drift on {key}")
    if kind=="time":
        return summary(rows)
    return dict(requests_per_arm=len(plan)//2,vectors_per_arm=len(plan)//2*OUTPUTS,
                compared_fp32=len(plan)//2*OUTPUTS*WIDTH,scores={str(k):v for k,v in scores.items()})


def verify(doc,proof=None):
    eq(doc["summary"],evaluate(doc,proof),"Summary changed")
    return doc
