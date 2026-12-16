"""Offline verification of the Qwen3 partial-prefix CLI study."""
from itertools import permutations,pairwise
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
QWEN=HERE.parent if (HERE.parent/"spec.py").exists() else HERE.parent/"qwen"
sys.path.insert(0,str(QWEN))
import spec as p
import fields
import timing
from spec import eq,need,sha,parse,digest,read
need(Path(p.__file__).resolve()==QWEN/"spec.py","Wrong proof checker")
SERVER="9f1b418d05a5783fda2dff8d758b53ea4ace4fb7150d55037e059c3bc47c0866"
SOURCE="023cf189223df06d2028783a1f4929eab5694c9dcb60cb8b937b833ea46b30ae"
PATCH=parse(read(HERE/"candidate.json",SOURCE))
FILES={**p.original.SOURCE["helper_sha256"],**p.MANIFEST["after"],**PATCH["after"]}
COMMANDS=p.original.STUDY/"window/commands"
TRANSPORT={"run.py":"807fedce7e2be2f9148aa98b53e92c4aa559d5efb85fe72e4a15b151ee1a9b93",
           "audit.py":"45529a05f18b6846ae441042f52e2f21cfd4dbb34fa36c683fc1ad9ad17f785d"}
ROLES=("blocks","partial")
TRACE=("llmcpu slots ","llmcpu delivered ","llmcpu prefix blocks ")
FLAGS="""--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 -t 3 -tb 3
--fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 256 --batch-size 2048
--cont-batching --no-kv-unified --threads-http 2 --slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0
--device none --cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup
-lv 4 --no-log-prefix --no-log-timestamps""".split()


def data(scores,window):
    need(type(window) is bool,"Window selector")
    m=scores["meta"]
    if m["profile"]=="fields":
        prompts=[q["text"] for q in fields.questions()]
    else:
        prompts=[text for _,text,_ in p.questions()]
    cases=scores["inputs"]
    responses=scores["runs"][0]["rows"]
    order=[0,4,1,5,2,6,3,7] if window else list(range(8))
    queries=[]
    answers=[]
    for i in order:
        q=cases[i]
        a=responses[i]["answer"]
        body=prompts[i]
        raw=m["profile"]=="raw"
        eq(q["rendered"],body if raw else fields.PREFIX+body+fields.SUFFIX,"Rendered question")
        queries.append(dict(id=q["name"],prompt=body))
        answers.append(dict(id=q["name"],response=a["content"],stop=a["stop_type"],
                            prompt_tokens=len(q["ids"]),generated_tokens=len(a["tokens"])))
    def encode(rows):
        return "".join(json.dumps(row,allow_nan=False)+"\n" for row in rows).encode()
    return order,queries,encode(queries),encode(answers)


def metadata(scores,pin,window):
    for key,value in TRANSPORT.items():
        read(COMMANDS/key,value)
    _,_,stdin,stdout=data(scores,window)
    return dict(scores_sha256=pin,score_source=scores["meta"],files=FILES,transport=TRANSPORT,window=window,
                input_sha256=sha(stdin),output_sha256=sha(stdout),tools={k:sha((HERE/k).read_bytes())
                for k in ("candidate.json","evidence.py","commands.py")})


def argv(scores,window,role):
    m=scores["meta"]
    out=[p.ALIAS,"--reuse-prefix","--threads","3","--mask","0x15","--steps",str(m["steps"])]
    if m["profile"]=="raw":
        out.append("--raw")
    if role=="partial":
        out.append("--partial-prefix")
    if window:
        out+=["--prefix-window","8"]
    return out


def plan(scores,window,role):
    """Check the order against all 720 fixed-endpoint possibilities on eight distinct prompts."""
    indices=data(scores,window)[0]
    rows=[scores["inputs"][i]["ids"] for i in indices]
    credit=[[p.cut(x,y,role) for y in rows] for x in rows]
    def total(route):
        return sum(credit[i][j] for i,j in pairwise(route))
    order=list(range(8))
    if window:
        route=[0]
        pool=order[1:-1]
        while pool:
            j=max(pool,key=lambda j:credit[route[-1]][j]-credit[j][-1])
            route.append(j)
            pool.remove(j)
        route.append(7)
        if total(route)>total(order):
            order=route
        optimum=max(total((0,*mid,7)) for mid in permutations(range(1,7)))
        need(total(order)==optimum,"Suboptimal prefix order")
    amounts=[0]+[credit[i][j] for i,j in pairwise(order)]
    delivered=[max(order.index(k)+1 for k in range(i+1)) for i in range(8)]
    return dict(input=indices,execution=[indices[i] for i in order],cache=amounts,
                evaluated=sum(map(len,rows))-sum(amounts),deliveries=delivered)


def expected(scores,window,role):
    m=scores["meta"]
    policy=plan(scores,window,role)
    ids=scores["inputs"]
    source=scores["runs"][p.ROLES.index(role)]
    rows=[]
    trace=[]
    prev=stored=[]
    for i,amount in zip(policy["execution"],policy["cache"],strict=True):
        case=ids[i]
        tokens=case["ids"]
        orig=scores["runs"][0]["rows"][i]
        req=p.payload(m,role,dict(case,reset=not prev))
        size=len(tokens)
        counts=dict(orig["counts"],cache_n=amount,prompt_n=size-amount)
        rows.append(dict(orig,payload_sha256=digest(req),counts=counts))
        if prev:
            common=p.prefix(stored,tokens)
            trace.append(f"llmcpu prefix blocks {common} {len(prev)} {size} {amount}")
        replies=orig["answer"]["tokens"]
        for j,(sample,h) in enumerate(zip(replies,orig["scores"],strict=True)):
            pp=int(j==0)
            pos=size+j-1
            start=pos if j else amount
            n=pos-start+1
            trace.extend([f"llmcpu slots view 0 {n} 0 {start} {pp} 1 {pp*n}",
                          f"llmcpu slots scores 0 {pos} {pp} {p.MODEL['width']} {h}",f"llmcpu delivered {sample}"])
        prev,stored=tokens,tokens+replies[:-1]
    order=policy["input"]
    emitted=[[8 if window and j else j+1,0,x] for j,x in enumerate(policy["deliveries"])]
    return dict(role=role,argv=argv(scores,window,role),flags=FLAGS,controls=p.controls(role,m["avx2"]),
                masks=[[0,2,4]],slots=[p.slot(role)],trace=trace,events=source["events"],mapped=source["mapped"],
                tokenized=[digest(ids[i]["ids"]) for i in order],emitted=emitted,
                templates=[] if m["profile"]=="raw" else [sha(ids[i]["rendered"].encode()) for i in order],
                rows=rows,stdout=data(scores,window)[3].decode())


def evaluate(doc,scores,pin):
    window=doc["meta"]["window"]
    eq(doc["meta"],metadata(scores,pin,window),"CLI identity")
    policies={}
    for role,record in zip(ROLES,doc["runs"],strict=True):
        desired=expected(scores,window,role)
        eq(sorted(record),sorted(desired),"Launch fields")
        for key,val in desired.items():
            eq(record[key],val,"Different "+role+" "+key)
        policies[role]=plan(scores,window,role)
    gold=fields.grade(scores["runs"][0])
    return dict(profile=scores["meta"]["profile"],window=window,policies=policies,
                saved=policies["blocks"]["evaluated"]-policies["partial"]["evaluated"],
                outputs=scores["result"]["outputs"],fp32=scores["result"]["fp32"],
                exact=gold["exact"],eos=gold["eos"],stdout_sha256=doc["meta"]["output_sha256"])


def proof(path,scores,pin):
    raw=path.read_bytes()
    doc=parse(raw)
    need("invalid" not in doc,doc.get("invalid"))
    need(set(doc)=={"meta","runs","result"},"CLI proof structure")
    eq(doc["result"],evaluate(doc,scores,pin),"CLI proof result")
    return doc,sha(raw)


def time_protocol(args,scores,pin):
    doc,h=proof(args.proof,scores,pin)
    resident,ref=timing.validate(args.resident_time,args.scores,args.server_sha)
    need(resident["result"]["summary"]["wall"]["ratio"]>1 and doc["result"]["saved"]>0,
         "Require positive median paired resident wall speedup and extra CLI credit")
    return dict(meta=doc["meta"],proof_sha256=h,resident_time_sha256=ref,order=list(timing.ORDER))


def timed(doc,scores,identity):
    eq(doc["protocol"],identity,"CLI clock protocol")
    window=identity["meta"]["window"]
    stdout=data(scores,window)[3]
    eq(doc["stdout"],stdout.decode(),"Command output")
    pairs=[]
    for i,(role,launch) in enumerate(zip(timing.ORDER,doc["launches"],strict=True)):
        ns=launch["elapsed_ns"]
        arrivals=launch["arrivals_ns"]
        eq(launch,dict(role=role,argv=argv(scores,window,role),elapsed_ns=ns,arrivals_ns=arrivals,
                       stdout_sha256=sha(stdout),stderr_bytes=0,status=0),"Command invocation or output")
        need(type(ns) is int and 0<ns<2**63 and len(arrivals)==8 and arrivals==sorted(arrivals) and
             all(type(t) is int and 0<t<=ns for t in arrivals),"Invalid command clock")
        if i%2==0:
            pairs.append({})
        pairs[-1][role]=dict(wall=ns/1e9,first=arrivals[0]/1e9,second=arrivals[1]/1e9,
                             mean_completion=sum(arrivals)/8e9)
    return {key:timing.summarize(pairs,key) for key in pairs[0]["blocks"]}


def clocks(path,scores,identity):
    raw=path.read_bytes()
    doc=parse(raw)
    need("invalid" not in doc,doc.get("invalid"))
    need(set(doc)=={"protocol","launches","stdout","result"},"Timing structure")
    eq(doc["result"],timed(doc,scores,identity),"Command results")
    return doc,sha(raw)
