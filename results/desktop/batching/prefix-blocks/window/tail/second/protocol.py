"""Pinned raw-input controls and model-free verification of final-window scheduling."""
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
WINDOW = next(p/"results/desktop/batching/prefix-blocks/window" for p in HERE.parents
              if (p/"results/desktop/batching/prefix-blocks/window/scores/questions.py").is_file())
SCORES, COMMANDS = WINDOW/"scores", WINDOW/"commands"
QUEUE = HERE/"candidate/scripts/batch_prompts.py"
CANDIDATE = "51f52fabce5fa2bf7ad0305458c93b152b5768260952fb690b87132f82f8881c"
SERVER = "d624cd7295724518d7ed917243e8165568862817e616975470d6fddd86dc6d2c"
FIXED = {"granite-moe":"2033d1a75307eedef08e39d26b7afdd92bc916d304bea00c73d6d92f75803643",
         "qwen3-0.6b":"803a4fc5388771c0d6e7e8fda7d4841c35b1ccad9c1a1221091c2d08df0d945c"}
NATURAL = {"granite-moe":"d4e99f1bea19c7ca136857cbce3ae2e49c2163cfcb83ff5bb32d5e0ac3e128a8",
           "qwen3-0.6b":"35acbca88810eeb9c8e0c36beb6ca7de1491dbc9b9836537d48f34e151725a98"}
PINS = {"scores/questions.py":"d9a17f25722c10ba75fcd38ab696466b8212209510e77bfbe277709bf9f497c8",
        "scores/sources.json":"b77d6e63b9fd74001af86c842bcbefaad59598bdcc056841de05fccdaff7701c",
        "commands/audit.py":"45529a05f18b6846ae441042f52e2f21cfd4dbb34fa36c683fc1ad9ad17f785d",
        "commands/run.py":"807fedce7e2be2f9148aa98b53e92c4aa559d5efb85fe72e4a15b151ee1a9b93"}
SCHEDULE = [(fixed,w) for fixed in (True,False) for w in (8,9,16)]
PAIRS = ((8,16), (16,8), (16,8), (8,16))
FLAGS = """--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 -t 3 -tb 3
--fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 256 --batch-size 2048
--cont-batching --no-kv-unified --threads-http 2 --slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0
--device none --cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup
-lv 4 --no-log-prefix --no-log-timestamps""".split()
ENV = {"LLMCPU_"+k:v for k,v in dict(STOCK="0", TEST_IDS="1", TEST_SLOT_LOGITS="1", TRACE="1",
       DEMAND="1", GREEDY="1", PREFIX_BLOCKS="1", INDEPENDENT="kv", BATCH_MIN="2", ROUTE_ROWS="0",
       MATRIX_ROWS="0", ROUTE_SLAB="0").items()}
SLOT = dict(id=0,n_ctx=2048,is_processing=False,speculative=False,llmcpu_prefix_block=256)
TRACE = ("llmcpu slots ","llmcpu delivered ","llmcpu prefix blocks ")


def sha(b):
    return sha256(b).hexdigest()


def need(ok,label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha(json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":")).encode())


def eq(a,b,label):
    need(digest(a)==digest(b),label)


def read(path,pin):
    data=path.read_bytes()
    need(sha(data)==pin,"Different file "+path.name)
    return data


for name,pin in PINS.items():
    read(WINDOW/name,pin)
sys.path.insert(0,str(COMMANDS))
import audit as cli
need(Path(cli.__file__).resolve()==COMMANDS/"audit.py","Wrong command helper")
parse=cli.parse
CONFIG=parse((SCORES/"sources.json").read_bytes())
MODELS=CONFIG["models"]
need(set(MODELS)==set(FIXED)==set(NATURAL),"Model list")


def scripts():
    read(QUEUE,CANDIDATE)
    return {key:sha((HERE/key).read_bytes()) for key in
            ("candidate/scripts/batch_prompts.py","protocol.py","collect.py")}


@lru_cache(None)
def inputs():
    questions=runpy.run_path(str(SCORES/"questions.py"))
    read(questions["SOURCE"],CONFIG["fixture_sha256"])
    docs=questions["documents"]()
    return docs,cli.input_data(docs)


@lru_cache(None)
def reference(alias):
    raw=decompress((SCORES/"raw"/f"window52-proof_{alias}.json.gz").read_bytes())
    need(sha(raw)==FIXED[alias],"Changed original score evidence")
    proof=parse(raw)
    timed=parse(read(COMMANDS/"raw"/f"window52-raw_{alias}.json",NATURAL[alias]))
    fresh=proof["runs"]["fresh"]["rows"]
    need(proof["meta"]["model"]==timed["meta"]["model"]==alias and
         proof["meta"]["width"]==MODELS[alias]["width"],"Wrong original model")
    need(sha(cli.stdout(timed["answers"]))==timed["launches"][0]["stdout_sha256"],"Command output")
    ids=[r["ids"] for r in fresh]
    need(len({tuple(x) for x in ids})==len(ids)==len(cli.NAMES),"Unique prompts")
    return fresh,timed["answers"],proof["runs"]["window"],ids


def meta(alias,binary,proof=None):
    need(len(binary)==64 and set(binary)<=set("0123456789abcdef"),"Bad executable hash")
    return dict(model=alias,weights=MODELS[alias],server_sha256=binary,helpers=CONFIG["helper_sha256"],
                tools=scripts(),parent_files=PINS,prior_fixed=FIXED[alias],prior_natural=NATURAL[alias],
                inputs_sha256=sha(inputs()[1]),workers=[0,2,4],proof_sha256=proof)


def argv(alias,width):
    return [alias,"--threads","3","--mask","0x15","--steps","8","--ctx","2048","--slots","1",
            "--weights","mapped","--reuse-prefix","--raw","--prefix-window",str(width)]


def common(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def credit(a,b):
    return min(common(a,b),len(a)-1,len(b)-1)//256*256


@lru_cache(None)
def plan(alias,width):
    """Independent group bound and earliest-member sorting, with no client planner calls."""
    _,_,parent,ids=reference(alias)
    n=len(ids)
    groups={}
    path=[]
    for i,t in enumerate(ids):
        keys=[tuple(t[:end]) for end in range(256,len(t),256)]
        for key in keys:
            groups.setdefault(key,[]).append(i)
        path.append(keys)
    final=n<width
    need(width in (8,9,16),"Unexpected window")
    order=(sorted(range(n),key=lambda i:[groups[key][0] for key in path[i]]+[i])
           if final else parent["order"])
    if final:
        before=parent["order"]
        need(set(order[:order.index(1)])<=set(before[:before.index(1)]),"New predecessor of second answer")
        need(credit(ids[0],ids[-1])==credit(ids[0],ids[1])==256,"Different first and last group")
    maximum=0
    for group in groups.values():
        split=not final and len(group)<n and 0 in group and n-1 in group
        bound=len(group)-1-int(split)
        need(sum(i in group and j in group for i,j in pairwise(order))==bound,"Nonoptimal block run")
        maximum+=256*bound
    credits=[0]+[credit(ids[a],ids[b]) for a,b in pairwise(order)]
    need(order[0]==0 and (final or order[-1]==n-1) and sum(credits)==maximum and
         maximum==(5376 if final else 5120),"Cache bound")
    served=[]
    prefill=[]
    for i in range(n):
        k=max(order.index(j)+1 for j in range(i+1))
        served.append(k)
        prefill.append(sum(len(ids[j]) for j in order[:k])-sum(credits[:k]))
    return dict(order=order,cache_n=credits,maximum=maximum,emitted_after=served,prefill_through=prefill)


def payload(ids,previous,fixed):
    return dict(id_slot=0,prompt=ids,n_predict=8,seed=1,temperature=0,cache_prompt=bool(previous),
                ignore_eos=fixed,return_tokens=True)


def inspect(run,alias,fixed,width):
    fresh,natural,parent,ids=reference(alias)
    rule=plan(alias,width)
    need(set(run)==set("window fixed argv slots flags controls affinity events trace rows stdout reads tokenized".split()),
         "Incomplete launch")
    eq([run["window"],run["fixed"],run["argv"]],[width,fixed,argv(alias,width)],"Invocation")
    eq(run["flags"],FLAGS,"Server command")
    eq(run["controls"],ENV,"Server controls")
    eq(run["slots"],[SLOT],"Slot control")
    eq(run["affinity"],[[0,2,4]],"Worker affinity")
    eq(run["events"],parent["events"],"Different dispatch markers")
    eq(run["tokenized"],[digest(t) for t in ids],"Tokenizer order")
    eq(run["reads"],[[1,0,1]]+[[8,int(width>8),k] for k in rule["emitted_after"][1:]],
       "Wrong output availability or input lookahead")
    result=[None]*8
    trace=[]
    prev=[]
    stored=[]
    for r,i,c in zip(run["rows"],rule["order"],rule["cache_n"],strict=True):
        need(set(r)==set("original payload_sha256 samples settings counts answer".split()),"Row fields")
        eq(r["original"],i,"Request order")
        eq(r["payload_sha256"],digest(payload(ids[i],prev,fixed)),"Completion settings or token IDs")
        size=len(ids[i])
        if prev:
            trace.append(f"llmcpu prefix blocks {common(stored,ids[i])} {len(prev)} {size} {c}")
        orig=fresh[i]
        answer=r["answer"]
        samples=r["samples"]
        n=8 if fixed else natural[i]["generated_tokens"]
        reason="limit" if fixed else natural[i]["stop"]
        text=orig["text"] if fixed else natural[i]["response"]
        need(type(samples) is list and len(samples)==n and all(type(t) is int and 0<=t<MODELS[alias]["width"]
             for t in samples),"Returned token IDs")
        # The fixed control masks EOS after logits are available. Every
        # natural sample except its optional final EOS must have the same ID.
        shared=n-int(reason=="eos")
        eq(samples[:shared],orig["tokens"][:shared],"Different generated ID on shared history")
        eq(answer,dict(id_slot=0,index=0,stop=True,stop_type=reason,truncated=False,content=text,stopping_word="",
                       tokens_cached=size+n-1,tokens_evaluated=size,tokens_predicted=n),"Text or finish state")
        temp=r["settings"]["temperature"]
        need(type(temp) in (int,float) and temp==0,"Sampling temperature")
        eq(r["settings"],dict(seed=1,temperature=temp,n_predict=8,ignore_eos=fixed,backend_sampling=False,
                              stream=False,n_probs=0),"Sampling settings")
        eq(r["counts"],dict(predicted_n=n,prompt_n=size-c,cache_n=c),"Cache counts")
        for j,t in enumerate(samples):
            pp=int(j==0)
            position=size-1+j
            start=c if pp else position
            count=position+1-start
            trace.extend([f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {count*pp}",
                          f"llmcpu slots scores 0 {position} {pp} {MODELS[alias]['width']} {orig['scores'][j]}",
                          f"llmcpu delivered {t}"])
        result[i]=dict(id=orig["name"],response=text,stop=reason,prompt_tokens=size,generated_tokens=n)
        prev,stored=ids[i],ids[i]+samples[:-1]
    eq(run["trace"],trace,"Slot positions, IDs, score hashes or prefix markers")
    eq(run["stdout"],cli.stdout(result).decode(),"Answer bytes or output order")
    if not fixed:
        eq(result,natural,"Ordinary command output")
    return sorted((r["original"],r["samples"]) for r in run["rows"])


def proof_result(doc,binary):
    need(set(doc)=={"meta","runs"} or set(doc)=={"meta","runs","result"},"Proof structure")
    alias=doc["meta"]["model"]
    eq(doc["meta"],meta(alias,binary),"Proof metadata")
    evidence={}
    for run,(fixed,width) in zip(doc["runs"],SCHEDULE,strict=True):
        values=inspect(run,alias,fixed,width)
        eq(values,evidence.setdefault(fixed,values),"Different deliveries across window widths")
    counts={("fixed" if k else "natural"):sum(len(ids) for _,ids in v) for k,v in evidence.items()}
    return dict(model=alias,outputs_per_arm=counts,scores_per_arm={k:n*MODELS[alias]["width"] for k,n in counts.items()},
                natural_stdout=sha(cli.stdout(reference(alias)[1])),
                schedules={str(w):plan(alias,w) for w in (8,9,16)})


def proof(path,binary):
    data=path.read_bytes()
    doc=parse(data)
    eq(proof_result(doc,binary),doc["result"],"Changed proof summary")
    return doc,sha(data)


def time_record(alias,raw,pair,width,elapsed,arrivals):
    expected=cli.stdout(reference(alias)[1])
    need(raw==expected,"CLI stdout changed")
    need(type(elapsed) is int and 0<elapsed<2**63 and isinstance(arrivals,list) and
         len(arrivals)==8 and all(type(t) is int and 0<t<=elapsed for t in arrivals) and
         arrivals==sorted(arrivals),"Invalid clocks")
    return dict(pair=pair,window=width,argv=["-BS","-X","utf8","CANDIDATE",*argv(alias,width)],
                elapsed_ns=elapsed,arrivals_ns=arrivals,stderr_bytes=0,status=0,stdout_sha256=sha(raw))


def time_result(doc,binary,gate):
    need(set(doc)=={"meta","launches","answers"} or set(doc)=={"meta","launches","answers","result"},
         "Timing structure")
    earlier,pin=gate
    alias=earlier["meta"]["model"]
    eq(doc["meta"],meta(alias,binary,pin),"Timing identity")
    data=cli.stdout(doc["answers"])
    eq(sha(data),earlier["result"]["natural_stdout"],"Command differs from score control")
    translated=[]
    sequence=[(i,w) for i,pair in enumerate(PAIRS,1) for w in pair]
    for launch,(i,w) in zip(doc["launches"],sequence,strict=True):
        eq(launch,time_record(alias,data,i,w,launch["elapsed_ns"],launch["arrivals_ns"]),"Launch evidence")
        translated.append(dict(launch,arm=cli.BASE if w==8 else cli.WINDOW))
    def statistics(index=None):
        result=cli.statistics(translated,index)
        for old,new in (("input_s","full8_s"),("window_s","tail16_s"),
                        ("input_first","full8_first"),("window_first","tail16_first")):
            result[new]=result.pop(old)
        return result
    return dict(model=alias,whole=statistics(),cumulative=[statistics(i) for i in range(8)])
