"""Reconstruct public token fixtures and compare 256-token page suffixes against fresh scores."""
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
STUDY=next(p/"results/desktop/batching/prefix-blocks" for p in HERE.parents
           if (p/"results/desktop/batching/prefix-blocks/release/raw").is_dir())
CONTROL="b77d6e63b9fd74001af86c842bcbefaad59598bdcc056841de05fccdaff7701c"
SERVER="d624cd7295724518d7ed917243e8165568862817e616975470d6fddd86dc6d2c"
REFERENCE={"granite-moe":"2176edcdffaccbf2985254c2028f9c3fd72e3d47860760af452f8d32fac4caaf",
           "qwen3-0.6b":"0bfab183e4b85ae52af5930525cfdda02cfc662f77bd867ce455028e5c93a813"}
PROFILES=("quick","edges","directory")
ARMS=("fresh","ordinary")
SLOT=dict(id=0,n_ctx=2048,is_processing=False,speculative=False)
FLAGS="""--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 -t 3 -tb 3
--fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 256 --batch-size 2048
--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15
--load-mode mmap --no-repack --no-warmup --slots --no-kv-unified -lv 4 --no-log-prefix --no-log-timestamps""".split()
ENV={"LLMCPU_"+k:v for k,v in dict(STOCK="0",TEST_IDS="1",TEST_SLOT_LOGITS="1",DEMAND="1",TRACE="1",
    GREEDY="1",BATCH_MIN="2",ROUTE_ROWS="0",MATRIX_ROWS="0",ROUTE_SLAB="0",INDEPENDENT="kv").items()}


def need(cond,label):
    if not cond:
        raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def digest(obj):
    return sha(encode(obj))


def eq(a,b,label):
    need(encode(a)==encode(b),label)


def parse(raw):
    def unique(pairs):
        data=dict(pairs)
        need(len(data)==len(pairs),"Duplicate field")
        return data
    def invalid(_):
        raise ValueError("Nonfinite JSON")
    return json.loads(raw.decode(),object_pairs_hook=unique,parse_constant=invalid)


def read(path,pin):
    data=path.read_bytes()
    need(sha(data)==pin,"Changed input "+str(path))
    return data


SOURCE=parse(read(STUDY/"window/scores/sources.json",CONTROL))
MODELS=SOURCE["models"]


@lru_cache(None)
def original(alias):
    raw=decompress((STUDY/"release/raw"/f"reuse51-directory_{alias}.json.gz").read_bytes())
    need(sha(raw)==REFERENCE[alias],"Changed production score reference")
    doc=parse(raw)
    need(doc["meta"]["model_sha256"]==MODELS[alias]["sha256"],"Wrong model")
    return doc["rounds"][0]["fresh"]["rows"]


def common(left,right):
    return next((i for i,(x,y) in enumerate(zip(left,right)) if x!=y),min(len(left),len(right)))


def proposal(prev,cur):
    """Maximum tested-granularity cut. This is a research hypothesis."""
    if not prev:
        return 0
    p,q=len(prev),len(cur)
    shared=min(common(prev,cur),p-1,q-1)
    base=shared//256*256
    x,y=p-base,q-base
    if x>256 or y>256 or (x>=64)!=(y>=64):
        return base
    reserve=64 if x>=64 else 16
    return base+max(0,min(shared-base,x-reserve,y-reserve))//16*16


def fixtures(alias,profile):
    original_rows=original(alias)
    seed=original_rows[0]["ids"]
    other=original_rows[1]["ids"]
    cases=[]
    def add(name,kind,tokens,cut=0,reference=None):
        prev=cases[-1]["ids"] if cases else []
        need(2<=len(tokens)<=2048-8-2,"Length")
        if cut:
            need(common(prev,tokens)==cut and min(len(prev),len(tokens))>cut,"Uncontrolled overlap "+name)
        if kind in ("scalar","tiled"):
            need(cut%16==0 and cut%256 and proposal(prev,tokens)==cut,"Wrong trial cut "+name)
        if kind=="blocks":
            need(cut==proposal(prev,tokens) and cut%256==0,"Ordinary control")
        cases.append(dict(name=name,kind=kind,ids=tokens,cut=cut,reference=reference))
    def change(tokens,k):
        result=list(tokens)
        result[k]=next(t for t in other[12:48] if t!=tokens[k])
        return result
    def ladder(label,kind,first,steps):
        current=seed[:first]
        add(label+"-seed","seed",current)
        for i,(size,cut) in enumerate(steps,1):
            current=change(current[:cut+1]+seed[cut+1:size],cut)
            add(label+"-"+str(i),kind,current,cut)
    if profile=="quick":
        ladder("scalar","scalar",48,[(48,32),(63,16)])
        ladder("tiled","tiled",80,[(80,16),(96,16),(160,32),(160,96)])
        ladder("page","tiled",416,[(421,352)])
        ladder("cross","diagnostic",79,[(79,16)])
    elif profile=="edges":
        ladder("single-page","scalar",32,[(32,16),(47,16),(47,16),(48,16),(63,32)])
        ladder("boundary","tiled",96,[(96,32),(127,32),(128,48),(192,64),(255,128),(256,176),(256,192)])
        ladder("page-low","scalar",319,[(318,288),(304,288),(288,272)])
        ladder("page-high","tiled",384,[(385,320),(448,320),(511,384),(512,432)])
        ladder("trailing","diagnostic",64,[(64,16)])
        ladder("cross-source","diagnostic",63,[(96,16)])
        ladder("cross-target","diagnostic",96,[(63,16)])
        ladder("one","diagnostic",64,[(64,63)])
    elif profile=="directory":
        # A real unmodified second question at every cut. A single
        # predecessor token differs if a shorter-than-natural hit is needed.
        natural=common(seed,other)
        chosen=proposal(seed,other)
        cap=chosen//256*256
        probes=[("blocks","blocks",cap)]
        if chosen>cap:
            probes.append(("aligned","tiled",chosen))
        else:
            probes.append(("would-cross","diagnostic",cap+48))
        probes.append(("longest","diagnostic",natural))
        for name,kind,cut in probes:
            first=seed if cut==natural else change(seed,cut)
            add(name+"-seed","seed",first,reference=0 if cut==natural else None)
            add(name,kind,other,cut,reference=1)
    else:
        raise ValueError("Profile")
    return cases


def metadata(alias,profile,server,avx2):
    need(alias in REFERENCE and profile in PROFILES and type(avx2) is bool and re.fullmatch("[0-9a-f]{64}",server),
         "Control settings")
    return dict(model=alias,gguf=MODELS[alias],profile=profile,steps=8 if profile=="directory" else 3,
                workers=[0,2,4],avx2=avx2,server_sha256=server,inputs_sha256=digest(fixtures(alias,profile)),
                prior_sha256=REFERENCE[alias],helpers_sha256=CONTROL,
                tools={k:sha((HERE/k).read_bytes()) for k in ("gate.py","probe.py")})


def controls(avx2):
    return dict(ENV,LLMCPU_AVX512="0",LLMCPU_VNNI="0") if avx2 else ENV


def request(case,arm,n):
    return dict(id_slot=0,prompt=case["ids"],n_predict=n,return_tokens=True,cache_prompt=arm=="ordinary" and
                bool(case["cut"]),ignore_eos=True,seed=1,temperature=0)


def inspect(run,arm,m,cases):
    need(set(run)==set("arm flags controls slots masks buffered trace events rows".split()) and run["arm"]==arm,
         "Wrong arm")
    eq(run["flags"],FLAGS,"Launch flags")
    eq(run["controls"],controls(m["avx2"]),"Server controls")
    eq(run["slots"],[SLOT],"Unexpected guard")
    eq(run["masks"],[[0,2,4]],"Worker placement")
    need(any("CPU_Mapped model buffer size" in s for s in run["buffered"]) and
         not any(tag in s for s in run["buffered"] for tag in ("CPU_REPACK","using device CUDA")),"Device")
    alias=m["model"]
    isa="AVX-512 VNNI" if not m["avx2"] else ("AVX2-FMA" if alias=="qwen3-0.6b" else "AVX2")
    product="llmcpu "+("Q8_0 GEMV " if alias=="qwen3-0.6b" else "Q4_K raw GEMV ")+isa
    need(product in run["events"] and "llmcpu greedy AVX2" in run["events"],"Missing dispatch")
    if m["avx2"]:
        need(not any("AVX-512" in s or "VNNI" in s for s in run["events"]),"Wide path in restricted control")
    elif alias=="qwen3-0.6b":
        need("llmcpu Q8_0 16-token prompt AVX-512 VNNI" in run["events"],"Missing Q8_0 tile")
    n=m["steps"]
    width=m["gguf"]["width"]
    expected=[]
    result=[]
    for case,r in zip(cases,run["rows"],strict=True):
        need(set(r)==set("name payload_sha256 answer counts settings scores".split()),"Row fields")
        eq(r["name"],case["name"],"Order")
        eq(r["payload_sha256"],digest(request(case,arm,n)),"Request")
        size=len(case["ids"])
        c=case["cut"] if arm=="ordinary" else 0
        ans=r["answer"]
        ids=ans["tokens"]
        need(len(ids)==n and all(type(i) is int and 0<=i<width for i in ids) and
             isinstance(ans["content"],str),"Token IDs or content")
        eq(ans,dict(tokens=ids,content=ans["content"],id_slot=0,index=0,stop=True,stop_type="limit",
                    stopping_word="",truncated=False,tokens_evaluated=size,tokens_predicted=n,
                    tokens_cached=size+n-1),"Finish state")
        eq(r["counts"],dict(cache_n=c,prompt_n=size-c,predicted_n=n),"Cache mismatch "+case["name"])
        temp=r["settings"]["temperature"]
        need(type(temp) in (int,float) and temp==0,"Temperature")
        eq(r["settings"],dict(seed=1,n_predict=n,temperature=temp,ignore_eos=True,n_probs=0,stream=False,
                              backend_sampling=False),"Sampler")
        for j,(token,h) in enumerate(zip(ids,r["scores"],strict=True)):
            need(re.fullmatch("[0-9a-f]{64}",h),"Bad score digest")
            pp=int(j==0)
            pos=size+j-1
            start=c if pp else pos
            length=pos+1-start
            expected.extend([f"llmcpu slots view 0 {length} 0 {start} {pp} 1 {length*pp}",
                             f"llmcpu slots scores 0 {pos} {pp} {width} {h}",f"llmcpu delivered {token}"])
        signature=dict(tokens=ids,text_sha256=sha(ans["content"].encode()),scores=r["scores"])
        if case["reference"] is not None and arm=="fresh" and not m["avx2"]:
            source=original(alias)[case["reference"]]
            eq(signature,{k:source[k] for k in signature},"Fresh directory differs from original controller")
        result.append(signature)
    eq(run["trace"],expected,"Slot view, position, digest or delivery discrepancy")
    return result


def compare(doc,server):
    m=doc["meta"]
    alias=m["model"]
    eq(m,metadata(alias,m["profile"],server,m["avx2"]),"Metadata")
    cases=fixtures(alias,m["profile"])
    eq(doc["cases"],cases,"Changed fixture")
    fresh,reused=[inspect(r,arm,m,cases) for r,arm in zip(doc["runs"],ARMS,strict=True)]
    groups={}
    differences=[]
    for case,a,b in zip(cases,fresh,reused,strict=True):
        label=case["kind"]
        group=groups.setdefault(label,dict(requests=0,full_scores=0,extra_credit=0,changed=0))
        group["requests"]+=1
        group["full_scores"]+=m["steps"]*m["gguf"]["width"]
        group["extra_credit"]+=case["cut"]%256
        if a!=b:
            group["changed"]+=1
            at=[j for j,(x,y) in enumerate(zip(a["tokens"],b["tokens"])) if x!=y]
            drift=[j for j,(x,y) in enumerate(zip(a["scores"],b["scores"])) if x!=y]
            differences.append(dict(name=case["name"],kind=label,id_steps=at,score_steps=drift,
                         same_history=[j for j in drift if not at or j<=at[0]],text=a["text_sha256"]!=b["text_sha256"]))
    return dict(passed=all(d["kind"]=="diagnostic" for d in differences),groups=groups,differences=differences)


def verify(path,server):
    raw=path.read_bytes()
    doc=parse(raw)
    need("invalid" not in doc,doc.get("invalid","Invalid record"))
    need(set(doc)=={"meta","cases","runs","result"},"Receipt structure")
    eq(compare(doc,server),doc["result"],"Result")
    print("PASS" if doc["result"]["passed"] else "REJECT",path,sha(raw),json.dumps(doc["result"],sort_keys=True))
    return 0 if doc["result"]["passed"] else 1
