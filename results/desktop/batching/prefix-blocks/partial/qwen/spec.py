"""Model-free verification of the guarded Qwen3 final-chunk experiment."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import runpy
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import gate as original
from gate import parse,eq,need,sha,digest,read
need(Path(original.__file__).resolve()==HERE.parent/"gate.py","Wrong pilot")
GATE="05416e8f5837af3ec7866a715e4136307d7556f8610a5aa8db64cf024196a614"
RECEIPT="6e1131df2d236733eb6ddaf2bc887da76606b45f126e1f2d751ae841b30df4de"
MANIFEST=parse(read(HERE/"candidate.json",RECEIPT))
ALIAS="qwen3-0.6b"
MODEL=original.MODELS[ALIAS]
SHAPES=("quick","edges")
NATURAL=("raw","chat")
PROFILES=(*SHAPES,"directory",*NATURAL)
ROLES=("fresh","blocks","partial")
QUESTIONS=((0,13),(1,13),(3,13),(4,13),(2,47),(5,47),(6,47),(7,47))
NAMES=("Amina","Clara","Jacob","Fatima","Vera","Willem","Ingrid","Bruno")
PAGES=256
SCENARIOS="29f33e969ec37e6ca35f8dab5a6fa0327bd6f78f0cc42af766a6283e49a90d77"


def tools():
    read(HERE.parent/"gate.py",GATE)
    read(HERE/"candidate.json",RECEIPT)
    return {n:sha((HERE/n).read_bytes()) for n in ("spec.py","collect.py","candidate.json","../gate.py")}


def metadata(profile,binary,avx2):
    need(profile in PROFILES and type(avx2) is bool and re.fullmatch("[a-f0-9]{64}",binary),"Command settings")
    return dict(model=ALIAS,gguf=MODEL,server_sha256=binary,native=MANIFEST["after"],
                helpers=original.SOURCE["helper_sha256"],pilot_sha256=original.REFERENCE[ALIAS],
                tools=tools(),profile=profile,avx2=avx2,workers=[0,2,4],questions_sha256=SCENARIOS,
                steps=3 if profile in SHAPES else 8,ignore_eos=profile not in NATURAL)


def controls(role,avx2,scores=True):
    env=original.controls(avx2).copy()
    if role!="fresh":
        env["LLMCPU_PREFIX_BLOCKS"]="1"
    if role=="partial":
        env["LLMCPU_PREFIX_PARTIAL"]=ALIAS
    if not scores:
        env.pop("LLMCPU_TEST_SLOT_LOGITS")
    return env


def slot(role):
    s=original.SLOT.copy()
    if role!="fresh":
        s["llmcpu_prefix_block"]=256
    if role=="partial":
        s["llmcpu_prefix_partial"]=16
    return s


@lru_cache(None)
def questions():
    path=original.STUDY/"scenarios.py"
    read(path,SCENARIOS)
    source=runpy.run_path(str(path))
    read(source["SOURCE"],original.SOURCE["fixture_sha256"])
    docs=source["documents"]()
    archived=original.original(ALIAS)
    result=[]
    for i,count in QUESTIONS:
        name,prompt=docs[i]
        document,question=prompt.split("\n\n")
        # Preserve the original title, table header, complete staff records,
        # blank separator and unmodified question. Every subject is present.
        page="\n".join(document.splitlines()[:count+2])
        text=page+"\n\n"+question
        ids=archived[i]["ids"]
        newlines=[j for j,t in enumerate(ids) if t==198]
        need(name==archived[i]["name"] and name+" East;" in page and len(newlines)==72 and ids.count(271)==1,
             "Directory structure")
        # Qwen uses 198 at a single newline and 271 at the blank separator.
        # Live tokenization must reproduce these exact release subsequences.
        expected=ids[:newlines[count]]+ids[ids.index(271):]
        result.append((name,text,expected))
    eq([x[0] for x in result],list(NAMES),"Query order")
    eq([len(x[2]) for x in result],[225,224,224,225,723,724,724,723],"Source length")
    return result


def static_cases(profile):
    if profile in SHAPES:
        return [dict(name=r["name"],ids=r["ids"],reset=r["kind"]=="seed") for r in original.fixtures(ALIAS,profile)]
    need(profile=="directory","Expected token fixture")
    return [dict(name=r["name"],ids=r["ids"],reset=i==0) for i,r in enumerate(original.original(ALIAS))]


def validate_inputs(items,profile):
    if profile not in NATURAL:
        eq(items,static_cases(profile),"Token fixture")
        return
    for i,(case,(name,text,expected)) in enumerate(zip(items,questions(),strict=True)):
        need(set(case)=={"name","ids","reset","rendered","pieces"} and case["name"]==name and
             case["reset"] is (i==0),"Question identity")
        ids,rendered=case["ids"],case["rendered"]
        need(type(rendered) is str and rendered.count(text)==1 and type(ids) is list and 2<=len(ids)<=2038
             and all(type(t) is int and 0<=t<MODEL["width"] for t in ids),"Prompt array")
        if profile=="raw":
            eq(ids,expected,"Different raw tokenizer")
            eq(rendered,text,"Different raw question")
        else:
            need("<|im_start|>user" in rendered and "<|im_start|>assistant" in rendered,"Chat template")
        pieces=case["pieces"]
        eq([p["id"] for p in pieces],ids,"Token pieces")
        rendered_bytes=b"".join(p["piece"].encode() if type(p["piece"]) is str else bytes(p["piece"]) for p in pieces)
        need(rendered_bytes==text.encode() if profile=="raw" else text.encode() in rendered_bytes,"Question bytes")
    need(len({tuple(r["ids"]) for r in items})==8,"Duplicate question")


def prefix(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))


def cut(a,b,role):
    """Independently enumerate possible stopping boundaries, using only prompt IDs."""
    if not a or role=="fresh":
        return 0
    p,q=len(a),len(b)
    raw=prefix(a,b)
    base=max(j for j in range(0,min(p,q),PAGES) if j<=raw)
    if role=="blocks" or max(p,q)>base+PAGES:
        return base
    stop=base
    for j in range(base+16,min(p,q,raw+1),16):
        if min(p,q)-j>=64 or (max(p,q)-base<64 and min(p,q)-j>=16):
            stop=j
    return stop


def payload(m,role,case):
    return dict(id_slot=0,prompt=case["ids"],n_predict=m["steps"],cache_prompt=role!="fresh" and not case["reset"],
                ignore_eos=m["ignore_eos"],return_tokens=True,temperature=0,seed=1)


def launch(run,m,items,role,scores=True):
    eq([run["role"],run["slots"],run["flags"],run["controls"],run["masks"]],
       [role,[slot(role)],original.FLAGS,controls(role,m["avx2"],scores),[[0,2,4]]],"Selector or CPU controls")
    need(set(run)==set("role slots flags controls masks trace events mapped input_sha256 rows".split()),"Launch fields")
    eq(run["input_sha256"],digest(items),"Different rendered inputs")
    need(any("CPU_Mapped model buffer size" in line for line in run["mapped"]) and
         not any(t in line for line in run["mapped"] for t in ("CPU_REPACK","using device CUDA")),"Mapping")
    events=run["events"]
    expected={"llmcpu greedy AVX2","llmcpu qwen3 partial rollback, no probe"}
    if m["avx2"]:
        need(not any("AVX-512" in line or "VNNI" in line for line in events),"Wide instruction in AVX2 control")
        expected.update(("llmcpu Q8_0 GEMV AVX2-FMA","llmcpu Q8_0 prompt AVX2-FMA"))
    else:
        expected.update(("llmcpu Q8_0 GEMV AVX-512 VNNI","llmcpu Q8_0 16-token prompt AVX-512 VNNI"))
    need(events==sorted(set(events)) and expected<=set(events),"Missing measured dispatch")
    trace=[]
    previous=stored=[]
    signatures=[]
    cache=[]
    for i,(r,case) in enumerate(zip(run["rows"],items,strict=True)):
        req=payload(m,role,case)
        eq(r["payload_sha256"],digest(req),"Payload")
        need(set(r)==set("name payload_sha256 settings answer counts scores".split()) and case["name"]==r["name"],
             "Answer owner")
        ids=case["ids"]
        size=len(ids)
        amount=cut(previous,ids,role) if req["cache_prompt"] else 0
        cache.append(amount)
        if req["cache_prompt"]:
            raw=prefix(stored,ids)
            trace.append(f"llmcpu prefix blocks {raw} {len(previous)} {size} {amount}")
        ans=r["answer"]
        tokens=ans["tokens"]
        stop=ans["stop_type"]
        n=len(tokens)
        need(all(type(t) is int and 0<=t<MODEL["width"] for t in tokens) and 1<=n<=m["steps"] and
             ((stop=="limit" and n==m["steps"]) or (not m["ignore_eos"] and stop=="eos")) and
             type(ans["content"]) is str,"Sampled IDs or stop")
        eq(ans,dict(tokens=tokens,content=ans["content"],index=0,id_slot=0,stop=True,stop_type=stop,
                    stopping_word="",truncated=False,tokens_cached=size+n-1,tokens_evaluated=size,
                    tokens_predicted=n),"Length or cache ownership")
        eq(r["counts"],dict(cache_n=amount,prompt_n=size-amount,predicted_n=n),"Cache count "+r["name"])
        t=r["settings"]["temperature"]
        need(type(t) in (int,float) and t==0,"Sampling temperature")
        eq(r["settings"],dict(temperature=t,ignore_eos=m["ignore_eos"],seed=1,n_predict=m["steps"],n_probs=0,
                              backend_sampling=False,stream=False),"Sampling control")
        need(len(r["scores"])==(n if scores else 0),"Wrong score count")
        for j,token in enumerate(tokens):
            if scores:
                h=r["scores"][j]
                need(re.fullmatch("[0-9a-f]{64}",h),"Bad score digest")
                pos=size+j-1
                start=amount if j==0 else pos
                count=pos+1-start
                trace.extend([f"llmcpu slots view 0 {count} 0 {start} {int(j==0)} 1 {count if not j else 0}",
                              f"llmcpu slots scores 0 {pos} {int(j==0)} {MODEL['width']} {h}"])
            trace.append(f"llmcpu delivered {token}")
        signature=dict(tokens=tokens,stop=stop,text_sha256=sha(ans["content"].encode()),scores=r["scores"])
        if m["profile"]=="directory" and role=="fresh" and scores and not m["avx2"]:
            old=original.original(ALIAS)[i]
            eq({k:signature[k] for k in ("tokens","scores","text_sha256")},
               {k:old[k] for k in ("tokens","scores","text_sha256")},"Historic release parity")
        signatures.append(signature)
        previous,stored=ids,ids+tokens[:-1]
    eq(run["trace"],trace,"Prefix marker, view, complete FP32 hash or delivered ID")
    return signatures,cache


def evaluate(doc,binary):
    m=doc["meta"]
    eq(m,metadata(m["profile"],binary,m["avx2"]),"Source identity")
    validate_inputs(doc["inputs"],m["profile"])
    all_rows={}
    credit={}
    for run,role in zip(doc["runs"],ROLES,strict=True):
        all_rows[role],credit[role]=launch(run,m,doc["inputs"],role)
    changed=[]
    for role in ROLES[1:]:
        for i,(a,b) in enumerate(zip(all_rows["fresh"],all_rows[role],strict=True)):
            if a==b:
                continue
            n=prefix(a["tokens"],b["tokens"])
            diff=[j for j,(x,y) in enumerate(zip(a["scores"],b["scores"])) if x!=y]
            changed.append(dict(role=role,row=i,different_rows=diff,same_history=[k for k in diff if k<=n],
                                first_id=n if a["tokens"]!=b["tokens"] else None,stop=a["stop"]!=b["stop"],
                                text=a["text_sha256"]!=b["text_sha256"]))
    added=sum(credit["partial"])-sum(credit["blocks"])
    need(added==0 if m["profile"]=="directory" else added>0,"No applicable extra prefix")
    if m["profile"]=="raw":
        eq(credit["blocks"],[0,0,0,0,0,512,512,512],"Document blocks")
        eq(credit["partial"],[0,160,160,160,0,656,656,656],"Document suffixes")
    nout=sum(len(r["tokens"]) for r in all_rows["fresh"])
    return dict(passed=not changed,profile=m["profile"],avx2=m["avx2"],differences=changed,
                input_ids=sum(len(i["ids"]) for i in doc["inputs"]),credit=credit,additional=added,
                outputs=nout,eos=sum(r["stop"]=="eos" for r in all_rows["fresh"]),fp32=nout*MODEL["width"])


def proof(path,binary):
    raw=path.read_bytes()
    doc=parse(raw)
    need("invalid" not in doc,doc.get("invalid","Missing report"))
    need(set(doc)=={"meta","inputs","runs","result"},"Proof structure")
    eq(doc["result"],evaluate(doc,binary),"Verdict")
    return doc,sha(raw)
