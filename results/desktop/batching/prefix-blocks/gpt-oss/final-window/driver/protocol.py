"""Public prompts and independent GPT-OSS answer-channel evidence checks."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
SCRIPTS=HERE/"candidate/scripts"
MODEL="27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SERVER="72b2a9c51d84c8465b4be142df622d090a728880b138f40ff84a1dd9b0212f52"
SOURCE="5e75b7232458412f4ebfa304660078a856dc9e32b23fbb648001521f427e0edc"
STAFF="b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
FIXTURE=Path("results/desktop/document-alignment/staff.csv")
TAIL=("<|start|>assistant<|channel|>analysis<|message|><|end|>"
      "<|start|>assistant<|channel|>final<|message|> ")
SPECIAL=("return","call","start","channel","message","end","constrain","endoftext")
MARKERS=["<|"+key+"|>" for key in SPECIAL]
SLOT=dict(id=0,n_ctx=2048,is_processing=False,speculative=False,llmcpu_prefix_oss="gpt-oss-20b",llmcpu_prefix_block=256)
FLAGS="""--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 -t 3 -tb 3
--fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 256 --batch-size 2048
--cont-batching --no-kv-unified --threads-http 2 --slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0
--device none --cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup
-lv 4 --no-log-prefix --no-log-timestamps""".split()
ENV={"LLMCPU_"+k:v for k,v in dict(AVX512="1",VNNI="1",STOCK="0",TEST_IDS="1",TEST_SLOT_LOGITS="1",
     TRACE="1",DEMAND="1",GREEDY="1",PREFIX_BLOCKS="1",PREFIX_OSS="gpt-oss-20b",INDEPENDENT="kv",
     BATCH_MIN="2",ROUTE_ROWS="0",MATRIX_ROWS="0",ROUTE_SLAB="0").items()}
OPS={"llmcpu greedy AVX2","llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI",
     "llmcpu gpt-oss partial rollback, no probe"}
ALIASES=("recompute","reuse")


class Invalid(Exception):
    """Only fixed diagnostic labels may leave a failed collector."""


def need(ok,label):
    if not ok:
        raise Invalid(label)


def parse(raw):
    def unique(items):
        d=dict(items)
        need(len(d)==len(items),"duplicate field")
        return d
    def invalid(n):
        raise Invalid("nonfinite JSON")
    return json.loads(raw.decode(),object_pairs_hook=unique,parse_constant=invalid)


def sha(raw):
    return sha256(raw).hexdigest()


def digest(x):
    return sha(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode())


def eq(x,y,why):
    need(digest(x)==digest(y),why)


def hash_ok(h):
    return type(h) is str and bool(re.fullmatch("[0-9a-f]{64}",h))


def token(x):
    return type(x) is int and 0<=x<201088


def scripts():
    files=("study.py","protocol.py","candidate/scripts/batch_prompts.py","candidate/scripts/oss_answer.py",
           "examples/fact.jsonl","source.json")
    pins={key:sha((HERE/key).read_bytes()) for key in files}
    need(pins["source.json"]==SOURCE,"source pin")
    return pins


def questions(mode,fixture):
    fact=parse((HERE/"examples/fact.jsonl").read_bytes())
    need(fact["id"]=="pickup" and fact["steps"]==8 and "482" in fact["prompt"],"example")
    if mode=="smoke":
        return [fact,dict(fact,steps=1)]
    need(mode=="complete","mode")
    raw=fixture.read_bytes()
    need(sha(raw)==STAFF,"fixture")
    head,*people=raw.decode().splitlines()
    def page(n):
        entries=[line.replace(";"," "+direction+";",1) for direction in ("East","West") for line in people]
        return head+"\n"+"\n".join(entries[:n])+"\n"
    arithmetic=("Answer the arithmetic question with just the integer. Ignore this fictional directory.\n"+
                page(20)+"\nQuestion: ")
    rows=[fact]+[dict(id=i,prompt=arithmetic+q,steps=96) for i,q in enumerate(("1 + 1 = ?","3 + 2 = ?","9 - 2 = ?"))]
    prompt="Use the following fictional directory. Answer with one field.\n"+page(42)
    for name,field in (("Amina","City"),("Bruno","Desk"),("Clara","Team")):
        rows.append(dict(id=name,prompt=prompt+f"{field} for {name} East?\nAnswer",steps=16))
    return [*rows,dict(rows[4],steps=1),rows[4]]


def jsonl(items):
    return "".join(json.dumps(x,allow_nan=False)+"\n" for x in items).encode()


def meta(mode,inputs):
    return dict(mode=mode,model_sha256=MODEL,model_bytes=12109566624,server_sha256=SERVER,
                input_sha256=sha(jsonl(inputs)),sources=scripts(),workers=[0,2,4])


def fields(obj,names):
    need(set(obj)==set(names.split()),"record fields")


def output(row,q):
    fields(row,"id response stop prompt_tokens generated_tokens answer_status")
    eq(row["id"],q["id"],"wrong request ordinal")
    n=row["generated_tokens"]
    need(type(n) is int and 1<=n<=q["steps"] and type(row["prompt_tokens"]) is int and
         1<=row["prompt_tokens"]<=2046-q["steps"],"decoded length")
    status,text=row["answer_status"],row["response"]
    need((row["stop"]=="limit" and n==q["steps"] and status=="limit") or
         (row["stop"]=="eos" and status in ("complete","empty","unexpected_stop","unexpected_channel")),
         "stop reason")
    if status=="complete":
        need(type(text) is str and text.strip() and "<|" not in text and "|>" not in text and n>=2,"final answer")
    else:
        need(text is None,"unverified response retained")


def trace(arm,mode,inputs):
    fields(arm,"arm controls flags slots masks operations kv marker_ids suffix rows")
    need(arm["arm"]==mode,"wrong policy")
    eq(arm["flags"],FLAGS,"server command")
    eq(arm["controls"],ENV,"server controls")
    eq(arm["slots"],[SLOT],"guard")
    eq(arm["masks"],[[0,2,4]],"worker masks")
    eq(arm["operations"],sorted(OPS),"CPU markers")
    eq(arm["kv"],[2048,512],"KV geometry")
    markers=arm["marker_ids"]
    need(len(markers)==len(SPECIAL) and all(map(token,markers)) and len(set(markers))==len(markers),"special tokens")
    suffix=arm["suffix"]
    need(all(map(token,suffix)),"assistant suffix")
    eq([markers.index(i) for i in suffix if i in markers],[2,3,4,5,2,3,4],"assistant channel layout")
    previous,prior_total=[],0
    checked=[]
    for i,(row,q) in enumerate(zip(arm["rows"],inputs,strict=True)):
        fields(row,"input rendered_sha256 reply counts marker delivery_verified terminal embedded body_sha256 "
                   "output_sha256 scores")
        ids=row["input"]
        reply=row["reply"]
        output(reply,q)
        n=reply["generated_tokens"]
        need(hash_ok(row["rendered_sha256"]) and all(map(token,ids)) and ids[-len(suffix):]==suffix and
             reply["prompt_tokens"]==len(ids),"rendered assistant tail")
        reusable=mode=="reuse" and i>0
        common=next((j for j,(x,y) in enumerate(zip(previous,ids)) if x!=y),min(len(previous),len(ids)))
        k=min(common,len(previous)-1,len(ids)-1)//256*256 if reusable else 0
        if not 1<=prior_total-k<=256:
            k=0
        eq(row["counts"],dict(prompt_n=len(ids)-k,cache_n=k,predicted_n=n,tokens_cached=len(ids)+n-1),
           "cache or EOS accounting")
        if reusable:
            marker=row["marker"]
            need(len(marker)==4 and type(marker[0]) is int and common<=marker[0]<=min(prior_total,len(ids)) and
                 (common==len(previous) or marker[0]==common),"actual common prefix")
            eq(marker[1:],[len(previous),len(ids),k],"cache cut")
        else:
            need(row["marker"] is None,"unexpected prefix")
        need(row["delivery_verified"] is True and type(row["terminal"]) is bool and type(row["embedded"]) is bool,
             "delivery or channel state")
        if reply["answer_status"]=="complete":
            need(row["terminal"] and not row["embedded"] and hash_ok(row["output_sha256"]) and
                 row["body_sha256"]==sha(reply["response"].encode()),"unverified answer bytes")
        else:
            need(row["body_sha256"] is None and row["output_sha256"] is None,"non-answer metadata")
        need(len(row["scores"])==n and all(map(hash_ok,row["scores"])),"missing score rows")
        checked.append({k:v for k,v in row.items() if k not in ("counts","marker")})
        previous,prior_total=ids,len(ids)+n-1
    return checked


def evaluate(doc,fixture):
    mode=doc["meta"]["mode"]
    inputs=questions(mode,fixture)
    eq(doc["meta"],meta(mode,inputs),"identity")
    arms=[trace(arm,role,inputs) for arm,role in zip(doc["arms"],ALIASES,strict=True)]
    need(type(doc["all_ids_equal"]) is bool,"comparison")
    matches=arms[0]==arms[1] and doc["all_ids_equal"]
    rows=[r["reply"] for r in arms[0]]
    actual=[r["counts"]["cache_n"] for r in doc["arms"][1]["rows"]]
    status=[r["answer_status"] for r in rows]
    expected=["482",None] if mode=="smoke" else ["482","2","5","7","Paris","R117","Cedar",None,"Paris"]
    correct=[i for i,(r,answer) in enumerate(zip(rows,expected,strict=True)) if answer is not None and
             r["answer_status"]=="complete" and r["response"].strip()==answer]
    # Separate content accuracy from exactness. The single-token case
    # deliberately cannot contain both the answer and its terminator.
    coverage=(all(s==("limit" if want is None else "complete") for s,want in zip(status,expected)) and
              (mode=="smoke" or min(actual[2],actual[3],*actual[5:])>0))
    return dict(mode=mode,passed=matches and coverage and 0 in correct,parity=matches,coverage=coverage,
                answers=status,exact_fact_ordinals=correct,cache_n=actual,outputs=[r["generated_tokens"] for r in rows],
                scores_per_reference=sum(r["generated_tokens"] for r in rows)*201088)


def validate(path,fixture):
    raw=path.read_bytes()
    doc=parse(raw)
    need("invalid" not in doc,"invalid collector evidence")
    fields(doc,"arms meta result all_ids_equal")
    eq(doc["result"],evaluate(doc,fixture),"different verdict")
    return doc,sha(raw)


def replay_record(proof,fixture):
    doc,pin=validate(proof,fixture)
    result=doc["result"]
    need(result["mode"]=="complete" and result["passed"],"passing complete proof required")
    rows=[r["reply"] for r in doc["arms"][0]["rows"]]
    return dict(proof_sha256=pin,source_sha256=scripts(),stdout_sha256=sha(jsonl(rows)),
                ordinal_sha256=[sha(jsonl([r])) for r in rows],policies=["reuse","recompute"])
