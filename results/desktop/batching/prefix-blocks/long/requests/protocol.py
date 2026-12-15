"""Pinned prompts and proof checks for the 4K and 8K single-slot CPU policy."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
import json

HERE = Path(__file__).resolve().parent
STUDY = next(p/"results/desktop/batching/prefix-blocks" for p in HERE.parents
             if (p/"results/desktop/batching/prefix-blocks/scenarios.py").is_file())
STAFF = STUDY.parents[1]/"document-alignment/staff.csv"
STAFF_SHA = "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
AUDIT_SHA = "462b71d143a7e03df7e45f7608bbad4e374ffa1c74999e194fb62131bbd9e0ca"


def sha(data):
    return sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


if file_sha(STUDY/"audit.py") != AUDIT_SHA or file_sha(STAFF) != STAFF_SHA:
    raise ValueError("Changed shared prefix audit or staff fixture")
sys.path.insert(0,str(STUDY))
import audit
from audit import need
need(Path(audit.__file__).resolve()==STUDY/"audit.py","Wrong prefix audit module")
audit.sources(STUDY)
sys.path.pop(0)

CONTEXTS = {"granite-moe":(4096,), "qwen3-0.6b":(4096,8192)}
STEPS = 8
ARMS = ("fresh","recompute","reuse")
PAIRS = (ARMS[1:], ARMS[2:0:-1], ARMS[2:0:-1], ARMS[1:])
SCRIPTS = ("local", "batch_prompts", "cpu_cache", "fetch_desktop", "prefix_cache", "prepare_dense",
           "prepare_palette","prepare_projection","prepare_screen","weight_cache")
BRANCHES = ("East","West","North","South","Lake","Hill","Valley","River","Glen","Forest",
            "Airport","Field","Market","Harbor")
QUESTIONS = (("Amina",0,"city"), ("Willem",-1,"desk"), ("Clara",4,"team"))
SHORT = "Write only the word red.\nAnswer"
EDGE_NAMES = ("short","below","boundary","answer","repeat","limit")


def sources(repo):
    return {name:file_sha(repo/("scripts/"+name+".py")) for name in SCRIPTS}


def documents(ctx):
    """Use the public directory as a pool of fictional names and field values."""
    rows = [line.split(";") for line in STAFF.read_text(encoding="utf-8").splitlines()]
    header, staff = rows[0], rows[1:]
    need(len(staff)==24 and len(header)==4, "Directory size")
    branches = BRANCHES[:8] if ctx==4096 else BRANCHES
    lines = [";".join(header)]
    for b,branch in enumerate(branches):
        for i,item in enumerate(staff):
            # Rotate fields independently. One person in two branches need not have the same desk.
            parts = [item[0]+" "+branch] + [staff[(i+k*b)%24][k] for k in (1,2,3)]
            lines.append(";".join(parts))
    prefix = ("Use this staff directory. Match both the name and the branch. "
              "Answer with just the requested field.\n" + "\n".join(lines) + "\n\n")
    return [(person,prefix+f"What is the {field} for {person} {branches[b]}?\nAnswer")
            for person,b,field in QUESTIONS]


def metadata(alias,ctx,avx2,binary,operator):
    need(alias in CONTEXTS and type(ctx) is int and ctx in CONTEXTS[alias],"Unsupported model or context")
    need(type(avx2) is bool, "ISA")
    audit.sha(binary,"Server")
    need(type(operator) is dict and set(operator)==set(SCRIPTS),"Missing launcher files")
    for key, value in operator.items():
        audit.sha(value,key)
    width,model = audit.MODELS[alias]
    return dict(model=alias,model_sha256=model,width=width,server_sha256=binary,scripts=operator,
                driver=file_sha(HERE/"run.py"),protocol=file_sha(HERE/"protocol.py"),staff=STAFF_SHA,
                documents_sha256=audit.digest([documents(ctx),SHORT]),workers=[0,2,4],mask="0x15",
                weights="mapped",slots=1,context=ctx,batch=ctx,ubatch=256,avx2=avx2,steps=STEPS,
                seed=1,temperature=0,ignore_eos=True,raw=True)


def exact(a,b,label):
    def encode(v):
        return json.dumps(v,allow_nan=False,sort_keys=True,separators=(",",":"))
    need(encode(a)==encode(b),label)


def controls(arm,avx2,scores):
    env = dict(LLMCPU_STOCK="0", LLMCPU_DEMAND="1", LLMCPU_TRACE="1", LLMCPU_GREEDY="1",
               LLMCPU_BATCH_MIN="2", LLMCPU_MATRIX_ROWS="0", LLMCPU_ROUTE_ROWS="0",
               LLMCPU_ROUTE_SLAB="0", LLMCPU_INDEPENDENT="kv", LLMCPU_TEST_IDS="1")
    if arm!="fresh":
        env["LLMCPU_PREFIX_BLOCKS"]="1"
    if avx2:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    if scores:
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    return env


def contract(m,arm,scores):
    ctx=m["context"]
    flags=("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
           f"-c {ctx} -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
           f"--ubatch-size 256 --batch-size {ctx} --cont-batching --no-kv-unified --threads-http 2 --slots "
           "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15 "
           "--load-mode mmap --no-repack --no-warmup --no-log-prefix --no-log-timestamps").split()
    slot=dict(id=0,n_ctx=ctx,is_processing=False,speculative=False)
    if arm!="fresh":
        slot["llmcpu_prefix_block"]=256
    return dict(flags=flags,slot=slot,controls=controls(arm,m["avx2"],scores),affinity=[0,2,4])


def fingerprint(row,scores):
    return row["ids"],row["tokens"],row["text"],row["scores"] if scores else None


def same_result(row,ref,scores,label):
    for key in ("ids","tokens","text") + (("scores",) if scores else ()):
        if row[key]!=ref[key]:
            pos = next((i for i,(a,b) in enumerate(zip(row[key],ref[key])) if a!=b),
                       min(len(row[key]),len(ref[key])))
            raise ValueError(f"{label} {row['name']} {key} differ from fresh at index {pos}")


def check_row(r,name,m,scores):
    fields="name ids tokens text text_sha256 prompt_n cache_n"
    fields += " scores" if scores else " wall_s ttft_s prompt_ms predicted_ms"
    audit.keys(r,fields,name)
    need(r["name"]==name,"Unexpected row "+name)
    steps=m["steps"]
    for key,lo,hi in (("ids",2,m["context"]-steps-2),("tokens",steps,steps)):
        values=r[key]
        need(type(values) is list and lo<=len(values)<=hi and
             all(type(v) is int and 0<=v<m["width"] for v in values),name+" invalid "+key)
    n=len(r["ids"])
    need(audit.integer(r["cache_n"],0,n-1) and audit.integer(r["prompt_n"],1,n) and
         r["cache_n"]+r["prompt_n"]==n,name+" prompt accounting")
    need(type(r["text"]) is str and sha(r["text"].encode())==r["text_sha256"],name+" response hash")
    if scores:
        need(type(r["scores"]) is list and len(r["scores"])==steps,name+" score count")
        for s in r["scores"]:
            audit.sha(s,name+" logits")
    else:
        for k in ("wall_s","ttft_s","prompt_ms","predicted_ms"):
            audit.elapsed(r[k],name+" "+k)
        need(r["ttft_s"]<r["wall_s"] and r["prompt_ms"]<=1e3*r["ttft_s"]+2 and
             r["prompt_ms"]+r["predicted_ms"]<=1e3*r["wall_s"]+2,name+" inconsistent clocks")


def trace(rows,m,arm,scores):
    lines=[]
    prior=None
    for row in rows:
        n=len(row["ids"])
        count,marker=audit.reuse(prior,row["ids"],"blocks" if arm=="reuse" else "fresh")
        need(row["cache_n"]==count,f"{arm} {row['name']} expected {count} cached")
        if marker:
            lines.append(marker)
        for j,tok in enumerate(row["tokens"]):
            if scores:
                pos=n-1+j
                first=int(j==0)
                seen=row["prompt_n"] if first else 1
                offset=row["cache_n"] if first else pos
                lines.append(f"llmcpu slots view 0 {seen} 0 {offset} {first} 1 {seen*first}")
                lines.append(f"llmcpu slots scores 0 {pos} {first} {m['width']} {row['scores'][j]}")
            lines.append(f"llmcpu delivered {tok}")
        prior=row
    return lines


def shapes(rows,ctx,arm,scores):
    n=ctx//2
    docs=rows[:3]
    left=docs[0]["ids"]
    need(all(n<len(r["ids"]) and audit.lcp(left,r["ids"])>=n for r in docs),"Shared directory too short")
    need(len(set(tuple(r["ids"]) for r in docs))==3,"Duplicate directory question")
    if scores:
        short,below,boundary,answer,repeat,limit=rows[3:]
        need(len(short["ids"])<256 and audit.lcp(docs[-1]["ids"],short["ids"])<256,"Miss control")
        need(below["ids"]==left[:n-1] and boundary["ids"]==left[:n],"Wrong boundary prompts")
        need(answer["ids"]==left[:n]+boundary["tokens"][:1] and len(answer["ids"])==n+1,
             "Missing answer overlap")
        need(fingerprint(repeat,True)==fingerprint(answer,True),"Duplicate continuation changed")
        need(len(limit["ids"])==ctx-STEPS-2 and limit["ids"][:n]==left[:n],"Wrong maximum prompt")
        if arm=="reuse":
            need([r["cache_n"] for r in rows[3:]]==[0,0,n-256,n-256,n,n],
                 "Miss, terminal chunk or answer-credit mistake")


def launch(m,arm,run,scores,reference=None):
    fields="rows trace events launch" + ("" if scores else " setup_s queue_s")
    audit.keys(run,fields,arm)
    exact(run["launch"],contract(m,arm,scores),arm+" CPU launch, placement or slot changed")
    audit.products(run["events"],m)
    if m["model"]=="granite-moe":
        isa="AVX2" if m["avx2"] else "AVX-512 VNNI"
        need("llmcpu Q4_K routed tiled "+isa in run["events"],"Missing Granite routed product")
    rows=run["rows"]
    names=[q[0] for q in QUESTIONS]+(list(EDGE_NAMES) if scores else [])
    need(type(rows) is list and len(rows)==len(names),arm+" incomplete queue")
    for i,(row,name) in enumerate(zip(rows,names,strict=True)):
        check_row(row,name,m,scores)
        if reference is not None:
            same_result(row,reference[i],scores,arm)
    shapes(rows,m["context"],arm,scores)
    need(run["trace"]==trace(rows,m,arm,scores),arm+" prefix, slot, score or delivery trace")
    if not scores:
        audit.elapsed(run["setup_s"],arm+" setup")
        audit.elapsed(run["queue_s"],arm+" queue")
        need(sum(r["wall_s"] for r in rows)<=run["queue_s"]+1e-6,arm+" incomplete queue clock")
    return rows


def verify(doc,server=None,operator=None,proof=None):
    audit.keys(doc,"meta scores proof_sha256 rounds","Experiment")
    m=doc["meta"]
    expected=metadata(m["model"],m["context"],m["avx2"],server or m["server_sha256"],operator or m["scripts"])
    exact(m,expected,"Wrong source, geometry, fixture or binary")
    scores=doc["scores"]
    need(type(scores) is bool and type(doc["rounds"]) is list,"Run mode")
    if scores:
        need(doc["proof_sha256"] is None and proof is None,"Unexpected prior proof")
        baseline=None
    else:
        need(type(proof) is bytes and doc["proof_sha256"]==sha(proof),"Missing exact proof bytes")
        original=audit.decode(proof)
        need(original["scores"] is True,"Expected a full score proof")
        exact(original["meta"],m,"Proof alias, context, ISA, server or scripts differ")
        baseline=verify(original,server,operator)
    orders=(ARMS,) if scores else PAIRS
    need(len(doc["rounds"])==len(orders),"Wrong launch count")
    for group,seq in zip(doc["rounds"],orders,strict=True):
        need(type(group) is dict and tuple(group)==seq,"Unexpected policy order")
        for arm in seq:
            rows=launch(m,arm,group[arm],scores,baseline)
            if baseline is None:
                baseline=rows
    return baseline


def summarize(doc):
    m=doc["meta"]
    name=f"{m['model']} {m['context']} "+("AVX2" if m["avx2"] else "AVX-512 VNNI")
    reuse=doc["rounds"][0]["reuse"]["rows"]
    hits=[r["cache_n"] for r in reuse]
    total=sum(len(r["ids"]) for r in reuse[:3])
    common=dict(inputs=total,cached=sum(hits[:3]),evaluated=total-sum(hits[:3]))
    if doc["scores"]:
        ids=len(reuse)*STEPS
        return dict(name=name,**common,credits=hits,ids_per_arm=ids,fp32_per_arm=ids*m["width"])
    out=dict(name=name,**common)
    for field,measurement in (
        ("queue_s",lambda arm:arm["queue_s"]),
        ("setup_s",lambda arm:arm["setup_s"]),
        ("initial_ttft_s",lambda arm:arm["rows"][0]["ttft_s"]),
        ("followup_ttft_s",lambda arm:median(r["ttft_s"] for r in arm["rows"][1:])),
    ):
        a,b=([measurement(pair[arm]) for pair in doc["rounds"]] for arm in ARMS[1:])
        ratios=[x/y for x,y in zip(a,b)]
        out[field]=dict(recompute=median(a),reuse=median(b),ratios=ratios,paired=median(ratios),
                        wins=sum(r>1 for r in ratios),recompute_first=median((ratios[0],ratios[3])),
                        reuse_first=median(ratios[1:3]))
    return out
