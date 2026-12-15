"""Workloads, source identities and server settings for four-slot indexed attention."""
from hashlib import sha256
import json
from pathlib import Path
import re

HERE=Path(__file__).resolve().parent
MODELS={
    "qwen3-0.6b":(151936,639446688,"9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "granite-moe":(49155,821845024,"074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
}
CONTEXTS=(256,512)
ARMS=("solo","default","gaps")
CPUS=[0,2,4]
WEIGHTS=("repack","mapped")
ISAS=("auto","avx2")
HELPERS={
    "tests/slot_replay.py":"3e4d167b9eef161c880b845c0b54e33dc70bbe849110d21806e1278529cc1c8a",
    "tests/slot_natural.py":"0139fd6489ad79d035915e86029d1ea124a6b4ce87eaa851bc955096e813dcf0",
    "scripts/weight_cache.py":"7c52c2ccf9629338d40dfe12a11418dc0d33ade3ef4bf64611b64aac5bef55d6",
    "scripts/fetch_desktop.py":"92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034",
}
FILES=(*HELPERS,"scripts/local.py","scripts/bench_answers.py","scripts/bench_desktop.py",
       "scripts/check_desktop_avx2.py",*("src/desktop/"+k for k in (
           "slots.hpp","slots.cmake","slot_server.inc","slot_order.inc","slot_context.inc","slot_proof.hpp",
           "gap_plan.hpp","gap_matrix.inc","gap_rows.cmake")))
TOOLS=("work.py","audit.py","bench.py","paired.py")
CHATS=(
    ("city","Reply with one word. What is the capital of France?",32),
    ("count","Count from 1 to 100 in English words, separated by commas.",11),
    ("word","Answer with only the word OK.",32),
    ("plan","Give seven steps for planting a tomato seed.",13),
    ("math","Only return the number. What is 2 + 2?",32),
    ("names","List all months of the year in alphabetical order.",8),
    ("bool","Is water wet? Reply with yes or no.",32),
    ("days","Name the seven days of the week, then explain each name.",7),
)
CHAT_KEYS=[k for k,_,_ in CHATS]
MASKS={f"mask-{m:02d}":tuple(s for s in range(4) if m>>s&1) for m in range(1,16)}
SPARSE=[k for k,ids in MASKS.items() if ids[-1]-ids[0]+1>len(ids)]
# Output position is prompt length - 1 + generation index. Late requests
# reach at least 257. The final triple skips slot 1 after its late request.
BOUNDARY={
    "pair-13":[(1,248,11),(3,248,11)],
    "triple-013":[(0,247,13),(1,250,10),(3,248,12)],
    "triple-023":[(0,246,14),(2,248,12),(3,251,9)],
}


def need(condition,label):
    if not condition: raise ValueError(label)


def sha(data):
    return sha256(data).hexdigest()


def valid(h):
    return type(h) is str and bool(re.fullmatch("[0-9a-f]{64}",h))


def encode(x,sort=False):
    return json.dumps(x,separators=(",",":"),allow_nan=False,sort_keys=sort).encode()


def read(body):
    def pairs(items):
        d=dict(items)
        need(len(d)==len(items),"Duplicate JSON key")
        return d
    def invalid(value):
        raise ValueError("Invalid number "+value)
    return json.loads(body.decode(),object_pairs_hook=pairs,parse_constant=invalid)


def equal(a,b,label):
    need(encode(a,True)==encode(b,True),label)


def digest(x):
    return sha(encode(x))


def valid_ids(ids,width):
    return type(ids) is list and bool(ids) and all(type(t) is int and 0<=t<width for t in ids)


def source(repo):
    files={k:sha((repo/k).read_bytes()) for k in FILES}
    need(all(files[k]==v for k,v in HELPERS.items()),"Protocol helpers changed")
    return files


def metadata(alias,weights,isa,server,files):
    need(weights in WEIGHTS and isa in ISAS and valid(server) and alias in MODELS,"Unsupported profile")
    need(set(files)==set(FILES) and all(valid(x) for x in files.values()) and
         all(files[k]==v for k,v in HELPERS.items()),"Bad source manifest")
    width,size,h=MODELS[alias]
    return dict(format="four64-scores-1",alias=alias,weights=weights,isa=isa,width=width,model_bytes=size,
                model_sha256=h,server_sha256=server,sources=files,cpus=CPUS,threads=3,mask="0x15",
                contexts=list(CONTEXTS),tools={k:sha((HERE/k).read_bytes()) for k in TOOLS})


def controls(m,arm,timed):
    env=dict(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_GREEDY="1")
    if not timed: env.update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
    if m["isa"]=="avx2": env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    if m["weights"]=="mapped": env.update(LLMCPU_DEMAND="1")
    if arm!="solo": env.update(LLMCPU_SLOT_POLICY="exact")
    if arm=="gaps": env.update(LLMCPU_SLOT_GAPS="1")
    return env


def flags(m,arm,ctx):
    n=1 if arm=="solo" else 4
    extra="--load-mode mmap --no-repack" if m["weights"]=="mapped" else ""
    return f"""--offline --no-webui --no-mmproj --host 127.0.0.1 --port PORT --threads-http 8
    --metrics --slots --parallel {n} --cont-batching --no-kv-unified -c {n*ctx} --batch-size {n*ctx}
    --ubatch-size {ctx} --fit off -t 3 -tb 3 --cpu-mask 0x15 --cpu-mask-batch 0x15 -ngl 0 --device none
    --reasoning off --no-cache-prompt --no-context-shift --ctx-checkpoints 0 --cache-ram 0
    --no-log-prefix --no-log-timestamps {extra} --no-warmup""".split()


def waves(ctx):
    need(ctx in CONTEXTS,"Wrong context size")
    def probes(name,slots):
        return [(f"{name}-{s}",s,9,2) for s in slots]
    work={"warm":probes("warm",range(4))}
    for i,(name,slots) in enumerate(MASKS.items(),1):
        base=3 if len(slots)==1 else (6 if name in SPARSE else 5)
        work[name]=[(f"{name}-{s}",s,10+(i*3+s)%7,base+(i+s)%3) for s in slots]
    if ctx==512:
        for name,tasks in BOUNDARY.items():
            work[name]=[(f"{name}-{s}",s,n,cap) for s,n,cap in tasks]
    work["natural"]=[(k,None,None,cap) for k,_,cap in CHATS]
    work["reset"]=probes("reset",reversed(range(4)))
    return work


def prompts():
    chats={k:s for k,s,_ in CHATS}
    result={}
    for phase,jobs in waves(512).items():
        for key,_,_,_ in jobs:
            if phase=="natural": text=chats[key]
            elif phase in ("warm","reset"): text="Compare two fictional offices and give the new room number."
            else: text=f"{len(result):03d}. A fictional desk in São Paulo changed rooms from A to B. Return the new room."
            result[key]=text
    return result


def inputs(m,raw):
    texts=prompts()
    need(set(raw)==set(texts),"Tokenization inventory")
    ids={}
    seen=set()
    for phase,tasks in waves(512).items():
        for key,s,n,cap in tasks:
            r=raw[key]
            source=r["tokens"]
            need(valid_ids(source,m["width"]) and len(source)>1,"Bad input tokens")
            if phase=="natural":
                need(set(r)=={"prompt","tokens"} and type(r["prompt"]) is str and
                     texts[key] in r["prompt"] and r["prompt"]!=texts[key],"Missing chat rendering")
                values=source
            else:
                need(set(r)=={"tokens"},"Unexpected raw template")
                values=source[:1]+(source[1:]*n)[:n-1]
            need(len(values)+cap+2<=(512 if phase in BOUNDARY else 256),"Prompt or generation budget")
            if phase in ("warm","reset"):
                equal(raw["warm-0"],r,"Changed warm/reset tokenization")
            else:
                need(tuple(values) not in seen,"Repeated prompt")
            seen.add(tuple(values))
            ids[key]=values
    return ids
