"""Compare raw Q4_K row groups on AVX2 and 256-bit VNNI with two mapped Qwen2.5 requests."""
from argparse import ArgumentParser
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter_ns
from types import ModuleType
from unittest.mock import patch
import fcntl
import gzip
import json
import math
import os
import re
import subprocess
import sys

HERE = Path(__file__).resolve()
PATH = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(d/PATH for d in HERE.parents if (d/PATH/"gemv.py").is_file())
PROTOCOL = FOUR/"gemv.py"
BANK = FOUR/"raw/gemv131-q2-check.json.gz"
BANK_SHA = "8bbe53e5da7fadffac0ca9d7e02af819c76cb629107ea486b90ba69b7e828207"
PARENT = "88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
SOURCE = "7455615224687d984314ebb6d23868d3c430d6b88185e9d3a7836a5460a61818"
BEFORE = {
    "scripts/bench_avx512.py":"0db7cfa4bc42d6285d50e0127f8145c148c2b948bd36a9ff9d2abba839f87598",
    "scripts/check_desktop_avx2.py":"bd6122813060645a46ad79f3a615d873f0ce5afb7a62907afd4d2634ef4c9617",
    "src/desktop/dispatch.cpp":"29b2f6e03b79b294fd7a02f0bb1fe0e22c2d471686cd90759df0ad07806385d4",
    "src/desktop/q4raw_256.inc":"448aabd492a4168176dee219cc873cc337ede442fefa383bf8117f7920ea59b1",
    "src/desktop/rows.h":"f3ffb68c3b27f213b1ccf58d0dba674c0ba934b6c924120b6d6006f22ac9a384",
    "tests/q4raw.inc":"dbd48c546fe1eef8b2c02f3d49191d9af9172c1cd7cf78f8943e71008807edca",
    "tests/test_desktop.py":"e7d6d3f15e040173128747eadade662d2a9d2b782aa28baa6f4fc9946cd76b7f",
}
code = PROTOCOL.read_bytes()
if sha256(code).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Different Q4_K_M helper")
g = ModuleType("four")
g.__file__ = str(PROTOCOL)
exec(compile(code,str(PROTOCOL),"exec"),g.__dict__)
need,eq,digest,encode,table,ledger = g.need,g.same,g.digest,g.encode,g.table,g.ledger
same = eq
DRIVER = "driver/pairs.py"
BINARY,CPUS = g.BINARY,g.CPUS
MODEL = g.MODELS["q2"]
FILE,SIZE,GGUF = g.FILES["q2"]
CHECKS = ("check","vl","wide")
TIMED = ("time","vltime")
PHASES = CHECKS+TIMED
ARMS = ("plain","group")
ISA = dict(check="AVX2",time="AVX2",vl="AVX-VNNI",vltime="AVX-VNNI",wide="AVX-512 VNNI")
MARKERS = {k:f"llmcpu Q4_K raw rows {isa}" for k,isa in ISA.items() if k!="wide"}
ORDER = tuple(ARMS if k=="A" else ARMS[::-1] for k in "ABBAABBA")
TASKS = ("cache","brief")
WIDTH,N,MIN_PAIRS = 151936,64,60
EXTRA = "--metrics --poll 0 --poll-batch 0 --no-log-prefix --no-log-timestamps".split()
QUESTIONS = dict(cache=g.QUESTIONS["cache"],brief=g.QUESTIONS["brief"].split("\nWednesday:")[0])


def inputs():
    raw = BANK.read_bytes()
    need(digest(raw)==BANK_SHA,"Different question bank")
    source = json.loads(gzip.decompress(raw))["launches"][0]["rows"]
    ids = {r["name"]:r["ids"] for r in source if r["name"] in TASKS}
    # End after Tuesday. Replace the final period and newline by a period
    # and restore the original end-of-turn and assistant suffix.
    brief = ids["brief"]
    eq(brief[168:170],[624,40519],"Library sentence boundary")
    ids["brief"] = brief[:168]+[13]+brief[-5:]
    eq([len(ids[k]) for k in TASKS],[49,174],"Input lengths")
    return ids


PROMPTS = inputs()
PROMPT_TOTAL = sum(map(len,PROMPTS.values()))


def identity(pins):
    paths = table(pins)
    need({DRIVER,BINARY,*BEFORE}<=paths.keys(),"Missing launch input")
    driver,server = paths.pop(DRIVER),paths.pop(BINARY)
    need(driver==digest(HERE.read_bytes()) and len(paths)==360 and digest(ledger(paths))==SOURCE and
         digest(ledger(paths|BEFORE))==PARENT and
         all(paths[k]!=v for k,v in BEFORE.items()),"Unexpected source, driver or edits")
    return dict(server_sha256=server,driver_sha256=driver,source_sha256=digest(ledger(paths)),pins_sha256=digest(pins))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),"Server path")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(digest((root/k).read_bytes())==h,"Changed deployment "+k)
    return ids


def prepare(root,folder,server):
    base,code,delta = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(base))==PARENT and delta.keys()==BEFORE.keys() and base|delta==code,"Wrong patch")
    pins = ledger(code|{BINARY:server,DRIVER:digest(HERE.read_bytes())})
    snapshot(root,pins)
    return pins


def arms(phase):
    return ARMS if phase in TIMED else ("solo",*ARMS)


def config(phase,pins):
    need(phase in PHASES,"Unknown phase")
    return dict(build=identity(pins),model=MODEL,filename=FILE,model_sha256=GGUF,model_bytes=SIZE,
                cpus=CPUS,threads=3,mask="0x15",weights="mapped",ctx=256,ubatch=256,width=WIDTH,outputs=N,
                phase=phase,arms=list(arms(phase)),min_pairs=MIN_PAIRS,rounds=len(ORDER) if phase in TIMED else 0,
                bank_sha256=BANK_SHA,prompts_sha256=digest(encode(PROMPTS)),questions_sha256=digest(encode(QUESTIONS)))


def schedule(phase):
    for place,arm in enumerate(arms(phase)):
        yield 0,place,arm
    if phase in TIMED:
        for pair,order in enumerate(ORDER,1):
            for place,arm in enumerate(order):
                yield pair,place,arm


def tasks(pair):
    return TASKS[::-1] if pair and not pair%2 else TASKS


def slots(arm):
    return 1 if arm=="solo" else 2


def initial(arm):
    mode = {} if arm=="solo" else dict(llmcpu_slot_policy="exact")
    return [dict(id=i,n_ctx=256,is_processing=False,speculative=False,**mode) for i in range(slots(arm))]


def restrict(phase):
    # The launcher preserves the two CPU feature controls. The 256-bit
    # path may use a VEX or EVEX encoding according to host support.
    if ISA[phase]=="AVX2":
        return dict(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    if ISA[phase]=="AVX-VNNI":
        return dict(LLMCPU_AVX512="256")
    return {}


def contract(phase,arm):
    count = slots(arm)
    flags = (f"--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel {count} -c {256*count} "
             f"-t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
             f"--ubatch-size 256 --batch-size {256*count} --cont-batching --no-kv-unified --threads-http {2*count} "
             "--slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 "
             "--cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup").split()+EXTRA
    controls = g.contract(dict(avx2=False,pairs=int(phase in TIMED)),"plain")["controls"]|restrict(phase)
    if count==2:
        controls.update(LLMCPU_SLOT_DENSE=MODEL,LLMCPU_SLOT_POLICY="exact")
    if arm=="group":
        controls["LLMCPU_Q4_RAW_BATCH"] = "1"
    return dict(flags=flags,controls=controls)


def metrics(waves,calls):
    return dict(prompt_tokens_total=PROMPT_TOTAL*waves,prompt_tokens_cached_total=0,
                tokens_predicted_total=2*N*waves,n_decode_total=calls,spec_decode_num_draft_tokens_total=0)


def trace(row,lines):
    """Reconcile each graph with the next output ID in each participating HTTP stream."""
    solo = row["arm"]=="solo"
    pending = [deque() for _ in range(1 if solo else 2)]
    scores = {name:[] for name in TASKS}
    for r in row["replies"]:
        pending[r["slot"]].extend((r,j) for j in range(N))
    events = deque(lines)

    def take():
        need(events,"Incomplete slot trace")
        return events.popleft()

    paired = 0
    for _ in range(row["calls"]):
        view = take()
        match = re.fullmatch(r"llmcpu slots view ([02]) (\d+) ([01]) (\d+) ([01]) ([12]) (\d+)",view)
        need(match,"Invalid view "+view)
        policy,n,slot,start,prompt,width,pp = map(int,match.groups())
        need(policy==(0 if solo else 2) and slot+width<=len(pending),"Slot policy or range")
        if width==2:
            need(not prompt and take()=="llmcpu slots order 2 3","Missing ordered pair")
            paired += 1
        expected = []
        for i in range(slot,slot+width):
            need(pending[i],"More outputs than requested")
            r,j = pending[i].popleft()
            pos = r["prompt_n"]-1+j
            need(prompt==int(j==0) and (width==1 or j>0) and n==(r["prompt_n"] if prompt else width)
                 and pp==(n if prompt else 0) and (i!=slot or start==(0 if prompt else pos)),"Graph work or order")
            prefix = f"llmcpu slots scores {i} {pos} {prompt} {WIDTH} "
            line = take()
            need(line.startswith(prefix) and re.fullmatch("[a-f0-9]{64}",line[len(prefix):]),"Score position")
            scores[r["name"]].append(line[len(prefix):])
            expected.append(f"llmcpu delivered {r['tokens'][j]}")
        eq([take() for _ in expected],expected,"Slot delivery or sampled ID")
    need(not events and not any(pending) and paired==row["n2"],"Trace or paired count")
    return scores


def verify_launch(e,arm,phase,rows):
    need(set(e)==set("flags controls slots masks exit_status kernels trace metrics".split()) and
         type(e["exit_status"]) is int and e["exit_status"] in (0,-15),"Launch fields or exit")
    eq({k:e[k] for k in ("flags","controls")},contract(phase,arm),"Unexpected flags or environment")
    eq(e["slots"],initial(arm),"Server slots")
    eq(e["metrics"],rows[-1]["metrics"],"Final model work")
    need(set(e["masks"])=={"0,2,4"} and type(e["masks"]["0,2,4"]) is int and
         e["masks"]["0,2,4"]>=3,"Worker placement")
    kernels = e["kernels"]
    need(type(kernels) is list and all(type(k) is str and k.isprintable() and k.isascii() and
         k.startswith("llmcpu ") and not k.startswith((*g.TAGS,"llmcpu profile ","llmcpu Q4_K GEMV ",
         "llmcpu Q4_K dense x4 ","llmcpu prefix ","llmcpu verified batch ")) for k in kernels)
         and kernels==sorted(kernels) and "llmcpu greedy AVX2" in kernels,"Kernel evidence")
    isa = ISA[phase]
    tiles = [k for k in kernels if k.startswith("llmcpu Q4_K tiled ")]
    need(len(tiles)==1 and tiles[0].startswith("llmcpu Q4_K tiled "+isa+" "),"Mapped prompt ISA")
    direct = [k for k in kernels if k.startswith("llmcpu Q4_K raw GEMV ")]
    need(not direct or direct==["llmcpu Q4_K raw GEMV "+isa],"Unexpected raw GEMV ISA")
    if isa=="AVX2":
        need(not any("AVX-512" in k or "VNNI" in k for k in kernels),"VNNI in AVX2 mode")
    elif isa=="AVX-VNNI":
        need(not any("AVX-512" in k and k!="llmcpu VNNI encoding AVX-512VL" for k in kernels),
             "Unexpected full-width dispatch")
    if arm=="solo" or (phase!="wide" and arm=="plain"):
        need(direct,"Missing baseline raw decoder")
    if phase=="wide" and arm!="solo":
        need("llmcpu Q4_K rows AVX-512 VNNI" in kernels,"AVX-512 negative control")
    need(kernels.count("llmcpu independent rows 3")==int(arm!="solo"),"Independent grouping")
    expected = [MARKERS[phase]] if phase!="wide" and arm=="group" else []
    eq([s for s in kernels if "Q4_K raw rows" in s],expected,"Grouped kernel")
    if phase in TIMED:
        eq(e["trace"],[],"Score or ID logging in timed run")
    return len(expected)


def answer(r,name,slot,answers,timed):
    fields = "name slot ids tokens text prompt_n predicted_n cache_n stop clocks".split()
    need(set(r)==set(fields),"Reply fields")
    eq([r[k] for k in ("name","slot","ids","prompt_n","predicted_n","cache_n","stop")],
       [name,slot,PROMPTS[name],len(PROMPTS[name]),N,0,"limit"],"Different prompt, HTTP owner, length or stop")
    need(type(r["tokens"]) is list and len(r["tokens"])==N and all(type(i) is int and 0<=i<WIDTH for i in r["tokens"])
         and type(r["text"]) is str and r["text"].strip(),"Output IDs or text")
    result = [r["tokens"],r["text"]]
    eq(answers.setdefault(name,result),result,"Answer differs from single-slot run")
    c = r["clocks"]
    if not timed:
        need(c is None,"Timed setup or score check")
        return
    need(set(c)==set("start_ns arrival_ns end_ns prompt_ms decode_ms".split()),"Clock fields")
    start,arrivals,end = c["start_ns"],c["arrival_ns"],c["end_ns"]
    need(type(arrivals) is list and len(arrivals)==N and all(type(t) is int and t>0 for t in [start,*arrivals,end])
         and start<arrivals[0]<arrivals[-1]<end and all(x<=y for x,y in zip(arrivals,arrivals[1:])),
         "Ordered arrival clocks")
    need(all(type(t) in (int,float) and math.isfinite(t) and t>0 for t in (c["prompt_ms"],c["decode_ms"])) and
         c["prompt_ms"]<=(arrivals[0]-start)/1e6+2 and c["prompt_ms"]+c["decode_ms"]<=(end-start)/1e6+2,
         "Inconsistent client or server clocks")


def measures(row):
    origin = row["origin_ns"]
    clocks = {r["name"]:r["clocks"] for r in row["replies"]}
    first = max(c["arrival_ns"][0] for c in clocks.values())
    last = max(c["arrival_ns"][-1] for c in clocks.values())
    end = max(c["end_ns"] for c in clocks.values())
    totals = {name+"_ms":(c["end_ns"]-c["start_ns"])/1e6 for name,c in clocks.items()}
    return dict(first_ms=(first-origin)/1e6,body_ms=(last-first)/1e6,wall_ms=(end-origin)/1e6,**totals)


def stats(values):
    def comparison(a,b):
        ratios = [x/y for x,y in zip(values[a],values[b],strict=True)]
        def split(first):
            part = [r for r,order in zip(ratios,ORDER,strict=True) if (order.index(a)<order.index(b))==first]
            need(len(part)==4,"Unbalanced relative order")
            return median(part)
        return dict(ratios=ratios,paired=median(ratios),overall=sum(values[a])/sum(values[b]),
                    wins=sum(v>1 for v in ratios),left_first=split(True),right_first=split(False))
    return dict(medians={k:median(v) for k,v in values.items()},
                comparisons={a+"/"+b:comparison(a,b) for a,b in combinations(ARMS,2)})


def summary(doc,answers=None):
    phase,launches,rows = doc["phase"],doc["launches"],doc["rows"]
    need(type(rows) is list and set(launches)==set(arms(phase)),"Missing launch or row")
    if answers is None:
        answers = {}
    counts,markers,data = {},{},{}
    end = 0
    own = {arm:[] for arm in arms(phase)}
    for row,step in zip(rows,schedule(phase),strict=True):
        pair,place,arm = step
        need(set(row)==set("arm pair place parked_ticks calls n2 origin_ns replies metrics".split()),"Row fields")
        eq([row[k] for k in ("pair","place","arm")],list(step),"Out of order")
        need(type(row["calls"]) is int and type(row["n2"]) is int and row["n2"]==2*N-row["calls"] and
             (row["n2"]==0 if arm=="solo" else MIN_PAIRS<=row["n2"]<N),"Insufficient or impossible grouping")
        own[arm].append(row)
        eq(row["metrics"],metrics(len(own[arm]),sum(x["calls"] for x in own[arm])),"Cumulative server counters")
        need(type(row["replies"]) is list and len(row["replies"])==2,"Two replies required")
        for i,(r,name) in enumerate(zip(row["replies"],tasks(pair),strict=True)):
            answer(r,name,0 if arm=="solo" else i,answers,bool(pair))
        limit = 20
        if pair:
            clocks = [r["clocks"] for r in row["replies"]]
            origin = row["origin_ns"]
            need(type(origin) is int and end<origin<min(c["start_ns"] for c in clocks) and
                 max(c["start_ns"] for c in clocks)<min(c["arrival_ns"][0] for c in clocks) and
                 max(c["arrival_ns"][0] for c in clocks)<min(c["arrival_ns"][-1] for c in clocks),
                 "Missing simultaneous requests or overlapping waves")
            end = max(c["end_ns"] for c in clocks)
            data[arm,pair] = measures(row)
            limit = max(5,(end-origin)//10**9)
        else:
            need(row["origin_ns"] is None,"Setup clock")
        ticks = row["parked_ticks"]
        need(set(ticks)==set(arms(phase))-{arm} and all(type(k) is int and 0<=k<=limit for k in ticks.values()),
             "Busy or missing idle server")
    for arm,waves in own.items():
        e = launches[arm]
        markers[arm] = verify_launch(e,arm,phase,waves)
        counts[arm] = [r["n2"] for r in waves]
        if phase not in TIMED:
            scores = trace(waves[0],e["trace"])
            if arm=="solo":
                direct = scores
            eq(scores,direct,"Pre-sampling scores differ from single-slot reference")
    results = {}
    if data:
        for k in data[ARMS[0],1]:
            results[k] = stats({a:[data[a,i][k] for i in range(1,len(ORDER)+1)] for a in ARMS})
    waves = len(ORDER)+1 if data else 1
    return dict(requests=2*waves,prompts=PROMPT_TOTAL*waves,outputs=N*2*waves,
                fp32=0 if data else WIDTH*N*2,markers=markers,counts=counts,metrics=results)


def requirements(pins,proof,fallback,wide,phase):
    need(phase in TIMED and proof and fallback and wide,"All three diagnostics required")
    checks = [validate(raw,pins) for raw in (proof,fallback,wide)]
    eq([doc["phase"] for doc in checks],list(CHECKS),"Wrong diagnostics")
    # Compare with the one-slot result on the matching CPU path. The
    # negative control must pass but need not have the same FP32 hashes.
    reference = checks[0 if phase=="time" else 1]
    return {r["name"]:[r["tokens"],r["text"]] for r in reference["rows"][0]["replies"]}


def validate(raw,pins,proof=None,fallback=None,wide=None):
    doc = json.loads(raw)
    phase = doc["phase"]
    need(set(doc)==set("phase config proof_sha256 fallback_sha256 wide_sha256 launches rows summary".split()) and
         encode(doc)==raw,"Report fields or encoding")
    eq(doc["config"],config(phase,pins),"Trial settings")
    timed = phase in TIMED
    refs = (proof,fallback,wide)
    need(all((x is not None)==timed for x in refs),"Unexpected diagnostics")
    eq([doc[k+"_sha256"] for k in ("proof","fallback","wide")],
       [digest(x) if x else None for x in refs],"Proof seals")
    eq(doc["summary"],summary(doc,requirements(pins,*refs,phase) if timed else {}),"Trial summary")
    return doc


def line(row):
    ids = " ".join(digest(encode(r["tokens"])) for r in row["replies"])
    timing = " %.3f ms"%measures(row)["wall_ms"] if row["pair"] else ""
    return f"{row['pair']} {row['place']} {row['arm']} paired {row['n2']} IDs {ids}"+timing


def closing(doc):
    s = doc["summary"]
    if doc["phase"] in TIMED:
        ratios = s["metrics"]["wall_ms"]["comparisons"]
        text = "paired wall "+" ".join(f"{k} {v['paired']:.6f}" for k,v in sorted(ratios.items()))
    else:
        text = f"{s['fp32']} FP32 per arm"
    return f"PASS {doc['phase']} {text} {digest(encode(doc))}"


def console(doc):
    return ("\n".join([line(r) for r in doc["rows"]]+[closing(doc)])+"\n").encode()


def masks(pid):
    counts = Counter()
    for t in Path(f"/proc/{pid}/task").iterdir():
        try:
            cpus = sorted(os.sched_getaffinity(int(t.name)))
        except ProcessLookupError:
            continue
        counts[",".join(map(str,cpus))] += 1
    return dict(counts)


def ticks(proc):
    need(proc.poll() is None,"Parked server exited")
    fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
    return int(fields[11])+int(fields[12])


def start(stack,local,root,model,phase,arm,record,dry=False):
    class DryStop(Exception):
        pass

    spawned = []
    binary = root/BINARY
    popen = subprocess.Popen
    def spawn(cmd,*args,**kw):
        need(not spawned and cmd[:3]==[str(binary),"-m",str(model)],"Unexpected binary or model")
        # The independent queue intentionally filters experimental settings.
        # Insert the study-only controls at launch and verify the final command.
        env = kw["env"]
        need("LLMCPU_Q4_RAW_BATCH" not in env and "LLMCPU_TEST_SLOT_LOGITS" not in env,"Inherited study switch")
        if arm=="group":
            env["LLMCPU_Q4_RAW_BATCH"] = "1"
        if phase not in TIMED:
            env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
        cmd = [*cmd,*EXTRA]
        flags = cmd[3:]
        flags[flags.index("--port")+1] = "PORT"
        controls = {k:v for k,v in env.items() if k.startswith(("LLMCPU_","LLAMA_","GGML_"))
                    and k!="LLAMA_API_KEY"}
        eq(dict(flags=flags,controls=controls),contract(phase,arm),f"Launch changed {flags} {controls}")
        if dry:
            raise DryStop
        record.update(flags=flags,controls=controls)
        proc = popen(cmd,*args,**kw)
        spawned.append(proc)
        return proc

    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    env.update(restrict(phase))
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(subprocess,"Popen",spawn):
            client = stack.enter_context(local.running(model,"cpu",3,256,mask="0x15",weights="mapped",
                bench=True,one_shot=True,record_ids=phase not in TIMED,independent_slots=slots(arm),
                independent_alias=MODEL if arm!="solo" else None))
    except DryStop:
        need(dry,"Unexpected dry launch")
        return
    proc, = spawned
    need(not dry and proc.pid==client.pid and client.binary==binary and binary.samefile(f"/proc/{proc.pid}/exe")
         and client.checkpoints_disabled and client.weights=="mapped" and client.ubatch_size==256,"Server identity")
    props = client.json("/props")
    need(props["total_slots"]==slots(arm) and props["default_generation_settings"]["n_ctx"]==256 and
         Path(props["model_path"]).resolve()==model and props["endpoint_metrics"],"Wrong CPU server")
    record["slots"] = [{k:v for k,v in s.items() if k in initial(arm)[0] or k.startswith("llmcpu_")}
                       for s in sorted(client.json("/slots"),key=lambda s:s["id"])]
    eq(record["slots"],initial(arm),"Slot layout")
    eq(g.counters(client),metrics(0,0),"Server already used")
    for name,question in QUESTIONS.items():
        request = local.chat_template(client,local.user_turn([],question),False)
        eq(request,dict(messages=[dict(role="user",content=question)],reasoning_effort="none"),"Chat parameters")
        prompt = client.json("/apply-template",request)["prompt"]
        ids = client.json("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"]
        eq(ids,PROMPTS[name],"Different rendered question "+name)
    return client,proc


def preflight(root,pins):
    local = g.operators(root)
    identity(pins)
    need(local.MODEL_FILES[MODEL]==FILE,"Wrong Qwen file")
    with ExitStack() as stack:
        for phase in PHASES:
            for arm in arms(phase):
                start(stack,local,root,root/"models"/FILE,phase,arm,{},True)


def send(client,slot,name,gate,measured):
    ids = PROMPTS[name]
    payload = dict(id_slot=slot,prompt=ids,n_predict=N,temperature=0,seed=1,ignore_eos=True,
                   cache_prompt=False,return_tokens=True,stream=True)
    tokens,text,arrivals = [],[],[]
    final = None
    if gate:
        gate.wait(timeout=30)
    start_ns = perf_counter_ns() if measured else None
    with client.request("/completion",payload) as response:
        for data in response:
            if not data.startswith(b"data: "):
                continue
            if data.strip()==b"data: [DONE]":
                break
            stamp = perf_counter_ns() if measured else None
            part = json.loads(data[6:])
            need(final is None and "error" not in part and part["index"]==0 and part["id_slot"] in (-1,slot),
                 "Wrong stream or response after termination")
            chunk = part["tokens"]
            need(type(chunk) is list,"Token chunk")
            tokens.extend(chunk)
            arrivals.extend([stamp]*len(chunk))
            text.append(part["content"])
            if part["stop"]:
                final = part
    end_ns = perf_counter_ns() if measured else None
    need(final and final["id_slot"]==slot and final["stop_type"]=="limit" and not final["truncated"],
         "Incomplete response or wrong final slot")
    t,settings = final["timings"],final["generation_settings"]
    need(settings["temperature"]==0 and settings["seed"]==1 and settings["ignore_eos"] and settings["n_predict"]==N
         and not settings["backend_sampling"] and not t.get("draft_n",0),"Unexpected sampler")
    clock = None
    if measured:
        clock = dict(start_ns=start_ns,arrival_ns=arrivals,end_ns=end_ns,
                     prompt_ms=t["prompt_ms"],decode_ms=t["predicted_ms"])
    return dict(name=name,slot=slot,ids=ids,tokens=tokens,text="".join(text),prompt_n=t["prompt_n"],
                predicted_n=t["predicted_n"],cache_n=t.get("cache_n",0),stop=final["stop_type"],clocks=clock)


def wave(servers,step,pool):
    pair,place,arm = step
    idle = {k:v[1] for k,v in servers.items() if k!=arm}
    client = servers[arm][0]
    before = g.counters(client)
    previous = {k:ticks(proc) for k,proc in idle.items()}
    origin = []
    if arm=="solo":
        replies = [send(client,0,name,None,False) for name in tasks(pair)]
    else:
        gate = Barrier(2,action=(lambda:origin.append(perf_counter_ns())) if pair else None)
        jobs = [pool.submit(send,client,i,name,gate,bool(pair)) for i,name in enumerate(tasks(pair))]
        replies = [job.result() for job in jobs]
    parked = {k:ticks(proc)-previous[k] for k,proc in idle.items()}
    after = g.counters(client)
    calls = after["n_decode_total"]-before["n_decode_total"]
    # Each complete prompt emits one ID. Only two continuation rows can
    # share a graph, so each saved call identifies exactly one such graph.
    return dict(arm=arm,pair=pair,place=place,parked_ticks=parked,calls=calls,n2=2*N-calls,
                origin_ns=origin[0] if pair else None,replies=replies,metrics=after)


def collect(root,pins,phase,out,proof,fallback,wide):
    bad = out.with_suffix(".rejected.json")
    need(out.parent.is_dir() and out.suffix==".json" and not any(os.path.lexists(f) for f in (out,bad)),
         "Use fresh output paths")
    snapshot(root,pins)
    need((phase in TIMED)==bool(proof)==bool(fallback)==bool(wide),"Timing needs all three diagnostics")
    answers = requirements(pins,proof,fallback,wide,phase) if proof else {}
    launches = {arm:{} for arm in arms(phase)}
    doc = dict(phase=phase,config=config(phase,pins),proof_sha256=digest(proof) if proof else None,
               fallback_sha256=digest(fallback) if fallback else None,wide_sha256=digest(wide) if wide else None,
               launches=launches,rows=[],summary={})
    local = g.operators(root)
    model = local.resolve_model(MODEL)
    need(model.name==FILE and model.stat().st_size==SIZE and local.ROOT==root,"Wrong model or launcher")
    paths = [model,HERE,PROTOCOL,BANK,*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sys.platform=="linux" and os.sysconf("SC_CLK_TCK")==100 and sorted(os.sched_getaffinity(0))==CPUS,
             "Use taskset -c 0,2,4 on Linux with 100 process accounting ticks per second")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns) for s in map(Path.stat,paths)]

    initial_state = state()
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(f,"sha256").hexdigest()==GGUF,"GGUF changed")
        try:
            with ExitStack() as stack:
                servers = {arm:start(stack,local,root,model,phase,arm,launches[arm]) for arm in arms(phase)}
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for step in schedule(phase):
                        row = wave(servers,step,pool)
                        doc["rows"].append(row)
                        for i,(r,name) in enumerate(zip(row["replies"],tasks(step[0]),strict=True)):
                            answer(r,name,0 if step[2]=="solo" else i,answers,bool(step[0]))
                        print(line(row),flush=True)
                for arm,(client,proc) in servers.items():
                    launches[arm].update(metrics=g.counters(client),masks=masks(proc.pid))
            for arm,(client,proc) in servers.items():
                lines = client.evidence
                need(not any("using device CUDA" in s or "offloaded " in s or "CPU_REPACK" in s for s in lines),
                     "GPU or repacked model")
                launches[arm].update(exit_status=proc.returncode,trace=[s for s in lines if s.startswith(g.TAGS)],
                                    kernels=sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(g.TAGS)))
            need(initial_state==state(),"Inputs changed")
            snapshot(root,pins)
            doc["summary"] = summary(doc,answers)
            raw = encode(doc)
            validate(raw,pins,proof,fallback,wide)
        except BaseException:
            with bad.open("xb") as dest:
                dest.write(encode(doc))
            raise
    with out.open("xb") as dest:
        dest.write(raw)
    need(out.read_bytes()==raw,"On-disk report changed")
    print(closing(doc),flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight",*PHASES,"audit"):
        cmd = verbs.add_parser(action)
        cmd.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cmd.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            cmd.add_argument("--server-sha",required=True)
        else:
            cmd.add_argument("--out",type=Path,required=True)
        if action in (*TIMED,"audit"):
            for key in ("proof","fallback","wide"):
                cmd.add_argument("--"+key,type=Path,required=action in TIMED)
    args = cli.parse_args()
    if args.action!="audit":
        root = args.source.resolve(strict=True)
    if args.action in ("prepare","preflight"):
        pins = prepare(root,args.pins.parent,args.server_sha)
        if args.action=="prepare":
            with args.pins.open("xb") as f:
                f.write(pins)
        else:
            need(pins==args.pins.read_bytes(),"Different launch manifest")
            preflight(root,pins)
        print("PASS",args.action,digest(pins))
        return
    pins = args.pins.read_bytes()
    refs = [path.read_bytes() if (path:=getattr(args,key,None)) else None for key in ("proof","fallback","wide")]
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,*refs)))
    else:
        collect(root,pins,args.action,args.out,*refs)


if __name__=="__main__":
    main()
