"""Compare 32-head Qwen3 paired attention above 4,096 keys on two resident CPU servers."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from statistics import median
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

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/avx512/q4-decode/four/gemv.py").is_file())
DESKTOP = ROOT/"results/desktop"
SOURCE = DESKTOP/"batching/prefix-blocks/gpt-oss/layer-queue/source.sha256"
BANK = DESKTOP/"batching/prefix-blocks/dense/long/raw/long120-q3-check.json.gz"
BANK_SHA = "80ba6233033690e179078a879b692afa1fa3069fbcc928035f6e106850b2aa4b"
PROTOCOL = DESKTOP/"avx512/q4-decode/four/gemv.py"
code = PROTOCOL.read_bytes()
if sha256(code).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Different Q4_K_M protocol")
g = ModuleType("q4_protocol")
g.__file__ = str(PROTOCOL)
exec(compile(code,g.__file__,"exec"),g.__dict__)
need,eq,digest,encode,ledger,table = g.need,g.same,g.digest,g.encode,g.ledger,g.table
DRIVER = "driver/four.py"
BINARY,CPUS = g.BINARY,g.CPUS
MODEL = g.MODELS["q3"]
FILE,SIZE,GGUF = g.FILES["q3"]
CHANGED = {"src/desktop/kv512.inc","src/desktop/grouped_attention.inc","tests/paired_attention.inc"}
VOCAB = 151936
N = 17
ARMS = ("paired","long")
ORDER = ("paired","long","long","paired","long","paired","paired","long")
PHASES = ("check","time")
LENGTHS = (4097,7169)
TOTALS = {"check":(5,7427,19200),"time":(21,7443,109312)}
MARK = "llmcpu paired KV AVX-512"
HINT = "llmcpu paired KV prefetch AVX-512"
FOUR = "llmcpu paired KV four queries AVX-512"
LONG = "llmcpu paired KV long AVX-512"
TAGS = ("llmcpu slots ","llmcpu delivered ","llmcpu paired KV")
EXTRA = ("--threads-http 8 --metrics --slots --cont-batching --no-kv-unified --batch-size 8192 "
         "--ubatch-size 256 --no-log-prefix --no-log-timestamps --poll 0 --poll-batch 0 "
         "--cpu-strict 1 --cpu-strict-batch 1 --cache-type-k f16 --cache-type-v f16").split()
FLAGS = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 8192 "
         "-t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
         "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15 "
         "--load-mode mmap --no-repack --no-warmup").split()+EXTRA
BASE = dict(LLMCPU_STOCK="0",LLMCPU_DEMAND="1",LLMCPU_TRACE="1",LLMCPU_GREEDY="1",LLMCPU_BATCH_MIN="2",
            LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0",LLMCPU_INDEPENDENT="kv",
            LLMCPU_GROUPED_KV="0",LLMCPU_KV512="1",LLMCPU_KV512_PREFETCH="1",
            LLMCPU_FA512="1",LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")
SLOT = dict(id=0,n_ctx=8192,is_processing=False,speculative=False)


def controls(phase,arm):
    env = BASE.copy()
    if arm=="long":
        env["LLMCPU_KV512_LONG"] = "1"
    if phase=="check":
        env.update(LLMCPU_TEST_SLOT_LOGITS="1",LLMCPU_TEST_IDS="1")
    return env


def identity(pins):
    paths = table(pins)
    need(DRIVER in paths and BINARY in paths,"Incomplete inventory")
    driver,server = paths.pop(DRIVER),paths.pop(BINARY)
    old = SOURCE.read_bytes()
    need(digest(old)=="b14b7d3e34a76d75e279a0f4c768c040dec088963651501c130107a5ff130709","Base code")
    parent = table(old)
    need(driver==digest(Path(__file__).read_bytes()) and len(paths)==357 and paths.keys()==parent.keys()
         and {k for k in paths if paths[k]!=parent[k]}==CHANGED,"Wrong controller or edits")
    return dict(server=server,driver=driver,source=digest(ledger(paths)),launch=digest(pins))


def snapshot(root,pins):
    identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),"Expected one server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(digest((root/k).read_bytes())==h,"Changed input "+k)


def prepare(root,folder,server):
    before,after,edits = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(ledger(before)==SOURCE.read_bytes() and set(edits)==CHANGED and before|edits==after,"Wrong deployment")
    pins = ledger(after|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


@lru_cache(None)
def prompts():
    """Extend fixed raw Qwen3 4B token IDs. Mismatches enforce 3,840 and 4,096 cached IDs."""
    raw = BANK.read_bytes()
    need(digest(raw)==BANK_SHA,"Earlier 4B inputs changed")
    rows = json.loads(gzip.decompress(raw))["rounds"][0]["runs"]["fresh"]["rows"]
    a,b,c = [r["ids"] for r in rows]
    need(sum(map(len,(a,b,c)))==6449 and all(type(i) is int and 0<=i<VOCAB for i in a+b+c),"Token bank")
    # The last 16 IDs retain each question. Use ordinary IDs from the
    # directory for the two diverging branches, not an earlier answer.
    first,second = a[8],next(i for i in a[9:] if i!=a[8])
    def fill(prefix,n,suffix):
        filler = (a*4)[:n-len(prefix)-len(suffix)]
        seq = prefix+filler+suffix
        need(len(seq)==n,"Prompt length")
        return seq
    shared = (a*2)[:3840]
    guard = fill(shared+[first],4095,a[-16:])
    low = fill(shared+[second],4097,b[-16:])
    high = fill(low[:4096]+[first if first!=low[4096] else second],7169,c[-16:])
    for prev,row,n in ((guard,low,3840),(low,high,4096)):
        need(prev[:n]==row[:n] and prev[n]!=row[n],"Cache boundary")
    return {4095:guard,4097:low,7169:high}


def config(phase,pins):
    need(phase in PHASES,"Unknown phase")
    return dict(build=identity(pins),model=MODEL,filename=FILE,model_bytes=SIZE,model_sha256=GGUF,
                threads=3,mask="0x15",cpus=CPUS,weights="mapped",ctx=8192,batch=8192,ubatch=256,
                width=VOCAB,outputs=N,bank_sha256=BANK_SHA,phase=phase,order=list(ORDER) if phase=="time" else [])


def schedule(phase):
    for place,arm in enumerate(ARMS):
        yield 4095,0,-2,place,arm
    for n,cached in zip(LENGTHS,(3840,4096),strict=True):
        starts = ("long","paired")+(ORDER if phase=="time" else ())
        for pair,first in enumerate(starts,-2):
            for place,arm in enumerate(ARMS if first=="paired" else ARMS[::-1]):
                yield n,cached if pair==-2 else n-1,pair,place,arm


def totals(rows):
    return dict(prompt_tokens_total=sum(r["n"]-r["cached"] for r in rows),
                prompt_tokens_cached_total=sum(r["cached"] for r in rows),
                tokens_predicted_total=N*len(rows),n_decode_total=N*len(rows),spec_decode_num_draft_tokens_total=0)


def trace(phase,arm,rows,events):
    """First two singleton steps visit exactly 4,096 and 4,097 visible keys."""
    need(type(events) is list and all(type(e) is str for e in events),"Event list")
    timed = phase=="time"
    scores = {}
    log = iter(events)
    def expect(message):
        seen = next(log,None)
        need(seen==message,f"{arm} expected {message}, got {seen}")
    for row in rows:
        n,cached = row["n"],row["cached"]
        hashes = []
        for j,token in enumerate(row["tokens"]):
            pos = n+j-1
            pp = int(j==0)
            if not timed:
                view = n-cached if pp else 1
                expect(f"llmcpu slots view 0 {view} 0 {cached if pp else pos} {pp} 1 {view*pp}")
            if n==4095 and j==1:
                for marker in (MARK,HINT,FOUR):
                    expect(marker)
            if n==4095 and j==2 and arm=="long":
                expect(LONG)
            if not timed:
                prefix = f"llmcpu slots scores 0 {pos} {pp} {VOCAB} "
                line = next(log,"")
                need(line.startswith(prefix) and re.fullmatch("[a-f0-9]{64}",line[len(prefix):]),"Score position or hash")
                hashes.append(line[len(prefix):])
                expect(f"llmcpu delivered {token}")
        eq(scores.setdefault(n,hashes),hashes,"Warm score drift")
    need(next(log,None) is None,"Extra trace")
    return scores


def verify_launch(record,phase,arm,rows):
    need(set(record)==set("flags controls exit_status masks counts slot kernels trace".split()) and
         type(record["exit_status"]) is int and record["exit_status"] in (0,-15),"Server fields or exit")
    eq(record["flags"],FLAGS,"Server argv")
    eq(record["controls"],controls(phase,arm),"CPU and tracing options")
    eq(record["slot"],SLOT,"Cache or slot")
    eq(record["counts"],totals(rows),"Graph and cache counters")
    masks = record["masks"]
    need({"0","2","4"}<=set(masks)<={"0","2","4","0,2,4"} and
         all(type(i) is int and i>=1 for i in masks.values()),"Worker placement")
    kernels = record["kernels"]
    need(all(type(s) is str and s.startswith("llmcpu ") and s.isascii() and s.isprintable() and
             not s.startswith((*TAGS,"llmcpu grouped KV","llmcpu prefix ","llmcpu indexed ","llmcpu profile ",
                               "llmcpu Q4_K dense x4","llmcpu Q6_K dense strip")) for s in kernels)
         and kernels==sorted(kernels),"Kernel records")
    for marker in ("llmcpu tiled attention AVX-512","llmcpu tiled attention K pack AVX-512",
                   "llmcpu tiled attention mask AVX-512","llmcpu Q4_K raw GEMV AVX-512 VNNI","llmcpu greedy AVX2"):
        need(marker in kernels,"Missing "+marker)
    return trace(phase,arm,rows,record["trace"])


def measurements(row):
    t = row["clocks"]
    need(set(t)=={"start_ns","arrival_ns","wall_ns","prompt_ms","decode_ms"},"Clock fields")
    start,arrive,wall = t["start_ns"],t["arrival_ns"],t["wall_ns"]
    need(type(arrive) is list and len(arrive)==N and all(type(k) is int and k>0 for k in [start,*arrive,wall])
         and all(a<b for a,b in zip(arrive,arrive[1:]+[wall])),"Ordered token timestamps")
    need(all(type(t[k]) in (float,int) and math.isfinite(t[k]) and t[k]>0 for k in ("prompt_ms","decode_ms"))
         and t["prompt_ms"]<=arrive[0]/1e6+2 and t["prompt_ms"]+t["decode_ms"]<=wall/1e6+2,"Server clocks")
    return dict(first_ms=arrive[0]/1e6,body_ms=(arrive[-1]-arrive[0])/1e6,
                wall_ms=wall/1e6,decode_ms=t["decode_ms"])


def ratios(a,b):
    r = [x/y for x,y in zip(a,b,strict=True)]
    def split(arm):
        return median(v for v,k in zip(r,ORDER,strict=True) if k==arm)
    return dict(paired_ms=median(a),long_ms=median(b),ratios=r,median_ratio=median(r),
                wins=sum(x<y for x,y in zip(b,a)),combined=sum(a)/sum(b),
                paired_first=split("paired"),long_first=split("long"))


def summary(doc,proof=None):
    phase = doc["phase"]
    timed = phase=="time"
    rows = doc["rows"]
    plan = list(schedule(phase))
    need(type(rows) is list and len(rows)==len(plan) and set(doc["launches"])==set(ARMS),"Schedule")
    answers = {} if not timed else {r["n"]:(r["tokens"],r["text"]) for r in proof["rows"]}
    stats = {}
    end = 0
    for row,step in zip(rows,plan,strict=True):
        n,cached,pair,place,arm = step
        need(set(row)==set("n cached pair place arm tokens text input_sha256 stop predicted_n prompt_n parked_ticks clocks".split()),
             "Unexpected request fields")
        eq([row[k] for k in ("n","cached","pair","place","arm","stop","predicted_n","prompt_n")],
           [n,cached,pair,place,arm,"limit",N,n-cached],"Row assignment, cache work or decoding")
        need(row["input_sha256"]==digest(encode(prompts()[n])) and type(row["tokens"]) is list
             and len(row["tokens"])==N and all(type(k) is int and 0<=k<VOCAB for k in row["tokens"])
             and type(row["text"]) is str,"Token IDs or input digest")
        answer = (row["tokens"],row["text"])
        eq(answers.setdefault(n,answer),answer,"Changed tokens or answer")
        ticks = row["parked_ticks"]
        need(type(ticks) is int and ticks>=0 and (pair<0 or ticks<=1),"Parked server busy")
        if pair<0:
            need(row["clocks"] is None,"Untimed request contains timing")
        else:
            values = measurements(row)
            need(row["clocks"]["start_ns"]>end,"Overlapping requests")
            end = row["clocks"]["start_ns"]+row["clocks"]["wall_ns"]
            stats[n,pair,arm] = values
    traces = []
    for arm in ARMS:
        own = [r for r in rows if r["arm"]==arm]
        traces.append(verify_launch(doc["launches"][arm],phase,arm,own))
    eq(*traces,"Paired settings differed on a full vocabulary digest")
    count,prompt,cached = TOTALS[phase]
    measures = {}
    if timed:
        for n in LENGTHS:
            measures[str(n)] = {k:ratios(*([stats[n,i,a][k] for i in range(8)] for a in ARMS))
                                for k in ("body_ms","first_ms","wall_ms","decode_ms")}
    return dict(requests=count,prompt=prompt,cached=cached,generated=count*N,
                fp32=0 if timed else count*N*VOCAB,metrics=measures)


def validate(raw,pins,proof=None):
    doc = json.loads(raw)
    phase = doc["phase"]
    need(set(doc)==set("phase proof_sha256 config launches rows summary".split()) and phase in PHASES,"Report fields")
    eq(doc["config"],config(phase,pins),"Study controls")
    if phase=="check":
        need(proof is None and doc["proof_sha256"] is None,"Unexpected score prerequisite")
        baseline = None
    else:
        need(proof is not None and doc["proof_sha256"]==digest(proof),"Score prerequisite")
        baseline = validate(proof,pins)
        need(baseline["phase"]=="check","Expected check")
    eq(doc["summary"],summary(doc,baseline),"Recomputed summary")
    need(encode(doc)==raw,"Output encoding")
    return doc


def line(row):
    return (f"{row['arm']} n {row['n']} cached {row['cached']} pair {row['pair']} place {row['place']} "
            f"tokens {digest(encode(row['tokens']))}")


def closing(doc):
    lines = []
    for n,stats in doc["summary"]["metrics"].items():
        v = stats["body_ms"]
        lines.append(f"{n} body {v['paired_ms']:.4f} {v['long_ms']:.4f} ms "
                     f"ratio {v['median_ratio']:.5f} wins {v['wins']}/8")
    return lines+[f"PASS {doc['phase']} {digest(encode(doc))}"]


def console(doc):
    return ("\n".join([line(r) for r in doc["rows"]]+closing(doc))+"\n").encode()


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
    processes = []
    spawn = subprocess.Popen
    binary = root/BINARY
    def observe(cmd,*args,**kwargs):
        need(not processes and cmd[:3]==[str(binary),"-m",str(model)],"Unexpected server or model")
        flags = cmd[3:]
        flags[flags.index("--port")+1] = "PORT"
        actual = {k:v for k,v in kwargs["env"].items() if k.startswith(("LLMCPU_","LLAMA_","GGML_"))
                  and k!="LLAMA_API_KEY"}
        eq(flags,FLAGS,"Server arguments "+repr(flags))
        eq(actual,controls(phase,arm),"Server options "+repr(actual))
        if dry:
            raise DryStop
        need(kwargs["stdout"] is kwargs["stderr"] and os.fstat(kwargs["stdout"].fileno()).st_nlink==0,"Temporary log")
        record.update(flags=flags,controls=actual)
        processes.append(spawn(cmd,*args,**kwargs))
        return processes[0]

    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    if phase=="check":
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm=="long":
        env["LLMCPU_KV512_LONG"] = "1"
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(subprocess,"Popen",observe):
            client = stack.enter_context(local.running(model,"cpu",3,8192,mask="0x15",weights="mapped",bench=True,
                                                       one_shot=True,tuned_ops=True,record_ids=phase=="check",extra=EXTRA))
    except DryStop:
        need(dry,"Unexpected dry start")
        return
    need(not dry and len(processes)==1 and processes[0].pid==client.pid and client.binary==binary
         and binary.samefile(f"/proc/{client.pid}/exe") and client.weights=="mapped" and client.checkpoints_disabled,
         "Unexpected CPU server")
    props = client.json("/props")
    need(props["total_slots"]==1 and props["default_generation_settings"]["n_ctx"]==8192
         and Path(props["model_path"]).resolve()==model and props["endpoint_metrics"],"Wrong context or model")
    slot, = client.json("/slots")
    record["slot"] = {k:v for k,v in slot.items() if k in SLOT or k.startswith("llmcpu_")}
    eq(record["slot"],SLOT,"Initial slot")
    eq(g.counters(client),totals([]),"Server already used")
    return client,processes[0]


def send(local,client,parked,step):
    n,cached,pair,place,arm = step
    ids = prompts()[n]
    payload = dict(id_slot=0,prompt=ids,n_predict=N,temperature=0,seed=1,ignore_eos=True,
                   cache_prompt=bool(cached),return_tokens=True)
    tokens,text,arrivals = [],[],[]
    final = None
    before = ticks(parked)
    start_ns = perf_counter_ns()
    # Timestamp token arrival before JSON parsing. Keep the last response
    # clock separate from the arrival of the seventeenth generated ID.
    with client.request("/completion",dict(payload,stream=True)) as response:
        for data in response:
            if not data.startswith(b"data: "):
                continue
            if data.strip()==b"data: [DONE]":
                break
            stamp = perf_counter_ns()
            part = json.loads(data[6:])
            need(final is None and "error" not in part and part["index"]==0 and part["id_slot"] in (-1,0),
                 "Unexpected SSE event")
            chunk = part["tokens"]
            need(len(chunk)<=1,"Coalesced delivery")
            if chunk:
                tokens.extend(chunk)
                arrivals.append(stamp-start_ns)
            text.append(part["content"])
            if part["stop"]:
                final = part
    wall = perf_counter_ns()-start_ns
    delta = ticks(parked)-before
    need(final and final["id_slot"]==0 and final["stop_type"]=="limit" and not final["truncated"] and
         len(tokens)==N,"Incomplete response")
    t,settings = final["timings"],final["generation_settings"]
    need(settings["temperature"]==0 and settings["ignore_eos"] and settings["n_predict"]==N and
         not settings["backend_sampling"] and not t.get("draft_n",0),"Unexpected sampler")
    eq([t["prompt_n"],t.get("cache_n",0),t["predicted_n"]],[n-cached,cached,N],"Changed cache work "+repr(t))
    clocks = None
    if pair>=0:
        clocks = dict(start_ns=start_ns,arrival_ns=arrivals,wall_ns=wall,prompt_ms=t["prompt_ms"],decode_ms=t["predicted_ms"])
    return dict(n=n,cached=t.get("cache_n",0),prompt_n=t["prompt_n"],predicted_n=t["predicted_n"],pair=pair,place=place,
                arm=arm,stop=final["stop_type"],input_sha256=digest(encode(ids)),tokens=tokens,text="".join(text),
                parked_ticks=delta,clocks=clocks)


def helpers(root):
    local = g.operators(root)
    model = local.resolve_model(MODEL)
    need(model.name==FILE and model.stat().st_size==SIZE and model.samefile(root/"models"/MODEL/FILE)
         and local.ROOT==root and local.runtime("cpu",None,{})==root/BINARY,"Wrong installation")
    return local,model


def preflight(root):
    local,model = helpers(root)
    prompts()
    with ExitStack() as stack:
        for phase in PHASES:
            for arm in ARMS:
                start(stack,local,root,model,phase,arm,{},True)


def collect(root,pins,phase,out,proof):
    bad = out.with_suffix(".rejected.json")
    need(out.suffix==".json" and out.parent.is_dir() and out!=bad and not any(os.path.lexists(f) for f in (out,bad)),
         "Use fresh output paths")
    snapshot(root,pins)
    need((phase=="time")==bool(proof),"Expected score check before timing")
    baseline = validate(proof,pins) if proof else None
    answers = {} if baseline is None else {r["n"]:(r["tokens"],r["text"]) for r in baseline["rows"]}
    launches = {arm:{} for arm in ARMS}
    doc = dict(phase=phase,config=config(phase,pins),proof_sha256=digest(proof) if proof else None,
               launches=launches,rows=[],summary={})
    local,model = helpers(root)
    paths = [model,Path(__file__),BANK,PROTOCOL,SOURCE,*(root/k for k in table(pins) if k!=DRIVER)]
    def state():
        need(sorted(os.sched_getaffinity(0))==CPUS and sys.platform=="linux","Use taskset -c 0,2,4 on Linux")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]
    initial = state()
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(f,"sha256").hexdigest()==GGUF,"Unexpected GGUF bytes")
        try:
            with ExitStack() as stack:
                servers = {arm:start(stack,local,root,model,phase,arm,launches[arm]) for arm in ARMS}
                for step in schedule(phase):
                    n,_,_,_,arm = step
                    other = "long" if arm=="paired" else "paired"
                    row = send(local,servers[arm][0],servers[other][1],step)
                    doc["rows"].append(row)
                    answer = (row["tokens"],row["text"])
                    eq(answers.setdefault(n,answer),answer,"Different answer at "+str(n))
                    print(line(row),flush=True)
                for arm,(client,proc) in servers.items():
                    launches[arm].update(counts=g.counters(client),masks=masks(proc.pid))
            for arm,(client,proc) in servers.items():
                lines = client.evidence
                need(not any("using device CUDA" in x or "CPU_REPACK" in x for x in lines),"GPU or repack")
                launches[arm].update(exit_status=proc.returncode,trace=[s for s in lines if s.startswith(TAGS)],
                                     kernels=sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(TAGS)))
            need(state()==initial,"Model or source changed")
            snapshot(root,pins)
            doc["summary"] = summary(doc,baseline)
            raw = encode(doc)
            validate(raw,pins,proof)
        except BaseException:
            with bad.open("xb") as dst:
                dst.write(encode(doc))
            raise
        with out.open("xb") as dst:
            dst.write(raw)
        need(out.read_bytes()==raw,"Capture changed on disk")
        print("\n".join(closing(doc)),flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight","check","time","audit"):
        cmd = verbs.add_parser(action)
        cmd.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cmd.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            cmd.add_argument("--server-sha",required=True)
        else:
            cmd.add_argument("--out",type=Path,required=True)
        if action in ("time","audit"):
            cmd.add_argument("--proof",type=Path,required=action=="time")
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
            preflight(root)
        print("PASS",args.action,digest(pins))
        return
    pins = args.pins.read_bytes()
    proof = args.proof.read_bytes() if getattr(args,"proof",None) else None
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,proof)))
    else:
        collect(root,pins,args.action,args.out,proof)


if __name__=="__main__":
    main()
