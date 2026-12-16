"""Measure the optional 16-position MXFP4 kernel on uncached GPT-OSS 20B requests."""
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
PARENT = "d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
BANK = DESKTOP/"batching/prefix-blocks/gpt-oss/extended/raw/ring195-check.json.gz"
BANK_SHA = "b4d760a2f8dc65745095b8ea84ff82c33483611c24073f453ab6db39e62aea09"
PROTOCOL = DESKTOP/"avx512/q4-decode/four/gemv.py"
code = PROTOCOL.read_bytes()
if sha256(code).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Different Q4_K_M protocol")
g = ModuleType("q4_protocol")
g.__file__ = str(PROTOCOL)
exec(compile(code,g.__file__,"exec"),g.__dict__)
need,eq,digest,encode,ledger,table = g.need,g.same,g.digest,g.encode,g.ledger,g.table
DRIVER = "driver/prompt.py"
BINARY,CPUS = g.BINARY,g.CPUS
MODEL,FILE,SIZE = "gpt-oss-20b","gpt-oss-20b-MXFP4.gguf",12109566624
GGUF = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
OLD = {
    "src/desktop/CMakeLists.txt":"e664f32ebb66be19df86ff4d36b04a637451ab351767946a517369467e1dd150",
    "src/desktop/dispatch.cpp":"9c8734f8cced57e094dc640c8b5881ee397aa7b0ebb6f4aeb2a9ac6bc781699e",
    "src/desktop/experts.inc":"0ad4d6b849dd571cb70eca7632a8ba61c923cb07176e45d643e942461ef7a64c",
    "src/desktop/kquants_vl.S":"81e663558e8d037ee45770db94d8b41727d4b8301a017192b96e43f150e46959",
    "src/desktop/rows.h":"00532f6c84ca0600a0a472e2917abcd9dba3a764ebfe95b599c5fdaee94d9c71",
    "tests/mxrows.inc":"446fd7f0cdbc29345c8329a405b4c143170e42209b55af28502b03c6e4ae582b",
}
ADDED = {"src/desktop/mxtriple_512.hpp","src/desktop/mxtriple_512.inc"}
CHANGED = OLD.keys()|ADDED
VOCAB = 201088
ARMS = ("plain","triple")
ORDER = ("plain","triple","triple","plain","plain","triple")
PHASES = ("check","avx2","time")
LENGTHS = (128,767)
MARK = "llmcpu MXFP4 triple AVX-512 VNNI"
TAGS = ("llmcpu slots ","llmcpu delivered ")
EXTRA = ("--threads-http 2 --metrics --slots --no-log-prefix --no-log-timestamps --poll 0 --poll-batch 0").split()
FLAGS = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 "
         "-t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 512 "
         "--batch-size 2048 --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 "
         "--cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup").split()+EXTRA
SLOT = dict(id=0,n_ctx=2048,is_processing=False,speculative=False)


def switches(phase,arm):
    env = {"LLMCPU_MX_TRIPLE":"1"} if arm=="triple" else {}
    if phase!="time":
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if phase=="avx2":
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return env


def controls(phase,arm):
    env = dict(LLMCPU_STOCK="0",LLMCPU_DEMAND="1",LLMCPU_TRACE="1",LLMCPU_GREEDY="1",LLMCPU_BATCH_MIN="2",
               LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0",LLMCPU_INDEPENDENT="kv")
    if phase!="time":
        env["LLMCPU_TEST_IDS"] = "1"
    return env|switches(phase,arm)


def identity(pins):
    paths = table(pins)
    need({DRIVER,BINARY}|CHANGED<=paths.keys(),"Missing inputs")
    driver,server = paths.pop(DRIVER),paths.pop(BINARY)
    parent = {k:v for k,v in paths.items() if k not in ADDED}|OLD
    need(driver==digest(Path(__file__).read_bytes()) and digest(ledger(parent))==PARENT and
         all(paths[k]!=v for k,v in OLD.items()),"Different source or driver")
    return dict(server_sha256=server,driver_sha256=driver,source_sha256=digest(ledger(paths)),pins_sha256=digest(pins))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),"Expected one server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(digest((root/k).read_bytes())==h,"Changed input "+k)
    return ids


def prepare(root,folder,server):
    before,after,edits = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(before))==PARENT and set(edits)==CHANGED and before|edits==after,"Wrong deployment")
    pins = ledger(after|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


@lru_cache(None)
def prompts():
    raw = BANK.read_bytes()
    need(digest(raw)==BANK_SHA,"Changed prompt bank")
    item = json.loads(gzip.decompress(raw))["launches"][0]["inputs"][1]
    ids = [p["id"] for p in item["pieces"]]
    need(len(ids)==767 and all(type(k) is int and 0<=k<VOCAB for k in ids),"Unexpected fixed prompt")
    return {n:ids[:n] for n in (16,128,256,767)}


def count(phase):
    return 2 if phase=="avx2" else 8


def config(phase,pins):
    need(phase in PHASES,"Unknown phase")
    return dict(build=identity(pins),model=MODEL,filename=FILE,model_bytes=SIZE,model_sha256=GGUF,
                threads=3,mask="0x15",cpus=CPUS,weights="mapped",ctx=2048,batch=2048,ubatch=512,
                width=VOCAB,outputs=count(phase),bank_sha256=BANK_SHA,phase=phase,
                order=list(ORDER) if phase=="time" else [])


def schedule(phase):
    for n in ((16,256) if phase=="avx2" else (16,*LENGTHS)):
        for place,arm in enumerate(ARMS):
            yield n,-1,place,arm
    if phase=="time":
        for n in LENGTHS:
            for pair,first in enumerate(ORDER):
                for place,arm in enumerate(ARMS if first=="plain" else ARMS[::-1]):
                    yield n,pair,place,arm


def totals(rows):
    generated = sum(r["predicted_n"] for r in rows)
    return dict(prompt_tokens_total=sum(r["n"] for r in rows),prompt_tokens_cached_total=0,
                tokens_predicted_total=generated,n_decode_total=generated,spec_decode_num_draft_tokens_total=0)


def verify_launch(record,phase,arm,rows):
    need(set(record)==set("flags controls exit_status masks counts slot kernels".split()) and
         type(record["exit_status"]) is int and record["exit_status"] in (0,-15),"Server fields or exit")
    eq(record["flags"],FLAGS,"Server argv")
    eq(record["controls"],controls(phase,arm),"CPU and tracing options")
    eq(record["slot"],SLOT,"Cache or slot")
    eq(record["counts"],totals(rows),"Graph and cache counters")
    masks = record["masks"]
    need(set(masks)=={"0,2,4"} and all(type(i) is int and i>=1 for i in masks.values()),"Worker placement")
    kernels = record["kernels"]
    need(all(type(s) is str and s.startswith("llmcpu ") and s.isascii() and s.isprintable() and
             not s.startswith((*TAGS,"llmcpu prefix ","llmcpu raw GGUF ","llmcpu profile ","llmcpu enabled GGUF"))
             for s in kernels) and kernels==sorted(kernels),"Kernel records")
    need("llmcpu greedy AVX2" in kernels and "llmcpu gpt-oss partial rollback, no probe" in kernels,"Missing dispatch")
    if phase=="avx2":
        need(not any("AVX-512" in s or "VNNI" in s for s in kernels),"Wide dispatch in fallback")
    else:
        for m in ("llmcpu MXFP4 rows AVX-512 VNNI","llmcpu Q8_0 rows AVX-512 VNNI"):
            need(m in kernels,"Missing "+m)
    marked = [r for r in rows if r["triple"]]
    active = arm=="triple" and phase!="avx2"
    markers = [k for k in kernels if k.startswith("llmcpu MXFP4 triple")]
    need(len(marked)==int(active) and markers==[MARK]*int(active) and
         all(r["pair"]==-1 and r["n"] in LENGTHS for r in marked),"Unexpected fast path or tiny dispatch")


def measurements(row):
    N = row["predicted_n"]
    t = row["clocks"]
    need(type(t) is dict and set(t)=={"start_ns","arrival_ns","wall_ns","prompt_ms","decode_ms"},"Clock fields")
    start,arrive,wall = t["start_ns"],t["arrival_ns"],t["wall_ns"]
    need(type(arrive) is list and len(arrive)==N and all(type(k) is int and k>0 for k in [start,*arrive,wall])
         and arrive[0]<arrive[-1]<wall and all(a<=b for a,b in zip(arrive,arrive[1:])),"Ordered token timestamps")
    need(all(type(t[k]) in (float,int) and math.isfinite(t[k]) and t[k]>0 for k in ("prompt_ms","decode_ms"))
         and t["prompt_ms"]<=arrive[0]/1e6+2 and t["prompt_ms"]+t["decode_ms"]<=wall/1e6+2,"Server clocks")
    return dict(first_ms=arrive[0]/1e6,body_ms=(arrive[-1]-arrive[0])/1e6,
                wall_ms=wall/1e6,decode_ms=t["decode_ms"],prompt_ms=t["prompt_ms"])


def ratios(a,b):
    r = [x/y for x,y in zip(a,b,strict=True)]
    def split(arm):
        return median(v for v,k in zip(r,ORDER,strict=True) if k==arm)
    return dict(plain_ms=median(a),triple_ms=median(b),ratios=r,median_ratio=median(r),
                wins=sum(x<y for x,y in zip(b,a)),combined=sum(a)/sum(b),
                plain_first=split("plain"),triple_first=split("triple"))


def summary(doc,proof=None):
    phase,rows = doc["phase"],doc["rows"]
    timed = phase=="time"
    need(type(rows) is list and set(doc["launches"])==set(ARMS),"Schedule")
    fields = ("output_sha256","text_sha256","scores")
    answers = {} if not timed else {r["n"]:(r["output_sha256"],r["text_sha256"],[]) for r in proof["rows"]}
    stats,end = {},0
    for row,step in zip(rows,schedule(phase),strict=True):
        n,pair,place,arm = step
        N = count(phase)
        need(set(row)==set(("n pair place arm input_sha256 output_sha256 text_sha256 stop prompt_n cached predicted_n "
                            "parked_ticks clocks scores triple").split()),"Row fields")
        eq([row[k] for k in ("n","pair","place","arm","stop","prompt_n","cached","predicted_n")],
           [n,pair,place,arm,"limit",n,0,N],"Changed work, order or sampling")
        need(type(row["scores"]) is list and len(row["scores"])==(0 if timed else N) and
             all(re.fullmatch("[0-9a-f]{64}",h) for h in (row["text_sha256"],row["output_sha256"],*row["scores"]))
             and row["input_sha256"]==digest(encode(prompts()[n])) and type(row["triple"]) is bool,"Request evidence")
        answer = tuple(row[k] for k in fields)
        eq(answers.setdefault(n,answer),answer,"Output or score mismatch")
        ticks = row["parked_ticks"]
        need(type(ticks) is int and ticks>=0,"Idle ticks")
        if pair<0:
            need(row["clocks"] is None,"Clock on setup request")
        else:
            stats[n,pair,arm] = measurements(row)
            clocks = row["clocks"]
            need(clocks["start_ns"]>end and ticks<=max(5,clocks["wall_ns"]//10**9),"Overlap or busy parked server")
            end = clocks["start_ns"]+clocks["wall_ns"]
    for arm in ARMS:
        own = [r for r in rows if r["arm"]==arm]
        verify_launch(doc["launches"][arm],phase,arm,own)
    measures = {}
    if timed:
        for n in LENGTHS:
            measures[str(n)] = {k:ratios(*([stats[n,i,a][k] for i in range(6)] for a in ARMS))
                                for k in ("body_ms","first_ms","wall_ms","decode_ms","prompt_ms")}
    per_arm = len(rows)//2
    generated = count(phase)*per_arm
    return dict(requests=per_arm,prompt=sum(r["n"] for r in rows)//2,cached=0,generated=generated,
                fp32=0 if timed else generated*VOCAB,metrics=measures)


def requirements(pins,proof,fallback):
    need(proof and fallback,"Both score checks required")
    a,b = [validate(raw,pins) for raw in (proof,fallback)]
    need(a["phase"]=="check" and b["phase"]=="avx2","Different prerequisites")
    return a


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    phase = doc["phase"]
    need(set(doc)==set("phase proof_sha256 fallback_sha256 config launches rows summary".split()),"Report fields")
    eq(doc["config"],config(phase,pins),"Study controls")
    timed = phase=="time"
    need(timed==(proof is not None)==(fallback is not None),"Unexpected prerequisites")
    eq([doc["proof_sha256"],doc["fallback_sha256"]],[digest(x) if x else None for x in (proof,fallback)],"Proof seals")
    eq(doc["summary"],summary(doc,requirements(pins,proof,fallback) if timed else None),"Summary")
    need(encode(doc)==raw,"Report encoding")
    return doc


def line(row):
    return f"{row['arm']} n {row['n']} pair {row['pair']} place {row['place']} IDs {row['output_sha256']}"


def closing(doc):
    lines = []
    for n,stats in doc["summary"]["metrics"].items():
        v = stats["prompt_ms"]
        lines.append(f"{n} prompt {v['plain_ms']:.3f} {v['triple_ms']:.3f} ms "
                     f"ratio {v['median_ratio']:.5f} wins {v['wins']}/6")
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
    logs = []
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
        logs.append(kwargs["stdout"])
        processes.append(spawn(cmd,*args,**kwargs))
        return processes[0]

    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    env.update(switches(phase,arm))
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(subprocess,"Popen",observe):
            client = stack.enter_context(local.running(model,"cpu",3,2048,mask="0x15",weights="mapped",bench=True,
                                                       one_shot=True,ubatch_size=512,record_ids=phase!="time",extra=EXTRA))
    except DryStop:
        need(dry,"Unexpected dry start")
        return
    need(not dry and len(processes)==1 and processes[0].pid==client.pid and client.binary==binary
         and binary.samefile(f"/proc/{client.pid}/exe") and client.weights=="mapped" and client.checkpoints_disabled,
         "Unexpected CPU server")
    props = client.json("/props")
    need(props["total_slots"]==1 and props["default_generation_settings"]["n_ctx"]==2048
         and Path(props["model_path"]).resolve()==model and props["endpoint_metrics"],"Wrong context or model")
    slot, = client.json("/slots")
    record["slot"] = {k:v for k,v in slot.items() if k in SLOT or k.startswith("llmcpu_")}
    eq(record["slot"],SLOT,"Initial slot")
    eq(g.counters(client),totals([]),"Server already used")
    return client,processes[0],logs[0]


def send(client,parked,step,phase):
    n,pair,place,arm = step
    N = count(phase)
    ids = prompts()[n]
    payload = dict(id_slot=0,prompt=ids,n_predict=N,temperature=0,seed=1,ignore_eos=True,
                   cache_prompt=False,return_tokens=True)
    tokens,text,arrivals = [],[],[]
    final = None
    before = ticks(parked)
    start_ns = perf_counter_ns()
    # Timestamp token arrival before JSON parsing. Keep the last response
    # clock separate from the arrival of the last generated ID.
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
            # Several tokens can share an event when a UTF-8 sequence spans IDs.
            if chunk:
                tokens.extend(chunk)
                arrivals.extend([stamp-start_ns]*len(chunk))
            text.append(part["content"])
            if part["stop"]:
                final = part
    wall = perf_counter_ns()-start_ns
    delta = ticks(parked)-before
    need(final and final["id_slot"]==0 and final["stop_type"]=="limit" and not final["truncated"] and
         len(tokens)==N and all(type(i) is int and 0<=i<VOCAB for i in tokens),"Incomplete response")
    t,settings = final["timings"],final["generation_settings"]
    need(settings["temperature"]==0 and settings["seed"]==1 and settings["ignore_eos"] and settings["n_predict"]==N and
         not settings["backend_sampling"] and not t.get("draft_n",0),"Unexpected sampler")
    eq([t["prompt_n"],t.get("cache_n",0),t["predicted_n"]],[n,0,N],"Changed cache work "+repr(t))
    clocks = None
    if pair>=0:
        clocks = dict(start_ns=start_ns,arrival_ns=arrivals,wall_ns=wall,prompt_ms=t["prompt_ms"],decode_ms=t["predicted_ms"])
    return dict(n=n,cached=0,prompt_n=n,predicted_n=N,pair=pair,place=place,arm=arm,
                stop=final["stop_type"],input_sha256=digest(encode(ids)),output_sha256=digest(encode(tokens)),
                text_sha256=digest("".join(text).encode()),parked_ticks=delta,clocks=clocks,
                scores=[],triple=False),tokens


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


def score_rows(lines,rows,outputs,phase):
    # Verify exact graph shapes and native ID delivery, then retain only
    # score and output digests. No intermediate text is written to disk.
    trace = [s for s in lines if s.startswith(TAGS)]
    if phase=="time":
        need(not trace,"Unexpected timed score or delivery trace")
        return
    layout = [dict(ids=range(row["n"]),tokens=ids) for row,ids in zip(rows,outputs,strict=True)]
    g.trace(layout,VOCAB,trace)
    hashes = iter(s.split()[-1] for s in trace if s.startswith("llmcpu slots scores "))
    for row,ids in zip(rows,outputs,strict=True):
        need(digest(encode(ids))==row["output_sha256"],"Delivered tokens changed")
        row["scores"] = [next(hashes) for _ in ids]
    need(next(hashes,None) is None,"Extra score trace")


def collect(root,pins,phase,out,proof,fallback):
    bad = out.with_suffix(".rejected.json")
    need(out.suffix==".json" and out.parent.is_dir() and out!=bad and not any(os.path.lexists(f) for f in (out,bad)),
         "Use fresh output paths")
    snapshot(root,pins)
    need((phase=="time")==bool(proof)==bool(fallback),"Both checks required before timing")
    baseline = requirements(pins,proof,fallback) if proof else None
    answers = {} if baseline is None else {r["n"]:(r["output_sha256"],r["text_sha256"]) for r in baseline["rows"]}
    launches = {arm:{} for arm in ARMS}
    doc = dict(phase=phase,config=config(phase,pins),proof_sha256=digest(proof) if proof else None,
               fallback_sha256=digest(fallback) if fallback else None,launches=launches,rows=[],summary={})
    local,model = helpers(root)
    paths = [model,Path(__file__),BANK,PROTOCOL,*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sorted(os.sched_getaffinity(0))==CPUS and sys.platform=="linux" and os.sysconf("SC_CLK_TCK")==100,
             "Use taskset -c 0,2,4 on Linux with 100 process accounting ticks per second")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    initial = state()
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(f,"sha256").hexdigest()==GGUF,"Unexpected GGUF bytes")
        outputs = {arm:[] for arm in ARMS}
        marked = set()
        try:
            with ExitStack() as stack:
                servers = {arm:start(stack,local,root,model,phase,arm,launches[arm]) for arm in ARMS}
                for step in schedule(phase):
                    n,pair,_,arm = step
                    client,_,log = servers[arm]
                    other = "triple" if arm=="plain" else "plain"
                    row,tokens = send(client,servers[other][1],step,phase)
                    doc["rows"].append(row)
                    outputs[arm].append(tokens)
                    # Check first use outside all timed intervals. pread
                    # leaves the server's log file offset untouched.
                    if pair<0:
                        fd = log.fileno()
                        current = local.trace_evidence(os.pread(fd,os.fstat(fd).st_size,0))
                        if MARK in current and arm not in marked:
                            marked.add(arm)
                            row["triple"] = True
                    answer = (row["output_sha256"],row["text_sha256"])
                    eq(answers.setdefault(n,answer),answer,"Different output at "+str(n))
                    print(line(row),flush=True)
                for arm,(client,proc,_) in servers.items():
                    launches[arm].update(counts=g.counters(client),masks=masks(proc.pid))
            for arm,(client,proc,_) in servers.items():
                lines = client.evidence
                need(not any("using device CUDA" in x or "CPU_REPACK" in x or "offloaded " in x for x in lines),
                     "GPU or repack")
                launches[arm].update(exit_status=proc.returncode,
                                     kernels=sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(TAGS)))
                score_rows(lines,[r for r in doc["rows"] if r["arm"]==arm],outputs[arm],phase)
            need(state()==initial,"Model or source changed")
            snapshot(root,pins)
            doc["summary"] = summary(doc,baseline)
            raw = encode(doc)
            validate(raw,pins,proof,fallback)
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
        if action=="check":
            cmd.add_argument("--avx2",action="store_true")
        if action in ("time","audit"):
            cmd.add_argument("--fallback",type=Path,required=action=="time")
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
    fallback = args.fallback.read_bytes() if getattr(args,"fallback",None) else None
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,proof,fallback)))
    else:
        collect(root,pins,"avx2" if getattr(args,"avx2",False) else args.action,args.out,proof,fallback)


if __name__=="__main__":
    main()
