"""Verify automatic demand-zero KV selection for short, one-shot Qwen questions."""
from argparse import ArgumentParser
from contextlib import chdir, redirect_stderr, redirect_stdout
import fcntl
from hashlib import file_digest, sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/pages/pages.py").is_file())
BASE = ROOT/"results/desktop"
PARENT = "179dae17fecbacdb18eea4996d6048b7e3daa0079754017bbf9ff561c34d7dc1"
DRIVER = "driver/quick.py"
CHANGED = {"scripts/local.py","tests/test_desktop.py"}


def load(path,expected):
    p = BASE/path
    raw = p.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Different protocol "+path)
    mod = ModuleType(p.stem)
    mod.__file__ = str(p)
    exec(compile(raw,str(p),"exec"),mod.__dict__)
    return mod


pages = load("kv-wide/pages/pages.py","f90ce4767dd3a3ac64acec6cb54472ca1174a3325bdbb321691fb3b2a1bdfb45")
q4 = load("avx512/q4-decode/command/decode.py","68efd3b2134c4cb33781905e62efd15b92a3b72a956471ae0e13db26cfa309b4")
chat,g = pages.chat,q4.g
digest,encode,table,ledger,need,same = chat.digest,chat.encode,chat.table,chat.ledger,chat.need,chat.same
BINARY,WIDTH,ARMS = chat.BINARY,chat.WIDTH,pages.ARMS
MODELS = dict(small=chat.MODEL,four=chat.MODEL,**q4.MODELS)
SMALL = (Path(chat.FILE).name,639446688,chat.GGUF)
CONTEXTS = dict(short4096=4096,short8192=8192,cache=4096)
QUESTIONS = dict(short4096=chat.SHORT,short8192=chat.SHORT,cache=q4.QUESTIONS["cache"])
STEPS = dict(short4096=48,short8192=48,cache=192)
# FP16 K and V, 128 components per head.
GEOMETRY = dict(small=(28,8),four=(28,8),q2=(28,2),q3=(36,8))


def identity(pins):
    src = table(pins)
    driver,server = src.pop(DRIVER),src.pop(BINARY)
    old = (BASE/"kv-wide/pages/source.sha256").read_bytes()
    need(digest(old)=="8ef63846587afa735bd371b03ff6927726661603027fe9a1515a659d7286e371","Prior build")
    prev = table(old)
    need(digest(Path(__file__).read_bytes())==driver and src.keys()==prev.keys() and
         {k for k in src if src[k]!=prev[k]}==CHANGED,"Different driver or native code")
    return dict(driver_sha256=driver,server_sha256=server,pins_sha256=digest(pins),source_sha256=digest(ledger(src)))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            data = (root/k).read_bytes()
            need(digest(data)==h,"Changed input "+k)
            if k==BINARY:
                need(b"llmcpu profile %lld weights=" not in data and pages.MARK.encode() in data,"Wrong server")
    return ids


def prepare(root,folder,server):
    parent,src,delta = [table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after")]
    need(digest(ledger(parent))==PARENT and set(delta)==CHANGED and parent|delta==src
         and all(parent[k]!=delta[k] for k in delta),"Unexpected launcher patch")
    pins = ledger(src|{DRIVER:digest(Path(__file__).read_bytes()),BINARY:server})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(phase in ("check","avx2","time") and key in MODELS,"Unknown job")
    n = 4 if key=="four" else 3
    filename,size,h = q4.FILES.get(key,SMALL)
    return dict(**identity(pins),key=key,model=MODELS[key],threads=n,cpus=chat.CPUS[n],
                filename=filename,model_bytes=size,model_sha256=h,questions=QUESTIONS,steps=STEPS,
                contexts=CONTEXTS,env=chat.ENV,avx2=phase=="avx2",width=WIDTH,
                weights="mapped" if key in q4.FILES else "repack")


def schedule(phase):
    if phase!="time":
        for case in CONTEXTS:
            for arm in ARMS.values():
                yield 0,case,arm
        return
    for i,order in enumerate(pages.ORDER*2,1):
        cases = tuple(CONTEXTS)[:3 if i<=4 else 2]
        for case in (cases if i%2 else cases[::-1]):
            for label in order:
                yield i,case,ARMS[label]


def request(m,pair,case,arm):
    args = ["scripts/local.py",m["model"],QUESTIONS[case],"--threads",str(m["threads"]),
            "--ctx",str(CONTEXTS[case]),"--steps",str(STEPS[case])]
    if arm=="plain" or m["weights"]=="mapped":
        args.append("--tuned-ops")
    return dict(argv=args,pair=pair,case=case,arm=arm,env=pages.toggle(arm) if arm=="plain" else {})


def contract(m,case,arm):
    # The command omits any mask. The server inherits the caller's CPU set.
    flags = chat.flags(m,"short")
    flags[flags.index("-c")+1] = str(CONTEXTS[case])
    if m["weights"]=="mapped":
        flags[-1:-1] = ["--load-mode","mmap","--no-repack"]
        controls = q4.contract(m,"tuned")["controls"]
    else:
        controls = chat.controls(m,"short","tuned")
    return dict(flags=flags,controls=controls|pages.toggle(arm))


def status(m):
    return (q4.status(m,"cache","tuned") if m["weights"]=="mapped" else chat.status(m,"short","tuned"))


def check_diagnostic(row,m):
    case,arm = row["case"],row["arm"]
    need(set(row)=={"pair","case","arm","argv","env","flags","controls","probes","affinity","turns",
                   "stdout","status","evidence","vmhwm_kib"},"Diagnostic fields")
    same({k:row[k] for k in ("flags","controls")},contract(m,case,arm),"Launch profile")
    same([row["probes"],row["affinity"],row["status"]],[chat.probes(m),m["cpus"],status(m)],"Dispatch")
    peak, = row["vmhwm_kib"]
    need(type(peak) is int and peak>0,"Resident memory")
    layers,heads = GEOMETRY[m["key"]]
    size = CONTEXTS[case]*layers*heads*128*4
    lines = row["evidence"]
    events = [line for line in lines if line.startswith(pages.MARK)]
    if arm=="pages":
        need(len(events)>=3 and events==[f"{pages.MARK}mapped {size} bytes"]+
             [f"{pages.MARK}cleared {size} bytes"]*(len(events)-1),"KV allocation or reset")
    else:
        need(not events,"Unexpected KV allocation")
    need(not any("using device CUDA" in s or s.startswith(("llmcpu profile","offloaded ","llmcpu grouped KV",
             "llmcpu tiled attention ","llmcpu paired KV ")) for s in lines),"Unexpected kernel or GPU")
    kernels = sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith((*g.TAGS,pages.MARK)))
    if m["weights"]=="mapped":
        g.dispatch(m,"x4",kernels)
    elif m["avx2"]:
        need("llmcpu Q8_0 GEMV AVX2-FMA" in kernels and
             not any("AVX-512" in x or "VNNI" in x for x in kernels),"Q8 AVX2 fallback")
    else:
        need("llmcpu Q8_0 GEMV AVX-512 VNNI" in kernels,"Q8 AVX-512 decoder")
    turn, = row["turns"]
    n,k = turn["prompt"],turn["predicted"]
    need(set(turn)=={"prompt","cached","predicted","finish","text"} and
         all(type(x) is int for x in (n,k,turn["cached"])) and 8<=n<64 and turn["cached"]==0 and
         1<k<=STEPS[case] and (turn["finish"]=="stop" or turn["finish"]=="length" and k==STEPS[case])
         and turn["text"].strip() and row["stdout"]==turn["text"]+"\n","Work or answer")
    trace = [s for s in lines if s.startswith(g.TAGS)]
    ids = [int(s.split()[-1]) for s in trace if s.startswith("llmcpu delivered ")]
    scores = [s.split()[-1] for s in trace if s.startswith("llmcpu slots scores ")]
    need(len(ids)==k and all(0<=t<WIDTH for t in ids),"Output IDs")
    g.trace([dict(ids=range(n),tokens=ids)],WIDTH,trace)
    t = dict(turn,fp32=WIDTH*k,ids_sha256=digest(encode(ids)),scores_sha256=digest(encode(scores)))
    result = dict(turns=[t],fp32=t["fp32"])
    if arm=="pages":
        result.update(mapped_bytes=size,clears=len(events)-1)
    return result


def clocks(row,m,expected,end):
    need(set(row)=={"pair","case","arm","argv","env","clock_ns","stdout","stderr","exit","usage"}
         and type(row["exit"]) is int and row["exit"]==0 and row["stdout"]==expected["text"]+"\n",
         "Command failure or changed answer")
    start,first,stop = row["clock_ns"]
    need(all(type(t) is int for t in (start,first,stop)) and end<start<first<=stop,"Clocks or order")
    suffix = "".join(s+"\n" for s in status(m))
    pattern = pages.TIMES.replace("repack",m["weights"])
    if expected["finish"]=="length":
        pattern = pattern.replace("From launch",re.escape(q4.LIMIT+"\n")+"From launch")
    diag = re.fullmatch(pattern+re.escape(suffix),row["stderr"])
    need(diag,"Timed operator, weight mode or finish")
    output,visible,finished,seen,total,setup = map(float,diag.groups())
    need(0<output<=visible<=finished and 0<setup<seen<=total and seen>=setup+visible-.016 and
         total>=setup+finished-.016 and seen<=(first-start)/1e9+.006 and total<=(stop-start)/1e9+.006,
         "Timing consistency")
    u = row["usage"]
    need(set(u)==set(pages.USAGE) and all(type(v) is (float if k.endswith("time") else int)
         and math.isfinite(v) and v>=0 for k,v in u.items()) and u["utime"]>0 and u["minflt"]>0,
         "Usage counters")
    return dict(first_ms=first-start,whole_ms=stop-start,setup_ms=round(setup*1000),
                cpu_ms=(u["utime"]+u["stime"])*1000,minflt=u["minflt"]),stop


def analyze(doc,pins,proof=None,fallback=None):
    m,phase = doc["config"],doc["phase"]
    same(m,config(m["key"],pins,phase),"Config")
    timed = phase=="time"
    need(set(doc)=={"phase","config","launches","summary"}|({"proofs"} if timed else set()),"Record fields")
    if timed:
        need(proof and fallback,"Both checks required before timing")
        gold,other = (validate(raw,pins) for raw in (proof,fallback))
        need(gold["phase"]=="check" and other["phase"]=="avx2" and gold["config"]==m
             and other["config"]==dict(m,avx2=True),"Different proofs")
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Proof binding")
    else:
        need(proof is None and fallback is None,"Unexpected proofs")
    result,times,end = {},{},0
    for row,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        expected = request(m,pair,case,arm)
        same({k:row[k] for k in expected},expected,"Command or order")
        if timed:
            interval,end = clocks(row,m,gold["summary"][case]["turns"][0],end)
            times.setdefault(case,{"plain":[],"pages":[]})[arm].append(interval)
        else:
            record = result.setdefault(case,dict(vmhwm_kib={}))
            record["vmhwm_kib"][arm] = row["vmhwm_kib"]
            for k,v in check_diagnostic(row,m).items():
                same(record.setdefault(k,v),v,"Different scores, IDs, text, work or stopping reason")
    for case,pairs in times.items():
        result[case] = {field:pages.metric(pairs,field) for field in pairs["plain"][0]}
    return result


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw,"Unexpected encoding or duplicate key")
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Summary")
    return doc


console = chat.console


def diagnostic(root,local,model,m,row,dry=False):
    # Inject trace and ISA limits only after automatic launcher selection.
    original,invoke = sp.Popen,local.chat
    stdout,stderr = StringIO(),StringIO()
    clients = []
    case,arm = row["case"],row["arm"]
    row.update(probes=chat.probes(m))

    def observe(args,**kw):
        need("flags" not in row and args[:3]==[str(root/BINARY),"-m",str(model)],"Wrong server or model")
        flags = args[3:]
        flags[flags.index("--port")+1] = "PORT"
        env = kw["env"]
        spec = dict(flags=flags,controls={k:v for k,v in env.items()
                    if k.startswith(("LLMCPU_","GGML_","LLAMA_")) and k!="LLAMA_API_KEY"})
        same(spec,contract(m,case,arm),"Launch profile "+repr(spec))
        row.update(spec)
        if dry:
            raise chat.DryStop
        env.update(row["probes"])
        return original(args,**kw)

    def capture(client,messages,steps,**kw):
        need(not clients and not dry and client.binary==root/BINARY and
             os.path.samefile(root/BINARY,f"/proc/{client.pid}/exe") and
             client.weights==m["weights"] and client.checkpoints_disabled and
             client.batch["threads"]==m["threads"] and client.ubatch_size is None,
             "Unexpected executable, layout or pool")
        same([messages,steps,kw],[[dict(role="user",content=QUESTIONS[case])],STEPS[case],
                                  dict(cache=False,answer_only=False,schema=None)],"Chat request")
        clients.append(client)
        row["affinity"] = sorted(os.sched_getaffinity(client.pid))
        result = invoke(client,messages,steps,**kw)
        same(sorted(os.sched_getaffinity(client.pid)),m["cpus"],"Server affinity")
        status_text = Path(f"/proc/{client.pid}/status").read_text()
        peak = re.search(r"^VmHWM:\s+([0-9]+) kB$",status_text,re.M)
        need(peak,"Server high-water mark")
        row["vmhwm_kib"] = [int(peak[1])]
        t = result["timings"]
        need(not t.get("draft_n",0),"Unexpected proposals")
        row["turns"] = [dict(text=result["text"],finish=result["finish"],prompt=t["prompt_n"],
                             cached=t.get("cache_n",0),predicted=t["predicted_n"])]
        return result

    with chdir(root),patch.dict(os.environ,chat.clean()|row["env"],clear=True),\
            patch.object(sys,"stdin",StringIO()),patch.object(sys,"argv",row["argv"]),\
            redirect_stdout(stdout),redirect_stderr(stderr),patch.object(local,"chat",capture),\
            patch.object(sp,"Popen",observe):
        try:
            local.main()
        except chat.DryStop:
            need(dry,"Unexpected dry run")
            return
    need(not dry and len(clients)==1,"Missing or duplicate server")
    signals = [s for s in stderr.getvalue().splitlines() if s.startswith(m["model"]+" ")]
    row.update(stdout=stdout.getvalue(),status=signals,evidence=clients[0].evidence)


def preflight(root,pins):
    local = g.operators(root)
    for key in MODELS:
        m = config(key,pins,"check")
        path = q4.resolve(local,root,m)
        for args in schedule("check"):
            diagnostic(root,local,path,m,request(m,*args),dry=True)


def live(root,pins,doc,proof,fallback):
    snapshot(root,pins)
    m,phase = doc["config"],doc["phase"]
    if phase=="time":
        for mode,raw in (("check",proof),("avx2",fallback)):
            ref = validate(raw,pins)
            need(ref["phase"]==mode and ref["config"]["key"]==m["key"],"Wrong proof")
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    local = g.operators(root)
    model = q4.resolve(local,root,m)
    files = [root/"models"/m["model"]/m["filename"],Path(__file__),Path(pages.__file__),
             Path(chat.__file__),Path(q4.__file__),Path(g.__file__),*(root/k for k in table(pins) if k!=DRIVER)]
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)

        def state():
            need(sorted(os.sched_getaffinity(0))==m["cpus"],"CPU set")
            need(os.path.samestat(files[0].stat(),os.fstat(f.fileno())),"Replaced model")
            return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,files)]

        before = state()
        need(file_digest(f,"sha256").hexdigest()==m["model_sha256"],"GGUF digest")
        for pair,case,arm in schedule(phase):
            row = request(m,pair,case,arm)
            doc["launches"].append(row)
            need(state()==before,"Changed files before command")
            if pair:
                with patch.object(q4,"clean",lambda:chat.clean()|row["env"]):
                    prev = pages.usage()
                    q4.timed(root,row)
                    row["usage"] = {k:v-prev[k] for k,v in pages.usage().items()}
            else:
                diagnostic(root,local,model,m,row)
                check_diagnostic(row,m)
            need(state()==before,"Changed files during command")
            print(chat.summary_line(row),flush=True)
    snapshot(root,pins)
    doc["summary"] = analyze(doc,pins,proof,fallback)


def main():
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action",required=True)
    for name in ("prepare","preflight","check","time","audit"):
        p = actions.add_parser(name)
        p.add_argument("--pins",type=Path,required=True)
        if name!="audit":
            p.add_argument("--source",type=Path,required=True)
        if name in ("prepare","preflight"):
            p.add_argument("--server-sha",required=True)
            continue
        p.add_argument("--out",type=Path,required=True)
        if name!="audit":
            p.add_argument("--model",choices=MODELS,required=True)
        if name=="check":
            p.add_argument("--avx2",action="store_true")
        else:
            for opt in ("--proof","--fallback"):
                p.add_argument(opt,type=Path,required=name=="time")
    a = cli.parse_args()
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as f:
                f.write(pins)
        else:
            need(a.pins.read_bytes()==pins,"Manifest changed")
            preflight(root,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof,fallback = (path.read_bytes() if (path:=getattr(a,k,None)) else None for k in ("proof","fallback"))
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof,fallback)))
        return
    fail = a.out.with_suffix(".rejected.json")
    need(not any(os.path.lexists(x) for x in (a.out,fail)),"Need fresh output names")
    phase = "avx2" if getattr(a,"avx2",False) else a.action
    doc = dict(phase=phase,config=config(a.model,pins,phase),launches=[],summary={})
    try:
        live(root,pins,doc,proof,fallback)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        with fail.open("xb") as f:
            f.write(encode(doc))
        raise
    with a.out.open("xb") as f:
        f.write(raw)
    print("PASS",digest(raw))


if __name__=="__main__":
    main()
