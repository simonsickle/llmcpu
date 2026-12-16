"""Compare conventional and demand-zero CPU KV buffers on the same Qwen3 chat commands."""
from argparse import ArgumentParser
from contextlib import contextmanager
import fcntl
from functools import lru_cache
import gzip
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
import resource
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/avx512/prompt-attention/automatic")
ROOT = next(p for p in HERE.parents if (p/REL/"chat.py").is_file())
BASE = ROOT/REL
PROTOCOL = BASE/"chat.py"
code = PROTOCOL.read_bytes()
if sha256(code).hexdigest()!="e52345014dd293e27ddf834f994271d09ae82708632aada5506ee25fb9a04473":
    raise ValueError("Changed chat protocol")
chat = ModuleType("chat_protocol")
chat.__file__ = str(PROTOCOL)
exec(compile(code,chat.__file__,"exec"),chat.__dict__)
digest,encode,table,ledger,need,same = chat.digest,chat.encode,chat.table,chat.ledger,chat.need,chat.same
MODEL,FILE,GGUF,BINARY = chat.MODEL,chat.FILE,chat.GGUF,chat.BINARY
DRIVER = "driver/pages.py"
CPUS = [0,2,4]
HEADER = "src/desktop/kv_pages.hpp"
CMAKE = "src/desktop/CMakeLists.txt"
PARENTS = {"check":"7ee434a9990712b2aca525e2e3d1b986a8d2764e42a2cb74ded3aa4a1a8ada55",
           "avx2":"b928c7948d68e3e99eb8bea12ed1fda560cd1f628b5efdb2990e53fabbe44982"}
CONTEXTS = dict(short4096=4096,short8192=8192,article=4096,follow=4096)
ARMS = {"A":"plain","B":"pages"}
ORDER = ("AB","BA","BA","AB")
USAGE = ("utime","stime","minflt","majflt","inblock","nvcsw","nivcsw")
MARK = "llmcpu KV pages "
DEC = r"([0-9]+\.[0-9]{2})s"
TIMES = (r"First output "+DEC+r", first visible text "+DEC+r", finished "+DEC+
         r", [0-9]+\.[0-9]{2} tokens/s\nFrom launch to visible text "+DEC+
         r", to completed answer "+DEC+r" \("+DEC+r" loading, repack\)\n")


@lru_cache(None)
def parent(phase):
    pins = (BASE/"launch.sha256").read_bytes()
    archive = (BASE/"raw"/f"chat133-3-{phase}.json.gz").read_bytes()
    need(digest(pins)=="d888ba8e2dd720d0362406f3378b80834500d1c4ad5fc8d65d87c4eda565a0d1"
         and digest(archive)==PARENTS[phase],"Different reference inputs")
    doc = chat.validate(gzip.decompress(archive),pins)
    need(doc["phase"]==phase and doc["config"]["threads"]==3,"Wrong reference check")
    return doc


def identity(pins):
    paths = table(pins)
    driver,server = paths.pop(DRIVER),paths.pop(BINARY)
    old = (BASE/"source.sha256").read_bytes()
    need(digest(old)=="37ddd959ca542b1d64d399f93457f44eb82007e6372354a754b5f8ef8f9729ef","Base inventory")
    need(driver==digest(Path(__file__).read_bytes()) and len(paths)==358 and set(paths)==set(table(old))|{HEADER}
         and chat.CSV_FILES.items()<=paths.items(),"Source inventory or driver")
    return dict(driver_sha256=driver,protocol_sha256=digest(code),server_sha256=server,
                source_sha256=digest(ledger(paths)),pins_sha256=digest(pins))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            data = (root/k).read_bytes()
            need(digest(data)==h,"Changed input "+k)
            if k==BINARY:
                need(b"llmcpu profile %lld weights=" not in data and MARK.encode() in data,
                     "Unexpected server configuration")
    return ids


def prepare(root,folder,server):
    before,after,edits = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(set(edits)=={HEADER,CMAKE} and HEADER not in before and before[CMAKE]!=edits[CMAKE]
         and before|edits==after,"Unexpected KV patch")
    pins = ledger(after|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(phase,pins):
    need(phase in ("check","avx2","time"),"Unknown phase")
    return dict(**identity(pins),model=MODEL,model_sha256=GGUF,threads=3,cpus=CPUS,width=chat.WIDTH,
                steps=chat.STEPS,contexts=CONTEXTS,avx2=phase=="avx2",weights="repack",env=chat.ENV,
                document=chat.DOC_SHA,slice_sha256=digest(chat.article()),references=PARENTS,
                questions=[chat.SHORT,chat.ARTICLE,chat.FOLLOW])


def schedule(phase):
    if phase!="time":
        for case in CONTEXTS:
            for arm in ARMS.values():
                yield 0,case,arm
        return
    for i,order in enumerate(ORDER*3,1):
        cases = ("short4096","short8192")+(("article",) if i<=4 else ())
        for case in (cases if i%2 else reversed(cases)):
            for letter in order:
                yield i,case,ARMS[letter]


def kind(case):
    return "short" if case.startswith("short") else case


def toggle(arm):
    return dict(LLMCPU_KV_PAGES={"plain":"0","pages":"1"}[arm])


# Keep the original launcher, live capture, graph parser and first-byte clock.
# Both arms request the same tuned operators. Only the KV allocation switch varies.
base_command,base_controls,base_flags = chat.command,chat.controls,chat.flags


def command(m,case,path="ARTICLE"):
    return base_command(m,kind(case),"tuned",path)+["--ctx",str(CONTEXTS[case])]


def controls(m,case,arm):
    return base_controls(m,kind(case),"tuned")|toggle(arm)


def flags(m,case):
    args = base_flags(m,kind(case))
    args[args.index("-c")+1] = str(CONTEXTS[case])
    return args


@contextmanager
def profile(case,arm):
    env = chat.clean()|toggle(arm)
    with patch.object(chat,"clean",lambda:env.copy()),\
            patch.object(chat,"command",lambda m,_k,_a,path:command(m,case,path)),\
            patch.object(chat,"controls",lambda m,_k,_a:controls(m,case,arm)),\
            patch.object(chat,"flags",lambda m,_k:flags(m,case)):
        yield


def diagnostic(local,root,m,row,path,dry):
    case,arm = row["case"],row["arm"]
    original = local.chat
    peaks = []

    def capture(client,*args,**kwargs):
        result = original(client,*args,**kwargs)
        status = Path(f"/proc/{client.pid}/status").read_text()
        match = re.search(r"^VmHWM:\s+([0-9]+) kB$",status,re.MULTILINE)
        need(match,"Missing server peak resident size")
        peaks.append(int(match[1]))
        return result

    run = dict(case=kind(case),arm="tuned")
    with profile(case,arm),patch.object(local,"chat",capture):
        chat.diagnostic(local,root,m,run,path,dry)
    if not dry:
        row.update({k:v for k,v in run.items() if k not in ("case","arm")},vmhwm_kib=peaks)


def inspect(row,m,phase):
    case,arm = row["case"],row["arm"]
    check = dict(row,case=kind(case),arm="tuned")
    peaks = check.pop("vmhwm_kib")
    with profile(case,arm):
        result = chat.inspect(check,m,kind(case),"tuned")
    same(result,parent(phase)["summary"][kind(case)],"Changed scores, IDs, text, stop or work")
    need(type(peaks) is list and len(peaks)==len(result["turns"]) and
         all(type(h) is int and h>0 for h in peaks),"Server memory measurements")
    # FP16 K and V, 28 layers of eight 128-wide KV heads.
    size = CONTEXTS[case]*2*2*28*8*128
    events = [e for e in row["evidence"] if e.startswith(MARK)]
    if arm=="pages":
        need(len(events)>=(2 if case=="follow" else 3) and events==[f"{MARK}mapped {size} bytes"]+
             [f"{MARK}cleared {size} bytes"]*(len(events)-1),"Missing mapping or failed KV clears")
        result.update(mapped_bytes=size,clears=len(events)-1)
    else:
        need(not events,"Unexpected KV mapping")
    return result


def usage():
    info = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {k:getattr(info,"ru_"+k) for k in USAGE}


def measure(root,m,row,path):
    with profile(row["case"],row["arm"]):
        before = usage()
        chat.timed(root,m,row,path)
        row["usage"] = {k:v-before[k] for k,v in usage().items()}


def clocks(row,m,reference,end):
    need(set(row)=={"pair","case","arm","argv","clock_ns","stdout","stderr","exit","usage"}
         and type(row["exit"]) is int and row["exit"]==0 and row["stdout"]==reference["text"]+"\n"
         and reference["finish"]=="stop","Command failure or changed answer")
    start,first,stop = row["clock_ns"]
    need(all(type(t) is int for t in (start,first,stop)) and end<start<first<=stop,"Clocks or order")
    status = "".join(s+"\n" for s in chat.status(m,kind(row["case"]),"tuned"))
    diag = re.fullmatch(TIMES+re.escape(status),row["stderr"])
    need(diag,"Unexpected dispatch, timing profile or stop condition")
    output,visible,finished,seen,total,setup = map(float,diag.groups())
    need(0<output<=visible<=finished and 0<setup<seen<=total and seen>=setup+visible-.016 and
         total>=setup+finished-.016 and seen<=(first-start)/1e9+.006 and total<=(stop-start)/1e9+.006,
         "Timing consistency")
    u = row["usage"]
    need(set(u)==set(USAGE) and all(type(v) is (float if k.endswith("time") else int)
         and math.isfinite(v) and v>=0 for k,v in u.items()) and u["utime"]>0 and u["minflt"]>0,
         "Usage counters")
    return dict(first_ms=first-start,whole_ms=stop-start,setup_ms=round(setup*1000),
                cpu_ms=(u["utime"]+u["stime"])*1000,minflt=u["minflt"]),stop


def metric(pairs,field):
    a,b = ([r[field] for r in pairs[arm]] for arm in ARMS.values())
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    divisor = 1e6 if field in ("first_ms","whole_ms") else 1
    return dict(plain=median(a)/divisor,pages=median(b)/divisor,ratios=ratios,
                paired=median(ratios),wins=sum(x>1 for x in ratios),combined=sum(a)/sum(b),
                plain_first=median(r for i,r in enumerate(ratios) if i%4 in (0,3)),
                pages_first=median(r for i,r in enumerate(ratios) if i%4 in (1,2)))


def analyze(doc,pins,proof=None,fallback=None):
    phase,m = doc["phase"],doc["config"]
    same(m,config(phase,pins),"Configuration")
    timed = phase=="time"
    need(set(doc)=={"phase","config","launches","summary"}|({"proofs"} if timed else set()),"Record fields")
    if timed:
        need(proof and fallback,"Both checks required")
        gold,other = (validate(raw,pins) for raw in (proof,fallback))
        need(gold["phase"]=="check" and other["phase"]=="avx2" and gold["config"]==m
             and other["config"]==dict(m,avx2=True),"Different controls")
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Different proofs")
    else:
        need(proof is None and fallback is None,"Unexpected proofs")
    result,elapsed,end = {},{},0
    for row,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        same([row[k] for k in ("pair","case","arm","argv")],[pair,case,arm,command(m,case)],"Launch order")
        if timed:
            sample,end = clocks(row,m,gold["summary"][case]["turns"][0],end)
            elapsed.setdefault(case,{"plain":[],"pages":[]})[arm].append(sample)
        else:
            summary = inspect(row,m,phase)
            case_result = result.setdefault(case,dict(vmhwm_kib={}))
            case_result["vmhwm_kib"][arm] = row["vmhwm_kib"]
            for k,v in summary.items():
                same(case_result.setdefault(k,v),v,"Different answers or scores")
    for case,pairs in elapsed.items():
        result[case] = {field:metric(pairs,field) for field in pairs["plain"][0]}
    return result


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw,"Unexpected encoding or duplicate fields")
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Different summary")
    return doc


def console(doc):
    return chat.console(doc)


def preflight(root,pins):
    local = chat.launcher(root)
    with TemporaryDirectory() as wd:
        path = Path(wd)/"reference.md"
        path.write_bytes(chat.article())
        for phase in PARENTS:
            parent(phase)
            m = config(phase,pins)
            for _,case,arm in schedule(phase):
                diagnostic(local,root,m,dict(case=case,arm=arm),path,True)


def live(root,pins,doc,proof,fallback):
    phase,m = doc["phase"],doc["config"]
    snapshot(root,pins)
    if phase=="time":
        for mode,raw in (("check",proof),("avx2",fallback)):
            need(validate(raw,pins)["phase"]==mode,"Wrong proof")
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    else:
        parent(phase)
    local = chat.launcher(root)
    with (root/FILE).open("rb") as model, TemporaryDirectory() as wd:
        fcntl.flock(model,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = Path(wd)/"reference.md"
        path.write_bytes(chat.article())
        files = [root/FILE,path,Path(__file__),PROTOCOL,*(root/k for k in table(pins) if k!=DRIVER)]

        def state():
            need(sorted(os.sched_getaffinity(0))==CPUS,"Unexpected CPU set")
            return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,files)]

        before = state()
        need(file_digest(model,"sha256").hexdigest()==GGUF,"Unexpected GGUF")
        for pair,case,arm in schedule(phase):
            row = dict(pair=pair,case=case,arm=arm,argv=command(m,case))
            doc["launches"].append(row)
            need(state()==before,"Files changed before launch")
            if pair:
                measure(root,m,row,path)
            else:
                diagnostic(local,root,m,row,path,False)
                inspect(row,m,phase)
            need(state()==before,"Files changed during launch")
            print(chat.summary_line(row),flush=True)
    snapshot(root,pins)
    doc["summary"] = analyze(doc,pins,proof,fallback)


def main():
    p = ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight","check","time","audit"):
        cli = sub.add_parser(action)
        cli.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cli.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            cli.add_argument("--server-sha",required=True)
            continue
        cli.add_argument("--out",type=Path,required=True)
        if action=="check":
            cli.add_argument("--avx2",action="store_true")
        else:
            for dep in ("--proof","--fallback"):
                cli.add_argument(dep,type=Path,required=action=="time")
    a = p.parse_args()
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as out:
                out.write(pins)
        else:
            need(a.pins.read_bytes()==pins,"Changed pins")
            preflight(root,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof,fallback = (path.read_bytes() if (path:=getattr(a,k,None)) else None for k in ("proof","fallback"))
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof,fallback)))
        return
    fail = a.out.with_suffix(".rejected.json")
    need(not any(os.path.lexists(k) for k in (fail,a.out)),"Need fresh outputs")
    phase = "avx2" if getattr(a,"avx2",False) else a.action
    doc = dict(phase=phase,config=config(phase,pins),launches=[],summary={})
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
