"""Check automatic Qwen3 chat against plain CPU chat, then time fresh commands."""
from argparse import ArgumentParser
from contextlib import chdir, redirect_stderr, redirect_stdout
import fcntl
from hashlib import file_digest, sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import select
import signal
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import monotonic_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
DOC = "results/desktop/experts.md"
ROOT = next(p for p in HERE.parents if (p/DOC).is_file())
SOURCE = ROOT/"results/desktop/batching/prefix-blocks/dense/partial/launch.sha256"
CSV_FILES = {
    "scripts/table_prompts.py":"dfedda06828c9ba935176f2daabe218f486c6719a17a34399d430cf55d666e18",
    "tests/test_table_prompts.py":"8ac33f115290eb33358933e221688c3e4912e1573456856b90606bb15ea3286f",
}
DOC_SHA = "dc0dbb544f319a96346de17318c5f4b04d0b20f0399b99ab430975d6e84be4b0"
MODEL = "qwen3-0.6b"
FILE = "models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf"
GGUF = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
BINARY,DRIVER = "build/linux/bin/llama-server","driver/chat.py"
WIDTH,STEPS = 151936,48
CPUS = {3:[0,2,4],4:[0,1,2,4]}
SHORT = "What is the capital of France? Reply with the city name only."
ARTICLE = ("According to the introduction, what percentages of cache misses do upload, mixed "
           "and compute assign to host computation? List only each mode and its percentage, in order.")
FOLLOW = "Which of those three modes assigns all cache misses to host computation? Give only the mode name."
ENV = dict(LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
ARMS = {"plain":["--plain-ops"],"auto":[],"tuned":["--tuned-ops"]}
ORDER = ("AB","BA","BA","AB")
HEX = r"[a-f0-9]{64}"
FA = "llmcpu tiled attention "
KV = "llmcpu paired KV "
MARKS = [FA+k+"AVX-512" for k in ("","K pack ","mask ")] + [KV+k+"AVX-512" for k in ("","prefetch ")]
OFF = ["Prompt attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
       "one to four batch workers and at least 64 queries in a batch.",
       "Paired attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
       "one to four workers and more than 2,048 visible keys."]
ON = ["Prompt attention used AVX-512, key transpose, uniform masks.","Paired attention used AVX-512, prefetch."]


def need(value,why):
    if not value:
        raise ValueError(why)


def encode(obj):
    return (json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n").encode()


def same(a,b,why):
    need(encode(a)==encode(b),why)


def digest(raw):
    return sha256(raw).hexdigest()


def ledger(entries):
    return "".join(h+"  "+k+"\n" for k,h in sorted(entries.items())).encode()


def table(raw):
    rows = {k:h for h,k in (s.split("  ",1) for s in raw.decode().splitlines())}
    need(ledger(rows)==raw and all(re.fullmatch(HEX,h) and str(Path(k))==k and
         not Path(k).is_absolute() and ".." not in Path(k).parts for k,h in rows.items()),"Malformed manifest")
    return rows


def article():
    data = (ROOT/DOC).read_bytes()
    need(digest(data)==DOC_SHA and data.count(b"\n## qwen4\n")==1,"Reference document")
    return data.split(b"\n## qwen4\n")[0]


def identity(pins):
    entries = table(pins)
    driver,server = entries.pop(DRIVER),entries.pop(BINARY)
    need(driver==digest(Path(__file__).read_bytes()),"Different driver")
    original = SOURCE.read_bytes()
    need(digest(original)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146","Parent inventory")
    names = {k for k in table(original) if not k.startswith(("build/","driver/"))}
    need(len(names)==352,"Historical source inventory")
    names.update(CSV_FILES)
    gaps = {"src/desktop/"+k for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")}
    need(ledger(CSV_FILES)==(SOURCE.parent.parent/"long/focus/after.sha256").read_bytes() and
         CSV_FILES.items()<=entries.items(),"Changed CSV command or tests")
    need(len(entries) in (354,357) and set(entries) in (names,names|gaps) and
         {"scripts/local.py","scripts/weight_cache.py","tests/test_desktop.py",
         "src/desktop/slot_proof.hpp","src/desktop/CMakeLists.txt"}<=entries.keys(),"Source inventory")
    return dict(driver_sha256=driver,server_sha256=server,pins_sha256=digest(pins),
                source_sha256=digest(ledger(entries)))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            data = (root/k).read_bytes()
            need(digest(data)==h,"Changed input "+k)
            if k==BINARY:
                need(b"llmcpu profile %lld weights=" not in data,"Instrumented server")
    return ids


def prepare(root,folder,server):
    parent,source,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(set(after)=={"scripts/local.py","tests/test_desktop.py"} and parent|after==source and
         parent.keys()==source.keys() and all(parent[k]!=h for k,h in after.items()),"Launcher delta")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(threads,pins,phase):
    need(phase in ("check","avx2","time") and type(threads) is int and threads in CPUS,"Unknown workload")
    return dict(**identity(pins),threads=threads,cpus=CPUS[threads],model=MODEL,model_sha256=GGUF,
                avx2=phase=="avx2",context=4096,steps=STEPS,weights="repack",env=ENV,width=WIDTH,
                document=DOC_SHA,slice_sha256=digest(article()),questions=[SHORT,ARTICLE,FOLLOW])


def schedule(phase):
    if phase=="time":
        for i,order in enumerate(ORDER):
            for case in (("short","article") if i%2==0 else ("article","short")):
                for arm in order:
                    yield i+1,case,"plain" if arm=="A" else "auto"
    else:
        for case in ("short","article","follow"):
            for arm in (ARMS if case=="article" else ("plain","auto")):
                yield 0,case,arm


def command(m,case,arm,path="ARTICLE"):
    args = ["scripts/local.py",MODEL]
    if case!="follow":
        args.append(SHORT if case=="short" else ARTICLE)
    if case!="short":
        args += ["--context-file",str(path)]
    return [*args,"--threads",str(m["threads"]),"--steps",str(STEPS),*ARMS[arm]]


def controls(m,case,arm):
    env = dict(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_GREEDY="1",LLMCPU_BATCH_MIN="2",
               LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0")
    if case!="follow":
        env.update(LLMCPU_INDEPENDENT="kv")
    if arm!="plain":
        env.update(LLMCPU_GROUPED_KV="0",LLMCPU_KV512="1",LLMCPU_KV512_PREFETCH="1",
                   LLMCPU_KV512_LONG="1",LLMCPU_FA512="1",LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")
    return env


def probes(m):
    extra = dict(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
    if m["avx2"]:
        extra.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return extra


def flags(m,case):
    n = m["threads"]
    cache = "--cache-prompt" if case=="follow" else "--no-cache-prompt --ctx-checkpoints 0 --cache-ram 0"
    return f"""--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 4096
        -t {n} -tb {n} --fit off --no-context-shift --reasoning off {cache} -ngl 0 --device none --no-warmup""".split()


def active(m,case,arm):
    return arm!="plain" and not m["avx2"] and case!="short"


def status(m,case,arm):
    if arm=="plain":
        return []
    return [MODEL+" "+s for s in (ON if active(m,case,arm) else OFF)]


def signals(lines):
    return [s for s in lines if s.startswith(MODEL+" ") and not s.startswith(MODEL+" ready ")]


def decisions(row,trace):
    # Validate actual graph boundaries as well as every output position. The final
    # prompt position predicts the first token, including on a cached follow-up.
    n,cache,count = (row[k] for k in ("prompt","cached","predicted"))
    need(all(type(i) is int for i in (n,cache,count)) and 0<n and 0<=cache and n+cache+STEPS<=4096
         and 1<count<=STEPS and row["text"].strip() and (row["finish"]=="stop" or
         row["finish"]=="length" and count==STEPS),"Answer or work counts")
    need(set(row)=={"prompt","cached","predicted","finish","text"},"Turn fields")
    scores,ids,pos = [],[],cache
    for i in range(count):
        while True:
            view = next(trace,"").split()
            need(len(view)==10 and view[:3]==["llmcpu","slots","view"],"Missing graph view")
            mode,width,slot,start,pp,out,total = map(int,view[3:])
            need(mode==slot==0 and 1<=width<=2048 and start==pos and pp==int(i==0) and
                 total==width*pp and (pp or width==1),"Graph shape or position")
            pos += width
            need(pos<=cache+n+i and out==int(pos==cache+n+i),"Unexpected graph output")
            if out:
                break
        score = next(trace,"").split()
        need(len(score)==8 and score[:-1]==f"llmcpu slots scores 0 {pos-1} {pp} {WIDTH}".split() and
             re.fullmatch(HEX,score[-1]),"Wrong score row")
        token = re.fullmatch("llmcpu delivered ([0-9]+)",next(trace,""))
        need(token and int(token[1])<WIDTH,"Wrong delivered ID")
        scores.append(score[-1])
        ids.append(int(token[1]))
    return dict(**row,fp32=count*WIDTH,ids_sha256=digest(encode(ids)),scores_sha256=digest(encode(scores)))


def inspect(rec,m,case,arm):
    need(set(rec)=={"pair","case","arm","argv","controls","flags","probes","turns","stdout","status","evidence"},
         "Unexpected diagnostic fields")
    same(rec["controls"],controls(m,case,arm),"Automatic selection")
    same(rec["flags"],flags(m,case),"Server configuration")
    same(rec["probes"],probes(m),"Diagnostic switches")
    same(rec["status"],status(m,case,arm),"Attention status")
    lines = rec["evidence"]
    need(not any("using device CUDA" in x or x.startswith(("llmcpu profile","llmcpu grouped KV","offloaded "))
                 for x in lines),"Different attention, profile or GPU")
    hits = sorted(x for x in lines if x.startswith((FA,KV)))
    need(hits==sorted(MARKS if active(m,case,arm) else []),"Unexpected attention dispatch")
    if m["avx2"]:
        need(not any("VNNI" in x or "AVX-512" in x for x in lines) and
             "llmcpu Q8_0 GEMV AVX2-FMA" in lines,"Missing AVX2 fallback")
    else:
        need("llmcpu Q8_0 GEMV AVX-512 VNNI" in lines,"Missing Q8_0 dispatch")
    trace = iter(s for s in lines if s.startswith(("llmcpu slots ","llmcpu delivered ")))
    turns = [decisions(row,trace) for row in rec["turns"]]
    need(next(trace,None) is None and len(turns)==1+(case=="follow") and turns[0]["cached"]==0,
         "Unexpected score, cache or turn count")
    need((turns[0]["prompt"]<64 if case=="short" else turns[0]["prompt"]>2048),"Wrong prompt length")
    text = [t["text"]+"\n" for t in turns]
    if case=="follow":
        need(turns[1]["cached"]>=2048 and turns[1]["prompt"]<256,"No long prefix hit on follow-up")
        want = "> "+text[0]+"> "+text[1]+"> "
    else:
        want = text[0]
    need(rec["stdout"]==want,"Changed console output")
    return dict(turns=turns,fp32=sum(t["fp32"] for t in turns))


def metric(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(plain=median(a)/1e6,auto=median(b)/1e6,ratios=ratios,paired=median(ratios),
                combined=sum(a)/sum(b),plain_first=median(ratios[::3]),auto_first=median(ratios[1:3]),
                wins=sum(x>1 for x in ratios))


def analyze(doc,pins,proof=None,fallback=None):
    phase,m = doc["phase"],doc["config"]
    same(m,config(m["threads"],pins,phase),"Configuration")
    timed = phase=="time"
    need(set(doc)=={"phase","config","launches","summary"}|({"proofs"} if timed else set()),"Record fields")
    if timed:
        need(proof and fallback,"Both proofs required for timing")
        gold,other = (validate(raw,pins) for raw in (proof,fallback))
        need(gold["phase"]=="check" and other["phase"]=="avx2" and gold["config"]==m and
             other["config"]==dict(m,avx2=True),"Missing dispatch control")
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Different proof inputs")
    else:
        need(proof is None and fallback is None,"Unexpected proof inputs")
    result,elapsed,end = {},{},0
    for row,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        same([row[k] for k in ("pair","case","arm","argv")],[pair,case,arm,command(m,case,arm)],"Launch order")
        if not timed:
            summary = inspect(row,m,case,arm)
            same(result.setdefault(case,summary),summary,"Different scores, IDs, text, stop or work")
            continue
        expected = gold["summary"][case]["turns"][0]
        need(set(row)=={"pair","case","arm","argv","stdout","stderr","exit","clock_ns"} and
             type(row["exit"]) is int and row["exit"]==0 and row["stdout"]==expected["text"]+"\n",
             "Timed output differs from diagnostic")
        lines = row["stderr"].splitlines()
        need(signals(lines)==status(m,case,arm) and any(s.startswith("From launch to visible text ")
             and s.endswith("s loading, repack)") for s in lines) and not any("llmcpu " in s or
             s.startswith(("LLMCPU_","Reused ")) for s in lines),"Wrong timing profile")
        limited = "Stopped at the output limit. Increase --steps for longer answers."
        need((limited in lines)==(expected["finish"]=="length"),"Changed stop condition")
        start,first,stop = row["clock_ns"]
        need(all(type(t) is int for t in (start,first,stop)) and end<start<first<=stop,"Clocks or order")
        end = stop
        elapsed.setdefault(case,{"plain":[],"auto":[]})[arm].append((first-start,stop-start))
    for case,pairs in elapsed.items():
        result[case] = {k:metric(*([x[i] for x in pairs[arm]] for arm in ("plain","auto")))
                        for i,k in enumerate(("first_ms","whole_ms"))}
    return result


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw,"Unexpected encoding or duplicate fields")
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Different summary")
    return doc


def summary_line(row):
    data = (str(round((row["clock_ns"][2]-row["clock_ns"][0])/1e6,3))+" ms" if row["pair"]
            else str(sum(t["predicted"] for t in row["turns"])*WIDTH)+" FP32")
    return f"{row['pair']} {row['case']} {row['arm']} {data} {digest(row['stdout'].encode())}"


def console(doc):
    return ("\n".join([*map(summary_line,doc["launches"]),"PASS "+digest(encode(doc))])+"\n").encode()


def clean():
    return dict(ENV,PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"))


class DryStop(Exception):
    pass


def diagnostic(local,root,m,row,path,dry):
    case,arm = row["case"],row["arm"]
    spawn,chat = sp.Popen,local.chat
    stdout,stderr = StringIO(),StringIO()
    stdin = StringIO("\n".join((ARTICLE,FOLLOW,"/quit",""))) if case=="follow" else StringIO()
    clients = []
    row.update(turns=[],probes=probes(m))

    def observe(args,**kw):
        need(args[:3]==[str(root/BINARY),"-m",str((root/FILE).resolve())],"Unexpected model or server")
        argv = args[3:]
        argv[argv.index("--port")+1] = "PORT"
        row["flags"] = argv
        same(argv,flags(m,case),"Server arguments "+repr(argv))
        env = kw["env"]
        selected = {k:v for k,v in env.items() if k.startswith(("LLMCPU_","LLAMA_ARG_","GGML_"))}
        row["controls"] = selected
        same(selected,controls(m,case,arm),"Profile selection "+arm+" "+case+" "+repr(selected))
        if dry:
            raise DryStop
        # The parser and launcher have finished. Only the diagnostic process
        # receives instrumentation and, for the fallback proof, ISA limits.
        env.update(row["probes"])
        return spawn(args,**kw)

    def capture(client,*args,**kw):
        need(client.weights=="repack" and client.batch["threads"]==m["threads"] and
             client.ubatch_size is None and kw.get("cache",True)==(case=="follow"),"Weight, worker or cache policy")
        clients.append(client)
        reply = chat(client,*args,**kw)
        t = reply["timings"]
        row["turns"].append(dict(text=reply["text"],finish=reply["finish"],prompt=t["prompt_n"],
                                 cached=t.get("cache_n",0),predicted=t["predicted_n"]))
        return reply

    with chdir(root),patch.dict(os.environ,clean(),clear=True),patch.object(sys,"stdin",stdin),\
            patch.object(sys,"argv",command(m,case,arm,path)),redirect_stderr(stderr),redirect_stdout(stdout),\
            patch.object(local,"chat",capture),patch.object(sp,"Popen",observe):
        try:
            local.main()
        except DryStop:
            need(dry,"Unexpected dry launch")
            return
    need(not dry and len(set(clients))==1,"Missing client or duplicate servers")
    row.update(stdout=stdout.getvalue(),status=signals(stderr.getvalue().splitlines()),evidence=clients[0].evidence)


def timed(root,m,row,path):
    args = [sys.executable,"-B",*command(m,row["case"],row["arm"],path)]
    env = clean()
    with TemporaryFile() as log:
        start = monotonic_ns()
        proc = sp.Popen(args,cwd=root,env=env,stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=log,
                        bufsize=0,start_new_session=True)
        try:
            need(select.select([proc.stdout],[],[],480)[0],"Timed out waiting for first answer byte")
            first = proc.stdout.read(1)
            seen = monotonic_ns()
            rest,_ = proc.communicate(timeout=120)
            stop = monotonic_ns()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        log.seek(0)
        row.update(exit=proc.returncode,clock_ns=[start,seen,stop],stdout=(first+rest).decode(),
                   stderr=log.read().decode())
    need(first and proc.returncode==0,"Failed command")


def launcher(root):
    sys.path.insert(0,str(root/"scripts"))
    import local
    need(local.ROOT==root and local.resolve_model(MODEL)==(root/FILE).resolve(),"Source export or model path")
    return local


def preflight(root,pins):
    local = launcher(root)
    with TemporaryDirectory() as wd:
        path = Path(wd)/"reference.md"
        path.write_bytes(article())
        for n in CPUS:
            for phase in ("check","avx2"):
                for _,case,arm in schedule(phase):
                    diagnostic(local,root,config(n,pins,phase),dict(case=case,arm=arm),path,True)


def live(root,pins,m,phase,doc,proof,fallback):
    snapshot(root,pins)
    if phase=="time":
        for kind,raw in (("check",proof),("avx2",fallback)):
            ref = validate(raw,pins)
            need(ref["phase"]==kind and ref["config"]["threads"]==m["threads"],"Wrong proof")
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    local = launcher(root)
    with (root/FILE).open("rb") as model, TemporaryDirectory() as wd:
        fcntl.flock(model,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ref = Path(wd)/"reference.md"
        ref.write_bytes(article())
        files = [root/FILE,ref,Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]

        def state():
            need(sorted(os.sched_getaffinity(0))==m["cpus"],"Unexpected CPU set")
            return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,files)]

        before = state()
        need(file_digest(model,"sha256").hexdigest()==GGUF,"Unexpected GGUF")
        for pair,case,arm in schedule(phase):
            row = dict(pair=pair,case=case,arm=arm,argv=command(m,case,arm))
            doc["launches"].append(row)
            need(state()==before,"Changed files before command")
            if pair:
                timed(root,m,row,ref)
            else:
                diagnostic(local,root,m,row,ref,False)
                summary = inspect(row,m,case,arm)
                same(doc["summary"].setdefault(case,summary),summary,"Different answers or scores")
            need(state()==before,"Changed files during command")
            print(summary_line(row),flush=True)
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
        if action!="audit":
            cli.add_argument("--threads",type=int,choices=CPUS,required=True)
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
    m = config(a.threads,pins,phase)
    doc = dict(phase=phase,config=m,launches=[],summary={})
    try:
        live(root,pins,m,phase,doc,proof,fallback)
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
