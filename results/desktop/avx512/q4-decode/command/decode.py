"""Check natural chat responses and compare complete launches of mapped Q4_K_M models."""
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
from tempfile import TemporaryFile
from time import monotonic_ns
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
FOUR = Path("results/desktop/avx512/q4-decode/four/gemv.py")
ROOT = next(p for p in HERE.parents if (p/FOUR).is_file())
DENSE = ROOT/"results/desktop/batching/prefix-blocks/dense"
CSV_FILES = {
    "scripts/table_prompts.py":"dfedda06828c9ba935176f2daabe218f486c6719a17a34399d430cf55d666e18",
    "tests/test_table_prompts.py":"8ac33f115290eb33358933e221688c3e4912e1573456856b90606bb15ea3286f",
}


def protocol():
    # Reuse the published model pins and the independent score and dispatch checks.
    raw = (ROOT/FOUR).read_bytes()
    if sha256(raw).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
        raise ValueError("Changed four-row protocol")
    mod = ModuleType("four_rows")
    mod.__file__ = str(ROOT/FOUR)
    exec(compile(raw,mod.__file__,"exec"),mod.__dict__)
    return mod


g = protocol()
encode,digest,ledger,table,need,same = g.encode,g.digest,g.ledger,g.table,g.need,g.same
MODELS,FILES,CPUS = g.MODELS,g.FILES,g.CPUS
BINARY,DRIVER = g.BINARY,"driver/decode.py"
WIDTH,STEPS = 151936,192
ENV = dict(LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
ARMS = {"plain":[],"tuned":["--tuned-ops"]}
ORDER = ("AB","BA","BA","AB")
QUESTIONS = {
    "cache":g.QUESTIONS["cache"]+" Answer in two sentences.",
    "brief":"Use at most 75 words. "+g.QUESTIONS["brief"],
}
FA = "llmcpu tiled attention "
ATTENTION = [FA+k+"AVX-512" for k in ("","K pack ","mask ")]
Q3_OPS = dict(LLMCPU_GROUPED_KV="0",LLMCPU_KV512="1",LLMCPU_KV512_PREFETCH="1",
              LLMCPU_FA512="1",LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")
LIMIT = "Stopped at the output limit. Increase --steps for longer answers."


def identity(pins):
    entries = table(pins)
    need({DRIVER,BINARY}<=entries.keys(),"Missing driver or server")
    driver,server = entries.pop(DRIVER),entries.pop(BINARY)
    need(driver==digest(Path(__file__).read_bytes()),"Different driver")
    old = (DENSE/"partial/launch.sha256").read_bytes()
    need(digest(old)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146","Parent inventory")
    names = {k for k in table(old) if not k.startswith(("build/","driver/"))}
    need(len(names)==352 and (DENSE/"long/focus/after.sha256").read_bytes()==ledger(CSV_FILES)
         and CSV_FILES.items()<=entries.items(),"Historical source and CSV inventory")
    names.update(CSV_FILES)
    names.update("src/desktop/"+n for n in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc"))
    need(len(names)==357 and set(entries) in (names,names|{"src/desktop/raw_ready.hpp"}),"Source inventory")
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
                need(b"llmcpu profile %lld weights=" not in data,"Profile server")
    return ids


def prepare(root,folder,server):
    parent,code,edits = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(set(edits)=={"scripts/local.py","tests/test_desktop.py"} and parent|edits==code and
         parent.keys()==code.keys() and all(parent[k]!=h for k,h in edits.items()),"Launcher delta")
    pins = ledger({**code,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(phase in ("check","avx2","time") and key in MODELS,"Unknown workload")
    filename,size,h = FILES[key]
    return dict(**identity(pins),key=key,model=MODELS[key],filename=filename,model_bytes=size,model_sha256=h,
                avx2=phase=="avx2",threads=3,cpus=CPUS,context=2048,steps=STEPS,weights="mapped",
                env=ENV,width=WIDTH,questions=QUESTIONS)


def schedule(phase):
    if phase=="time":
        for pair,order in enumerate(ORDER,1):
            for case in (("cache","brief") if pair%2 else ("brief","cache")):
                for arm in order:
                    yield pair,case,"plain" if arm=="A" else "tuned"
    else:
        for case in QUESTIONS:
            for arm in ARMS:
                yield 0,case,arm


def command(m,case,arm):
    return ["scripts/local.py",m["model"],QUESTIONS[case],"--weights","mapped","--threads","3",
            "--mask","0x15","--ctx","2048","--steps",str(STEPS),*ARMS[arm]]


def contract(m,arm):
    # Same one-shot pool as the four-row study. No diagnostic variables
    # are present at argument parsing, even in the restricted comparison.
    c = g.contract(dict(pairs=1,avx2=False),"x4" if arm=="tuned" else "plain")
    c["flags"] = c["flags"][:-len(g.EXTRA)]
    if arm=="tuned" and m["key"]=="q3":
        c["controls"].update(Q3_OPS)
    return c


def probes(m):
    extra = dict(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
    if m["avx2"]:
        extra.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return extra


def attention(m,case,arm):
    return m["key"]=="q3" and case=="brief" and arm=="tuned" and not m["avx2"]


def status(m,case,arm):
    if arm=="plain":
        return []
    lines = ["Four-row Q4_K decoding "+("was not observed." if m["avx2"] else "ran on AVX-512 VNNI.")]
    if m["key"]=="q3":
        lines.append("Prompt attention used AVX-512, key transpose, uniform masks." if attention(m,case,arm)
                     else "Prompt attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
                          "one to four batch workers and at least 64 queries in a batch.")
        lines.append("Four-query pairing stayed off. It needs AVX-512 VNNI, three workers, "
                     "32 query heads and 8 FP16 KV heads, a visible key at position 2,049 "
                     "and at most 4,096 cache positions including padding.")
    return [m["model"]+" "+s for s in lines]


def inspect(row,m,case,arm):
    need(set(row)=={"pair","case","arm","argv","controls","flags","probes","turns",
                    "stdout","status","evidence","affinity"},"Diagnostic fields")
    same({k:row[k] for k in ("controls","flags")},contract(m,arm),"Wrong launcher settings")
    same(row["probes"],probes(m),"Wrong diagnostic switches")
    same(row["affinity"],CPUS,"Wrong server processor set")
    same(row["status"],status(m,case,arm),"Preset status")
    lines = row["evidence"]
    need(type(lines) is list and not any("using device CUDA" in s or s.startswith(
         ("llmcpu profile","llmcpu grouped KV","llmcpu paired KV","offloaded ",
          "llmcpu Q4_K x4 row queue","llmcpu Q6_K dense strip","llmcpu Q4_K dense 16x8")) for s in lines),
         "Unexpected operator, profile or device")
    kernel = sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(g.TAGS))
    g.dispatch(m,"x4" if arm=="tuned" else "plain",kernel)
    same([s for s in kernel if s.startswith(FA)],sorted(ATTENTION) if attention(m,case,arm) else [],
         "Wrong tiled attention dispatch")
    turn, = row["turns"]
    n,k = turn["prompt"],turn["predicted"]
    need(set(turn)=={"prompt","cached","predicted","finish","text"} and
         type(n) is int and type(k) is int and 1<k<=STEPS and
         (128<=n<=512 if case=="brief" else 8<=n<128) and
         (m["key"]!="q3" or case!="cache" or n<64) and
         type(turn["cached"]) is int and turn["cached"]==0 and
         (turn["finish"]=="stop" or turn["finish"]=="length" and k==STEPS) and
         turn["text"].strip() and row["stdout"]==turn["text"]+"\n","Unexpected output or work")
    trace = [s for s in lines if s.startswith(g.TAGS)]
    scores = [s.split()[-1] for s in trace if s.startswith("llmcpu slots scores ")]
    ids = [int(s.split()[-1]) for s in trace if s.startswith("llmcpu delivered ")]
    need(len(ids)==k and all(0<=x<WIDTH for x in ids),"Missing token or wrong vocabulary")
    g.trace([dict(ids=range(n),tokens=ids)],WIDTH,trace)
    value = dict(turn,fp32=k*WIDTH,ids_sha256=digest(encode(ids)),scores_sha256=digest(encode(scores)))
    return dict(turns=[value],fp32=k*WIDTH)


def metric(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(plain=median(a)/1e6,tuned=median(b)/1e6,ratios=ratios,paired=median(ratios),
                combined=sum(a)/sum(b),plain_first=median(ratios[::3]),tuned_first=median(ratios[1:3]),
                wins=sum(x>1 for x in ratios))


def requirements(m,pins,proof,fallback):
    need(proof and fallback,"Both diagnostics required before timing")
    normal,limited = (validate(x,pins) for x in (proof,fallback))
    need(normal["phase"]=="check" and limited["phase"]=="avx2" and normal["config"]==m and
         limited["config"]==dict(m,avx2=True),"Wrong model or dispatch controls")
    return normal["summary"]


def analyze(doc,pins,proof=None,fallback=None):
    phase,m = doc["phase"],doc["config"]
    same(m,config(m["key"],pins,phase),"Run configuration")
    timed = phase=="time"
    need(set(doc)=={"phase","config","summary","launches"}|({"proofs"} if timed else set()),"Report fields")
    if timed:
        gold = requirements(m,pins,proof,fallback)
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Changed diagnostics")
    else:
        need(proof is None and fallback is None,"Unexpected proof input")
    result,elapsed,prior = {},{},0
    for row,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        same([row[k] for k in ("pair","case","arm","argv")],[pair,case,arm,command(m,case,arm)],"Command order")
        if not timed:
            turn = inspect(row,m,case,arm)
            same(result.setdefault(case,turn),turn,"Different score, token, output, stop or work")
            continue
        answer = gold[case]["turns"][0]
        need(set(row)=={"pair","case","arm","argv","stdout","stderr","exit","clock_ns"} and
             type(row["exit"]) is int and row["exit"]==0 and row["stdout"]==answer["text"]+"\n",
             "Different answer or bad exit code")
        lines = row["stderr"].splitlines()
        need(len(lines)>=2 and lines[0].startswith("First output ") and lines[0].endswith(" tokens/s")
             and not any("llmcpu " in s or s.startswith(("LLMCPU_","Reused ")) for s in lines),
             "Unexpected diagnostics in timed launch")
        at = 1+int(answer["finish"]=="length")
        need(len(lines)>at and (at==1 or lines[1]==LIMIT) and lines[at].startswith("From launch to visible text ")
             and lines[at].endswith("s loading, mapped)"),"Changed stop or layout")
        same(lines[at+1:],status(m,case,arm),"Timed operators")
        start,first,stop = row["clock_ns"]
        need(all(type(x) is int for x in (start,first,stop)) and prior<start<first<=stop,"Clock order")
        prior = stop
        elapsed.setdefault(case,{"plain":[],"tuned":[]})[arm].append((first-start,stop-start))
    for case,pairs in elapsed.items():
        result[case] = {k:metric(*([x[i] for x in pairs[arm]] for arm in ARMS))
                        for i,k in enumerate(("first_ms","whole_ms"))}
    return result


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw,"Noncanonical report")
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Different summary")
    return doc


def summary_line(row):
    data = (str(round((row["clock_ns"][2]-row["clock_ns"][0])/1e6,3))+" ms" if row["pair"]
            else str(row["turns"][0]["predicted"]*WIDTH)+" FP32")
    return f"{row['pair']} {row['case']} {row['arm']} {data} {digest(row['stdout'].encode())}"


def console(doc):
    lines = [*map(summary_line,doc["launches"]),"PASS "+digest(encode(doc))]
    return ("\n".join(lines)+"\n").encode()


def clean():
    return dict(ENV,PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"))


class DryStop(Exception):
    pass


def diagnostic(root,local,model,m,row,dry=False):
    # Intercept only the launch boundary. The server receives extra trace
    # switches after the CLI has decided on its normal CPU controls.
    case,arm = row["case"],row["arm"]
    original,chat = sp.Popen,local.chat
    stdout,stderr = StringIO(),StringIO()
    clients = []
    row.update(turns=[],probes=probes(m))

    def observe(args,**kw):
        need("flags" not in row and args[:3]==[str(root/BINARY),"-m",str(model)],"Wrong server or model")
        flags = args[3:]
        flags[flags.index("--port")+1] = "PORT"
        env = kw["env"]
        spec = dict(flags=flags,controls={k:v for k,v in env.items()
                    if k.startswith(("LLMCPU_","GGML_","LLAMA_")) and k!="LLAMA_API_KEY"})
        same(spec,contract(m,arm),"Different launcher settings "+repr(spec))
        if dry:
            raise DryStop
        row.update(spec)
        env.update(row["probes"])
        return original(args,**kw)

    def capture(client,messages,steps,**kw):
        need(not clients and not dry and client.binary==root/BINARY and
             os.path.samefile(root/BINARY,f"/proc/{client.pid}/exe") and
             client.weights=="mapped" and client.checkpoints_disabled and
             client.batch["threads"]==m["threads"] and client.ubatch_size is None,
             "Unexpected executable, layout or pool")
        same([messages,steps,kw],[[dict(role="user",content=QUESTIONS[case])],STEPS,
                                  dict(cache=False,answer_only=False,schema=None)],"Different chat request")
        clients.append(client)
        row["affinity"] = sorted(os.sched_getaffinity(client.pid))
        answer = chat(client,messages,steps,**kw)
        same(sorted(os.sched_getaffinity(client.pid)),CPUS,"Changed server CPU set")
        t = answer["timings"]
        need(not t.get("draft_n",0),"Unexpected proposals")
        row["turns"].append(dict(text=answer["text"],finish=answer["finish"],prompt=t["prompt_n"],
                                 cached=t.get("cache_n",0),predicted=t["predicted_n"]))
        return answer

    with chdir(root),patch.dict(os.environ,clean(),clear=True),patch.object(sys,"stdin",StringIO()),\
            patch.object(sys,"argv",command(m,case,arm)),redirect_stderr(stderr),redirect_stdout(stdout),\
            patch.object(local,"chat",capture),patch.object(sp,"Popen",observe):
        try:
            local.main()
        except DryStop:
            need(dry,"Unexpected dry launch")
            return
    need(not dry and len(clients)==1,"Missing or duplicate server")
    lines = stderr.getvalue().splitlines()
    row.update(stdout=stdout.getvalue(),status=[s for s in lines if s.startswith(m["model"]+" ")],
               evidence=clients[0].evidence)


def timed(root,row):
    args = [sys.executable,"-B",*row["argv"]]
    env = clean()
    with TemporaryFile() as log:
        start = monotonic_ns()
        child = sp.Popen(args,cwd=root,env=env,stdin=sp.DEVNULL,stdout=sp.PIPE,stderr=log,
                         bufsize=0,start_new_session=True)
        try:
            need(select.select([child.stdout],[],[],420)[0],"No stdout byte before deadline")
            first = child.stdout.read(1)
            seen = monotonic_ns()
            rest,_ = child.communicate(timeout=240)
            stop = monotonic_ns()
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        log.seek(0)
        row.update(exit=child.returncode,clock_ns=[start,seen,stop],stdout=(first+rest).decode(),
                   stderr=log.read().decode())
    need(first and child.returncode==0,"Failed command")


def resolve(local,root,m):
    model = local.resolve_model(m["model"])
    need(model==(root/"models"/m["model"]/m["filename"]).resolve() and model.name==m["filename"]
         and model.stat().st_size==m["model_bytes"],"Wrong model")
    return model


def preflight(root,pins):
    local = g.operators(root)
    for key in MODELS:
        m = config(key,pins,"check")
        model = resolve(local,root,m)
        for _,case,arm in schedule("check"):
            diagnostic(root,local,model,m,dict(case=case,arm=arm),dry=True)


def live(root,pins,doc,proof,fallback):
    snapshot(root,pins)
    phase,m = doc["phase"],doc["config"]
    if phase=="time":
        gold = requirements(m,pins,proof,fallback)
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    local = g.operators(root)
    model = resolve(local,root,m)
    paths = [model,ROOT/FOUR,Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    before = state()
    with model.open("rb") as gguf:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(gguf.fileno()),model.stat()) and
             file_digest(gguf,"sha256").hexdigest()==m["model_sha256"],"Changed GGUF")
        for pair,case,arm in schedule(phase):
            row = dict(pair=pair,case=case,arm=arm,argv=command(m,case,arm))
            doc["launches"].append(row)
            need(state()==before,"Changed inputs before launch")
            if pair:
                timed(root,row)
                need(row["stdout"]==gold[case]["turns"][0]["text"]+"\n","Different answer")
            else:
                diagnostic(root,local,model,m,row)
                turn = inspect(row,m,case,arm)
                same(doc["summary"].setdefault(case,turn),turn,"Different answers or scores")
            need(state()==before,"Changed inputs during launch")
            print(summary_line(row),flush=True)
    snapshot(root,pins)
    doc["summary"] = analyze(doc,pins,proof,fallback)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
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
            cli.add_argument("--model",choices=MODELS,required=True)
        if action=="check":
            cli.add_argument("--avx2",action="store_true")
        else:
            for dep in ("--proof","--fallback"):
                cli.add_argument(dep,type=Path,required=action=="time")
    a = parser.parse_args()
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as out:
                out.write(pins)
        else:
            need(pins==a.pins.read_bytes(),"Changed pins")
            preflight(root,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof,fallback = (path.read_bytes() if (path:=getattr(a,k,None)) else None for k in ("proof","fallback"))
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof,fallback)))
        return
    fail = a.out.with_suffix(".rejected.json")
    need(a.out.suffix==".json" and not any(os.path.lexists(k) for k in (fail,a.out)),"Need fresh outputs")
    phase = "avx2" if getattr(a,"avx2",False) else a.action
    doc = dict(phase=phase,config=config(a.model,pins,phase),launches=[],summary={})
    try:
        live(root,pins,doc,proof,fallback)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        with fail.open("xb") as out:
            out.write(encode(doc))
        raise
    with a.out.open("xb") as out:
        out.write(raw)
    print("PASS",digest(raw))


if __name__=="__main__":
    main()
