"""Check and time whole Qwen2.5 JSONL commands with one, two or four CPU slots."""
from argparse import ArgumentParser
from collections import deque
from contextlib import chdir, contextmanager
from hashlib import file_digest, sha256
from io import StringIO
from itertools import combinations
from pathlib import Path
from statistics import median
from tempfile import TemporaryFile
from threading import local as thread_local
from time import monotonic_ns
from types import ModuleType
from unittest.mock import patch
import fcntl
import json
import os
import re
import select
import signal
import subprocess as sp
import sys

HERE = Path(__file__).resolve()
CASE_FILE = HERE.with_name("cases.py")
HELPER = Path("results/desktop/avx2/q4-shared/two/pairs.py")
ROOT = next(p for p in HERE.parents if (p/HELPER).is_file())
PARENT = "3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"
SOURCE = "d7c4622e54ac7cf00b8f532de60a0d158c57691c5173f7923c6b36adcac151fa"
BEFORE = {
    "scripts/batch_prompts.py":"4f02dbcfd1435be197ef36ab4710c421ad7dd45220237e2398ac7a49ae50639a",
    "scripts/local.py":"d761a061dff4ebc141c0f124a0a4dc4aaaae478c41b7f7d693af6aa915699fe7",
    "tests/test_batch_prompts.py":"86855fc3b71cb899a09ca372a9fd7b0fb0f634e89f5ed9c65bdb2d389b8ba070",
}


def helper(path,h):
    body = path.read_bytes()
    if sha256(body).hexdigest()!=h:
        raise ValueError("Different study helper "+path.name)
    mod = ModuleType("queue_"+path.stem)
    mod.__file__ = str(path)
    exec(compile(body,str(path),"exec"),mod.__dict__)
    return mod


q = helper(ROOT/HELPER,"046de5afb00dbb78477e370e2af32dbb8e4f6f30ba7f678b7fdf1594ae3be07c")
g = q.g
need,eq,same,digest,encode,table,ledger = q.need,q.eq,q.eq,q.digest,q.encode,q.table,q.ledger
CASES_SHA = "d7d14cb7269f1b208ea6e37db7c50b7679743b5e3344d1c63f69daca8b3f9f05"
cases = helper(CASE_FILE,CASES_SHA)
CASES = cases.CASES
TASKS = {k:cases.tasks(k) for k in CASES}
REFERENCE = {k:cases.reference(k) for k in CASES}
PAYLOAD = {k:cases.payload(k) for k in CASES}
DRIVER,CASE_DRIVER = "driver/serve.py","driver/cases.py"
BINARY,CPUS,WIDTH = q.BINARY,q.CPUS,q.WIDTH
MODEL,FILE,SIZE,GGUF = q.MODEL,q.FILE,q.SIZE,q.GGUF
CHECKS = ("check","avx2","vl")
TIMED = dict(time="check",a2time="avx2",vltime="vl")
PHASES = (*CHECKS,*TIMED)
ARMS = ("solo","two","plain","tuned")
ORDER = tuple(tuple(ARMS["ABCD".index(key)] for key in word)
              for word in ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC"))
MIN_FOUR = 48
FOUR = "llmcpu Q4_K four split AVX-512 VNNI"
ISA = dict(check="AVX-512 VNNI",avx2="AVX2",vl="AVX-VNNI")
MARKERS = dict(check="llmcpu Q4_K two split AVX-512 VNNI",avx2=q.MARKERS["check"],vl=q.MARKERS["vl"])
EXTRA = ["--metrics","--no-log-prefix","--no-log-timestamps"]
PROBES = dict(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
EOG = (151643,151645)


def identity(pins):
    files = table(pins)
    need({DRIVER,CASE_DRIVER,BINARY,*BEFORE}<=files.keys(),"Incomplete launch inputs")
    driver,workload,server = (files.pop(k) for k in (DRIVER,CASE_DRIVER,BINARY))
    need(driver==digest(HERE.read_bytes()) and workload==CASES_SHA==digest(CASE_FILE.read_bytes()) and
         len(files)==360 and digest(ledger(files))==SOURCE and digest(ledger(files|BEFORE))==PARENT and
         all(files[k]!=v for k,v in BEFORE.items()),"Wrong driver, workload, parent or candidate")
    return dict(pins_sha256=digest(pins),server_sha256=server,driver_sha256=driver,
                cases_sha256=workload,source_sha256=SOURCE)


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for k,h in table(pins).items():
        if k not in (DRIVER,CASE_DRIVER):
            need(digest((root/k).read_bytes())==h,"Changed deployment "+k)
    return ids


def prepare(root,folder,server):
    parent,source,delta = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(parent))==PARENT and delta.keys()==BEFORE.keys() and parent|delta==source,"Expected three edits")
    pins = ledger(source|{BINARY:server,DRIVER:digest(HERE.read_bytes()),CASE_DRIVER:CASES_SHA})
    snapshot(root,pins)
    return pins


def config(phase,pins):
    need(phase in PHASES,"Unknown phase")
    return dict(build=identity(pins),phase=phase,isa=ISA[TIMED.get(phase,phase)],model=MODEL,filename=FILE,
                model_sha256=GGUF,model_bytes=SIZE,threads=3,mask="0x15",cpus=CPUS,context=256,
                weights="mapped",width=WIDTH,stdin_sha256={k:digest(PAYLOAD[k]) for k in CASES},
                min_four=MIN_FOUR,rounds=len(ORDER) if phase in TIMED else 0)


def schedule(phase):
    if phase in TIMED:
        for pair,order in enumerate(ORDER,1):
            for case in (CASES if pair%2 else CASES[::-1]):
                for arm in order:
                    yield pair,case,arm
    else:
        for case in CASES:
            for arm in ARMS:
                yield 0,case,arm


def slots(arm):
    return dict(solo=1,two=2,plain=4,tuned=4)[arm]


def command(arm):
    return ["scripts/batch_prompts.py",MODEL,"--slots",str(slots(arm)),"--ctx","256",
            "--weights","mapped","--threads","3","--mask","0x15","--steps","64"]+(
            ["--tuned-ops"] if arm in ("two","tuned") else [])


def controls(phase):
    return q.restrict(dict(check="wide",avx2="check",vl="vl")[TIMED.get(phase,phase)])


def status(phase,arm,observed=True):
    if arm not in ("two","tuned"):
        return ""
    label = "Two-input" if arm=="two" else "Grouped"
    result = "ran on "+ISA[TIMED.get(phase,phase)] if observed else "was not observed"
    return f"{MODEL} {label} Q4_K {result}.\n"


def checked_status(e,phase):
    arm = e["arm"]
    if arm=="tuned" and e["case"]=="mixed" and e["stderr"]==status(phase,arm,False):
        return False
    eq(e["stderr"],status(phase,arm),"Wrong command status "+repr(e["stderr"]))
    return arm in ("two","tuned")


def contract(phase,arm):
    count = slots(arm)
    flags = (f"--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel {count} -c {256*count} "
             f"-t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
             f"--ubatch-size 256 --batch-size {256*count} --cont-batching --no-kv-unified --threads-http {2*count} "
             "--slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 "
             "--cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup").split()
    settings = g.contract(dict(avx2=False,pairs=1),"plain")["controls"]|controls(phase)
    mode = {} if count==1 else dict(llmcpu_slot_policy="exact")
    if count>1:
        settings.update(LLMCPU_SLOT_DENSE=MODEL,LLMCPU_SLOT_POLICY="exact")
    if arm in ("two","tuned"):
        settings.update(LLMCPU_Q4_TWO="split",LLMCPU_Q4_RAW_BATCH="1")
    if arm=="tuned":
        settings["LLMCPU_Q4_FOUR"] = "1"
    initial = [dict(id=i,n_ctx=256,is_processing=False,speculative=False,**mode) for i in range(count)]
    return dict(flags=flags,controls=settings,extra=EXTRA,probes=PROBES,slots=initial,affinity=CPUS)


def trace(e):
    """Associate every score and delivery with the next position in its slot."""
    solo = e["arm"]=="solo"
    pending = [deque() for _ in range(slots(e["arm"]))]
    scores = [[] for _ in e["rows"]]
    for i,row in enumerate(e["rows"]):
        pending[row["slot"]].extend((i,j) for j in range(len(row["tokens"])))
    need(type(e["trace"]) is list and all(type(v) is str for v in e["trace"]),"Trace records")
    events = deque(e["trace"])

    def take():
        need(events,"Missing trace event")
        return events.popleft()

    widths = [0]*4
    while events:
        match = re.fullmatch(r"llmcpu slots view ([02]) (\d+) ([0-3]) (\d+) ([01]) ([1-4]) (\d+)",take())
        need(match,"Expected slot graph")
        policy,n,slot,start,prompt,count,pp = map(int,match.groups())
        need(policy==(0 if solo else 2) and slot+count<=len(pending) and pp==n*prompt,"Wrong graph policy or range")
        if count>1:
            need(not prompt and take()==f"llmcpu slots order {count} 3","Missing ordered projection")
        if not prompt:
            widths[count-1] += 1
        delivered = []
        for owner in range(slot,slot+count):
            need(pending[owner],"Unassigned output")
            i,j = pending[owner].popleft()
            row = e["rows"][i]
            size = len(row["ids"])
            pos = size-1+j
            need(prompt==int(j==0) and n==(size if prompt else count) and pos<256 and
                 (owner!=slot or start==(0 if prompt else pos)),"Prompt or output position")
            prefix = f"llmcpu slots scores {owner} {pos} {prompt} {WIDTH} "
            line = take()
            need(line.startswith(prefix) and re.fullmatch("[a-f0-9]{64}",line[len(prefix):]),"Score owner or digest")
            scores[i].append(line[len(prefix):])
            delivered.append(f"llmcpu delivered {row['tokens'][j]}")
        eq([take() for _ in delivered],delivered,"Wrong delivered ID")
    need(not any(pending),"Missing decisions")
    return scores,widths


def dispatch(e,phase,widths):
    arm,kernels = e["arm"],e["kernels"]
    need(type(kernels) is list and kernels==sorted(kernels) and
         all(type(s) is str and s.startswith("llmcpu ") and s.isascii() and s.isprintable() and
             not s.startswith((*g.TAGS,"llmcpu prefix ","llmcpu profile ","llmcpu Q4_K GEMV ",
                 "llmcpu Q4_K dense x4 ","llmcpu verified batch ")) for s in kernels),"Kernel record")
    isa = ISA[phase]
    need("llmcpu greedy AVX2" in kernels and
         any(s.startswith("llmcpu Q4_K tiled "+isa+" ") for s in kernels),"Prompt or sampler dispatch")
    if phase=="avx2":
        need(not any("AVX-512" in s or "VNNI" in s for s in kernels),"Wide AVX2 dispatch")
    if phase=="vl":
        need(not any("AVX-512" in s and s!="llmcpu VNNI encoding AVX-512VL" for s in kernels),
             "Unexpected full-width dispatch")
    grouped = any(widths[1:])
    need(kernels.count("llmcpu independent rows 3")==int(grouped),"Independent queue dispatch")
    # A prompt can also use a row product. A marker proves a kernel ran
    # somewhere in the process. Graph widths separately establish overlap.
    direct = "llmcpu Q4_K raw GEMV "+isa
    rows512 = "llmcpu Q4_K rows AVX-512 VNNI"
    if arm=="solo" or arm=="plain" and phase!="check":
        need(direct in kernels,"Missing baseline decoder")
    if arm=="plain" and phase=="check" and grouped:
        need(rows512 in kernels,"Missing grouped baseline")
    marks = [s for s in kernels if s.startswith(("llmcpu Q4_K two ","llmcpu Q4_K four ","llmcpu Q4_K raw rows "))]
    expected = []
    if arm=="two":
        expected.append(MARKERS[phase])
    if arm=="tuned":
        if phase=="check":
            if widths[3] or FOUR in marks:
                expected.append(FOUR)
            if widths[1] or MARKERS[phase] in marks:
                expected.append(MARKERS[phase])
        elif grouped or marks:
            expected.append(MARKERS[phase])
    eq(marks,sorted(expected),"Wrong grouped kernel")
    need(checked_status(e,phase)==(grouped and bool(marks)),"CLI report differs from server dispatch")
    return len(marks)


def outputs(e):
    result = [json.loads(line) for line in e["stdout"].splitlines()]
    need("".join(json.dumps(r,allow_nan=False)+"\n" for r in result)==e["stdout"],"Changed JSONL encoding")
    case = e["case"]
    tasks,reference = TASKS[case],REFERENCE[case]
    for answer,task,ref in zip(result,tasks,reference,strict=True):
        eq(list(answer),["id","response","stop","prompt_tokens","generated_tokens"],"CLI response fields")
        eq([answer["id"],answer["prompt_tokens"]],[task["id"],ref["prompt_n"]],"Task order or prompt length")
        n = answer["generated_tokens"]
        need(type(n) is int and 1<=n<=task["steps"] and answer["stop"] in ("eos","limit") and
             (answer["stop"]=="eos" or n==task["steps"]),"Output length or stop")
        need(type(answer["response"]) is str and answer["response"].strip(),"Empty answer")
    return result


def inspect(e,phase,reference):
    arm,case = e["arm"],e["case"]
    launch = dict(e["launch"])
    code = launch.pop("exit_status")
    need(type(code) is int and code in (0,-15),"CPU server failed")
    eq(launch,contract(phase,arm),"CPU flags, controls or slots")
    rows = e["rows"]
    tasks = TASKS[case]
    results = outputs(e)
    need(type(rows) is list and len(rows)==len(tasks),"Request count")
    for i,(r,task,result) in enumerate(zip(rows,tasks,results,strict=True),1):
        need(set(r)=={"line","slot","ids","tokens","answer"} and type(r["line"]) is int and r["line"]==i
             and type(r["slot"]) is int and 0<=r["slot"]<slots(arm) and
             (i>slots(arm) or r["slot"]==i-1),"Line or slot ownership")
        eq(r["answer"],result,"CLI output versus HTTP result")
        ids,tokens = r["ids"],r["tokens"]
        need(all(type(s) is list and s and all(type(t) is int and 0<=t<WIDTH for t in s) for s in (ids,tokens))
             and len(ids)==result["prompt_tokens"] and len(tokens)==result["generated_tokens"]
             and len(ids)+task["steps"]+2<=256 and not any(t in EOG for t in tokens[:-1]) and
             (tokens[-1] in EOG)==(result["stop"]=="eos"),"Incomplete or invalid token stream")
    scores,widths = trace(e)
    markers = dispatch(e,phase,widths)
    prompts = sum(len(r["ids"]) for r in rows)
    count = sum(map(len,scores))
    calls = len(rows)+sum(widths)
    eq(e["metrics"],dict(prompt_tokens_total=prompts,prompt_tokens_cached_total=0,tokens_predicted_total=count,
                         n_decode_total=calls,spec_decode_num_draft_tokens_total=0),"Graph or cache counters")
    need(count==len(rows)+sum(i*n for i,n in enumerate(widths,1)),"Unaccounted predictions")
    if arm=="two":
        need(widths[1]>0,"Missing two-input work")
    elif arm in ("plain","tuned") and case=="balanced":
        need(widths[3]>=MIN_FOUR,"Too few four-input calls")
    evidence = [e["stdout"],[[r["ids"],r["tokens"]] for r in rows],scores]
    eq(reference.setdefault(case,evidence),evidence,"Different IDs, answers or FP32 scores from solo")
    return dict(requests=len(rows),prompts=prompts,outputs=count,fp32=WIDTH*count,
                eos=sum(r["stop"]=="eos" for r in results)),markers,widths,calls


def prerequisites(pins,phase,proof,fallback,vl):
    need(proof and fallback and vl,"All three diagnostics are required")
    refs = [validate(raw,pins) for raw in (proof,fallback,vl)]
    eq([r["phase"] for r in refs],list(CHECKS),"Wrong diagnostic order")
    return {e["case"]:e["stdout"] for e in refs[CHECKS.index(TIMED[phase])]["launches"] if e["arm"]=="solo"}


def stats(samples):
    def compare(a,b):
        xs,ys = samples[a],samples[b]
        ratios = [x/y for x,y in zip(xs,ys,strict=True)]
        def split(first):
            part = [r for r,order in zip(ratios,ORDER,strict=True) if (order.index(a)<order.index(b))==first]
            need(len(part)==4,"Relative order imbalance")
            return median(part)
        return dict(ratios=ratios,paired=median(ratios),overall=sum(xs)/sum(ys),
                    wins=sum(x>y for x,y in zip(xs,ys)),left_first=split(True),right_first=split(False))
    return dict(medians={a:median(x) for a,x in samples.items()},
                comparisons={a+"/"+b:compare(a,b) for a,b in combinations(ARMS,2)})


def summary(doc,gold=None):
    phase = doc["phase"]
    timed = phase in TIMED
    need(timed==bool(gold) and type(doc["launches"]) is list,"Prerequisites or launch list")
    output,reference,records,end = {},{},{},0
    observed = {k:dict(two=0,tuned=0) for k in CASES}
    fields = set("pair case arm argv env stdout stderr exit".split())
    fields.update(["clock_ns"] if timed else ["launch","rows","trace","kernels","metrics"])
    for e,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        need(set(e)==fields and type(e["exit"]) is int and e["exit"]==0,"Command fields or exit")
        eq([e[k] for k in ("pair","case","arm","argv","env")],
           [pair,case,arm,command(arm),controls(phase)],"Command or order")
        if checked_status(e,phase):
            observed[case][arm] += 1
        if timed:
            need(e["stdout"]==gold[case],"Timed stdout differs from the diagnostic")
            clock = e["clock_ns"]
            need(type(clock) is list and len(clock)==len(TASKS[case])+2 and
                 all(type(t) is int for t in clock) and end<clock[0]<clock[1] and
                 all(a<=b for a,b in zip(clock,clock[1:])) and clock[-2]<clock[-1],"Command timestamps")
            records[pair,case,arm] = {k:(clock[i]-clock[0])/1e6 for k,i in
                                     (("first_ms",1),("last_ms",-2),("whole_ms",-1))}
            end = clock[-1]
        else:
            counts,marks,widths,calls = inspect(e,phase,reference)
            values = output.setdefault(case,dict(**counts,markers={},widths={},calls={}))
            values["markers"][arm] = marks
            values["widths"][arm] = widths
            values["calls"][arm] = calls
    if timed:
        for case in CASES:
            output[case] = {k:stats({a:[records[i,case,a][k] for i in range(1,len(ORDER)+1)] for a in ARMS})
                            for k in ("first_ms","last_ms","whole_ms")}
            output[case]["observed"] = observed[case]
    return output


def validate(raw,pins,proof=None,fallback=None,vl=None):
    doc = json.loads(raw)
    phase = doc["phase"]
    need(encode(doc)==raw and set(doc)==set("phase config proof_sha256 fallback_sha256 vl_sha256 launches summary".split()),
         "Report fields or encoding")
    eq(doc["config"],config(phase,pins),"Trial configuration")
    refs = (proof,fallback,vl)
    timed = phase in TIMED
    need(all((r is not None)==timed for r in refs),"Unexpected diagnostic arguments")
    eq([doc[k+"_sha256"] for k in ("proof","fallback","vl")],[digest(x) if x else None for x in refs],"Proof links")
    eq(doc["summary"],summary(doc,prerequisites(pins,phase,*refs) if timed else None),"Summary")
    return doc


def line(e):
    if e["pair"]:
        value = f"{(e['clock_ns'][-1]-e['clock_ns'][0])/1e6:.3f} ms"
    else:
        value = f"{e['metrics']['n_decode_total']} graphs"
    return f"{e['pair']} {e['case']} {e['arm']} {value} {digest(e['stdout'].encode())}"


def console(doc):
    return ("\n".join([line(e) for e in doc["launches"]]+[f"PASS {doc['phase']} {digest(encode(doc))}"])+"\n").encode()


def launcher(root):
    local = g.operators(root)
    import batch_prompts as app
    need(Path(app.__file__).resolve()==root/"scripts/batch_prompts.py" and app.local is local and local.ROOT==root,
         "Wrong queue launcher")
    return app


class DryStop(BaseException):
    pass


def observe(app,root,model,phase,case,arm,dry=False):
    """Use the real parser, queue and HTTP code. Observe diagnostics only."""
    local = app.local
    spawn,running,complete,http = sp.Popen,local.running,app.complete,local.Client.json
    expected = contract(phase,arm)
    tasks = TASKS[case]
    rows = [None]*len(tasks)
    current = thread_local()
    launch,processes,info = {},[],{}

    def start(cmd,*args,**kw):
        need(not processes and cmd[:3]==[str(root/BINARY),"-m",str(model)],"Wrong binary or model")
        flags = cmd[3:]
        port = flags.index("--port")+1
        need(flags[port].isdecimal() and 0<int(flags[port])<65536,"Wrong loopback port")
        flags[port] = "PORT"
        env = kw["env"]
        actual = {k:v for k,v in env.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_")) and k!="LLAMA_API_KEY"}
        eq(flags,expected["flags"],"Queue server arguments "+repr(flags))
        eq(actual,expected["controls"],"Queue server environment "+repr(actual))
        if dry:
            raise DryStop
        # The independent launcher strips external test settings. Verify
        # the clean invocation before enabling only the diagnostic probes.
        launch.update(flags=flags,controls=actual,extra=EXTRA,probes=PROBES)
        env.update(PROBES)
        proc = spawn(cmd+EXTRA,*args,**kw)
        processes.append(proc)
        return proc

    @contextmanager
    def session(*args,**kwargs):
        with running(*args,**kwargs) as client:
            proc, = processes
            need(client.pid==proc.pid and client.binary==root/BINARY and
                 client.binary.samefile(f"/proc/{proc.pid}/exe") and client.weights=="mapped" and
                 client.ubatch_size==256 and client.checkpoints_disabled,"Unexpected runtime")
            launch["affinity"] = sorted(os.sched_getaffinity(proc.pid))
            eq(g.counters(client),q.metrics(0,0),"Server already used")
            yield client
            need(sorted(os.sched_getaffinity(proc.pid))==CPUS,"CPU assignment changed")
            info["metrics"] = g.counters(client)
        launch["exit_status"] = proc.returncode
        lines = client.evidence
        need(not any("using device CUDA" in s or "offloaded " in s or "CPU_REPACK" in s for s in lines),
             "GPU or repack active")
        info["trace"] = [s for s in lines if s.startswith(g.TAGS)]
        info["kernels"] = sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(g.TAGS))

    def request(client,route,data=None):
        if route=="/props":
            props = http(client,route)
            need(props["endpoint_metrics"] and model.samefile(props["model_path"]),"Different model or metrics")
            return props
        if route=="/slots":
            slots = http(client,route)
            fields = expected["slots"][0]
            launch["slots"] = [{k:v for k,v in s.items() if k in fields or k.startswith("llmcpu_")}
                               for s in sorted(slots,key=lambda s:s["id"])]
            eq(launch,expected,"Slots, affinity or launch")
            return slots
        task = current.task
        if route=="/apply-template":
            eq(data,dict(messages=[dict(role="user",content=task["prompt"])],reasoning_effort="none"),"Chat prompt")
            response = http(client,route,data)
            current.rendered = response["prompt"]
            return response
        if route=="/tokenize":
            eq(data,dict(content=current.rendered,add_special=True,parse_special=True),"Tokenizer controls")
            response = http(client,route,data)
            current.record["ids"] = response["tokens"]
            return response
        need(route=="/completion","Unexpected HTTP route")
        r = current.record
        eq(data,dict(id_slot=r["slot"],prompt=r["ids"],n_predict=task["steps"],seed=1,
                     temperature=0,cache_prompt=False,ignore_eos=False),"Generation controls")
        # Request the emitted IDs in the same response. The unmodified
        # command consumes the text, stop condition and counters as usual.
        response = http(client,route,data|dict(return_tokens=True))
        r["tokens"] = response["tokens"]
        return response

    def turn(client,item,slot,ctx,raw):
        i = item.line-1
        need(ctx==256 and not raw and 0<=i<len(tasks) and rows[i] is None,"Unexpected queue assignment")
        current.task = tasks[i]
        eq(dict(id=item.key,prompt=item.prompt,steps=item.steps),tasks[i],"Changed queue item")
        current.record = dict(line=i+1,slot=slot)
        current.rendered = None
        answer = complete(client,item,slot,ctx,raw)
        rows[i] = current.record|dict(answer=answer)
        return answer

    with (patch.object(sys,"argv",command(arm)),patch.object(sp,"Popen",start),patch.object(local,"running",session),
          patch.object(app,"complete",turn),patch.object(local.Client,"json",request)):
        try:
            app.main()
        except DryStop:
            need(dry,"Unexpected dry launch")
            return
    need(not dry and all(rows),"Missing diagnostic rows")
    return info|dict(launch=launch,rows=rows)


def preflight(root,pins):
    identity(pins)
    app = launcher(root)
    model = root/"models"/FILE
    need(app.local.MODEL_FILES[MODEL]==FILE,"Wrong alias")
    for phase in CHECKS:
        for arm in ARMS:
            with (chdir(root),patch.dict(os.environ,environment(phase),clear=True),
                  patch.object(app.local,"resolve_model",return_value=model),
                  patch.object(sys,"stdin",StringIO(PAYLOAD["balanced"].decode()))):
                observe(app,root,model,phase,"balanced",arm,True)


def environment(phase):
    return dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR=os.environ.get("TMPDIR","/dev/shm"),
                PYTHONDONTWRITEBYTECODE="1",**controls(phase))


def probe(fd):
    # A separate interpreter enters the staged command. Its stdin, stdout
    # and stderr belong entirely to that command. Evidence uses a private FD.
    root = Path.cwd().resolve()
    with os.fdopen(fd,"r+b") as f:
        entry = json.loads(f.read())
        phase,case,arm = (entry[k] for k in ("phase","case","arm"))
        need(phase in CHECKS and case in CASES and arm in ARMS,"Invalid diagnostic")
        snapshot(root,entry["pins"].encode())
        result = observe(launcher(root),root,Path(entry["model"]),phase,case,arm)
        f.seek(0)
        f.write(encode(result))
        f.truncate()


def execute(root,pins,model,phase,e):
    timed = phase in TIMED
    with TemporaryFile() as source,TemporaryFile() as err,TemporaryFile() as evidence:
        source.write(PAYLOAD[e["case"]])
        source.seek(0)
        if timed:
            argv = [sys.executable,"-BS",*e["argv"]]
            fds = ()
        else:
            evidence.write(encode(dict(pins=pins.decode(),model=str(model),phase=phase,case=e["case"],arm=e["arm"])))
            evidence.seek(0)
            fds = (evidence.fileno(),)
            argv = [sys.executable,"-BS",str(HERE),"_probe",str(fds[0])]
        env = environment(phase)
        stdout = bytearray()
        clocks = [monotonic_ns()] if timed else []
        child = sp.Popen(argv,cwd=root,stdin=source,stdout=sp.PIPE,stderr=err,env=env,bufsize=0,
                         pass_fds=fds,start_new_session=True)
        try:
            while True:
                need(select.select([child.stdout],[],[],600)[0],"No command output before timeout")
                chunk = os.read(child.stdout.fileno(),65536)
                if not chunk:
                    break
                if timed:
                    clocks.extend([monotonic_ns()]*chunk.count(b"\n"))
                stdout.extend(chunk)
            code = child.wait(timeout=120)
            if timed:
                clocks.append(monotonic_ns())
        finally:
            child.stdout.close()
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        err.seek(0)
        e.update(exit=code,stdout=stdout.decode(),stderr=err.read().decode())
        need(code==0,"Command failed "+e["stderr"][-600:])
        if timed:
            e["clock_ns"] = clocks
        else:
            evidence.seek(0)
            e.update(json.loads(evidence.read()))


def collect(root,pins,phase,out,proof,fallback,vl):
    bad = out.with_suffix(".rejected.json")
    need(out.parent.is_dir() and out.suffix==".json" and not any(os.path.lexists(f) for f in (out,bad)),
         "Use fresh report paths")
    snapshot(root,pins)
    refs = (proof,fallback,vl)
    timed = phase in TIMED
    need(all((r is not None)==timed for r in refs),"Unexpected diagnostic arguments")
    gold = prerequisites(pins,phase,*refs) if timed else None
    doc = dict(phase=phase,config=config(phase,pins),launches=[],summary={})
    doc.update({k+"_sha256":digest(r) if r else None for k,r in zip(("proof","fallback","vl"),refs,strict=True)})
    app = launcher(root)
    model = app.local.resolve_model(MODEL)
    need(model.name==FILE and model.stat().st_size==SIZE,"Wrong GGUF")
    paths = [model,HERE,CASE_FILE,ROOT/HELPER,q.PROTOCOL,q.BANK,*(ROOT/k for k in cases.PINS),
             *(root/k for k in table(pins) if k not in (DRIVER,CASE_DRIVER))]

    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4 on Linux")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns) for s in map(Path.stat,paths)]

    initial = state()
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(f,"sha256").hexdigest()==GGUF,"GGUF changed")
        try:
            reference = {}
            for pair,case,arm in schedule(phase):
                need(initial==state(),"Inputs changed before command")
                e = dict(pair=pair,case=case,arm=arm,argv=command(arm),env=controls(phase))
                doc["launches"].append(e)
                execute(root,pins,model,phase,e)
                need(initial==state(),"Inputs changed during command")
                checked_status(e,phase)
                if timed:
                    eq(e["stdout"],gold[case],"CLI output differs from single-slot check")
                else:
                    inspect(e,phase,reference)
                print(line(e),flush=True)
            snapshot(root,pins)
            doc["summary"] = summary(doc,gold)
            raw = encode(doc)
            validate(raw,pins,*refs)
        except BaseException:
            with bad.open("xb") as dest:
                dest.write(encode(doc))
            raise
    with out.open("xb") as dest:
        dest.write(raw)
    need(out.read_bytes()==raw,"Report changed on disk")
    print(console(doc).decode().splitlines()[-1],flush=True)


def main():
    if len(sys.argv)==3 and sys.argv[1]=="_probe":
        probe(int(sys.argv[2]))
        return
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
            for key in ("proof","fallback","vl"):
                cmd.add_argument("--"+key,type=Path,required=action in TIMED)
    args = cli.parse_args()
    if args.action!="audit":
        root = args.source.resolve(strict=True)
    if args.action in ("prepare","preflight"):
        pins = prepare(root,args.pins.parent,args.server_sha)
        if args.action=="prepare":
            with args.pins.open("xb") as dest:
                dest.write(pins)
        else:
            need(pins==args.pins.read_bytes(),"Different launch manifest")
            preflight(root,pins)
        print("PASS",args.action,digest(pins))
        return
    pins = args.pins.read_bytes()
    refs = [path.read_bytes() if (path:=getattr(args,key,None)) else None for key in ("proof","fallback","vl")]
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,*refs)))
    else:
        collect(root,pins,args.action,args.out,*refs)


if __name__=="__main__":
    main()
