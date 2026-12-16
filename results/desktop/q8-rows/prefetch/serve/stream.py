"""Compare four Q8_0 dense GEMV schedules in a balanced, resident Qwen3 chat replay."""
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest, sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from types import ModuleType
from unittest.mock import patch
import fcntl
import gzip
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve()
BASE = Path("results/desktop/avx512/q4-decode/four")
FOUR = next(d/BASE for d in HERE.parents if (d/BASE/"gemv.py").is_file())
PROTOCOL = FOUR/"gemv.py"
BANK = FOUR/"raw/gemv131-q3-check.json.gz"
BANK_SHA = "cfc477a0a4adb3c14c6cfbbf8a4d714d203a18caf989f34adf5dedfc8873c7ae"
PARENT = "d5cd26ceda6263c55627638f04131ec1db29e4392d204c8f5b3420e3c2188631"
BEFORE = {
    "src/desktop/dispatch.cpp":"9c8734f8cced57e094dc640c8b5881ee397aa7b0ebb6f4aeb2a9ac6bc781699e",
    "src/desktop/rows_512.hpp":"8697fdca99c0953805faed4a728458951a65dbdc960e357e82323d4aefa74a75",
    "src/desktop/rows_512.inc":"fde191600f3c7c851fd3dc9cd5d102249059952c99aafc7489626c934e0fabba",
    "tests/rows_512.inc":"f7819bceae2d1d96f7179e78b8ee406248e19ea0f6c2cbc4dba1a14a674e1353",
}
CHANGES = set(BEFORE)
code = PROTOCOL.read_bytes()
if sha256(code).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Different Q4_K_M stream protocol")
# Pin this smaller model's natural answer. It spells out the addition.
WARM_TEXT = "2 plus 2 equals 4. So, the answer is **4**."
WARM_IDS = [17,5519,220,17,16819,220,19,13,2055,11,279,4226,374,3070,19,334,13,151645]
old = b'r["text"].strip()=="4"'
if code.count(old)!=1:
    raise ValueError("Different warm-up check")
code = code.replace(old,b'r["text"]=='+repr(WARM_TEXT).encode())
g = ModuleType("four")
g.__file__ = str(PROTOCOL)
exec(compile(code,str(PROTOCOL),"exec"),g.__dict__)
need,eq,digest,encode,ledger,table = g.need,g.same,g.digest,g.encode,g.ledger,g.table
same = eq
DRIVER = "driver/stream.py"
BINARY,CPUS,TAGS = g.BINARY,g.CPUS,g.TAGS
MODEL,FILE,SIZE = "qwen3-0.6b","Qwen3-0.6B-Q8_0.gguf",639446688
GGUF = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
WIDTH = 151936
MODES = ("mapped","repack")
PHASES = ("check","avx2","time")
ARMS = ("plain","unroll","t0_8","t1_16")
WILLIAMS = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
ORDER = tuple(tuple(ARMS["ABCD".index(c)] for c in group) for group in WILLIAMS)
MARKERS = {a:f"llmcpu Q8_0 prefetch {a} AVX-512 VNNI" for a in ARMS[1:]}
TASKS = ("warm","cache","brief")
QUESTIONS,CAPS = g.QUESTIONS,g.CAPS
CAPS["warm"] = 32
SLOT = dict(id=0,n_ctx=2048,is_processing=False,speculative=False)
EXTRA = list(g.EXTRA)+"--threads-http 2 --poll 0 --poll-batch 0".split()
OPS = dict(LLMCPU_GROUPED_KV="0",LLMCPU_KV512="1",LLMCPU_KV512_PREFETCH="1",LLMCPU_KV512_LONG="1",
           LLMCPU_FA512="1",LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")


def prompts():
    # The earlier Qwen3-4B template lacks the small model's empty reasoning block.
    raw = BANK.read_bytes()
    need(digest(raw)==BANK_SHA,"Different archived prompt source")
    rows = json.loads(gzip.decompress(raw))["launches"][0]["rows"]
    out = {r["name"]:dict(prompt=r["prompt"]+"<think>\n\n</think>\n\n",
                          ids=r["ids"]+[151667,271,151668,271]) for r in rows}
    eq([len(out[k]["ids"]) for k in TASKS],[25,32,278],"Unexpected prompt lengths")
    return out


PROMPTS = prompts()


def identity(pins):
    paths = table(pins)
    need({DRIVER,BINARY,*BEFORE}<=paths.keys(),"Missing launch inputs")
    driver,server = paths.pop(DRIVER),paths.pop(BINARY)
    need(driver==digest(HERE.read_bytes()) and len(paths)==358 and digest(ledger(paths|BEFORE))==PARENT and
         all(paths[k]!=v for k,v in BEFORE.items()),"Different source, driver or kernel changes")
    return dict(server_sha256=server,driver_sha256=driver,source_sha256=digest(ledger(paths)),pins_sha256=digest(pins))


def prepare(root,folder,server):
    base,source,after = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    need(set(after)==CHANGES and digest(ledger(base))==PARENT and base|after==source,"Source manifest")
    pins = ledger(source|{DRIVER:digest(HERE.read_bytes()),BINARY:server})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(key in MODES and phase in PHASES,"Unknown layout or phase")
    return dict(**identity(pins),key=key,weights=key,model=MODEL,filename=FILE,model_bytes=SIZE,model_sha256=GGUF,
                width=WIDTH,context=2048,cpus=CPUS,threads=3,mask="0x15",avx2=phase=="avx2",
                pairs=len(ORDER) if phase=="time" else 0,arms=list(ARMS),caps=CAPS,bank_sha256=BANK_SHA,
                questions_sha256=digest(encode(QUESTIONS)),prompts_sha256=digest(encode(PROMPTS)))


def schedule(phase):
    # Equal setup on all four servers. Every arm occupies each place once
    # per question order. Adjacent arms run sequentially, with three parked.
    for place,arm in enumerate(ARMS):
        for name in TASKS:
            yield 0,place,arm,name
    if phase=="time":
        for pair,order in enumerate(ORDER,1):
            for place,arm in enumerate(order):
                for name in (TASKS[1:] if pair%2 else TASKS[:0:-1]):
                    yield pair,place,arm,name


def switches(m,arm):
    return g.switches(m,"plain")|({} if arm=="plain" else {"LLMCPU_Q8_PREFETCH":arm})


def contract(m,arm):
    spec = g.contract(m,"plain")
    spec["flags"].extend(EXTRA[len(g.EXTRA):])
    spec["controls"].update(OPS|switches(m,arm))
    if m["weights"]=="repack":
        i = spec["flags"].index("--load-mode")
        del spec["flags"][i:i+3]
        del spec["controls"]["LLMCPU_DEMAND"]
    return spec


def checked_row(m,row,step,answers):
    pair,place,arm,name = step
    extra = ("pair","place","arm","parked_ticks")
    eq([row[k] for k in extra[:3]],[pair,place,arm],"Request order")
    core = {k:v for k,v in row.items() if k not in extra}
    answer = g.checked_row(core,name,m,bool(pair))
    eq({k:answer[k] for k in ("ids","prompt")},PROMPTS[name],"Template or input IDs")
    if name=="warm":
        eq(answer["tokens"],WARM_IDS,"Different arithmetic reply or end of turn")
    eq(answers.setdefault(name,answer),answer,"Answer differs for "+name)
    idle = row["parked_ticks"]
    limit = max(5,int(row["clock"][-1]-row["clock"][0])) if pair else 10
    need(set(idle)==set(ARMS)-{arm} and all(type(v) is int and 0<=v<=limit for v in idle.values()),
         "Parked server busy or missing")


def verify_launch(m,e,arm,rows):
    need(set(e)==set("flags controls masks slot exit_status kernels trace metrics repacked".split()) and
         type(e["exit_status"]) is int and e["exit_status"] in (0,-15) and type(e["repacked"]) is bool and
         (not e["repacked"] or m["weights"]=="repack"),"Server status or layout")
    eq({k:e[k] for k in ("controls","flags")},contract(m,arm),"Server launch")
    eq(e["slot"],SLOT,"Initial slot")
    eq(e["metrics"],g.totals(rows),"Cache or graph counts")
    masks = e["masks"]
    need(set(masks)=={"0,2,4"} and type(masks["0,2,4"]) is int and masks["0,2,4"]>=3,"CPU placement")
    if m["pairs"]:
        eq(e["trace"],[],"Timed score trace")
    else:
        g.trace(rows,WIDTH,e["trace"])
    kernels = e["kernels"]
    need(all(type(s) is str and s.isascii() and s.isprintable() and s.startswith("llmcpu ")
             and not s.startswith((*TAGS,"llmcpu profile ","llmcpu prefix ")) for s in kernels) and
         kernels==sorted(kernels) and "llmcpu greedy AVX2" in kernels,"Dispatch evidence")
    isa = "AVX2-FMA" if m["avx2"] else "AVX-512 VNNI"
    gemv = "llmcpu Q8_0 GEMV "+isa
    active = gemv in kernels
    need(e["repacked"] or active,"Missing dense decoder")
    if m["avx2"]:
        need(not any("AVX-512" in s or "VNNI" in s for s in kernels),"AVX2 fallback used VNNI")
    if active:
        prompt = "prompt " if m["avx2"] else "16-token prompt "
        need("llmcpu Q8_0 "+prompt+isa in kernels and (m["avx2"] or
             "llmcpu Q8_0 rows "+isa in kernels),"Missing prompt or dense rows")
    expected = [MARKERS[arm]] if active and not m["avx2"] and arm!="plain" else []
    eq([s for s in kernels if "Q8_0 prefetch" in s],expected,"Different prefetch loop")
    return int(active)


def measurements(row):
    return g.measurements(row)|dict(prompt=row["prompt_ms"]/1000)


def compare(samples,left,right):
    a,b = samples[left],samples[right]
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def split(first):
        part = [r for r,order in zip(ratios,ORDER,strict=True) if (order.index(left)<order.index(right))==first]
        need(len(part)==4,"Relative order")
        return median(part)
    return dict(ratios=ratios,paired=median(ratios),overall=sum(a)/sum(b),wins=sum(r>1 for r in ratios),
                left_first=split(True),right_first=split(False))


def summary(doc,answers,reference=None):
    m,launches,rows = doc["config"],doc["launches"],doc["rows"]
    need(type(rows) is list and set(launches)==set(ARMS),"Launch inventory")
    data,end = {},0
    for row,step in zip(rows,schedule(doc["phase"]),strict=True):
        checked_row(m,row,step,answers)
        pair,_,arm,name = step
        if pair:
            need(row["clock"][0]>end,"Overlapping requests")
            end = row["clock"][-1]
            data[pair,arm,name] = measurements(row)
    gemv,markers = {},{}
    for arm,e in launches.items():
        own = [r for r in rows if r["arm"]==arm]
        gemv[arm] = verify_launch(m,e,arm,own)
        markers[arm] = sum(k in MARKERS.values() for k in e["kernels"])
        eq(e["trace"],launches["plain"]["trace"],"Scores or delivered IDs differ")
        if reference:
            before = reference["launches"][arm]
            eq(e["repacked"],before["repacked"],"Repack changed since score check")
    need(len(set(gemv.values()))==len({e["repacked"] for e in launches.values()})==1,"Mixed dispatch")
    if not m["pairs"]:
        totals = launches["plain"]["metrics"]
        outputs = totals["tokens_predicted_total"]
        return dict(requests=3,prompts=totals["prompt_tokens_total"],outputs=outputs,fp32=outputs*WIDTH,
                    markers=markers,gemv=gemv)
    eq([markers,gemv],[reference["summary"][k] for k in ("markers","gemv")],"Dispatch changed after check")
    for pair in range(1,9):
        for arm in ARMS:
            a,b = (data[pair,arm,k] for k in TASKS[1:])
            data[pair,arm,"total"] = {k:a[k]+b[k] for k in a}
    def stats(task,metric):
        xs = {a:[data[i,a,task][metric] for i in range(1,9)] for a in ARMS}
        return dict(medians={a:median(v) for a,v in xs.items()},
                    comparisons={a+"/"+b:compare(xs,a,b) for a,b in combinations(ARMS,2)})
    return {task:{k:stats(task,k) for k in ("first","prompt","body","wall","decode")}
            for task in ("cache","brief","total")}


def prerequisites(m,pins,proof,fallback):
    if not m["pairs"]:
        need(proof is fallback is None,"Unexpected score reports")
        return {},{},None
    need(proof and fallback,"Both score reports required")
    a,b = [validate(raw,pins) for raw in (proof,fallback)]
    need(a["phase"]=="check" and b["phase"]=="avx2" and
         a["config"]["key"]==b["config"]["key"]==m["key"],"Wrong checks")
    answers = {}
    for row,step in zip(a["rows"],schedule("check"),strict=True):
        checked_row(a["config"],row,step,answers)
    return answers,dict(check=digest(proof),avx2=digest(fallback)),a


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw and set(doc)==set("config phase proofs launches rows summary".split()),"Report encoding")
    m = config(doc["config"]["key"],pins,doc["phase"])
    eq(doc["config"],m,"Configuration")
    answers,refs,a = prerequisites(m,pins,proof,fallback)
    eq(doc["proofs"],refs,"Proof seals")
    eq(doc["summary"],summary(doc,answers,a),"Summary")
    return doc


def line(r):
    value = " %.6fs"%measurements(r)["body"] if r["pair"] else ""
    return f"{r['pair']} {r['place']} {r['arm']} {r['name']} {r['text_sha256']}"+value


def closing(doc):
    s = doc["summary"]
    if doc["phase"]=="time":
        ratios = s["total"]["body"]["comparisons"]
        text = "paired body "+" ".join(f"{a} {ratios['plain/'+a]['paired']:.6f}" for a in ARMS[1:])
    else:
        text = f"{s['fp32']} FP32"
    count = sum(k in MARKERS.values() for e in doc["launches"].values() for k in e["kernels"])
    return f"PASS {doc['config']['key']} {doc['phase']} {text} variants {count} {digest(encode(doc))}"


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
    need(proc.poll() is None,"Idle server exited")
    fields = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")",1)[1].split()
    return int(fields[11])+int(fields[12])


def start(stack,root,local,model,m,arm,record,dry=False):
    class DryStop(Exception):
        pass
    spawned = []
    binary = root/BINARY
    popen = subprocess.Popen
    def spawn(cmd,*args,**kw):
        need(not spawned and cmd[:3]==[str(binary),"-m",str(model)],"Unexpected binary or model")
        flags = cmd[3:]
        flags[flags.index("--port")+1] = "PORT"
        controls = {k:v for k,v in kw["env"].items() if k.startswith(("LLMCPU_","LLAMA_","GGML_"))
                    and k!="LLAMA_API_KEY"}
        eq(dict(flags=flags,controls=controls),contract(m,arm),f"Launch changed {flags} {controls}")
        if dry:
            raise DryStop
        record.update(flags=flags,controls=controls)
        proc = popen(cmd,*args,**kw)
        spawned.append(proc)
        return proc

    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    try:
        with patch.dict(os.environ,env|switches(m,arm),clear=True),patch.object(subprocess,"Popen",spawn):
            client = stack.enter_context(local.running(model,"cpu",3,2048,mask="0x15",weights=m["weights"],
                            tuned_ops=True,bench=True,one_shot=True,record_ids=not m["pairs"],extra=EXTRA))
    except DryStop:
        need(dry,"Unexpected preflight exit")
        return
    proc, = spawned
    need(not dry and proc.pid==client.pid and client.binary==binary and client.weights==m["weights"] and
         binary.samefile(f"/proc/{proc.pid}/exe") and client.checkpoints_disabled,"Unexpected CPU server")
    props = client.json("/props")
    need(props["total_slots"]==1 and Path(props["model_path"]).resolve()==model and props["endpoint_metrics"],
         "Wrong model or slot count")
    slot, = client.json("/slots")
    record["slot"] = {k:v for k,v in slot.items() if k in SLOT or k.startswith("llmcpu_")}
    eq(record["slot"],SLOT,"Slot not ready")
    eq(g.counters(client),g.totals([]),"Server already used")
    return client,proc


def preflight(root,pins):
    local = g.operators(root)
    need(local.MODEL_FILES[MODEL]==FILE,"GGUF name")
    with ExitStack() as stack:
        for mode in MODES:
            for phase in PHASES:
                m = config(mode,pins,phase)
                for arm in ARMS:
                    start(stack,root,local,root/"models"/FILE,m,arm,{},True)


def collect(root,pins,key,phase,proof,fallback,out):
    bad = out.with_suffix(".rejected.json")
    need(out.parent.is_dir() and out.suffix==".json" and not any(os.path.lexists(f) for f in (out,bad)),
         "Use fresh output paths")
    snapshot(root,pins)
    m = config(key,pins,phase)
    answers,refs,a = prerequisites(m,pins,proof,fallback)
    launches = {arm:{} for arm in ARMS}
    doc = dict(phase=phase,config=m,proofs=refs,launches=launches,rows=[],summary={})
    local = g.operators(root)
    model = local.resolve_model(MODEL)
    need(model.name==FILE and model.stat().st_size==SIZE and model.samefile(root/"models"/MODEL/FILE),"Wrong GGUF")
    paths = [HERE,PROTOCOL,BANK,model,*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sys.platform=="linux" and os.sysconf("SC_CLK_TCK")==100 and sorted(os.sched_getaffinity(0))==CPUS,
             "Use taskset -c 0,2,4 on Linux with 100 clock ticks per second")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns) for s in map(Path.stat,paths)]

    initial = state()
    with model.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(f,"sha256").hexdigest()==GGUF,"GGUF changed")
        try:
            with ExitStack() as stack:
                servers = {arm:start(stack,root,local,model,m,arm,launches[arm]) for arm in ARMS}
                for step in schedule(phase):
                    pair,place,arm,name = step
                    idle = {k:v[1] for k,v in servers.items() if k!=arm}
                    before = {k:ticks(proc) for k,proc in idle.items()}
                    row = g.request(local,servers[arm][0],name,bool(pair))
                    row.update(pair=pair,place=place,arm=arm,
                               parked_ticks={k:ticks(proc)-before[k] for k,proc in idle.items()})
                    doc["rows"].append(row)
                    checked_row(m,row,step,answers)
                    print(line(row),flush=True)
                for arm,(client,proc) in servers.items():
                    launches[arm].update(metrics=g.counters(client),masks=masks(proc.pid))
            for arm,(client,proc) in servers.items():
                lines = client.evidence
                need(not any("using device CUDA" in s or "offloaded " in s for s in lines),"GPU launch")
                launches[arm].update(exit_status=proc.returncode,trace=[s for s in lines if s.startswith(TAGS)],
                      kernels=sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(TAGS)),
                      repacked=any("CPU_REPACK" in s and "model buffer size" in s for s in lines))
            need(initial==state(),"Inputs changed during run")
            snapshot(root,pins)
            doc["summary"] = summary(doc,answers,a)
            raw = encode(doc)
            validate(raw,pins,proof,fallback)
        except BaseException:
            with bad.open("xb") as dest:
                dest.write(encode(doc))
            raise
    with out.open("xb") as dest:
        dest.write(raw)
    print(closing(doc),flush=True)


# Reuse the pinned CLI, source verification, chat requests and trace parser.
g.DRIVER,g.MODELS,g.identity = DRIVER,{k:k for k in MODES},identity
g.prepare,g.preflight,g.collect,g.validate = prepare,preflight,collect,validate
g.console = console
snapshot = g.snapshot


if __name__=="__main__":
    g.main()
