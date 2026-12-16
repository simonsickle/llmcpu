"""Compare ordinary serial and live Linux JSON Lines commands on a gated pipe."""
from argparse import ArgumentParser
import ast
import fcntl
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import select
from statistics import median
import subprocess as sp
import sys
from time import monotonic_ns

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/batching/eight/gaps/natural")
ROOT = next(p for p in HERE.parents if (p/PATH/"check.py").is_file())
DATA = ROOT/PATH
SOURCE = ROOT/"results/desktop/batching/prefix-blocks/dense/partial/launch.sha256"
CSV_FILES = {
    "scripts/table_prompts.py":"dfedda06828c9ba935176f2daabe218f486c6719a17a34399d430cf55d666e18",
    "tests/test_table_prompts.py":"8ac33f115290eb33358933e221688c3e4912e1573456856b90606bb15ea3286f",
}
BINARY, DRIVER = "build/linux/bin/llama-server", "driver/pipes.py"
CHANGES = {"scripts/batch_prompts.py","tests/test_batch_prompts.py"}
MODELS = {"granite":"granite-moe","q3":"qwen3-0.6b"}
WEIGHTS = {"granite":("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",821845024,
                     "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
           "q3":("Qwen3-0.6B-Q8_0.gguf",639446688,
                 "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031")}
RECORDS = {"q3":"6181575c91f9027a529bf558c1c996099aafd8080b90c4638032abf629bb11c0",
           "granite":"63f55ad709208759180aaceea9b61e6d7bc0a7e35f6a9a3f09bcc049f8da614e"}
ORDER = ("city","spanish","count","math","japanese","plan","days","word","french","length","portuguese")
BURSTS = (1,3,4,2,1)
ARMS = {"solo":1,"live4":4,"live8":8}
CPUS = [0,2,4]
PHASES = ("check","avx2","time")
# Each arm occurs twice in each position. Both orders of each contrast occur three times.
ROUNDS = ("148","481","814","184","841","418")
METRICS = ("first","later","last","whole")


def digest(raw):
    return sha256(raw).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def encode(doc):
    return (json.dumps(doc, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()


def ledger(items):
    return "".join(f"{h}  {k}\n" for k,h in sorted(items.items())).encode()


def table(raw):
    result = {}
    for line in raw.decode().splitlines():
        h,k = line.split("  ",1)
        need(re.fullmatch(r"[a-f0-9]{64}",h) and re.fullmatch(r"[\w./-]+",k) and
             not k.startswith("/") and ".." not in k.split("/"), "Invalid digest or path")
        result[k] = h
    need(ledger(result)==raw, "Manifest order or duplicate path")
    return result


def identity(pins):
    files = table(pins)
    need(files.pop(DRIVER)==digest(Path(__file__).read_bytes()), "Changed controller")
    server = files.pop(BINARY)
    original = SOURCE.read_bytes()
    need(digest(original)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146","Parent inventory")
    names = {k for k in table(original) if not k.startswith(("build/","driver/"))}
    need(len(names)==352,"Historical source inventory")
    names.update(CSV_FILES)
    gaps = {"src/desktop/"+k for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")}
    need(ledger(CSV_FILES)==(SOURCE.parent.parent/"long/focus/after.sha256").read_bytes() and
         CSV_FILES.items()<=files.items(),"Changed CSV command or tests")
    names.update(gaps)
    need(len(files) in (357,358) and CHANGES<=files.keys() and
         set(files) in (names,names|{"src/desktop/raw_ready.hpp"}), "Unexpected source export")
    return dict(manifest=digest(pins),server=server,source=digest(ledger(files)))


def snapshot(source,pins):
    identity(pins)
    need(os.access(source/BINARY,os.X_OK) and not (source/"build/desktop/bin/llama-server").exists(),
         "Missing or ambiguous server")
    for key,h in table(pins).items():
        if key!=DRIVER:
            need(digest((source/key).read_bytes())==h, "Changed deployment "+key)


def prepare(src,folder,server):
    old,new,change = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(set(old)==set(new) and change.keys()==CHANGES and old|change==new and
         all(new[k]!=old[k] for k in change),"Unexpected CLI patch")
    pins = ledger(new|{DRIVER:digest(Path(__file__).read_bytes()),BINARY:server})
    snapshot(src,pins)
    return pins


def questions():
    raw = (DATA/"check.py").read_bytes()
    need(digest(raw)=="510f03668b735596ef100035337d43b52c79d24f7559bd9b5b988c1c98cdcd28","Changed question set")
    node, = [n.value for n in ast.parse(raw).body if isinstance(n,ast.Assign) and getattr(n.targets[0],"id",None)=="QUESTIONS"]
    prompts = {k:(text,n) for k,text,n in ast.literal_eval(node)}
    return [(k,*prompts[k]) for k in ORDER]


def wire():
    parts,ids,cuts = [],[],[]
    ends = [sum(BURSTS[:i]) for i in range(1,len(BURSTS))]
    line = 0
    for index,(name,prompt,n) in enumerate(questions()):
        if index in (1,6):
            parts.append(b" \r\n")
            line += 1
        line += 1
        item = dict(prompt=prompt,steps=n)
        if index%3==0:
            item["id"] = name
        elif index%3==2:
            item["id"] = 100+index
        ids.append(item.get("id",line))
        row = json.dumps(item,ensure_ascii=False).encode()
        if index in ends:
            # The next line starts now and stops in the middle of a UTF-8 code point.
            cuts.append(sum(map(len,parts))+1+next(i for i,b in enumerate(row) if b>=128))
        parts.append(row+(b"" if index+1==len(ORDER) else b"\r\n"))
    data = b"".join(parts)
    chunks = [data[i:j] for i,j in zip([0]+cuts,cuts+[len(data)])]
    need([s.count(b"\n") for s in chunks]==[2,3,5,2,0] and not data.endswith(b"\n"),"Unexpected framing")
    return chunks,ids


def historical(key):
    data = (DATA/"raw"/f"gapchat62-{key}-scores.json.gz").read_bytes()
    need(digest(data)==RECORDS[key],"Different historical reference")
    launch = json.loads(gzip.decompress(data))["launches"][0]
    need(launch["arm"]=="solo","One-slot reference")
    return {r["case"]:r for r in launch["rows"]}


def controls(phase):
    return {"LLMCPU_AVX512":"0","LLMCPU_VNNI":"0"} if phase=="avx2" else {}


def settings(key,phase,pins):
    need(phase in PHASES,"Phase")
    name,size,h = WEIGHTS[key]
    return dict(**identity(pins),key=key,alias=MODELS[key],gguf=name,size=size,sha256=h,prior=RECORDS[key],
                environment=controls(phase),cpus=CPUS,questions=ORDER,bursts=BURSTS,parts=list(map(digest,wire()[0])))


def command(key,arm):
    n = ARMS.get(arm,4)
    return ["scripts/batch_prompts.py",MODELS[key],"--slots",str(n),"--ctx","256","--threads","3",
            "--mask","0x15","--weights","repack"]+(["--live"] if arm.startswith("live") else [])


def schedule(phase):
    if phase!="time":
        return [(0,a) for a in ("probe",*ARMS)]
    arms = dict(zip("148",ARMS))
    return [(i,arms[a]) for i,row in enumerate(ROUNDS,1) for a in row]


# Only the old blocking control adds markers. It never changes a prompt, response or launch option.
PROBE = r"""
import json, os, sys
sys.path.insert(0,"scripts")
import batch_prompts as bp
stream = sys.stdin
class Input:
    def __iter__(self):
        yield next(stream)
        os.write(2,b"next row\n")
        yield from stream
class Pool(bp.ThreadPoolExecutor):
    def submit(self,*args,**kwargs):
        future = super().submit(*args,**kwargs)
        def done(f):
            f.result()
            os.write(2,b"finished\n")
        future.add_done_callback(done)
        return future
trace = bp.local.trace_evidence
def record(raw):
    result = trace(raw)
    seen = sorted({s for s in result if s.startswith("llmcpu Q") and ("AVX" in s or "VNNI" in s)})
    os.write(2,("kernels "+json.dumps(seen)+"\n").encode())
    return result
bp.local.trace_evidence = record
bp.ThreadPoolExecutor = Pool
sys.stdin = Input()
bp.main()
"""


def transfer(cmd,src,env,probe):
    chunks,_ = wire()
    if probe:
        chunks = [chunks[0].split(b"\n",1)[0]+b"\n"]
    buf = b""
    received,events = [],[]
    start = monotonic_ns()
    with sp.Popen(cmd,cwd=src,env=env,stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE,bufsize=0) as child:
        def stamp():
            return monotonic_ns()-start
        def close():
            if child.stdin is not None:
                child.stdin.close()
                child.stdin = None
        def wait_for(fd):
            left = (240_000_000_000-stamp())/1e9
            need(left>0 and select.select([fd],[],[],left)[0],"Pipe deadline")
        err = b""
        try:
            for i,data in enumerate(chunks):
                events.append(stamp())
                need(os.write(child.stdin.fileno(),data)==len(data),"Short pipe write")
                if probe:
                    while err.count(b"\n")<2:
                        wait_for(child.stderr)
                        part = os.read(child.stderr.fileno(),4096)
                        need(part,"Probe closed before both events")
                        err += part
                    need(not select.select([child.stdout],[],[],0)[0],"Old client replied before EOF")
                if i==len(chunks)-1:
                    events.append(stamp())
                    close()
                goal = 1 if probe else sum(BURSTS[:i+1])
                while len(received)<goal:
                    wait_for(child.stdout)
                    part = os.read(child.stdout.fileno(),8192)
                    now = stamp()
                    need(part,"Missing output row")
                    buf += part
                    while b"\n" in buf:
                        line,buf = buf.split(b"\n",1)
                        received.append([now,line.decode()])
                need(len(received)==goal and not buf,"Extra output before the next burst")
        finally:
            # EOF releases a blocked read even on a failed gate. Always drain both pipes and reap.
            close()
            out,more = child.communicate()
        elapsed = stamp()
        need(child.returncode==0 and not out,"CLI status or trailing output")
    return dict(events=events,rows=received,exit_ns=elapsed,stderr=(err+more).decode().splitlines(),status=0)

def valid_rows(lines,ids):
    work = []
    for (_,_,cap),label,raw in zip(questions(),ids,lines):
        row = json.loads(raw)
        need(json.dumps(row,allow_nan=False)==raw and
             list(row)==["id","response","stop","prompt_tokens","generated_tokens"],"Unexpected answer format")
        n,m = row["prompt_tokens"],row["generated_tokens"]
        need(type(label) is type(row["id"]) and label==row["id"] and isinstance(row["response"],str) and
             type(n) is int and 1<=n<=254-cap and type(m) is int and 1<=m<=cap and
             (row["stop"]=="eos" or (row["stop"]=="limit" and m==cap)),"ID, work or stop")
        work.append(row)
    return work


def check_entry(data,phase,key,pair,arm):
    probe = arm=="probe"
    need(set(data)=={"pair","arm","command","events","rows","exit_ns","stderr","status"} and
         data["pair"]==pair and type(data["pair"]) is int and data["arm"]==arm and
         data["command"]==command(key,arm) and type(data["status"]) is int and data["status"]==0,
         "Launch order, command or status")
    stderr = data["stderr"]
    if probe:
        need(len(stderr)==3 and sorted(stderr[:2])==["finished","next row"] and
             stderr[2].startswith("kernels "),"Control never finished its first worker or requested the next input")
        markers = json.loads(stderr[2][8:])
        need(markers and markers==sorted(set(markers)) and all(x.startswith("llmcpu Q") for x in markers),
             "Kernel selection")
        if phase=="avx2":
            need(any("AVX2" in x for x in markers) and not any("VNNI" in x or "AVX-512" in x for x in markers),
                 "Control did not restrict the CPU")
        else:
            need(any(x.endswith("AVX-512 VNNI") for x in markers),"Control did not use AVX-512 VNNI")
    else:
        need(stderr==[],"Unexpected standard error")
    stamps = data["events"]
    rows = data["rows"]
    stop = data["exit_ns"]
    schedule = (1,) if probe else BURSTS
    need(len(rows)==sum(schedule) and len(stamps)==len(schedule)+1,"Missing row or burst")
    seen = [t for t,_ in rows]
    all_times = stamps+seen+[stop]
    need(all(type(t) is int and 0<t<=stop for t in all_times) and seen==sorted(seen) and
         stamps==sorted(set(stamps)) and seen[-1]<stop, "Invalid clock order")
    j = 0
    for i,n in enumerate(schedule):
        if i+1<len(schedule):
            need(stamps[i]<seen[j] and seen[j+n-1]<stamps[i+1], "Reply did not precede the next write")
        else:
            need(stamps[-1]<seen[j], "Final row before EOF")
        j += n
    lines = [line for _,line in rows]
    valid_rows(lines,wire()[1])
    return lines


def durations(entry):
    times = [t for t,_ in entry["rows"]]
    return dict(first=times[0], later=times[-1]-times[0],last=times[-1],whole=entry["exit_ns"])


def compare(launches):
    stats = {}
    for b in ("live4","live8"):
        out = {}
        for field in METRICS:
            a_times,b_times = [],[]
            split = {"solo_first":[],"live_first":[]}
            for i in range(1,7):
                pair = {r["arm"]:durations(r)[field] for r in launches if r["pair"]==i}
                a_times.append(pair["solo"])
                b_times.append(pair[b])
                label = "solo_first" if list(pair).index("solo")<list(pair).index(b) else "live_first"
                split[label].append(a_times[-1]/b_times[-1])
            need(all(len(x)==3 for x in split.values()),"Unbalanced orders")
            ratios = [a/y for a,y in zip(a_times,b_times)]
            out[field] = dict(solo_ms=median(a_times)/1e6,live_ms=median(b_times)/1e6,ratios=ratios,
                              paired=median(ratios),wins=sum(r>1 for r in ratios),overall=sum(a_times)/sum(b_times),
                              **{k:median(v) for k,v in split.items()})
        stats[b] = out
    return stats


def analyze(doc,pins,proof=None,fallback=None):
    key,phase = doc["config"]["key"],doc["phase"]
    need(encode(doc["config"])==encode(settings(key,phase,pins)), "Launch configuration")
    ref = None
    prior = {}
    if phase=="time":
        for expected,raw in (("check",proof),("avx2",fallback)):
            need(raw,"Missing score-independent CLI proof")
            record = validate(raw,pins)
            need(record["phase"]==expected and record["config"]["key"]==key,"Mismatched proof")
            prior[expected] = digest(raw)
            if expected=="check":
                ref = [line for _,line in record["launches"][1]["rows"]]
    else:
        need(proof is None and fallback is None,"Extraneous proof")
    launch = doc["launches"]
    need(len(launch)==len(schedule(phase)),"Missing launch")
    for entry,(i,arm) in zip(launch,schedule(phase),strict=True):
        lines = check_entry(entry,phase,key,i,arm)
        if arm=="probe":
            first, = lines
        elif ref is None:
            need(arm=="solo" and lines[0]==first,"Probe disagrees with serial")
            ref = lines
        else:
            need(lines==ref,"Changed answer, order or accounting")
    work = valid_rows(ref,wire()[1])
    need(len(work)==len(ORDER) and {r["stop"] for r in work}=={"eos","limit"},"Expected both kinds of stop")
    old = historical(key)
    matches = sum((r["stop"],r["generated_tokens"],r["prompt_tokens"],digest(r["response"].encode()))==
                  (old[k]["stop"],old[k]["output_n"],old[k]["prompt_n"],old[k]["text_sha256"])
                  for r,k in zip(work, ORDER,strict=True))
    return dict(proofs=prior,stdout=digest(("\n".join(ref)+"\n").encode()),historical=matches,
                eos=sum(r["stop"]=="eos" for r in work),prompt=sum(r["prompt_tokens"] for r in work),
                generated=sum(r["generated_tokens"] for r in work),times=compare(launch) if prior else {})


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw and set(doc)=={"config","phase","launches","summary"}, "Report format")
    need(encode(analyze(doc,pins,proof,fallback))==encode(doc["summary"]), "Summary mismatch")
    return doc


def console(doc):
    s = doc["summary"]
    text = [f"{doc['config']['alias']} {doc['phase']}: {len(ORDER)} answers, {s['eos']} EOS, "
            f"{s['generated']} generated tokens, {s['historical']} historical matches"]
    for arm in ("live4","live8"):
        if arm in s["times"]:
            w = s["times"][arm]["whole"]
            text.append(f"{arm} median paired {w['paired']:.4f}, {w['wins']}/6 complete commands")
    text.append("PASS "+digest(encode(doc)))
    return ("\n".join(text)+"\n").encode()


def resolve(src,key):
    # Resolve with the tested launcher, including its duplicate-file checks.
    code = "import sys;sys.path.insert(0,'scripts');import local;print(local.resolve_model(sys.argv[1]))"
    path = Path(sp.check_output([sys.executable,"-BS","-c",code,MODELS[key]],cwd=src,text=True).strip())
    name,size,_ = WEIGHTS[key]
    need(path.name==name and path.samefile(src/"models"/MODELS[key]/name) and path.stat().st_size==size,
         "Different GGUF or location")
    return path


def publish(path,data):
    with path.open("xb") as f:
        f.write(data)
    need(path.read_bytes()==data, "Readback changed")


def collect(args,src,pins,proof,fallback):
    phase = "avx2" if getattr(args,"avx2",False) else args.action
    key = next(k for k,name in MODELS.items() if args.model in (k,name))
    out = args.out
    rejected = out.with_suffix(".rejected.json")
    need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS and
         all(not os.path.lexists(x) for x in (out,rejected)), "Run on CPUs 0,2,4 with a fresh output path")
    snapshot(src,pins)
    config = settings(key,phase,pins)
    model = resolve(src,key)
    doc = dict(config=config,phase=phase,launches=[])
    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",
               **controls(phase))
    if phase=="time":
        for mode,raw in (("check",proof),("avx2",fallback)):
            r = validate(raw,pins)
            need(r["config"]["key"]==key and r["phase"]==mode,"Wrong prerequisite")
    try:
        with model.open("rb") as file:
            fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            need(file_digest(file,"sha256").hexdigest()==config["sha256"],"GGUF digest")
            def state(s):
                return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
            initial = state(os.fstat(file.fileno()))
            for i,arm in schedule(phase):
                argv = command(key,arm)
                probe = arm=="probe"
                cmd = ["-c",PROBE,*argv[1:]] if probe else argv
                need(state(model.stat())==initial and sorted(os.sched_getaffinity(0))==CPUS,"Model or affinity changed")
                run = transfer([sys.executable,"-B",*cmd],src,env,probe)
                run.update(pair=i,arm=arm,command=argv)
                doc["launches"].append(run)
                check_entry(run,phase,key,i,arm)
            need(state(model.stat())==initial,"Changed model")
        snapshot(src,pins)
        doc["summary"] = analyze(doc,pins,proof,fallback)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        publish(rejected,encode(doc))
        raise
    publish(out,raw)
    sys.stdout.buffer.write(console(doc))


def main():
    parser = ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action",required=True)
    for verb in ("prepare","preflight","check","time","audit"):
        p = cmds.add_parser(verb)
        p.add_argument("--pins",type=Path,required=True)
        if verb!="audit":
            p.add_argument("--source",type=Path,required=True)
        if verb in ("prepare","preflight"):
            p.add_argument("--server-sha",required=True)
            continue
        p.add_argument("--out",type=Path,required=True)
        if verb!="audit":
            p.add_argument("--model",choices=(*MODELS,*MODELS.values()),required=True)
        if verb=="check":
            p.add_argument("--avx2",action="store_true")
        if verb in ("time","audit"):
            for flag in ("--proof","--fallback"):
                p.add_argument(flag,type=Path,required=verb=="time")
    args = parser.parse_args()
    if args.action=="audit":
        pins = args.pins.read_bytes()
    else:
        src = args.source.resolve(strict=True)
    if args.action in ("prepare","preflight"):
        pins = prepare(src,args.pins.parent,args.server_sha)
        if args.action=="prepare":
            publish(args.pins,pins)
        else:
            need(args.pins.read_bytes()==pins, "Changed launch pins")
            for key in MODELS:
                resolve(src,key)
                settings(key,"check",pins)
                historical(key)
            compile(PROBE,"control","exec")
        print("PASS",args.action,digest(pins))
        return
    proof,fallback = [p.read_bytes() if (p:=getattr(args,k,None)) else None for k in ("proof","fallback")]
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,proof,fallback)))
    else:
        collect(args,src,args.pins.read_bytes(),proof,fallback)


if __name__=="__main__":
    main()
