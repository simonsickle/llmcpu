"""Check GPT-OSS recent expert page scans on the pinned one-token read-ahead case.

Each live launch advises away only the owned, locked, SHA-checked private model.
Run on a quiet Linux machine with CPUs 0, 2 and 4 and no other model readers.
"""
from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
DESKTOP = Path("results/desktop")
ROOT = next(r for r in HERE.parents if (r/DESKTOP/"read-ahead/team/serve/team_protocol.py").is_file())
SOURCE = ROOT/"results/desktop/batching/prefix-blocks/dense/partial/launch.sha256"
CSV_FILES = {
    "scripts/table_prompts.py":"dfedda06828c9ba935176f2daabe218f486c6719a17a34399d430cf55d666e18",
    "tests/test_table_prompts.py":"8ac33f115290eb33358933e221688c3e4912e1573456856b90606bb15ea3286f",
}
GAPS = ROOT/DESKTOP/"batching/eight/gaps/command/source.sha256"
Q4 = ROOT/DESKTOP/"avx512/q4-decode/four/after.sha256"
PROTOCOL = ROOT/DESKTOP/"read-ahead/team/serve/team_protocol.py"

# Keep the previous model, cold reader, exact output and page-volume checks.
code = PROTOCOL.read_bytes()
if sha256(code).hexdigest()!="ae7dc75ca3b705dc2474971aa81a54dce8409d47dcebeffce1b4eaddbce51e4c":
    raise ValueError("Different read-ahead protocol")
p = ModuleType("team_protocol")
p.__file__ = str(PROTOCOL)
exec(compile(code,p.__file__,"exec"),p.__dict__)
need,eq,digest,encode,ledger = p.need,p.eq,p.digest,p.encode,p.ledger
DRIVER = "driver/recent.py"
BINARY = p.SERVER
VOCAB = 201088
ADDED = "src/desktop/raw_recent.hpp"
CHANGED = {"src/desktop/"+k for k in ("CMakeLists.txt","raw_demand.hpp","raw_recent.hpp","weights.cpp")}
HEAD = "llmcpu raw GGUF recent "
RECENT = re.compile(HEAD+r"mode ([12]) follow ([01]) keep ([01]) layers 24 runs (\d+) windows (\d+) "
                         r"candidates (\d+) skip (\d+) missed (\d+) candidate_bytes (\d+) missed_bytes (\d+)",re.ASCII)
MODE = {"layer":None,"observe":"observe","active":"1"}
ORDER = ["layer","active","active","layer","layer","active"]
PHASES = ("check","time")
MIN_BYTES = 24*4*p.EXPERT
STRIDE = p.EXPERT//3
PRIMARY = "repeat_decode_s"
MIN_STEPS = 3
IO = p.IO
EXTRA = ["--no-log-prefix","--no-log-timestamps"]


def table(raw):
    rows = {k:h for h,k in (s.split("  ",1) for s in raw.decode().splitlines())}
    need(all(re.fullmatch(r"[0-9a-f]{64}",h) and re.fullmatch(r"[.\w/-]+",k,re.ASCII) and
             ".." not in Path(k).parts and not Path(k).is_absolute() and str(Path(k))==k
             for k,h in rows.items()) and ledger(rows)==raw,"Source inventory")
    return rows


def identity(pins):
    files = table(pins)
    server = files.pop(BINARY)
    driver = files.pop(DRIVER)
    original = SOURCE.read_bytes()
    need(digest(original)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146","Parent inventory")
    old = table(original)
    names = {k for k in old if not k.startswith(("build/","driver/"))}
    need(len(names)==352,"Historical source inventory")
    names.update(CSV_FILES)
    gaps = {"src/desktop/"+k for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")}
    need(ledger(CSV_FILES)==(SOURCE.parent.parent/"long/focus/after.sha256").read_bytes() and
         CSV_FILES.items()<=files.items(),"Changed CSV command or tests")
    parent = table(GAPS.read_bytes())
    q4 = table(Q4.read_bytes())
    need(len(names)==354 and set(parent)==names|gaps and len(q4)==6 and q4.items()<=parent.items(),
         "Need the released slot scheduler with the four-row decoder")
    need(set(files)==parent.keys()|{ADDED} and driver==digest(Path(__file__).read_bytes()) and
         {k for k,h in files.items() if parent.get(k)!=h}==CHANGED,
         "Wrong source or controller")
    for name in ("bench_gguf_reads","bench_reads","bench_desktop","check_desktop","weight_cache"):
        k = "scripts/"+name+".py"
        need(old[k]==files[k],"Changed measurement or cold-file helper "+k)
    return dict(server=server,driver=driver,source=digest(ledger(files)),launch=digest(pins),
                base=digest(ledger(parent)))


def snapshot(root,pins):
    identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Expected one executable")
    for key,h in table(pins).items():
        if key!=DRIVER:
            need(digest((root/key).read_bytes())==h,"Changed file "+key)


def prepare(root,folder,server):
    before,after,edits = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    need(ledger(before)==GAPS.read_bytes(),"Wrong production base")
    need(after.keys()-before.keys()=={ADDED} and before|edits==after and CHANGED==edits.keys()
         and all(before.get(k)!=h for k,h in edits.items()),"Expected three edits and one new header")
    pins = ledger(after|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


@lru_cache(None)
def reference():
    ref = p.reference("tiny")
    eq(ref["logical"],[24*4*p.EXPERT]*16,"Expected four selected experts per layer")
    eq([ref["input_sha256"],ref["output_sha256"]],
       ["da07ad0b3cf2351fc55fff2a6d989e8d39d25f4beef4fd9a4ed0770233de7120",
        "f47855472ad29bf5c980fada7be748dc53a7275ea8c7af4af0fdac2d8d87200d"],
       "Different historical one-token prompt or response")
    return ref


def schedule(phase):
    need(phase in PHASES,"Unknown phase")
    if phase=="check":
        return [list(MODE)]
    return [[first,"active" if first=="layer" else "layer"] for first in ORDER]


def config(phase,pins):
    return dict(model=p.MODEL,model_sha256=p.MODEL_SHA,model_bytes=p.SIZE,case="tiny",
                context=2048,steps=p.STEPS,threads=3,cpus=p.CPUS,mask=p.MASK,weights="stream-gguf",
                drop_gguf=True,page_bytes=4096,order=schedule(phase),build=identity(pins),
                minimum_bytes=MIN_BYTES,minimum_steps=MIN_STEPS,primary=PRIMARY,**reference())


def controls(phase,arm):
    opts = p.controls("tiny","layer")
    del opts["LLMCPU_RAW_TEAM"]
    if MODE[arm] is not None:
        opts["LLMCPU_RAW_RECENT"] = MODE[arm]
    if phase=="check":
        opts.update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
    return opts


def windows(lines,arm):
    stats = p.trace({"case":"tiny",**reference()},"layer",[s for s in lines if not s.startswith(HEAD)])
    if arm=="layer":
        need(not any(s.startswith(HEAD) for s in lines),"Active baseline")
        return [],stats
    rows = []
    trace = iter(s for s in lines if s.startswith("llmcpu raw GGUF "))
    for i,hints in enumerate(stats["hints"]):
        m = RECENT.fullmatch(next(trace,""))
        need(m and p.DEMAND.fullmatch(next(trace,"")),"Missing singleton schedule or demand report")
        mode,follow,keep,runs,n,candidates,skip,missed,total,lost = map(int,m.groups())
        # Each projection has 4 selected experts per layer. A run of k
        # adjacent experts has 2*k+1 windows for every possible page skew.
        # All three siblings have identical active masks and matching runs.
        span_count = n-2*(MIN_BYTES//STRIDE)
        other = span_count-runs
        need(mode==(1 if arm=="observe" else 2) and 72<=span_count<=288 and span_count%3==runs%3==0
             and 0<=runs<=span_count and total%p.EXPERT==0
             and runs*STRIDE<=total<=4*runs*STRIDE
             and other*STRIDE<=MIN_BYTES-total<=4*other*STRIDE
             and candidates==2*(total//STRIDE)+runs and candidates<=n,
             "Invalid contiguous expert coverage")
        # History never crosses the prompt boundary. A major fault, timeout
        # or discontinuity may cancel eligibility despite the previous keep.
        need(keep==int(not hints) and (follow or not candidates)
             and (not follow or (i%8 and rows[i-1]["keep"])),"Unexpected history reuse")
        need(skip==(candidates if mode==2 else 0) and missed<=candidates-skip
             and missed*(STRIDE-2*p.WINDOW)<=lost<=min(total,hints,missed*p.WINDOW)
             and (mode==1 or hints<=MIN_BYTES-total),"Wrong observed misses or skipped windows")
        rows.append(dict(follow=follow,keep=keep,runs=runs,windows=n,candidates=candidates,
                         skip=skip,missed=missed,candidate_bytes=total,missed_bytes=lost))
    need(next(trace,None) is None and len(rows)==16,"Unexpected number of events")
    eq([x["windows"] for x in rows[:8]],[x["windows"] for x in rows[8:]],"Different repeat windows")
    return rows,stats


def coverage(rows,stats):
    def subset(a,b):
        group = rows[a:b]
        fields = "follow keep runs windows candidates skip missed candidate_bytes missed_bytes".split()
        out = {k:sum(x[k] for x in group) for k in fields}
        out.update(steps=sum(x["candidates"]>0 for x in group),routes=24*(b-a),graphs=b-a,
                   hints=sum(stats["hints"][a:b]))
        return out
    return dict(first_graph=subset(0,1),decode=subset(1,8),repeat_first_graph=subset(8,9),
                repeat_decode=subset(9,16),repeat=subset(8,16))


def gate(launches):
    # The seven steps after the first token of the repeat set eligibility.
    # The observer runs the original mincore and advice for every candidate.
    _,observe,active = launches
    eq([x["arm"] for x in launches],["layer","observe","active"],"Check mode order")
    if observe["coverage"]["repeat"]["missed"] or not active["coverage"]["repeat_decode"]["skip"]:
        return False
    for entry in (observe,active):
        c = entry["coverage"]["repeat_decode"]
        if c["candidate_bytes"]<MIN_BYTES or c["steps"]<MIN_STEPS:
            return False
    return True


def score_lines(lines,outputs):
    # Check the view, FP32 row and native token in order against the HTTP IDs.
    it = iter(line for line in lines if line.startswith(("llmcpu slots ","llmcpu delivered ")))
    result = []
    for tokens in outputs:
        scores = []
        for i,tok in enumerate(tokens):
            pp = int(i==0)
            need(next(it,None)==f"llmcpu slots view 0 1 0 {i} {pp} 1 {pp}","Unexpected singleton view")
            key = f"llmcpu slots scores 0 {i} {pp} {VOCAB} "
            line = next(it,"")
            need(line.startswith(key) and re.fullmatch("[0-9a-f]{64}",line[len(key):]),"Score position or width")
            scores.append(line[len(key):])
            need(next(it,None)==f"llmcpu delivered {tok}","HTTP/native ID mismatch")
        result.append(scores)
    need(next(it,None) is None,"Unexpected score or delivery event")
    return result


def validate_launch(entry,phase,arm,proof):
    fields = "arm cpus resident status flags controls pool rows events coverage costs".split()
    eq(sorted(entry),sorted(fields),"Launch fields")
    eq([entry[k] for k in ("arm","cpus","resident","flags","controls","pool")],
       [arm,p.CPUS,0,p.FLAGS+EXTRA,controls(phase,arm),p.POOL],"Layout, affinity, residency or process")
    need(type(entry["status"]) is int and entry["status"] in (0,-15),"Server did not stop cleanly")
    rows,stats = windows(entry["events"],arm)
    eq(coverage(rows,stats),entry["coverage"],"Incorrect coverage totals")
    need(len(entry["rows"])==2,"Missing repeat")
    ref = reference()
    timed = phase=="time"
    costs = p.costs(ref,entry["costs"],stats) if timed else {}
    if not timed:
        need(entry["costs"] is None,"Proof must not count toward timing")
    for j,record in enumerate(entry["rows"]):
        base = dict(prompt_tokens=1,cache=0,output_tokens=8,stop="limit",input_sha256=ref["input_sha256"],
                    output_sha256=ref["output_sha256"])
        scores = record["scores"]
        if timed:
            key = ("first","repeat")[j]
            arrival = record["arrival_s"]
            need(len(arrival)==8 and all(p.positive(x) for x in arrival) and
                 all(x<=y for x,y in zip(arrival,arrival[1:])) and arrival[-1]>arrival[0] and
                 arrival[0]==entry["costs"][key]["ttft_s"] and arrival[-1]<=entry["costs"][key]["wall_s"],
                 "Invalid stream clocks")
            costs[key+"_decode_s"] = arrival[-1]-arrival[0]
            need(scores==[],"Score traces in timed launch")
        else:
            need(record["arrival_s"]==[] and len(scores)==8 and
                 all(re.fullmatch("[0-9a-f]{64}",s) for s in scores),"Missing or malformed FP32 vector")
            eq(scores,proof["rows"][0]["scores"],"Score trajectory changed")
        eq(record,base|dict(scores=scores,arrival_s=record["arrival_s"]),"Input, output or cache changed")
    return costs


def summary(doc):
    phase = doc["phase"]
    launches = doc["launches"]
    order = schedule(phase)
    arms = [arm for group in order for arm in group]
    need(len(launches)==len(arms),"Incomplete launches")
    values = [validate_launch(row,phase,arm,launches[0]) for row,arm in zip(launches,arms,strict=True)]
    # Same projection window count at each position across launches,
    # independent of how many of those windows still reside in memory.
    traces = [[int(m[5]) for s in entry["events"] if (m:=RECENT.fullmatch(s))]
              for entry in launches if entry["arm"]!="layer"]
    need(all(x==traces[0] for x in traces),"Different projection windows between launches")
    if phase=="check":
        return dict(fp32_per_arm=16*VOCAB,gate_open=gate(launches),
                    coverage={x["arm"]:x["coverage"] for x in launches})
    result = {}
    first = [a[0] for a in order]
    for key in (PRIMARY,"first_decode_s","launch_ttft_s","launch_wall_s","first_wall_s","repeat_wall_s"):
        pairs = [{x:values[2*i+j][key] for j,x in enumerate(group)} for i,group in enumerate(order)]
        ratios = [q["layer"]/q["active"] for q in pairs]
        result[key] = dict(layer=median(q["layer"] for q in pairs),active=median(q["active"] for q in pairs),
                           ratios=ratios,paired=median(ratios),wins=sum(r>1 for r in ratios),
                           layer_first=median(r for r,k in zip(ratios,first) if k=="layer"),
                           active_first=median(r for r,k in zip(ratios,first) if k=="active"),
                           combined=sum(q["layer"] for q in pairs)/sum(q["active"] for q in pairs))
    for key in ("launch_read_bytes","launch_major_faults","repeat_read_bytes","repeat_major_faults"):
        result[key] = {arm:median(v[key] for v,a in zip(values,arms) if a==arm) for arm in ("layer","active")}
    active = [r["coverage"] for r in launches if r["arm"]=="active"]
    result["active_coverage"] = active
    return result


def prerequisite(pins,proof):
    need(proof is not None,"Timing requires the checked launch")
    report = validate(proof,pins)
    need(report["phase"]=="check" and report["summary"]["gate_open"],"Warm repeat gate closed")
    return digest(proof)


def validate(raw,pins,proof=None):
    doc = json.loads(raw)
    phase = doc["phase"]
    eq(sorted(doc),sorted(("phase","config","launches","summary","proof_sha256")),"Unexpected report fields")
    eq(doc["config"],config(phase,pins),"Changed trial controls")
    if phase=="check":
        need(proof is None and doc["proof_sha256"] is None,"Unexpected prerequisite")
    else:
        need(doc["proof_sha256"]==prerequisite(pins,proof),"Proof changed")
    eq(doc["summary"],summary(doc),"Different results")
    need(raw==encode(doc),"Different report bytes")
    return doc


def progress(i,row):
    counts = row["coverage"]
    if row["arm"]=="layer":
        return f"{i+1} layer current-layer control"
    d=counts["repeat_decode"]
    return (f"{i+1} {row['arm']} repeat {d['candidate_bytes']} bytes in {d['steps']}/7 steps, "
            f"{d['candidates']} candidate windows, {d['skip']} skipped, {d['missed']} observed misses")


def end(doc):
    return "PASS "+doc["phase"]+" "+digest(encode(doc))


def console(doc):
    return ("\n".join([*(progress(i,x) for i,x in enumerate(doc["launches"])),end(doc),""])).encode()


def helpers(root):
    sys.path.insert(0,str(root/"scripts"))
    import bench_gguf_reads as b
    import bench_reads,bench_desktop,local,weight_cache
    for module in (b,bench_reads,bench_desktop,local,weight_cache):
        need(Path(module.__file__).resolve().parent==root/"scripts","Wrong helper")
    model = local.resolve_model("gpt-oss-20b")
    need(local.ROOT==root and local.runtime("cpu",None,{})==root/BINARY and
         model.name==p.MODEL and model.samefile(root/"models/gpt-oss-20b"/p.MODEL) and
         model.stat().st_size==p.SIZE and b.PROMPTS["tiny"]=="The" and
         b.fetch_desktop.PACKAGES[b.MODEL][2][p.MODEL]==p.MODEL_SHA and
         b.fetch_desktop.SINGLE_FILE_BYTES[b.MODEL]==p.SIZE,"Wrong model or server")
    return b,model


def stream(local,client,row,timed):
    # Keep the exact historical measure_pair call. The timestamp supplied by
    # local.events already precedes JSON parsing in both arms.
    original = local.events
    outputs = []
    def capture(who,route,data):
        need(who is client and route=="/completion","Unexpected server call")
        eq(data,dict(prompt="The",temperature=0,seed=1,n_predict=8,ignore_eos=True,
                     cache_prompt=False,return_tokens=True),"Different completion request")
        ids,arrival,final = [],[],None
        for when,part in original(who,route,data):
            need(final is None and part["index"]==0 and part["id_slot"] in (-1,0),"Stream association")
            ids.extend(part["tokens"])
            arrival.extend([when]*len(part["tokens"]))
            if part["stop"]:
                final = part
            yield when,part
        need(final and final["id_slot"]==0 and not final["truncated"],"Incomplete request")
        settings = final["generation_settings"]
        t = final["timings"]
        need(settings["temperature"]==0 and settings["ignore_eos"] is True and
             settings["n_predict"]==8 and not settings["backend_sampling"] and not t.get("draft_n") and
             len(ids)==8 and all(type(k) is int and 0<=k<VOCAB for k in ids),"Different sampler or draft")
        outputs.append(ids)
        row["rows"].append(dict(prompt_tokens=t["prompt_n"],cache=t.get("cache_n",0),
                                stop=final["stop_type"],output_tokens=t["predicted_n"],
                                output_sha256=digest(json.dumps(ids,separators=(",",":")).encode()),
                                arrival_s=arrival if timed else [],scores=[]))
    return patch.object(local,"events",capture),outputs


def launch(root,b,model,phase,arm,row,dry=False):
    local = b.local
    class Dry(Exception):
        pass
    popen = sp.Popen
    children = []
    def spawn(cmd,*args,**kw):
        need(not children and not args and cmd[:3]==[str(root/BINARY),"-m",str(model)],"Server executable")
        flags = list(cmd[3:])
        i = flags.index("--port")+1
        need(flags[i].isdecimal() and 0<int(flags[i])<65536,"Server port")
        flags[i] = "PORT"
        switches = {k:v for k,v in kw["env"].items() if k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
        eq(flags,p.FLAGS+EXTRA,"Unexpected server command")
        eq(switches,controls(phase,arm),"Unexpected CPU controls "+str(sorted(switches)))
        if dry:
            raise Dry
        row.update(flags=flags,controls=switches)
        proc = popen(cmd,**kw)
        children.append(proc)
        return proc

    timed = phase=="time"
    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")
    if "TMPDIR" in os.environ:
        env["TMPDIR"] = os.environ["TMPDIR"]
    if MODE[arm] is not None:
        env["LLMCPU_RAW_RECENT"] = MODE[arm]
    if not timed:
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(sp,"Popen",spawn), \
             local.running(model,"cpu",3,2048,mask=p.MASK,batch_threads=3,batch_mask=p.MASK,bench=True,
                           weights="stream-gguf",tuned_ops=True,extra=EXTRA,record_ids=not timed) as client:
            need(not dry and client.pid==children[0].pid and client.checkpoints_disabled and
                 client.weights=="stream-gguf" and os.path.samefile(root/BINARY,f"/proc/{client.pid}/exe"),
                 "Wrong launch")
            row.update(cpus=sorted(os.sched_getaffinity(client.pid)),pool=client.batch,rows=[])
            eq([row["cpus"],row["pool"]],[p.CPUS,p.POOL],"CPU placement")
            observe,outputs = stream(local,client,row,timed)
            with observe:
                result = b.measure_pair(client,"The",8)
            need(len(outputs)==2 and children[0].poll() is None and
                 sorted(os.sched_getaffinity(client.pid))==p.CPUS,"Server moved or stopped")
    except Dry:
        need(dry,"Unexpected dry launch")
        return
    lines = client.evidence
    forbidden = ("using device CUDA","offloaded ","llmcpu profile ","llmcpu selected expert read-ahead",
                 "llmcpu prefix ","llmcpu indexed ","llama_moe_cache:")
    need(not any(bad in s for bad in forbidden for s in lines),"Wrong CPU, cache, or operator set")
    b.proof(lines,"layer",8,cold=True)
    row.update(events=p.events(lines),status=children[0].returncode,costs=result if timed else None)
    need(result["input_sha256"]==reference()["input_sha256"],"Prompt changed")
    rows,stats = windows(row["events"],arm)
    row["coverage"] = coverage(rows,stats)
    vectors = score_lines(lines,[] if timed else outputs)
    for j,(data,label) in enumerate(zip(row["rows"],("first","repeat"),strict=True)):
        data["input_sha256"] = result["input_sha256"]
        need(data["output_sha256"]==result[label]["output_sha256"],"HTTP output digest changed")
        if timed:
            times = data["arrival_s"]
            data["arrival_s"] = [result[label]["ttft_s"]+(t-times[0]) for t in times]
        else:
            data["scores"] = vectors[j]


def preflight(root):
    b,model = helpers(root)
    reference()
    with patch.object(b.local.socket,"socket") as sock:
        sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1",32001)
        for phase in PHASES:
            for arm in MODE:
                if phase=="check" or arm!="observe":
                    launch(root,b,model,phase,arm,{},dry=True)


def collect(root,pins,phase,path,proof):
    snapshot(root,pins)
    rejected = path.with_suffix(".rejected.json")
    need(path.parent.is_dir() and not any(os.path.lexists(f) for f in (path,rejected)),"New output path required")
    b,model = helpers(root)
    need(sys.platform=="linux" and os.sysconf("SC_PAGE_SIZE")==4096,"Expected 4 KiB pages on Linux")
    link = prerequisite(pins,proof) if phase=="time" else None
    doc = dict(config=config(phase,pins),phase=phase,proof_sha256=link,launches=[],summary={})
    paths = [model,Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]
    def state():
        eq(sorted(os.sched_getaffinity(0)),p.CPUS,"Use CPUs 0, 2 and 4")
        return [(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns) for x in map(Path.stat,paths)]
    baseline = state()
    try:
        # Only this one private 11.28 GiB GGUF, held under the existing
        # exclusive advisory lock, can be evicted by the benchmark.
        with b.owned_gguf(model,p.MODEL_SHA,p.SIZE,True) as cold:
            for group in schedule(phase):
                for arm in group:
                    need(state()==baseline,"Changed executable, model or source")
                    row = dict(arm=arm,resident=cold())
                    doc["launches"].append(row)
                    launch(root,b,model,phase,arm,row)
                    need(state()==baseline,"Changed executable, model or source")
                    validate_launch(row,phase,arm,doc["launches"][0])
                    print(progress(len(doc["launches"])-1,row),flush=True)
        snapshot(root,pins)
        doc["summary"] = summary(doc)
        raw = encode(doc)
        validate(raw,pins,proof)
    except BaseException as exc:
        doc["rejection"] = type(exc).__name__
        with rejected.open("xb") as f:
            f.write(encode(doc))
        raise
    with path.open("xb") as f:
        f.write(raw)
    print(end(doc),flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight","check","time","audit","gate"):
        sub = verbs.add_parser(action)
        sub.add_argument("--pins",required=True,type=Path)
        if action not in ("audit","gate"):
            sub.add_argument("--source",required=True,type=Path)
        if action in ("prepare","preflight"):
            sub.add_argument("--server-sha",required=True)
        else:
            sub.add_argument("--out",required=True,type=Path)
        if action in ("time","audit"):
            sub.add_argument("--proof",required=action=="time",type=Path)
    args = cli.parse_args()
    root = args.source.resolve(strict=True) if hasattr(args,"source") else None
    if args.action in ("prepare","preflight"):
        pins = prepare(root,args.pins.parent,args.server_sha)
        if args.action=="prepare":
            with args.pins.open("xb") as f:
                f.write(pins)
        else:
            need(args.pins.read_bytes()==pins,"Different launch manifest")
            preflight(root)
        print("PASS",args.action,digest(pins))
        return
    pins = args.pins.read_bytes()
    proof = args.proof.read_bytes() if getattr(args,"proof",None) else None
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,proof)))
    elif args.action=="gate":
        doc = validate(args.out.read_bytes(),pins)
        print("OPEN" if doc["summary"]["gate_open"] else "CLOSED")
    else:
        collect(root,pins,args.action,args.out,proof)


if __name__=="__main__":
    main()
