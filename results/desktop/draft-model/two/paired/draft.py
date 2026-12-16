"""Compare direct, eager and paired Qwen3 CPU generation with one draft token."""
from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
import gzip
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = "f5c7f3a56db8be5b430eef55f6fabcee6600cffdf34238fef3ab2b3fa52135f9"
SOURCE = "fd77c7dccb9566c55faeac4214e45723a7c40c31dc3d672995f9c715df7f7eaf"
NEW = "src/desktop/simple_pair.cmake"
BEFORE = {
    "src/desktop/CMakeLists.txt":"64a49a5576e4bd04ad6a267da71c6abf4205d35d72927361528d0531b1377653",
    "src/desktop/simple_kv.cmake":"5403d8af5cbc8d8460e0e53c77f7762aca598091a8465cb76f41de821cd13443",
    "src/desktop/simple_kv.hpp":"31e174a7ee91211f4fb7d06fdef658b4aeb5d3d32bca7617bbe5f3907aa10545",
    "tests/simple_kv.inc":"e412eea084a1e72a9ede040549fd6dd6276b456dc6bd086bc84def4a1666b392",
}
DRIVER,TRACE_DRIVER = "driver/draft.py","driver/trace.py"
FILES = {DRIVER:HERE/"draft.py",TRACE_DRIVER:HERE/"trace.py"}
TRACE = FILES[TRACE_DRIVER].read_bytes()
trace = ModuleType("draft_trace")
trace.__file__ = str(FILES[TRACE_DRIVER])
exec(compile(TRACE,trace.__file__,"exec"),trace.__dict__)
g = trace.g
need,same,digest,encode,table,ledger = g.need,g.same,g.digest,g.encode,g.table,g.ledger
TOOL_HASHES = {DRIVER:digest(FILES[DRIVER].read_bytes()),TRACE_DRIVER:digest(TRACE)}
BINARY,CPUS,WIDTH = g.BINARY,trace.CPUS,trace.WIDTH
QUESTIONS,STEPS,ARMS = trace.QUESTIONS,trace.STEPS,trace.ARMS
MODELS = dict(
    target=dict(model=g.MODELS["q3"],filename=g.FILES["q3"][0],bytes=g.FILES["q3"][1],sha256=g.FILES["q3"][2]),
    draft=dict(model="qwen3-0.6b",filename="qwen3-proposal.gguf",bytes=396704416,
               sha256="15e434d8ddf0af38fe3f7003af6ce6eac4edada6df34324aa45979f9cc79f02e"))
PHASES = ("check","avx2","time")
TASKS = ("prose","code","copy")
# Each arm occupies every launch position twice. Each pair of arms
# runs in both orders three times, with each directed edge twice.
PERMUTATIONS = ("ABC","BCA","CAB","CBA","ACB","BAC")
LABELS = dict(zip("ABC",ARMS,strict=True))
ORDER = tuple(tuple(LABELS[c] for c in word) for word in PERMUTATIONS)


def identity(pins):
    files=table(pins)
    need({*FILES,BINARY,NEW,*BEFORE}<=files.keys(),"Missing launch input")
    server=files.pop(BINARY)
    for key,path in FILES.items():
        need(files.pop(key)==TOOL_HASHES[key]==digest(path.read_bytes()),"Changed driver "+key)
    need(len(files)==361 and digest(ledger(files))==SOURCE and
         all(files[k]!=v for k,v in BEFORE.items()),"Different paired source")
    files.pop(NEW)
    need(digest(ledger(files|BEFORE))==PARENT,"Different release parent")
    return dict(server_sha256=server,source_sha256=SOURCE,pins_sha256=digest(pins),
                driver_sha256=TOOL_HASHES[DRIVER],trace_sha256=TOOL_HASHES[TRACE_DRIVER])


def make_pins(folder,server):
    parent,code,changed=(table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(parent))==PARENT and set(changed)=={NEW,*BEFORE} and
         parent|changed==code,"Wrong source or patch")
    pins=ledger(code|{BINARY:server}|TOOL_HASHES)
    need(identity(pins)["server_sha256"]==server,"Different server hash")
    return pins


def snapshot(root,pins):
    stamp=identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed Linux server")
    for key,h in table(pins).items():
        if key not in FILES:
            need(digest((root/key).read_bytes())==h,"Different deployment file "+key)
    return stamp


def config(pins,phase):
    need(phase in PHASES,"Unknown phase")
    models={k:dict(v) for k,v in MODELS.items()}
    return dict(**identity(pins),**models,phase=phase,avx2=phase=="avx2",timed=phase=="time",
                width=WIDTH,weights="mapped",context=2048,ubatch=512,threads=3,mask="0x15",cpus=list(CPUS),
                questions_sha256=digest(encode(QUESTIONS)),steps=dict(STEPS),arms=dict(ARMS),
                rounds=len(ORDER) if phase=="time" else 0)


def schedule(phase):
    need(phase in PHASES,"Unknown schedule")
    if phase!="time":
        return [(0,i,a) for i,a in enumerate(ARMS)]
    return [(r,i,a) for r,row in enumerate(ORDER,1) for i,a in enumerate(row)]


def prerequisites(phase,pins,proof,fallback):
    if phase!="time":
        need(proof is None and fallback is None,"Diagnostics take no prerequisites")
        return {},None,None
    need(type(proof) is bytes and type(fallback) is bytes,"Missing prior diagnostics")
    auto,restricted=(validate(raw,pins) for raw in (proof,fallback))
    need((auto["phase"],restricted["phase"])==("check","avx2"),"Wrong diagnostic order")
    # Compare live clocks with the automatic CPU's own score-checked answers
    # and proposal decisions. Each CPU setting has its own greedy baseline.
    answers={}
    for e in auto["launches"]:
        trace.verify_launch(auto["config"],e,e["arm"],answers)
    return answers,digest(proof),digest(fallback)


def metrics(rows,counts):
    """Sum request intervals only. Warm and reset calls never enter rates."""
    result={}
    for row,work in zip(rows,counts,strict=True):
        if row["name"] not in TASKS:
            continue
        c=row["clock"]
        first,last=c["arrivals_ns"][0],c["arrivals_ns"][-1]
        n=len(row["tokens"])
        # With one proposal and a reserved bonus position each acceptance
        # saves exactly one target call. No scores are logged during timing.
        result[row["name"]]=dict(wall_ns=c["end_ns"]-c["start_ns"],ttft_ns=first-c["start_ns"],
                                 decode_ns=last-first,outputs=n,continuations=n-1,views=n-work["accepted"],
                                 **{k:work[k] for k in ("offered","accepted","paired","draft_us","verify_us")})
    need(tuple(result)==TASKS,"Wrong measured requests")
    result["total"]={k:sum(row[k] for row in result.values()) for k in result[TASKS[0]]}
    return result


def analyze(doc,pins,proof=None,fallback=None):
    need(type(doc) is dict and set(doc)=={"config","phase","proof_sha256","fallback_sha256","launches","summary"},
         "Report fields")
    phase=doc["phase"]
    m=config(pins,phase)
    same(doc["config"],m,"Different launch configuration")
    answers,p,f=prerequisites(phase,pins,proof,fallback)
    same([doc["proof_sha256"],doc["fallback_sha256"]],[p,f],"Different prerequisite digests")
    runs=doc["launches"]
    need(type(runs) is list and len(runs)==len(schedule(phase)),"Unexpected launch count")
    launches=[]
    end=0
    for e,(round_id,place,arm) in zip(runs,schedule(phase),strict=True):
        need(type(e) is dict,"Missing launch evidence")
        same([e.get("round"),e.get("place"),e.get("arm")],[round_id,place,arm],"Launch order")
        counts=trace.verify_launch(m,e,arm,answers)
        measurements=None
        if m["timed"]:
            for row in e["rows"]:
                clock=row["clock"]
                need(clock["start_ns"]>end,"Overlapping or repeated request intervals")
                end=clock["end_ns"]
            measurements=metrics(e["rows"],counts)
        launches.append(dict(round=round_id,place=place,arm=arm,counts=counts,metrics=measurements))
    first=runs[0]["rows"]
    total=sum(len(row["tokens"]) for row in first)
    return dict(requests=len(first),prompts=sum(len(row["ids"]) for row in first),outputs=total,
                fp32=0 if m["timed"] else WIDTH*total,evaluated=sum(STEPS[k] for k in TASKS),launches=launches)


def validate(raw,pins,proof=None,fallback=None):
    doc=json.loads(raw)
    need(raw==encode(doc),"Noncanonical evidence")
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Changed measurement or counts")
    return doc


def line(e):
    measured=[r for r in e["rows"] if r["name"] in TASKS]
    offered=sum(r["draft_n"] for r in measured)
    kept=sum(r["draft_n_accepted"] for r in measured)
    tokens=sum(len(r["tokens"]) for r in measured)
    result=f"{e['round']} {e['place']} {e['arm']} {tokens} outputs accepted {kept}/{offered}"
    if e["round"]:
        elapsed=sum(r["clock"]["end_ns"]-r["clock"]["start_ns"] for r in measured)
        result+=f" wall_ns {elapsed}"
    return result


def console(doc):
    lines=[line(e) for e in doc["launches"]]
    amount=(f"{len(ORDER)} rounds" if doc["phase"]=="time" else f"{doc['summary']['fp32']} FP32")
    lines.append(f"PASS {doc['phase']} {amount} {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


class DryStop(BaseException):
    pass


def launch(root,local,models,m,arm,round=0,place=0,dry=False):
    """Run a single server, recording its exact launcher controls before spawning."""
    binary=root/BINARY
    target,draft=models["target"],models["draft"]
    cap=ARMS[arm]
    e=dict(round=round,place=place,arm=arm,cap=cap)
    popen=sp.Popen
    spawned=[]

    def start(cmd,*args,**kwargs):
        need(not spawned and cmd[:3]==[str(binary),"-m",str(target)],"Wrong binary or target")
        flags=cmd[3:]
        i=flags.index("--port")+1
        need(i<len(flags) and flags[i].isdecimal() and 0<int(flags[i])<65536,"Loopback port")
        flags[i]="PORT"
        if cap:
            i=flags.index("--spec-draft-model")+1
            need(i<len(flags) and flags[i]==str(draft),"Wrong draft model")
            flags[i]="DRAFT"
        controls={k:v for k,v in kwargs["env"].items() if k.startswith(("LLMCPU_","LLAMA_","GGML_"))
                  and k!="LLAMA_API_KEY"}
        same(dict(flags=flags,controls=controls),trace.contract(m,arm),
             f"Launcher configuration changed {flags} {controls}")
        if dry:
            raise DryStop
        e.update(flags=flags,controls=controls)
        proc=popen(cmd,*args,**kwargs)
        spawned.append(proc)
        return proc

    # Preserve the same rollback, greedy and CPU settings for every arm.
    # Timed launches retain token delivery and draft decisions without score logging.
    env=dict(LC_ALL="C.UTF-8",PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"),
             PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",
             LLMCPU_STABLE="15",LLMCPU_STARTUP_PROBE="1",LLMCPU_GREEDY="1")
    if not m["timed"]:
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    env["LLMCPU_Q4_GEMV4"]="1"
    if cap:
        env["LLMCPU_Q4_TWO"]="split"
    if arm=="paired":
        env["LLMCPU_SIMPLE_PAIR"]="1"
    options=dict(draft_model=draft,draft_tokens=cap) if cap else dict(extra=trace.COMMON)
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(sp,"Popen",start), \
             local.running(target,"cpu",3,2048,weights="mapped",mask="0x15",batch_threads=3,batch_mask="0x15",
                           bench=True,one_shot=True,record_ids=True,ubatch_size=512,**options) as client:
            need(not dry and len(spawned)==1 and spawned[0].pid==client.pid and client.binary==binary and
                 binary.samefile(f"/proc/{client.pid}/exe") and client.checkpoints_disabled and
                 client.ubatch_size==512 and client.weights=="mapped","Wrong CPU runtime")
            props=client.json("/props")
            need(props["total_slots"]==1 and target.samefile(props["model_path"]) and
                 props["default_generation_settings"]["n_ctx"]==2048,"Model or context")
            slot,=client.json("/slots")
            e["slot"]={k:v for k,v in slot.items() if k in ("id","n_ctx","is_processing","speculative")
                       or k.startswith("llmcpu_")}
            e["affinity"]=sorted(os.sched_getaffinity(client.pid))
            e["rows"]=[]
            for name in QUESTIONS:
                same(sorted(os.sched_getaffinity(client.pid)),CPUS,"Changed server affinity")
                e["rows"].append(trace.request(local,client,name,m["timed"]))
    except DryStop:
        need(dry,"Unexpected launch interruption")
        return
    lines=client.evidence
    need(not any("using device CUDA" in s or s.startswith("offloaded ") for s in lines),"Unexpected GPU")
    e.update(exit_status=spawned[0].returncode,trace=[s for s in lines if s.startswith(trace.TAGS)],
             kernels=sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(trace.TAGS)))
    return e


def proposal(path):
    path=path.expanduser().resolve(strict=True)
    need(path.is_file() and path.suffix.lower()==".gguf" and path.stat().st_size==MODELS["draft"]["bytes"],
         "Expected the small Q4_K_M proposal file")
    return path


def resolve(local,draft_model):
    spec=MODELS["target"]
    target=local.resolve_model(spec["model"])
    draft=proposal(draft_model)
    need(target.name==local.MODEL_FILES[spec["model"]]==spec["filename"] and
         target.stat().st_size==spec["bytes"] and not target.samefile(draft),"Wrong target GGUF")
    return dict(target=target,draft=draft)


def prepare(root,folder,draft_model,server):
    pins=make_pins(folder,server)
    snapshot(root,pins)
    with proposal(draft_model).open("rb") as stream:
        need(file_digest(stream,"sha256").hexdigest()==MODELS["draft"]["sha256"],"Different proposal weights")
    return pins


def preflight(root,pins,draft_model):
    local=g.operators(root)
    models=resolve(local,draft_model)
    for phase in PHASES:
        m=config(pins,phase)
        for arm in ARMS:
            launch(root,local,models,m,arm,dry=True)


def collect(root,pins,phase,out,draft_model,proof=None,fallback=None):
    fail=out.with_suffix(".rejected.json")
    need(out.suffix==".json" and out.parent.is_dir() and not any(os.path.lexists(p) for p in (out,fail)),
         "Expected fresh report paths")
    snapshot(root,pins)
    m=config(pins,phase)
    answers,p,f=prerequisites(phase,pins,proof,fallback)
    doc=dict(phase=phase,config=m,proof_sha256=p,fallback_sha256=f,launches=[],summary={})
    local=g.operators(root)
    models=resolve(local,draft_model)
    paths=[*models.values(),*FILES.values(),*(root/k for k in table(pins) if k not in FILES)]

    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    original=state()
    with ExitStack() as stack:
        for role,path in models.items():
            stream=stack.enter_context(path.open("rb"))
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            need(os.path.samestat(os.fstat(stream.fileno()),path.stat()) and
                 file_digest(stream,"sha256").hexdigest()==MODELS[role]["sha256"],"Wrong GGUF "+role)
        try:
            for round_id,place,arm in schedule(phase):
                need(state()==original,"Inputs changed before launch")
                e=launch(root,local,models,m,arm,round_id,place)
                doc["launches"].append(e)
                need(state()==original,"Inputs changed during launch")
                trace.verify_launch(m,e,arm,answers)
                print(line(e),flush=True)
            snapshot(root,pins)
            doc["summary"]=analyze(doc,pins,proof,fallback)
            raw=encode(doc)
            validate(raw,pins,proof,fallback)
        except BaseException:
            with fail.open("xb") as stream:
                stream.write(encode(doc))
            raise
    with out.open("xb") as stream:
        stream.write(raw)
    print(console(doc).decode().splitlines()[-1],flush=True)


def report(path):
    """Read a live report or its archived gzip copy. Bind the original JSON bytes."""
    raw=path.read_bytes()
    return gzip.decompress(raw) if path.suffix==".gz" else raw


def main():
    parser=ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight","check","time","audit"):
        cli=commands.add_parser(action)
        cli.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cli.add_argument("--source",type=Path,required=True)
            cli.add_argument("--draft-model",type=Path,required=True)
        if action in ("prepare","preflight"):
            cli.add_argument("--server-sha",required=True)
        else:
            cli.add_argument("--out",type=Path,required=True)
        if action=="check":
            cli.add_argument("--avx2",action="store_true")
        if action in ("time","audit"):
            for key in ("proof","fallback"):
                cli.add_argument("--"+key,type=Path,required=action=="time")
    args=parser.parse_args()
    if args.action in ("time","audit"):
        proof=report(args.proof) if args.proof else None
        fallback=report(args.fallback) if args.fallback else None
    else:
        proof=fallback=None
    if args.action=="audit":
        doc=validate(report(args.out),args.pins.read_bytes(),proof,fallback)
        sys.stdout.buffer.write(console(doc))
        return
    root=args.source.resolve(strict=True)
    if args.action in ("prepare","preflight"):
        pins=prepare(root,args.pins.parent,args.draft_model,args.server_sha)
        if args.action=="prepare":
            with args.pins.open("xb") as stream:
                stream.write(pins)
        else:
            need(args.pins.read_bytes()==pins,"Changed launch manifest")
            preflight(root,pins,args.draft_model)
        print("PASS",args.action,digest(pins))
        return
    phase="avx2" if args.action=="check" and args.avx2 else args.action
    collect(root,args.pins.read_bytes(),phase,args.out,args.draft_model,proof,fallback)


if __name__=="__main__":
    main()
