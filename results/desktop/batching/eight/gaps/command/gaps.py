"""Replay the 32 independent natural chats through the production --slot-gaps launcher."""
from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stderr
import fcntl
import gzip
from hashlib import file_digest, sha256
import inspect
from io import StringIO
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/batching")
ROOT = next(p for p in HERE.parents if (p/BASE/"eight/gaps/natural/bench.py").is_file())
OLD = ROOT/BASE/"eight/gaps"
SOURCE = ROOT/BASE/"prefix-blocks/dense/partial/launch.sha256"
CSV_FILES = {
    "scripts/table_prompts.py":"dfedda06828c9ba935176f2daabe218f486c6719a17a34399d430cf55d666e18",
    "tests/test_table_prompts.py":"8ac33f115290eb33358933e221688c3e4912e1573456856b90606bb15ea3286f",
}
BINARY = "build/linux/bin/llama-server"
DRIVER = "driver/gaps.py"
MODELS = {"q3":"qwen3-0.6b", "granite":"granite-moe"}
REFS = {"q3":"6181575c91f9027a529bf558c1c996099aafd8080b90c4638032abf629bb11c0",
        "granite":"63f55ad709208759180aaceea9b61e6d7bc0a7e35f6a9a3f09bcc049f8da614e"}
DRIVERS = {
    "natural/bench.py":"ed74fcc6a8a3d5d89ed3125819c470376b9ca09957c164a670dee3f2b6fd373d",
    "natural/check.py":"510f03668b735596ef100035337d43b52c79d24f7559bd9b5b988c1c98cdcd28",
    "study/cases.py":"0fa4dcb9ed363075cb5fbbb6af1e82166bcb153db23e6e160341b44950df27b9",
    "study/clockcheck.py":"e4ffc25220cd4c7bc526927aa5401ddcffd185cec1a3f16c7a8bb4419e326f10",
    "study/run.py":"d7657dc40f761fd35bd8e772935a93d75b6b8cd09b4e59b4cb57cbbd81e2eba4",
    "study/timing.py":"d01e07fcaa87f822574172532c482c44b0dc542b1d2dc872ddfbdbe77418e40e",
    "study/verify.py":"87dae59229a557c201b816ee1db4b08b1d118f3ba32aa569dad43d903458b0dd",
}


def digest(raw):
    return sha256(raw).hexdigest()


def verify_drivers():
    for k,h in DRIVERS.items():
        if digest((OLD/k).read_bytes())!=h:
            raise ValueError("Different historical driver "+k)


verify_drivers()
with patch.dict(sys.modules), patch.object(sys,"path",[str(OLD/"natural"),*sys.path]):
    for path in DRIVERS:
        sys.modules.pop(Path(path).stem,None)
    import bench
    from check import c, ck, equal, need, v
    q = bench.audit
    for path in DRIVERS:
        need(Path(sys.modules[Path(path).stem].__file__).resolve()==OLD/path,"Historical import "+path)


def encode(doc):
    return (json.dumps(doc,allow_nan=False,sort_keys=True,ensure_ascii=False,separators=(",",":"))+"\n").encode()


def ledger(entries):
    return "".join(h+"  "+k+"\n" for k,h in sorted(entries.items())).encode()


def table(raw):
    rows = {k:h for h,k in (line.split("  ",1) for line in raw.decode().splitlines())}
    need(ledger(rows)==raw and all(map(v.valid,rows.values())),"Invalid or repeated manifest entries")
    return rows


def identity(pins):
    verify_drivers()
    old = SOURCE.read_bytes()
    need(digest(old)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146","Source list")
    names = {k for k in table(old) if not k.startswith(("driver/","build/"))}
    need(len(names)==352,"Historical source inventory")
    names.update(CSV_FILES)
    names.update("src/desktop/"+k for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc"))
    records = table(pins)
    need(ledger(CSV_FILES)==(SOURCE.parent.parent/"long/focus/after.sha256").read_bytes() and
         CSV_FILES.items()<=records.items(),"Changed CSV command or tests")
    need(len(names)==357 and set(records)==names|{BINARY,DRIVER},"Launch manifest inventory")
    need(records[DRIVER]==digest(Path(__file__).read_bytes()),"Different driver")
    for k,h in {**v.BASIS,q.CHAT:q.CHAT_SHA}.items():
        need(records[k]==h,"Changed chat helper "+k)
    return dict(server_sha256=records[BINARY],driver_sha256=records[DRIVER],pins_sha256=digest(pins),
                source_sha256=digest(ledger({k:records[k] for k in names})))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Ambiguous or missing server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(digest((root/k).read_bytes())==h,"Source or server changed "+k)
    return ids


def reference(key):
    packed = (OLD/f"natural/raw/gapchat62-{key}-scores.json.gz").read_bytes()
    need(digest(packed)==REFS[key],"Historical capture")
    body = gzip.decompress(packed)
    _,m,inputs,gold,_ = q.proof(body)
    need(m["alias"]==MODELS[key],"Wrong reference model")
    ids = q.validate_inputs(inputs,m["width"])
    _,scores = q.scores(v.read(body)["launches"][0],m,ids)
    return inputs,ids,gold,scores


def config(key,pins,phase):
    model = MODELS[key]
    width,size,h = c.MODELS[model]
    return dict(**identity(pins),key=key,model=model,model_sha256=h,model_bytes=size,width=width,
                context=256,weights="repack",threads=3,mask="0x15",cpus=c.CPUS,avx2=phase=="avx2",
                reference=REFS[key],questions=c.digest(q.ALL),pairs=6 if phase=="time" else 0)


def controls(m,arm,pair):
    env = (ck.controls if pair else v.controls)(arm,m["avx2"])
    env.update(LLMCPU_BATCH_MIN="2",LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0")
    if m["key"]=="q3":
        env["LLMCPU_INDEPENDENT"] = "kv"
    return env


def flags(arm):
    n = 1 if arm=="solo" else 8
    return f"""--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel {n}
        -c {n*256} -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt
        --ubatch-size 256 --batch-size {n*256} --cont-batching --no-kv-unified --threads-http {min(2*n,8)}
        --slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15
        --no-warmup --metrics --no-log-prefix --no-log-timestamps""".split()


def isa(markers,m):
    if m["avx2"]:
        return (not any("VNNI" in x or "AVX-512" in x for x in markers) and
                any(x.startswith("llmcpu Q") and "AVX2" in x for x in markers))
    return any(x.startswith("llmcpu Q") and x.endswith("AVX-512 VNNI") for x in markers)


def production_rows():
    # The archived graph parser also hardcodes its launcher's flags, env and ISA.
    # Bind those three tests to this launcher. Keep all data and graph logic intact.
    code = inspect.getsource(q.rows)
    for old,new in (("(ck.controls if pair else v.controls)(arm,False)","controls(m,arm,pair)"),
                    ("v.flags(arm)","flags(arm)"),
                    ('any(x.startswith("llmcpu Q") and x.endswith("AVX-512 VNNI") for x in markers)',
                     "isa(markers,m)")):
        need(code.count(old)==1,"Unexpected archived checker")
        code = code.replace(old,new)
    scope = dict(vars(q),controls=controls,flags=flags,isa=isa)
    exec(compile(code,"production_rows","exec"),scope)
    return scope["rows"]


def command(m,arm):
    cli = [m["model"],"--mask",m["mask"]]
    if arm=="gaps":
        return cli+["--slot-gaps"]
    return cli+["--slots","1" if arm=="solo" else "8","--ctx","256","--threads","3","--weights","repack"]


def dispatch(m,arm):
    slots = []
    for i in range(1 if arm=="solo" else 8):
        row = dict(id=i,n_ctx=256,is_processing=False,speculative=False)
        if arm!="solo":
            row["llmcpu_slot_policy"] = "pool8"
        if arm=="gaps":
            row["llmcpu_slot_gaps"] = "rows-v3"
        slots.append(row)
    status = [m["model"]+" Indexed slot attention ran."] if arm=="gaps" else []
    return dict(cli=command(m,arm),slots=slots,indexed=int(arm=="gaps"),stderr=status,affinity=c.CPUS)


def schedule(m):
    if m["pairs"]:
        return ck.order(m["pairs"])
    return ((0,a,None) for a in c.ARMS)


def verify_launch(entry,observed,m,pair,arm,ids,gold,scores):
    need(entry["arm"]==arm,"Arm order")
    equal(observed,dispatch(m,arm),"Slot advertisement, dispatch or CLI status")
    with patch.object(q,"rows",production_rows()):
        if pair:
            q.timed_launch(entry,m,ids,gold,pair,arm)
            return
        stats,actual = q.scores(entry,m,ids)
    # AVX2 arithmetic can differ. Its reference is an isolated AVX2 run.
    if arm=="solo" and m["avx2"]:
        scores.clear()
        scores.update(actual)
    for key in q.CAPS:
        equal(actual[key],scores[key],f"Different {arm} answer or FP32 scores for {key}")
    return stats


def proofs(m,pins,proof,fallback):
    need(proof and fallback,"Both passing captures are required before timing")
    for phase,raw in (("check",proof),("avx2",fallback)):
        doc = validate(raw,pins)
        need(doc["phase"]==phase and doc["config"]["key"]==m["key"],"Wrong model or proof mode")
    return dict(check=digest(proof),avx2=digest(fallback))


def validate(raw,pins,proof=None,fallback=None):
    doc = v.read(raw)
    phase = doc["phase"]
    need(encode(doc)==raw and phase in ("check","avx2","time"),"Noncanonical JSON or phase")
    m = config(doc["config"]["key"],pins,phase)
    equal(doc["config"],m,"Model or launch manifest")
    keys = {"config","phase","launches","dispatch","summary"}
    if m["pairs"]:
        keys.add("proofs")
        equal(doc["proofs"],proofs(m,pins,proof,fallback),"Unlinked timing")
    else:
        need(proof is fallback is None,"Unexpected proofs")
    need(set(doc)==keys,"Unexpected capture fields")
    inputs,ids,gold,scores = reference(m["key"])
    stats = {}
    for entry,observed,(pair,arm,_) in zip(doc["launches"],doc["dispatch"],schedule(m),strict=True):
        stats[arm] = verify_launch(entry,observed,m,pair,arm,ids,gold,scores)
    if m["pairs"]:
        with patch.object(q,"rows",production_rows()):
            stats = q.summary(doc["launches"],m,inputs,gold,m["pairs"])
    equal(doc["summary"],stats,"Summary")
    return doc


def console(doc):
    lines = [bench.line(e) for e in doc["launches"]]
    lines.append(f"Verified gap123-{doc['config']['key']}-{doc['phase']} {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


class DryStop(Exception):
    """Dry launch reached Popen and validated the exact command."""


def helpers(root,m):
    args = SimpleNamespace(repo=root,binary=root/BINARY,alias=m["model"],scores=not m["pairs"],avx2=m["avx2"])
    http = bench.run.helpers(args)
    import batch_prompts as bp
    import slot_natural as chat
    need(bp.local is http.local and chat.replay is http and Path(chat.__file__).resolve()==root/q.CHAT and
         Path(bp.__file__).resolve()==root/"scripts/batch_prompts.py","Unexpected client")
    args.model = bp.local.resolve_model(args.alias)
    need(args.model.stat().st_size==m["model_bytes"],"Model size")
    return args,http,bp,chat


def launch(doc,m,inputs,helpers,pair,arm,dry=False):
    args,http,bp,chat = helpers
    observed = dict(cli=command(m,arm))
    doc["dispatch"].append(observed)
    check = http.check_trace

    def configure(entry,argv,env,options,name):
        need(name==arm and options is args and "controls" not in entry and
             argv[:3]==[str(args.binary),"-m",str(args.model)],"Unexpected server or GGUF")
        # Observe launcher selectors as emitted. Add counters and clean log lines
        # on both arms, with native delivery and score traces only outside timing.
        captured = {k:x for k,x in env.items() if k.startswith("LLMCPU_")}
        equal(captured,controls(m,arm,1),"Unexpected launcher settings "+repr(captured))
        if args.scores:
            env.update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
        argv.extend(["--metrics","--no-log-prefix","--no-log-timestamps"])
        opts = argv[3:]
        pos = opts.index("--port")+1
        need(opts[pos].isdecimal() and 0<int(opts[pos])<65536,"Invalid port")
        opts[pos] = "PORT"
        equal(opts,flags(arm),"Unexpected server command "+repr(opts))
        entry.update(flags=opts,controls={k:x for k,x in env.items() if k.startswith("LLMCPU_")})
        if dry:
            raise DryStop

    def check_trace(lines,*values):
        selected = check(lines,*values,avx2=args.avx2)
        # The restricted kernel filter drops the sampler after checking it.
        return sorted(set(selected)|{x for x in lines if x=="llmcpu greedy AVX2"})

    def borrow(client,items,n,ctx,raw):
        need(n==(1 if arm=="solo" else 8) and ctx==256 and raw is False,"CLI slots or chat settings")
        equal([(r.key,r.prompt,r.steps) for r in items],requests,"CLI request parser")
        yield client

    @contextmanager
    def server(*unused):
        # Parse with main and then suspend run() at its HTTP scheduler. Use
        # exactly the archived scheduler, including its warm and reset probes.
        parsed = []
        def capture(opts,lines,**kwargs):
            parsed.append((opts,lines,kwargs))
            return ()
        lines = StringIO("".join(json.dumps(dict(id=k,prompt=text,steps=n))+"\n" for k,text,n in requests))
        with patch.object(bp,"run",capture),patch.object(sys,"argv",["batch_prompts.py",*observed["cli"]]), \
             patch.object(sys,"stdin",lines):
            bp.main()
        (opts,stream,kwargs), = parsed
        need((opts.weights,opts.threads,opts.mask,opts.slot_gaps)==("repack",3,"0x15",arm=="gaps"),"CLI options")
        err = StringIO()
        with patch.object(bp,"process",borrow),redirect_stderr(err):
            session = bp.run(opts,stream,**kwargs)
            try:
                client = next(session)
                need(client.binary==args.binary and os.path.samefile(args.binary,f"/proc/{client.pid}/exe") and
                     client.weights=="repack" and client.ubatch_size==256 and client.checkpoints_disabled and
                     client.json("/props")["endpoint_metrics"],"Running executable, weights or metrics")
                observed["affinity"] = sorted(os.sched_getaffinity(client.pid))
                rows = sorted(client.json("/slots"),key=lambda row:row["id"])
                observed["slots"] = [{k:x for k,x in r.items() if k.startswith("llmcpu_slot_") or
                                     k in ("id","n_ctx","is_processing","speculative")} for r in rows]
                yield client
                need(list(session)==[],"Unexpected CLI output")
            finally:
                session.close()
        need(not any("using device CUDA" in x for x in client.evidence),"Unexpected CUDA dispatch")
        observed.update(stderr=err.getvalue().splitlines(),indexed=client.evidence.count("llmcpu indexed slot rows"))

    prompts = {k:(k,text,n) for k,text,n in q.QUESTIONS}
    requests = [prompts[k] for k in q.tasks(pair)]
    env = {k:x for k,x in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    if args.avx2:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    with patch.dict(os.environ,env,clear=True),patch.object(http,"server",server), \
         patch.object(http,"check_trace",check_trace),patch.object(bench,"configure",configure):
        try:
            entry,_ = bench.launch(args,doc,m,inputs,http,chat,pair,arm)
            return entry,observed
        except DryStop:
            need(dry,"Unexpected dry launch")


def prepare(root,folder,server):
    previous,source,after = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    wanted = {"scripts/batch_prompts.py","scripts/local.py","tests/slot_windows.cpp","tests/test_eight_slots.py"}
    wanted.update("src/desktop/"+k for k in ("CMakeLists.txt","slot_context.inc","slot_order.inc","slots.hpp",
                                           "slots.cmake","gap_plan.hpp","gap_rows.cmake","gap_matrix.inc"))
    new = {"src/desktop/"+k for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")}
    need(len(previous)==354 and CSV_FILES.items()<=previous.items() and
         set(after)==wanted and source.keys()-previous.keys()==new and previous|after==source and
         all(previous.get(k)!=h for k,h in after.items()),"Unexpected 12-file change")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def preflight(root,pins):
    for key in MODELS:
        reference(key)
        for phase in ("check","avx2","time"):
            m = config(key,pins,phase)
            runtime = helpers(root,m)
            for arm in (("pool8","gaps") if phase=="time" else c.ARMS):
                launch(dict(dispatch=[],launches=[]),m,{},runtime,int(phase=="time"),arm,dry=True)


def collect(root,pins,key,phase,proof,fallback):
    snapshot(root,pins)
    m = config(key,pins,phase)
    doc = dict(config=m,phase=phase,launches=[],dispatch=[],summary={})
    if m["pairs"]:
        doc["proofs"] = proofs(m,pins,proof,fallback)
    inputs,ids,gold,scores = reference(key)
    runtime = helpers(root,m)
    args = runtime[0]
    paths = [args.model,Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]
    def state():
        need(sorted(os.sched_getaffinity(0))==c.CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]
    initial = state()
    with args.model.open("rb") as model:
        fcntl.flock(model,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(model,"sha256").hexdigest()==m["model_sha256"],"Different GGUF")
        for pair,arm,_ in schedule(m):
            need(state()==initial,"Changed files before launch")
            entry,observed = launch(doc,m,inputs,runtime,pair,arm)
            need(state()==initial,"Changed files during launch")
            stats = verify_launch(entry,observed,m,pair,arm,ids,gold,scores)
            if not pair:
                doc["summary"][arm] = stats
            print(bench.line(entry),flush=True)
    if m["pairs"]:
        with patch.object(q,"rows",production_rows()):
            doc["summary"] = q.summary(doc["launches"],m,inputs,gold,m["pairs"])
    return doc


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action",required=True)
    for verb in ("prepare","preflight","check","time","audit"):
        sub = commands.add_parser(verb)
        sub.add_argument("--pins",type=Path,required=True)
        if verb!="audit":
            sub.add_argument("--source",type=Path,required=True)
        if verb in ("prepare","preflight"):
            sub.add_argument("--server-sha",required=True)
            continue
        sub.add_argument("--out",type=Path,required=True)
        if verb!="audit":
            sub.add_argument("--model",choices=[*MODELS,*MODELS.values()],required=True)
        if verb=="check":
            sub.add_argument("--avx2",action="store_true")
        else:
            for field in ("--proof","--fallback"):
                sub.add_argument(field,type=Path,required=verb=="time")
    a = p.parse_args()
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as out:
                out.write(pins)
        else:
            need(a.pins.read_bytes()==pins,"Different launch manifest")
            preflight(root,pins)
        print("Verified",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof,fallback = (path.read_bytes() if (path:=getattr(a,k,None)) else None for k in ("proof","fallback"))
    if a.action=="audit":
        doc = validate(a.out.read_bytes(),pins,proof,fallback)
        sys.stdout.buffer.write(console(doc))
        return
    need(a.out.parent.is_dir() and not a.out.exists(),"Provide a fresh report path")
    key = next(k for k,model in MODELS.items() if a.model in (k,model))
    phase = "avx2" if getattr(a,"avx2",False) else a.action
    doc = collect(root,pins,key,phase,proof,fallback)
    body = encode(doc)
    validate(body,pins,proof,fallback)
    with a.out.open("xb") as out:
        out.write(body)
    print(console(doc).decode().splitlines()[-1],flush=True)


if __name__=="__main__":
    main()
