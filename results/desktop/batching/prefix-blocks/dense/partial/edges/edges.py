"""Exercise dense partial-prefix boundaries against same-build, same-ISA recomputation."""
from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import fcntl
from hashlib import file_digest
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = next(r for r in HERE.parents if (r/"results/desktop/batching/prefix-blocks/tuned/tuned.py").is_file())
PUBLIC = ROOT/"results/desktop/batching/prefix-blocks/dense/partial"
PRIVATE = ROOT/"local-runs/slot116/proof"
DRIVER = "driver/edges.py"
ARMS = ("recompute","partial")
STEPS = 2
NAMES = ("below-minimum","minimum","answer","below-step","tile","repeat","below-two-steps","cross")
LENGTHS = (95,96,97,127,128,128,256,257)
CREDITS = [0,0,32,0,32,64,32,0]


def provider():
    path = (PUBLIC if HERE.parent==PUBLIC else PRIVATE)/"partial.py"
    mod = ModuleType("dense_partial")
    mod.__file__ = str(path)
    exec(compile(path.read_bytes(),str(path),"exec"),mod.__dict__)
    return mod


q = provider()
p,t = q.p,q.t
need,digest,encode,ledger,table = q.need,q.digest,q.encode,q.ledger,q.table
BINARY,CPUS = q.BINARY,q.CPUS


def parent(pins):
    rows = table(pins)
    need(rows.pop(DRIVER,None)==digest(Path(__file__).read_bytes()),"Different edge driver")
    return ledger(rows)


def identity(pins):
    rows = table(pins)
    need(ledger(rows)==pins,"Noncanonical launch manifest")
    prior = parent(pins)
    q.identity(prior)
    if HERE.parent==PUBLIC:
        need(prior==(PUBLIC/"launch.sha256").read_bytes(),"Different directory proof build")
    return rows


def manifest(prior):
    q.identity(prior)
    pins = ledger(table(prior)|{DRIVER:digest(Path(__file__).read_bytes())})
    identity(pins)
    return pins


def fixture(base,index,control):
    """Use the recompute answer in both arms, even if a partial decision differs."""
    if index in (2,7):
        prev = control[index-1]
        return prev["ids"]+prev["tokens"][:1]
    ids = base[:LENGTHS[index]]
    if index>=3:
        ids[31] ^= 1
    if index==6:
        ids[63] ^= 1
    return ids


def config(model,pins,phase):
    need(model in q.FILES and phase in ("check","avx2"),"Unsupported model or mode")
    avx2 = phase=="avx2"
    width,h = p.audit.MODELS[model]
    return dict(context=q.CTX,model=model,steps=STEPS,workers=CPUS,weights="mapped",slots=1,
                width=width,ubatch=256,tile=q.TILE,model_sha256=h,server_sha256=identity(pins)[BINARY],
                avx2=avx2,manifest=digest(pins),reference=q.archived(model,avx2)[1],
                lengths=list(LENGTHS),seed=1,temperature=0,ignore_eos=True,raw=True)


def trace(cfg,arm,rows):
    if arm=="partial":
        return q.trace(rows,cfg,arm,True)
    return p.trace(rows,cfg,"recompute",True)


def analyze(cfg,runs):
    need(set(runs)==set(ARMS),"Missing or unexpected arms")
    base = q.reference(cfg["model"],cfg["avx2"])[0]["ids"]
    control = runs["recompute"]["rows"]
    for arm in ARMS:
        run = runs[arm]
        p.audit.keys(run,"launch rows trace events status exit_status",arm)
        p.exact(run["launch"],q.contract(cfg,arm,True),"Launch, placement or slot")
        need(type(run["exit_status"]) is int and run["exit_status"] in (0,-15),"Server exit")
        p.exact(run["status"],[],"CLI status")
        p.audit.products(run["events"],cfg)
        need(not any(s.startswith(t.ATTENTION) for s in run["events"]),"Unexpected attention setting")
        rows = run["rows"]
        need(len(rows)==len(NAMES),"Incomplete boundary test")
        for i,(row,name) in enumerate(zip(rows,NAMES,strict=True)):
            p.check_row(row,name,cfg,True)
            p.exact(row["ids"],fixture(base,i,control),"Different edge prompt "+name)
            need(len(row["ids"])==LENGTHS[i],"Unexpected length")
        p.exact([r["cache_n"] for r in rows],CREDITS if arm=="partial" else [0]*len(rows),"Cache credits")
        p.exact(run["trace"],trace(cfg,arm,rows),"Prefix or slot trace")
    # A prompt repeated with no cache must be deterministic. The corresponding
    # partial comparison may disagree, which is a recorded rejection.
    p.same_result(control[4],control[5],True,"recomputed duplicate")
    changed_scores = changed_tokens = changed_text = same_history = changed_same_history = 0
    for ref,hit in zip(control,runs["partial"]["rows"],strict=True):
        changed_text += ref["text"]!=hit["text"]
        for j in range(STEPS):
            same = ref["tokens"][:j]==hit["tokens"][:j]
            same_history += same
            different = ref["scores"][j]!=hit["scores"][j]
            changed_scores += different
            changed_same_history += different and same
            changed_tokens += ref["tokens"][j]!=hit["tokens"][j]
    outputs = len(control)*STEPS
    return dict(inputs=sum(LENGTHS),output_ids=outputs,fp32_per_arm=outputs*cfg["width"],
                cached={k:sum(r["cache_n"] for r in runs[k]["rows"]) for k in ARMS},
                evaluated={k:sum(r["prompt_n"] for r in runs[k]["rows"]) for k in ARMS},
                credits=CREDITS.copy(),changed_scores=changed_scores,changed_tokens=changed_tokens,
                changed_text=changed_text,same_history=same_history,changed_same_history=changed_same_history,
                verdict="reject" if changed_scores or changed_tokens or changed_text else "pass")


def validate(raw,pins):
    doc = p.audit.decode(raw)
    phase = doc["phase"]
    cfg = config(doc["config"]["model"],pins,phase)
    runs = doc["runs"]
    expected = dict(config=cfg,phase=phase,runs=runs,summary=analyze(cfg,runs))
    need(encode(expected)==raw,"Report encoding, settings or verdict")
    return doc


def console(doc):
    cfg,s = doc["config"],doc["summary"]
    lines = [f"{cfg['model']} {cfg['context']} {doc['phase']} {cfg['server_sha256']}",
             f"{s['inputs']} prompt IDs, {s['output_ids']} generated, {s['fp32_per_arm']} FP32 values per arm",
             "Partial credit "+" ".join(map(str,s["credits"])),
             f"Changed {s['changed_tokens']} tokens, {s['changed_text']} texts, {s['changed_scores']} score vectors",
             f"Changed {s['changed_same_history']} of {s['same_history']} same-history decisions by score",
             s["verdict"].upper()+" "+digest(encode(doc))]
    return ("\n".join(lines)+"\n").encode()


def launch(src,modules,model,cfg,arm,base,control,dry=False):
    driver,batch,local,_ = modules
    partial = arm=="partial"
    alias,ctx = cfg["model"],cfg["context"]
    options = SimpleNamespace(alias=alias,scores=True,steps=STEPS)
    items = [batch.Request(i+1,k,k,STEPS) for i,k in enumerate(NAMES)]
    stdin = "".join(json.dumps(dict(id=k,prompt=k))+"\n" for k in NAMES)
    argv = ["batch_prompts.py",alias,"--ctx",str(ctx),"--slots","1","--weights","mapped",
            "--raw","--threads","3","--mask","0x15","--steps",str(STEPS)]
    argv += ["--reuse-prefix","--partial-prefix"] if partial else ["--recompute-prefix"]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    if cfg["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    rows,procs,info = [],[],{}
    running,popen = local.running,subprocess.Popen
    expected = q.contract(cfg,arm,True)
    current = None

    class DryStop(Exception):
        pass

    def observe(cmd,*a,**kw):
        need(not info and cmd[:3]==[str(src/BINARY),"-m",str(model)],"Unexpected server or model")
        child = kw["env"]
        need("LLMCPU_TEST_IDS" not in child and "LLMCPU_TEST_SLOT_LOGITS" not in child,"Instrumentation")
        child.update(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
        cmd = cmd+["--no-log-prefix","--no-log-timestamps"]
        flags = cmd[3:]
        index = flags.index("--port")+1
        need(flags[index].isdecimal() and 0<int(flags[index])<65536,"Server port")
        flags[index] = "PORT"
        info.update(flags=flags,controls={k:v for k,v in child.items() if k.startswith("LLMCPU_")})
        for k in ("flags","controls"):
            p.exact(info[k],expected[k],"Wrong "+k)
        if dry:
            raise DryStop
        proc = popen(cmd,*a,**kw)
        procs.append(proc)
        return proc

    def tokens(client,item,size,raw):
        need(client is current and size==ctx and raw and item==items[len(rows)],"Prompt selection")
        return fixture(base,len(rows),control if partial else rows)

    def complete(client,item,slot,ids,previous=None,*,credit=None):
        need(slot==0 and item==items[len(rows)] and client is current,"Request order")
        need(previous==(rows[-1]["ids"] if rows and partial else []),"Wrong previous prompt")
        need(credit is (batch.dense_partial_reusable if partial else None),"Wrong policy")
        with patch.object(p.audit,"reuse",q.partial_credit if partial else q.FULL):
            result = q.transport.requests(options,client,driver,local,"reuse" if partial else "recompute",
                                          rows,item.key,ids)
        p.exact(credit(previous,ids) if partial else 0,rows[-1]["cache_n"],"Caller and server disagree")
        return result

    @contextmanager
    def session(path,backend,threads,context,**kw):
        nonlocal current
        need((path,backend,threads,context)==(model,"cpu",3,ctx) and current is None,"CPU pool")
        settings = dict(weights="mapped",mask="0x15",one_shot=True,independent_slots=1,
                        independent_prefix=alias,independent_alias=None,independent_partial=partial,tuned_ops=False)
        p.exact(kw,settings,"Wrong prefix configuration")
        with running(path,backend,threads,context,**kw) as client:
            current = client
            need(client.binary==src/BINARY and os.path.samefile(src/BINARY,f"/proc/{client.pid}/exe") and
                 client.weights=="mapped" and client.ubatch_size==256 and client.checkpoints_disabled,
                 "Wrong server, weights, checkpoints or microbatch")
            batch.verify_pool(client,1,ctx,model,prefix=True,partial_prefix=partial)
            slot, = client.json("/slots")
            fields = ("id","n_ctx","is_processing","speculative","llmcpu_prefix_block","llmcpu_slot_policy",
                      "llmcpu_prefix_oss","llmcpu_prefix_dense","llmcpu_prefix_partial")
            info["slot"] = {k:slot[k] for k in fields if k in slot}
            info["affinity"] = sorted(os.sched_getaffinity(client.pid))
            p.exact(info,expected,"Wrong slot or affinity")
            yield client
            need(len(rows)==len(NAMES) and sorted(os.sched_getaffinity(client.pid))==CPUS,"Queue or affinity drift")

    stdout,stderr = StringIO(),StringIO()
    with (patch.dict(os.environ,env,clear=True),patch.object(p,"STEPS",STEPS),
          patch.object(batch,"prompt_ids",tokens),patch.object(batch,"complete_ids",complete),
          patch.object(local,"running",session),patch.object(subprocess,"Popen",observe),
          patch.object(sys,"argv",argv),patch.object(sys,"stdin",StringIO(stdin)),
          redirect_stdout(stdout),redirect_stderr(stderr)):
        try:
            batch.main()
        except DryStop:
            return
        except SystemExit as e:
            raise ValueError("CLI failed "+stderr.getvalue()) from e
    need(not dry,"Expected a launch")
    emitted = [json.loads(s) for s in stdout.getvalue().splitlines()]
    p.exact(emitted,[dict(id=r["name"],response=r["text"],stop="limit",prompt_tokens=len(r["ids"]),
                          generated_tokens=STEPS) for r in rows],"Unexpected CLI output")
    proc, = procs
    lines = current.evidence
    need(not any("using device CUDA" in s for s in lines),"Unexpected CUDA dispatch")
    with patch.object(driver,"cut",q.aligned if partial else driver.cut):
        driver.check_trace(options,"blocks" if partial else "fresh",rows,lines)
    return dict(launch=info,rows=rows,trace=[s for s in lines if s.startswith(t.TAGS)],
                events=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(t.TAGS)}),
                status=stderr.getvalue().splitlines(),exit_status=proc.returncode)


def setup(src,pins):
    modules = q.transport.load(src)
    local = modules[2]
    need(local.ROOT==src and local.runtime("cpu",None,{})==src/BINARY,"Different launcher")
    stat = Path.stat
    with patch.object(local.socket,"socket") as factory:
        factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1",31001)
        for alias in q.MODELS.values():
            model = Path("/fixture")/local.MODEL_FILES[alias]
            def size(path,**kw):
                if path==model:
                    return SimpleNamespace(st_size=local.fetch_desktop.SINGLE_FILE_BYTES[alias])
                return stat(path,**kw)
            with patch.object(local,"resolve_model",return_value=model),patch.object(Path,"stat",size):
                for phase in ("check","avx2"):
                    cfg = config(alias,pins,phase)
                    for arm in ARMS:
                        launch(src,modules,model,cfg,arm,None,None,True)
    print("PASS 8 boundary launcher checks",digest(pins))


def live(src,out,pins,model,phase):
    cfg = config(model,pins,phase)
    need(q.snapshot(src)==parent(pins) and sorted(os.sched_getaffinity(0))==CPUS,"Source, binary or affinity")
    modules = q.transport.load(src)
    _,_,local,weights = modules
    gguf = local.resolve_model(model)
    need(local.ROOT==src and gguf.samefile(src/"models"/model/local.MODEL_FILES[model]),"Wrong checkout or model")
    rejected = out.with_suffix(".rejected.json")
    need(not any(os.path.lexists(path) for path in (out,rejected)) and out.parent.is_dir(),"New report required")
    paths = [gguf,src/BINARY,*[src/("scripts/"+name+".py") for name in p.SCRIPTS]]
    states = [weights.identity(path) for path in paths]
    def check():
        need(sorted(os.sched_getaffinity(0))==CPUS and states==[weights.identity(path) for path in paths],
             "Input or affinity drift")
    runs = {}
    doc = dict(phase=phase,config=cfg,runs=runs)
    try:
        with gguf.open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            need(file_digest(f,"sha256").hexdigest()==cfg["model_sha256"],"GGUF digest")
            base = q.reference(model,cfg["avx2"])[0]["ids"]
            for arm in ARMS:
                check()
                control = runs.get("recompute",{}).get("rows")
                runs[arm] = launch(src,modules,gguf,cfg,arm,base,control)
                check()
            need(q.snapshot(src)==parent(pins),"Candidate changed")
        doc["summary"] = analyze(cfg,runs)
        raw = encode(doc)
        validate(raw,pins)
    except BaseException:
        q.publish(rejected,encode(doc))
        raise
    q.publish(out,raw)
    return doc


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","audit"))
    for k in ("source","pins","out","parent"):
        cli.add_argument("--"+k,type=Path,required=k=="pins")
    cli.add_argument("--model",choices=tuple(q.MODELS.values()))
    cli.add_argument("--avx2",action="store_true")
    args = cli.parse_args()
    if args.action in ("prepare","preflight"):
        need(args.source and args.parent and not any((args.out,args.model,args.avx2)),"Supply source and parent")
        src = args.source.resolve(strict=True)
        prior = args.parent.read_bytes()
        need(q.snapshot(src)==prior,"Different parent source")
        pins = manifest(prior)
        setup(src,pins)
        if args.action=="prepare":
            q.publish(args.pins,pins)
        need(args.pins.read_bytes()==pins,"Changed launch manifest")
        return
    need(args.out and not args.parent,"Supply --out")
    pins = args.pins.read_bytes()
    if args.action=="audit":
        need(not any((args.source,args.model,args.avx2)),"Supply only report and pins")
        doc = validate(args.out.read_bytes(),pins)
    else:
        need(args.source and args.model,"Supply source and model")
        doc = live(args.source.resolve(strict=True),args.out,pins,args.model,"avx2" if args.avx2 else "check")
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
