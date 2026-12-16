"""Measure the cost of evaluating dense terminal prompt chunks on one mapped Qwen slot."""
from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
import gzip
from hashlib import file_digest, sha256
from io import StringIO
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/prefix-blocks")
BASE = next(r/REL for r in HERE.parents if (r/REL/"tuned/tuned.py").is_file())
PREVIOUS = BASE.parents[1]/"qwen-commands/launch.sha256"
DENSE = BASE/"dense/combined/serve/raw"
CTX = 2048
TILE = 32
MODELS = {"q3":"qwen3-4b","q2":"qwen2.5-1.5b"}
FILES = {
    "qwen3-4b":("q4","a65bf22d4f34f0614a9b07467e7ba09ed820805511e980b78eb06885196d1e04",
                    "37fc87038d9b488c8738c88c4c073338c283752c0483ead0d8a0be77bf19f391"),
    "qwen2.5-1.5b":("q2","a8ba00a1bdaa0627328db4b17d0347b125a9f0d92214d64ce97592183c3f659a",
                         "e259bc83ce832fca37acc604df81cc6749d0c8578e8ff98b1181f23aff0003e7"),
}
CHANGED = {"scripts/local.py","scripts/batch_prompts.py","src/desktop/prefix_blocks.hpp",
           "src/desktop/prefix_blocks.cmake","src/desktop/slot_context.inc",
           "tests/test_prefix_blocks.py","tests/test_partial_prefix.py"}
ARMS = ["blocks","partial"]
PAIRS = [ARMS,ARMS[::-1],ARMS[::-1],ARMS]


def shared():
    # Reuse the byte-checked staff directory, tokenizer settings and streaming transport.
    path = BASE/"tuned/tuned.py"
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!="79a8135d5cdea2fca657826cfcb45837b9de668f69e3d1770a07ecb6968ba28c":
        raise ValueError("Different queue driver")
    obj = ModuleType("shared_queue")
    obj.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),obj.__dict__)
    return obj


t = shared()
p,transport = t.protocol(CTX)
need,digest,encode,ledger,table = t.need,t.digest,t.encode,t.ledger,t.table
BINARY,CPUS = t.BINARY,t.CPUS
FULL = p.audit.reuse


def baseline():
    parent = table(PREVIOUS.read_bytes())
    original = table(t.pinned(t.SOURCE,t.PARENT))
    inputs = {k:h for k,h in parent.items() if not k.startswith(("driver/","build/"))}
    need(set(inputs)==set(original)|{"src/desktop/schema_forecast.hpp"} and
         len(inputs)==352 and CHANGED<=inputs.keys(),"Previous command source set")
    return inputs


def identity(pins):
    old = baseline()
    rows = table(pins)
    driver = "driver/partial.py"
    need(ledger(rows)==pins and set(rows)==set(old)|{driver,BINARY},"Unexpected launch manifest")
    need(rows[driver]==digest(Path(__file__).read_bytes()),"Driver changed")
    for name,h in rows.items():
        need(len(h)==64 and h==bytes.fromhex(h).hex(),"Invalid digest "+name)
    need({k for k in old if old[k]!=rows[k]}==CHANGED,"Different source changes")
    return rows


def snapshot(src):
    need(not (src/"build/desktop/bin/llama-server").exists(),"Ambiguous server")
    rows = {k:digest((src/k).read_bytes()) for k in [*baseline(),BINARY]}
    rows["driver/partial.py"] = digest(Path(__file__).read_bytes())
    pins = ledger(rows)
    identity(pins)
    return pins


def archived(model,avx2):
    tag,auto,restricted = FILES[model]
    phase = "avx2-check" if avx2 else "check"
    return DENSE/f"dense98-{tag}-{phase}.json.gz", restricted if avx2 else auto


def reference(model,avx2=False):
    old = p.audit.decode(gzip.decompress(t.pinned(*archived(model,avx2))))
    group = old["rounds"][0]
    rows = group["reuse"]["rows"]
    for key in ("fresh","recompute"):
        for a,b in zip(rows,group[key]["rows"],strict=True):
            p.same_result(a,b,True,key)
    need([r["cache_n"] for r in rows]==[0,512,512],"Different reference path")
    return rows


def config(model,pins,avx2):
    width,h = p.audit.MODELS[model]
    return dict(context=CTX,model=model,steps=p.STEPS,workers=CPUS,weights="mapped",slots=1,
                width=width,ubatch=256,tile=TILE,model_sha256=h,server_sha256=identity(pins)[BINARY],
                avx2=avx2,manifest=digest(pins),reference=archived(model,avx2)[1],
                documents=p.audit.digest(p.documents(CTX)),seed=1,temperature=0,ignore_eos=True,raw=True)


def contract(cfg,arm,scores):
    spec = t.contract(cfg,"plain",scores)
    if arm=="partial":
        spec["controls"]["LLMCPU_PREFIX_PARTIAL"] = cfg["model"]
        spec["slot"]["llmcpu_prefix_partial"] = TILE
    return spec


def aligned(common,before,after):
    block = max(0,min(common,before-1,after-1))//256*256
    if common>after or max(before,after)>CTX or not all(64<=n-block<=256 for n in (before,after)):
        return block
    return block+max(0,min(common,before-64,after-64)-block)//TILE*TILE


def partial_credit(previous,ids,arm):
    # The server trace sees delivered tokens except the last. Only prompt
    # IDs count towards the new credit. Require 64 queries on both sides.
    full,marker = FULL(previous,ids,arm)
    if marker is None:
        return full,None
    prior = previous["ids"]
    limit = p.audit.lcp(prior,ids)
    credit = aligned(limit,len(prior),len(ids))
    need(credit>=full and (credit-full)%TILE==0,"Invalid partial credit")
    return credit,marker.rsplit(" ",1)[0]+f" {credit}"


def trace(rows,cfg,arm,scores):
    with patch.object(p.audit,"reuse",partial_credit if arm=="partial" else FULL):
        return p.trace(rows,cfg,"reuse",scores)


def check_arm(cfg,arm,run,scores,ref):
    p.audit.keys(run,"launch rows trace events status exit_status"+("" if scores else " setup_s queue_s"),arm)
    p.exact(run["launch"],contract(cfg,arm,scores),"Controls, placement or slot")
    need(type(run["exit_status"]) is int and run["exit_status"] in (0,-15),"Server exit")
    p.exact(run["status"],[],"CLI status")
    p.audit.products(run["events"],cfg)
    need(not any(s.startswith(t.ATTENTION) for s in run["events"]),"Unexpected attention setting")
    rows = run["rows"]
    need(len(rows)==3,"Three directory questions required")
    for row,name,expected in zip(rows,p.QUESTIONS,ref,strict=True):
        p.check_row(row,name[0],cfg,scores)
        p.same_result(row,expected,scores,arm)
        if arm=="blocks":
            p.exact(row["cache_n"],expected["cache_n"],"Prior cache credit")
    p.exact(run["trace"],trace(rows,cfg,arm,scores),"Prefix or slot trace")
    if arm=="partial":
        need(all(r["cache_n"]>e["cache_n"] for r,e in zip(rows[1:],ref[1:],strict=True)),
             "Partial credit never used on a hit")
    if not scores:
        for field in ("setup_s","queue_s"):
            p.audit.elapsed(run[field],field)
        need(sum(r["wall_s"] for r in rows)<=run["queue_s"]+1e-6,"Invalid queue interval")
    return rows


def metrics(rounds):
    def report(measure):
        a,b = [[measure(pair["runs"][arm]) for pair in rounds] for arm in ARMS]
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        return dict(blocks=median(a),partial=median(b),paired=median(ratios),ratios=ratios,
                    wins=sum(x>1 for x in ratios),combined=sum(a)/sum(b),
                    blocks_first=median((ratios[0],ratios[3])),partial_first=median(ratios[1:3]))
    return dict(queue_s=report(lambda r:r["queue_s"]),
                first_s=report(lambda r:r["rows"][0]["ttft_s"]),
                follow_s=report(lambda r:sum(q["ttft_s"] for q in r["rows"][1:])),
                prompt_ms=report(lambda r:sum(q["prompt_ms"] for q in r["rows"])))


def schedule(phase):
    return [ARMS,*PAIRS] if phase=="time" else [ARMS]


def experiment(phase,model,pins,proof=None,fallback=None):
    need(phase in ("check","time","avx2") and model in FILES,"Setting")
    need((phase=="time")==bool(proof)==bool(fallback),"Both score proofs required for timing only")
    cfg = config(model,pins,phase=="avx2")
    records = {}
    for key,raw in (("check",proof),("avx2",fallback)):
        if raw:
            doc = validate(raw,pins)
            need(doc["phase"]==key and doc["config"]["model"]==model,"Incorrect prerequisite")
            records[key] = digest(raw)
    return dict(phase=phase,config=cfg,proofs=records)


def analyze(meta,rounds):
    phase,cfg = meta["phase"],meta["config"]
    scores = phase!="time"
    ref = reference(cfg["model"],cfg["avx2"])
    cached = {}
    for order,group in zip(schedule(phase),rounds,strict=True):
        p.audit.keys(group,"order runs",phase)
        need(group["order"]==order and set(group["runs"])==set(ARMS),"Launch order")
        for arm in order:
            rows = check_arm(cfg,arm,group["runs"][arm],scores,ref)
            n = sum(r["cache_n"] for r in rows)
            need(cached.setdefault(arm,n)==n,"Inconsistent credit")
    inputs = sum(len(r["ids"]) for r in ref)
    outputs = sum(len(r["tokens"]) for r in ref)
    trajectory = digest(encode([p.fingerprint(r,True) for r in ref])) if scores else None
    summary = dict(inputs=inputs,cached=cached,evaluated={k:inputs-v for k,v in cached.items()},
                   output_ids=outputs,fp32_per_arm=outputs*cfg["width"] if scores else 0,trajectory=trajectory)
    if not scores:
        summary.update(metrics(rounds[1:]))
    return summary


def validate(raw,pins,proof=None,fallback=None):
    doc = p.audit.decode(raw)
    need(raw==encode(doc),"Noncanonical report")
    meta = experiment(doc["phase"],doc["config"]["model"],pins,proof,fallback)
    summary = analyze(meta,doc["rounds"])
    need(encode(meta|dict(rounds=doc["rounds"],summary=summary))==raw,"Report identity or summary")
    return doc


def console(doc):
    cfg,data = doc["config"],doc["summary"]
    lines = [f"{cfg['model']} {cfg['context']} {doc['phase']} {cfg['server_sha256']}"]
    lines.append(f"{data['inputs']} prompt IDs, {data['output_ids']} generated per arm")
    for arm in ARMS:
        lines.append(f"{arm} {data['cached'][arm]} cached, {data['evaluated'][arm]} evaluated")
    if doc["phase"]=="time":
        for key in ("queue_s","first_s","follow_s","prompt_ms"):
            r = data[key]
            lines.append(f"{key} {r['blocks']:.6f} {r['partial']:.6f} {r['paired']:.5f} {r['wins']}/4")
    else:
        lines.append(f"{data['fp32_per_arm']} FP32 values compared per arm")
    lines.append("PASS "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


def launch(src,modules,model,cfg,arm,scores,dry=False):
    driver,batch,local,_ = modules
    ctx = cfg["context"]
    alias,steps = cfg["model"],cfg["steps"]
    partial = arm=="partial"
    options = SimpleNamespace(alias=alias,scores=scores,steps=steps)
    docs = p.documents(ctx)
    items = [batch.Request(i+1,k,v,steps) for i,(k,v) in enumerate(docs)]
    stdin = "".join(json.dumps(dict(id=k,prompt=v))+"\n" for k,v in docs)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    if cfg["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    cmd = ["batch_prompts.py",alias,"--ctx",str(ctx),"--slots","1","--weights","mapped",
           "--raw","--threads","3","--mask","0x15","--steps",str(steps),"--reuse-prefix"]
    if partial:
        cmd.append("--partial-prefix")
    stdout,stderr = StringIO(),StringIO()
    rows,procs,info = [],[],{}
    data = dict(launch=info,rows=rows)
    expected = contract(cfg,arm,scores)
    running,popen = local.running,subprocess.Popen
    current = None

    class DryStop(Exception):
        pass

    def observe(argv,*args,**kw):
        need(not info and argv[:3]==[str(src/BINARY),"-m",str(model)],"Unexpected server or model")
        child = kw["env"]
        need("LLMCPU_TEST_IDS" not in child and "LLMCPU_TEST_SLOT_LOGITS" not in child,"Instrumentation")
        child["LLMCPU_TEST_IDS"] = "1"
        if scores:
            child["LLMCPU_TEST_SLOT_LOGITS"] = "1"
        argv = argv+["--no-log-prefix","--no-log-timestamps"]
        flags = argv[3:]
        at = flags.index("--port")+1
        need(flags[at].isdecimal() and 0<int(flags[at])<65536,"Server port")
        flags[at] = "PORT"
        info.update(flags=flags,controls={k:v for k,v in child.items() if k.startswith("LLMCPU_")})
        for field in ("flags","controls"):
            p.exact(info[field],expected[field],"Unexpected "+field+" "+repr(info[field]))
        if dry:
            raise DryStop
        proc = popen(argv,*args,**kw)
        procs.append(proc)
        return proc

    def complete(client,item,slot,ids,previous=None,*,credit=None):
        need(slot==0 and client is current and item==items[len(rows)],"Unexpected request order")
        need(previous==(rows[-1]["ids"] if rows else []),"Changed CLI history")
        need(credit is (batch.dense_partial_reusable if partial else None),"Unexpected credit function")
        with patch.object(p.audit,"reuse",partial_credit if partial else FULL):
            result = transport.requests(options,client,driver,local,"reuse",rows,item.key,ids)
        actual = (credit or batch.reusable)(previous,ids)
        p.exact(actual,rows[-1]["cache_n"],"Caller and server disagree")
        return result

    @contextmanager
    def session(path,backend,threads,context,**kw):
        nonlocal current
        need((path,backend,threads,context)==(model,"cpu",3,ctx) and current is None,"CPU pool")
        settings = dict(weights="mapped",mask="0x15",one_shot=True,independent_slots=1,
                        independent_prefix=alias,independent_alias=None,independent_partial=partial,tuned_ops=False)
        p.exact(kw,settings,"Wrong CLI context, selection or prefix configuration")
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
            start = perf_counter()
            yield client
            elapsed = perf_counter()-start
            need(len(rows)==3 and sorted(os.sched_getaffinity(client.pid))==CPUS,"Queue or worker drift")
            if not scores:
                data.update(setup_s=client.setup,queue_s=elapsed)

    with (patch.dict(os.environ,env,clear=True),patch.object(local,"running",session),
          patch.object(batch,"complete_ids",complete),patch.object(subprocess,"Popen",observe),
          patch.object(sys,"argv",cmd),patch.object(sys,"stdin",StringIO(stdin)),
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
                          generated_tokens=steps) for r in rows],"Unexpected CLI output")
    proc, = procs
    lines = current.evidence
    need(not any("using device CUDA" in s for s in lines),"Unexpected CUDA dispatch")
    with patch.object(driver,"cut",aligned if partial else driver.cut):
        driver.check_trace(options,"blocks",rows,lines)
    data.update(trace=[s for s in lines if s.startswith(t.TAGS)],
                events=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(t.TAGS)}),
                status=stderr.getvalue().splitlines(),exit_status=proc.returncode)
    return data


def check_setup(src,pins):
    # Stop at process creation. Verify the client, command and environment
    # without starting a server, reading a GGUF or opening a network socket.
    modules = transport.load(src)
    local = modules[2]
    need(local.ROOT==src and local.runtime("cpu",None,{})==src/BINARY,"Different launcher")
    with patch.object(local.socket,"socket") as factory:
        factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1",31001)
        stat = Path.stat
        for alias in MODELS.values():
            model = Path("/fixture")/local.MODEL_FILES[alias]
            def fixture_stat(path,**kw):
                if path==model:
                    return SimpleNamespace(st_size=local.fetch_desktop.SINGLE_FILE_BYTES[alias])
                return stat(path,**kw)
            with patch.object(local,"resolve_model",return_value=model),patch.object(Path,"stat",fixture_stat):
                for avx2,scores in ((False,True),(True,True),(False,False)):
                    cfg = config(alias,pins,avx2)
                    for arm in ARMS:
                        launch(src,modules,model,cfg,arm,scores,True)
    print("PASS 12 launcher checks",digest(pins))


def publish(path,raw):
    with path.open("xb") as f:
        f.write(raw)
    need(path.read_bytes()==raw,"Incomplete publication")


def live(src,out,meta,pins,proof,fallback):
    cfg = meta["config"]
    phase = meta["phase"]
    need(snapshot(src)==pins and sorted(os.sched_getaffinity(0))==CPUS,"Source, server or affinity")
    modules = transport.load(src)
    _,_,local,weights = modules
    alias = cfg["model"]
    model = local.resolve_model(alias)
    need(local.ROOT==src and model.samefile(src/"models"/alias/local.MODEL_FILES[alias]),"Wrong checkout or GGUF")
    rejected = out.with_suffix(".rejected.json")
    need(not any(os.path.lexists(path) for path in (out,rejected)) and out.parent.is_dir(),"New report path required")
    paths = [model,src/BINARY,*[src/("scripts/"+name+".py") for name in p.SCRIPTS]]
    states = [weights.identity(path) for path in paths]

    def check():
        need(sorted(os.sched_getaffinity(0))==CPUS and states==[weights.identity(path) for path in paths],
             "Changed inputs or CPU placement")

    rounds = []
    data = meta | dict(rounds=rounds)
    scores = phase!="time"
    try:
        with model.open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            need(file_digest(f,"sha256").hexdigest()==cfg["model_sha256"],"GGUF hash")
            ref = reference(alias,cfg["avx2"])
            for order in schedule(phase):
                runs = {}
                rounds.append(dict(order=order,runs=runs))
                for arm in order:
                    check()
                    runs[arm] = launch(src,modules,model,cfg,arm,scores)
                    check()
                    check_arm(cfg,arm,runs[arm],scores,ref)
        need(snapshot(src)==pins,"Changed source or server")
        data["summary"] = analyze(meta,rounds)
        body = encode(data)
        validate(body,pins,proof,fallback)
    except BaseException:
        publish(rejected,encode(data))
        raise
    publish(out,body)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","time","audit"))
    cli.add_argument("--pins",type=Path,required=True)
    cli.add_argument("--source",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--model",choices=MODELS.values())
    cli.add_argument("--server-sha")
    cli.add_argument("--avx2",action="store_true")
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--fallback",type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    need(bool(args.server_sha)==(args.action in ("prepare","preflight")),"Supply --server-sha for setup only")
    if args.action=="audit":
        need(args.out and not (args.model or args.avx2 or args.source),"Supply report and pins")
    else:
        need(args.source,"Supply --source")
        source = args.source.resolve(strict=True)
    if args.action in ("prepare","preflight"):
        need(not any((args.out,args.model,args.avx2,args.proof,args.fallback)),"Supply only source and manifest")
        pins = snapshot(source)
        need(identity(pins)[BINARY]==args.server_sha,"Server hash")
        check_setup(source,pins)
        if args.action=="prepare":
            publish(args.pins,pins)
        need(args.pins.read_bytes()==pins,"Manifest changed")
        return
    proof = args.proof.read_bytes() if args.proof else None
    fallback = args.fallback.read_bytes() if args.fallback else None
    pins = args.pins.read_bytes()
    if args.action!="audit":
        need(args.model and args.out and (not args.avx2 or args.action=="check"),"Check model, output or ISA")
        meta = experiment("avx2" if args.avx2 else args.action,args.model,pins,proof,fallback)
        live(source,args.out,meta,pins,proof,fallback)
    doc = validate(args.out.read_bytes(),pins,proof,fallback)
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
