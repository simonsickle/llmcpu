"""Replay three staff-directory requests with the same prefix cache and two attention settings."""
from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
from functools import lru_cache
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
BASE = next(p/REL for p in HERE.parents if (p/REL/"audit.py").is_file())
OLD = BASE/"long/requests"
DENSE = BASE/"dense/combined/serve"
SOURCE = BASE.parents[1]/"avx512/prompt-attention/variants/source.sha256"
PARENT = "fadfe908272666e1afbf0cccc92724d5f0e3d61594e508da15176adb518f4177"
BINARY = "build/linux/bin/llama-server"
SERVER = "b16a9a56c9cf64bbf06283fd81c5a985f199777c36a4fa2b82c5ed6da146d561"
CHANGED = {"scripts/local.py","scripts/batch_prompts.py","tests/test_prefix_blocks.py"}
CPUS = [0,2,4]
SETTINGS = {2048:("qwen3-4b",4),4096:("qwen3-0.6b",8),8192:("qwen3-0.6b",8)}
REFERENCES = {
    2048:(DENSE/"raw/dense98-q4-check.json.gz","a65bf22d4f34f0614a9b07467e7ba09ed820805511e980b78eb06885196d1e04"),
    4096:(OLD/"raw/long64-scores-4096-qwen3-0.6b.json.gz","abe29bf693f9f1e79e37d75d7d15474ad26e58c86dafd99e46769f8bfc4ee67d"),
    8192:(OLD/"raw/long64-scores-8192-qwen3-0.6b.json.gz","9753fe81713595fe62151b188caaa0143e1749c37c7204c3b35671a361210eb9"),
}
ARMS = ["plain","tuned"]
PAIRS = [ARMS,ARMS[::-1],ARMS[::-1],ARMS]
TAGS = ("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")
ATTENTION = ("llmcpu tiled attention","llmcpu paired KV","llmcpu grouped KV")
FEATURES = {
    "products":"llmcpu tiled attention AVX-512",
    "transpose":"llmcpu tiled attention K pack AVX-512",
    "masks":"llmcpu tiled attention mask AVX-512",
    "paired":"llmcpu paired KV AVX-512",
    "prefetch":"llmcpu paired KV prefetch AVX-512",
    "long":"llmcpu paired KV long AVX-512",
}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(doc):
    return (json.dumps(doc,allow_nan=False,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()


def pinned(path,h):
    body = path.read_bytes()
    need(digest(body)==h,"Changed input "+path.name)
    return body


def helper(name,h):
    path = OLD/name
    obj = ModuleType("batch_"+path.stem)
    obj.__file__ = str(path)
    exec(compile(pinned(path,h),str(path),"exec"),obj.__dict__)
    return obj


@lru_cache(maxsize=3)
def protocol(ctx):
    # Keep each template and fixed-length b13171 transport exactly as in its earlier comparison.
    p = helper("protocol.py","fe089a684821d72cf097d554603d576d2d99b037f07914cc5762ecd81419708a")
    if ctx==2048:
        p.BRANCHES = ("East","West")
        p.QUESTIONS = (("Amina",0,"city"),("Willem",1,"desk"),("Clara",1,"team"))
    p.STEPS = SETTINGS[ctx][1]
    with patch.dict(sys.modules,{"protocol":p}):
        run = helper("run.py","fd88cca6b68e53c7633083b5540e1d33abf004e67b11fe47d707606b09bf6a37")
    return p,run


def ledger(entries):
    return "".join(v+"  "+k+"\n" for k,v in sorted(entries.items())).encode()


def table(data):
    return {k:v for v,k in (s.split("  ",1) for s in data.decode().splitlines())}


def identity(pins):
    old = table(pinned(SOURCE,PARENT))
    expected = old | {BINARY:SERVER,"driver/tuned.py":digest(Path(__file__).read_bytes())}
    actual = table(pins)
    need(ledger(actual)==pins and expected.keys()==actual.keys(),"Unexpected launch manifest")
    for name,value in actual.items():
        need((len(value)==64 and len(bytes.fromhex(value))==32) and
             (name in CHANGED)==(value!=expected[name]),"Unexpected digest "+name)
    return actual


def snapshot(src):
    need(not (src/"build/desktop/bin/llama-server").exists(),"Ambiguous CPU server")
    data = {k:digest((src/k).read_bytes()) for k in table(pinned(SOURCE,PARENT))}
    data.update({BINARY:digest((src/BINARY).read_bytes()),"driver/tuned.py":digest(Path(__file__).read_bytes())})
    pins = ledger(data)
    identity(pins)
    return pins


def config(ctx,pins,avx2):
    identity(pins)
    alias,steps = SETTINGS[ctx]
    p,_ = protocol(ctx)
    width,h = p.audit.MODELS[alias]
    return dict(context=ctx,model=alias,steps=steps,workers=CPUS,weights="mapped",slots=1,
                width=width,ubatch=256,model_sha256=h,server_sha256=SERVER,avx2=avx2,
                manifest=digest(pins),reference=archived(ctx,avx2)[1],documents=p.audit.digest(p.documents(ctx)),
                seed=1,temperature=0,ignore_eos=True,raw=True)


def archived(ctx,avx2):
    pair = REFERENCES[ctx]
    if ctx==2048 and avx2:
        pair = (DENSE/"raw/dense98-q4-avx2-check.json.gz","37fc87038d9b488c8738c88c4c073338c283752c0483ead0d8a0be77bf19f391")
    return pair


def reference(ctx,avx2=False):
    p,_ = protocol(ctx)
    old = p.audit.decode(gzip.decompress(pinned(*archived(ctx,avx2))))
    rows = old["rounds"][0]["reuse"]["rows"][:3]
    for arm in ("fresh","recompute"):
        for a,b in zip(rows,old["rounds"][0][arm]["rows"][:3],strict=True):
            p.same_result(a,b,True,arm)
    return rows


def contract(cfg,arm,scores):
    p,_ = protocol(cfg["context"])
    spec = p.contract(cfg,"reuse",scores)
    env = spec["controls"]
    if cfg["context"]==2048:
        env["LLMCPU_PREFIX_DENSE"] = spec["slot"]["llmcpu_prefix_dense"] = cfg["model"]
    if arm=="tuned":
        env.update(LLMCPU_GROUPED_KV="0",LLMCPU_KV512="1",LLMCPU_KV512_PREFETCH="1",
                   LLMCPU_FA512="1",LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")
        if cfg["context"]!=2048:
            env["LLMCPU_KV512_LONG"] = "1"
    return spec


def features(cfg,arm):
    if arm=="plain" or cfg["avx2"]:
        return []
    return list(FEATURES)[:{2048:3,4096:5,8192:6}[cfg["context"]]]


def status(cfg,arm):
    if arm=="plain":
        return []
    prefix = cfg["model"]+" "
    markers = features(cfg,arm)
    prompt = ("Prompt attention used AVX-512, key transpose, uniform masks." if markers else
              "Prompt attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
              "one to four batch workers and at least 64 queries in a batch.")
    if cfg["context"]==2048:
        paired = ("Four-query pairing stayed off. It needs AVX-512 VNNI, three workers, "
                  "32 query heads and 8 FP16 KV heads, a visible key at position 2,049 "
                  "and at most 4,096 cache positions including padding.")
    elif "paired" in markers:
        paired = "Paired attention used AVX-512, prefetch"+(", extended range." if "long" in markers else ".")
    else:
        paired = ("Paired attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, "
                  "one to four workers and more than 2,048 visible keys.")
    return [prefix+prompt,prefix+paired]


def check_arm(cfg,arm,run,scores,ref,check_scores):
    p,_ = protocol(cfg["context"])
    p.audit.keys(run,"launch rows trace events status exit_status"+("" if scores else " setup_s queue_s"),arm)
    p.exact(run["launch"],contract(cfg,arm,scores),"Controls, placement or slot")
    need(type(run["exit_status"]) is int and run["exit_status"] in (0,-15),"Server exit")
    p.exact(run["status"],status(cfg,arm),"CLI status")
    p.audit.products(run["events"],cfg)
    markers = sorted(FEATURES[k] for k in features(cfg,arm))
    p.exact([s for s in run["events"] if s.startswith(ATTENTION)],markers,"Prompt or decode selection")
    rows = run["rows"]
    need(len(rows)==3,"Three directory questions required")
    for row,name,expected in zip(rows,p.QUESTIONS,ref,strict=True):
        p.check_row(row,name[0],cfg,scores)
        if scores and not check_scores:
            # The original 4K/8K control used AVX-512. Compare AVX2 inputs
            # here and check every score against the fresh AVX2 baseline.
            p.exact(row["ids"],expected["ids"],"AVX2 prompt IDs")
        else:
            p.same_result(row,expected,check_scores,arm)
        p.exact(row["cache_n"],expected["cache_n"],"Cache credit")
    p.exact(run["trace"],p.trace(rows,cfg,"reuse",scores),"Prefix or slot trace")
    if not scores:
        for field in ("setup_s","queue_s"):
            p.audit.elapsed(run[field],field)
        need(sum(r["wall_s"] for r in rows)<=run["queue_s"]+1e-6,"Invalid queue interval")
    return rows


def metrics(rounds):
    from statistics import median
    def report(measure):
        a,b = [[measure(pair["runs"][arm]) for pair in rounds] for arm in ARMS]
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        return dict(plain=median(a),tuned=median(b),paired=median(ratios),ratios=ratios,
                    wins=sum(x>1 for x in ratios),combined=sum(a)/sum(b),
                    plain_first=median((ratios[0],ratios[3])),tuned_first=median(ratios[1:3]))
    return dict(queue_s=report(lambda r:r["queue_s"]),
                first_s=report(lambda r:r["rows"][0]["ttft_s"]),
                follow_s=report(lambda r:sum(q["ttft_s"] for q in r["rows"][1:])),
                prompt_ms=report(lambda r:sum(q["prompt_ms"] for q in r["rows"])))


def schedule(phase):
    return [ARMS,*PAIRS] if phase=="time" else [ARMS]


def experiment(phase,ctx,pins,proof,fallback):
    need(phase in ("time","check","avx2") and ctx in SETTINGS,"Setting")
    need((phase=="time")==bool(proof)==bool(fallback),"Supply both score proofs for timing only")
    cfg = config(ctx,pins,phase=="avx2")
    records = {}
    for key,raw in (("check",proof),("avx2",fallback)):
        if raw:
            doc = validate(raw,pins)
            need(doc["phase"]==key and doc["config"]["context"]==ctx,"Incorrect prerequisite")
            records[key] = digest(raw)
    return dict(phase=phase,config=cfg,proofs=records)


def analyze(meta,rounds):
    phase,cfg = meta["phase"],meta["config"]
    scores = phase!="time"
    p,_ = protocol(cfg["context"])
    ref = reference(cfg["context"],cfg["avx2"])
    for order,group in zip(schedule(phase),rounds,strict=True):
        p.audit.keys(group,"order runs",phase)
        need(group["order"]==order and set(group["runs"])==set(ARMS),"Launch order")
        for arm in order:
            run = group["runs"][arm]
            compare = scores and (arm=="tuned" or not cfg["avx2"] or cfg["context"]==2048)
            rows = check_arm(cfg,arm,run,scores,ref,compare)
            if scores and arm=="plain":
                ref = rows
    inputs = sum(len(r["ids"]) for r in ref)
    cached = sum(r["cache_n"] for r in ref)
    n = sum(len(r["tokens"]) for r in ref)
    summary = dict(inputs=inputs,cached=cached,evaluated=inputs-cached,output_ids=n,
                   fp32_per_arm=n*cfg["width"] if scores else 0,
                   trajectory=digest(encode(ref)) if scores else None,markers=features(cfg,"tuned"))
    if not scores:
        summary.update(metrics(rounds[1:]))
    return summary


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(raw==encode(doc),"Invalid report or duplicate key")
    meta = experiment(doc["phase"],doc["config"]["context"],pins,proof,fallback)
    summary = analyze(meta,doc["rounds"])
    need(encode(meta|dict(rounds=doc["rounds"],summary=summary))==raw,"Report identity or summary")
    return doc


def console(doc):
    cfg,data = doc["config"],doc["summary"]
    lines = [f"{cfg['model']} {cfg['context']} {doc['phase']} {cfg['server_sha256']}"]
    lines.append(f"{data['inputs']} prompt IDs, {data['cached']} cached, {data['output_ids']} generated per arm")
    lines.append("Features "+", ".join(data["markers"]))
    if doc["phase"]=="time":
        for key in ("queue_s","first_s","follow_s","prompt_ms"):
            r = data[key]
            lines.append(f"{key} {r['plain']:.6f} {r['tuned']:.6f} {r['paired']:.5f} {r['wins']}/4")
    else:
        lines.append(f"{data['fp32_per_arm']} FP32 values compared per arm")
    lines.append("PASS "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


def launch(src,modules,model,cfg,arm,scores,dry=False):
    driver,batch,local,_ = modules
    ctx = cfg["context"]
    p,transport = protocol(ctx)
    alias,steps = SETTINGS[ctx]
    options = SimpleNamespace(alias=alias,scores=scores,steps=steps)
    docs = p.documents(ctx)
    items = [batch.Request(i+1,k,v,steps) for i,(k,v) in enumerate(docs)]
    stdin = "".join(json.dumps(dict(id=k,prompt=v))+"\n" for k,v in docs)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    if cfg["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    cmd = ["batch_prompts.py",alias,"--ctx",str(ctx),"--slots","1","--weights","mapped",
           "--raw","--threads","3","--mask","0x15","--steps",str(steps),"--reuse-prefix"]
    if arm=="tuned":
        cmd.append("--tuned-ops")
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

    def complete(client,item,slot,ids,previous=None):
        need(slot==0 and client is current and item==items[len(rows)],"Unexpected request order")
        need(previous==(rows[-1]["ids"] if rows else []),"Changed CLI history")
        return transport.requests(options,client,driver,local,"reuse",rows,item.key,ids)

    @contextmanager
    def session(path,backend,threads,context,**kw):
        nonlocal current
        need((path,backend,threads,context)==(model,"cpu",3,ctx) and current is None,"CPU pool")
        settings = dict(weights="mapped",mask="0x15",one_shot=True,independent_slots=1,
                        independent_prefix=alias,independent_alias=None,independent_partial=False)
        if arm=="tuned" or "tuned_ops" in kw:
            settings["tuned_ops"] = arm=="tuned"
        p.exact(kw,settings,"Wrong CLI context, selection or prefix configuration")
        with running(path,backend,threads,context,**kw) as client:
            current = client
            need(client.binary==src/BINARY and os.path.samefile(src/BINARY,f"/proc/{client.pid}/exe") and
                 client.weights=="mapped" and client.ubatch_size==256 and client.checkpoints_disabled,
                 "Wrong server, weights, checkpoints or microbatch")
            batch.verify_pool(client,1,ctx,model,prefix=True)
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
    driver.check_trace(options,"blocks",rows,lines)
    data.update(trace=[s for s in lines if s.startswith(TAGS)],
                events=sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(TAGS)}),
                status=stderr.getvalue().splitlines(),exit_status=proc.returncode)
    return data


def check_setup(src,pins):
    # Stop at process creation. Verify the client, command and environment
    # without starting a server, reading a GGUF or opening a network socket.
    _,transport = protocol(4096)
    modules = transport.load(src)
    local = modules[2]
    need(local.ROOT==src and local.runtime("cpu",None,{})==src/BINARY,"Different launcher")
    with patch.object(local.socket,"socket") as factory:
        factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1",31001)
        for ctx,(alias,_) in SETTINGS.items():
            model = Path("/fixture")/local.MODEL_FILES[alias]
            with patch.object(local,"resolve_model",return_value=model):
                for avx2,scores in ((False,True),(True,True),(False,False)):
                    cfg = config(ctx,pins,avx2)
                    for arm in ARMS:
                        launch(src,modules,model,cfg,arm,scores,True)
    print("PASS 18 launcher checks",digest(pins))


def publish(path,raw):
    with path.open("xb") as f:
        f.write(raw)
    need(path.read_bytes()==raw,"Incomplete publication")


def live(src,out,meta,pins,proof,fallback):
    cfg = meta["config"]
    phase,ctx = meta["phase"],cfg["context"]
    p,transport = protocol(ctx)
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
            ref = reference(ctx,cfg["avx2"])
            for order in schedule(phase):
                runs = {}
                rounds.append(dict(order=order,runs=runs))
                for arm in order:
                    check()
                    runs[arm] = launch(src,modules,model,cfg,arm,scores)
                    check()
                    compare = scores and (arm=="tuned" or phase=="check" or ctx==2048)
                    rows = check_arm(cfg,arm,runs[arm],scores,ref,compare)
                    if scores and arm=="plain":
                        ref = rows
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
    cli.add_argument("--ctx",type=int,choices=tuple(SETTINGS))
    cli.add_argument("--avx2",action="store_true")
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--fallback",type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    if args.action=="audit":
        need(args.out and not (args.ctx or args.avx2 or args.source),"Supply report and pins")
    else:
        need(args.source,"Supply --source")
        source = args.source.resolve(strict=True)
    if args.action in ("prepare","preflight"):
        need(not any((args.out,args.ctx,args.avx2,args.proof,args.fallback)),"Supply only source and manifest")
        pins = snapshot(source)
        check_setup(source,pins)
        if args.action=="prepare":
            publish(args.pins,pins)
        need(args.pins.read_bytes()==pins,"Manifest changed")
        return
    proof = args.proof.read_bytes() if args.proof else None
    fallback = args.fallback.read_bytes() if args.fallback else None
    pins = args.pins.read_bytes()
    if args.action!="audit":
        need(args.ctx and args.out and (not args.avx2 or args.action=="check"),"Check context, output or ISA")
        meta = experiment("avx2" if args.avx2 else args.action,args.ctx,pins,proof,fallback)
        live(source,args.out,meta,pins,proof,fallback)
    doc = validate(args.out.read_bytes(),pins,proof,fallback)
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
