"""Check full-block reuse on 4,096-position dense Qwen queues with three mapped CPU workers."""
from contextlib import redirect_stderr
import fcntl
from functools import lru_cache
from hashlib import file_digest, sha256
from io import StringIO
import os
from pathlib import Path
import subprocess
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/prefix-blocks/dense")
BASE = next(r/REL for r in HERE.parents if (r/REL/"partial/launch.sha256").is_file())
PREVIOUS = BASE/"partial/launch.sha256"
DRIVER = "driver/longdense.py"
CTX = 4096
CHANGED = {"scripts/local.py","scripts/batch_prompts.py","tests/test_prefix_blocks.py",
           "src/desktop/slot_context.inc","src/desktop/prefix_blocks.cmake"}


def helper(name,h):
    path = BASE/name
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=h:
        raise ValueError("Different controller "+name)
    result = ModuleType("long_"+path.stem)
    result.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),result.__dict__)
    return result


# Keep these private. The archived drivers are also used unchanged by their own studies.
q = helper("partial/partial.py","48bbf3ed8f5c045ce959284d4d4cac149abfc9b372bd563c96752515d9acb897")
dense = helper("combined/serve/dense.py","f306fed31bb70d1647bef55ce357d330b673bb82cfb2c475c4b0c7678e96bfc5")
need,ledger,table,digest,encode = q.need,q.ledger,q.table,q.digest,q.encode
BINARY,CPUS,MODELS = q.BINARY,q.CPUS,q.MODELS
previous_identity = q.identity
FEATURES = {key:value for key,value in q.t.FEATURES.items() if key!="long"}
FEATURES["four"] = "llmcpu paired KV four queries AVX-512"


def baseline():
    original = q.t.pinned(PREVIOUS,"09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146")
    entries = previous_identity(original)
    return {k:h for k,h in entries.items() if not k.startswith(("driver/","build/"))}


def identity(pins):
    before = baseline()
    data = table(pins)
    need(len(before)==352 and ledger(data)==pins and set(data)==set(before)|{DRIVER,BINARY},"Source inventory")
    need(data[DRIVER]==digest(Path(__file__).read_bytes()),"Driver changed")
    need({k for k,v in before.items() if data[k]!=v}==CHANGED,"Expected exactly five source changes")
    need(all(len(h)==64 and bytes.fromhex(h).hex()==h for h in data.values()),"Invalid digest")
    return data


def snapshot(src):
    need(not (src/"build/desktop/bin/llama-server").exists(),"Ambiguous CPU server")
    entries = {k:digest((src/k).read_bytes()) for k in [*baseline(),BINARY]}
    entries[DRIVER] = digest(Path(__file__).read_bytes())
    pins = ledger(entries)
    identity(pins)
    return pins


def shapes(rows,ctx,arm,scores):
    need(ctx==CTX and len(rows)==3,"Three questions in one 4,096-token slot")
    prompts = [r["ids"] for r in rows]
    need(len({tuple(ids) for ids in prompts})==3,"Duplicate prompt")
    shared = next((i for i,col in enumerate(zip(*prompts)) if len(set(col))>1),min(map(len,prompts)))
    need(2048<=shared<min(map(len,prompts)) and max(map(len,prompts))<=2850,
         "Missing shared 2K prefix or unexpected six-branch directory")
    if arm=="reuse":
        need(rows[0]["cache_n"]==0 and all(r["cache_n"]>=2048 for r in rows[1:]),"Missing prefix hits")


@lru_cache(maxsize=2)
def adapter(pins):
    """Extend the byte-checked dense transport to the tuned launcher switch."""
    original = dense.pinned
    def load(name,h,edits=()):
        if name=="run.py":
            edits += (
                ("independent_partial=False)", "independent_partial=False,tuned_ops=args.tuned)"),
                ('f"--{arm}-prefix"]', 'f"--{arm}-prefix"]\n            if args.tuned: cmd.append("--tuned-ops")'),
                ('    lines=current.evidence', '''    lines=current.evidence
    need(not any("using device CUDA" in s for s in lines),"Unexpected CUDA dispatch")'''),
                ('            yield client\n            elapsed=perf_counter()-start',
                 '''            yield client
            elapsed=perf_counter()-start
            need(sorted(os.sched_getaffinity(client.pid))==info["affinity"],"Worker drift")'''),
            )
        return original(name,h,edits)
    with patch.object(dense,"pinned",load), patch.object(dense,"CTX",CTX):
        p,transport = dense.adapter(pins)
    old,_ = q.t.protocol(CTX)
    p.BRANCHES,p.QUESTIONS,p.shapes = old.BRANCHES[:6],old.QUESTIONS,shapes
    contract = p.contract
    def expected(cfg,arm,scores):
        spec = contract(cfg,arm,scores)
        if cfg.get("tuned"):
            need(cfg["model"]==MODELS["q3"] and arm=="reuse","Unexpected tuned arm")
            # Three prompt operations and the 4B decode path, without the 0.6B long switch.
            spec["controls"].update(LLMCPU_GROUPED_KV="0",LLMCPU_KV512="1",LLMCPU_KV512_PREFETCH="1",
                                    LLMCPU_FA512="1",LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")
        return spec
    p.contract = expected
    return p,transport


def config(model,pins,avx2):
    h = identity(pins)
    p,_ = adapter(pins)
    return p.metadata(model,CTX,avx2,h[BINARY],dense.script_hashes(p,pins)) | {"manifest":digest(pins)}


def arms(model):
    return ["fresh","recompute","reuse"]+(["tuned"] if model==MODELS["q3"] else [])


def schedule(model,phase):
    if phase!="time":
        return [arms(model)]
    pair = ["recompute",arms(model)[-1]]
    # An unmeasured launch of both arms precedes the counterbalanced four pairs.
    return [pair,pair,pair[::-1],pair[::-1],pair]


def status(cfg,arm):
    if arm!="tuned":
        return []
    lines = q.t.status(cfg | dict(context=2048),"tuned")
    if not cfg["avx2"]:
        lines[1] = cfg["model"]+" Paired attention used AVX-512, four queries per KV head, prefetch."
    return lines


def features(cfg,arm):
    return list(FEATURES) if arm=="tuned" and not cfg["avx2"] else []


def check_arm(p,cfg,arm,run,scores,ref):
    mode = "reuse" if arm=="tuned" else arm
    p.exact(run["status"],status(cfg,arm),"Launcher status")
    core = {k:v for k,v in run.items() if k!="status"}
    rows = p.launch(cfg | dict(tuned=arm=="tuned"),mode,core,scores,ref)
    markers = [s for s in run["events"] if s.startswith(q.t.ATTENTION)]
    p.exact(markers,sorted(FEATURES[k] for k in features(cfg,arm)),"Unexpected prompt or decode operations")
    return rows


def experiment(phase,model,pins,proof=None,fallback=None):
    need(phase in ("check","avx2","time") and model in MODELS.values(),"Model or phase")
    need((phase=="time")==bool(proof)==bool(fallback),"Both CPU proofs required for timing only")
    cfg = config(model,pins,phase=="avx2")
    records = {}
    for key,raw in (("check",proof),("avx2",fallback)):
        if raw:
            doc = validate(raw,pins)
            need(doc["phase"]==key and doc["config"]["model"]==model,"Incorrect prerequisite")
            records[key] = digest(raw)
            if key=="check":
                need(doc["config"]==cfg,"Changed CPU settings")
    return dict(config=cfg,phase=phase,proofs=records)


def metrics(model,rounds):
    # The same measures as the short dense comparison. A is recompute.
    # B reuses full blocks, and also requests tuned attention on Qwen3 4B.
    with patch.object(q,"ARMS",["recompute",arms(model)[-1]]):
        data = q.metrics(rounds)
    keys = {"blocks":"a","partial":"b","blocks_first":"a_first","partial_first":"b_first"}
    return {k:{keys.get(key,key):v for key,v in row.items()} for k,row in data.items()}


def reference(proof):
    return q.p.audit.decode(proof)["rounds"][0]["runs"]["fresh"]["rows"] if proof else None


def analyze(meta,rounds,pins,proof=None):
    p,_ = adapter(pins)
    cfg,phase = meta["config"],meta["phase"]
    scores = phase!="time"
    ref = reference(proof)
    cached = {}
    for order,group in zip(schedule(cfg["model"],phase),rounds,strict=True):
        p.audit.keys(group,"order runs",phase)
        need(group["order"]==order and set(group["runs"])==set(order),"Launch order")
        for arm in order:
            rows = check_arm(p,cfg,arm,group["runs"][arm],scores,ref)
            if ref is None:
                ref = rows
            n = sum(r["cache_n"] for r in rows)
            need(cached.setdefault(arm,n)==n,"Inconsistent cache credit")
    inputs = sum(len(r["ids"]) for r in ref)
    count = sum(len(r["tokens"]) for r in ref)
    summary = dict(inputs=inputs,cached=cached,evaluated={k:inputs-v for k,v in cached.items()},
                   output_ids=count,fp32_per_arm=count*cfg["width"] if scores else 0,
                   trajectory=digest(encode([p.fingerprint(r,True) for r in ref])) if scores else None,
                   features=features(cfg,arms(cfg["model"])[-1]))
    if not scores:
        summary.update(metrics(cfg["model"],rounds[1:]))
    return summary


def validate(raw,pins,proof=None,fallback=None):
    doc = q.p.audit.decode(raw)
    need(raw==encode(doc),"Noncanonical report")
    meta = experiment(doc["phase"],doc["config"]["model"],pins,proof,fallback)
    summary = analyze(meta,doc["rounds"],pins,proof)
    need(encode(meta|dict(rounds=doc["rounds"],summary=summary))==raw,"Report identity or summary")
    return doc


def console(doc):
    cfg,data = doc["config"],doc["summary"]
    lines = [f"{cfg['model']} {cfg['context']} {doc['phase']} {cfg['server_sha256']}",
             f"{data['inputs']} prompt IDs, {data['output_ids']} generated per arm"]
    for arm in sorted(data["cached"]):
        lines.append(f"{arm} {data['cached'][arm]} cached, {data['evaluated'][arm]} evaluated")
    lines.append("Tuned operations "+", ".join(data["features"]))
    if doc["phase"]=="time":
        for key in ("queue_s","first_s","follow_s","prompt_ms"):
            r = data[key]
            lines.append(f"{key} {r['a']:.6f} {r['b']:.6f} {r['paired']:.5f} {r['wins']}/4")
    else:
        lines.append(f"{data['fp32_per_arm']} FP32 values compared per arm")
    lines.append("PASS "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


class DryStop(Exception):
    pass


def launch(src,modules,model,cfg,arm,scores,ref,pins):
    _,transport = adapter(pins)
    driver,batch,local,_ = modules
    args = SimpleNamespace(ctx=CTX,alias=cfg["model"],avx2=cfg["avx2"],binary=src/BINARY,
                           steps=cfg["steps"],scores=scores,tuned=arm=="tuned")
    mode = "reuse" if args.tuned else arm
    output = StringIO()
    with redirect_stderr(output):
        try:
            data = transport.launch(args,cfg | dict(tuned=args.tuned),mode,model,driver,batch,local,ref)
        except SystemExit as e:
            raise ValueError("Unexpected CLI failure "+output.getvalue()) from e
    data["status"] = output.getvalue().splitlines()
    return data


def check_setup(src,pins):
    _,transport = adapter(pins)
    modules = transport.load(src)
    local = modules[2]
    need(local.ROOT==src and local.runtime("cpu",None,{})==src/BINARY,"Different launcher")
    count = 0
    with (patch.object(local.socket,"socket") as factory,
          patch.object(subprocess,"Popen",side_effect=DryStop)):
        factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1",31001)
        for alias in MODELS.values():
            model = Path("/fixture")/local.MODEL_FILES[alias]
            with patch.object(local,"resolve_model",return_value=model):
                for avx2,scores in ((False,True),(True,True),(False,False)):
                    cfg = config(alias,pins,avx2)
                    for arm in (arms(alias) if scores else schedule(alias,"time")[0]):
                        try:
                            launch(src,modules,model,cfg,arm,scores,None,pins)
                        except DryStop:
                            count += 1
                        else:
                            raise ValueError("Expected a mocked server launch")
    need(count==18,"Missing dry launch")
    print("PASS",count,"launcher checks",digest(pins))


def live(src,out,meta,pins,proof,fallback):
    cfg,phase = meta["config"],meta["phase"]
    need(snapshot(src)==pins and sorted(os.sched_getaffinity(0))==CPUS,"Source, server or affinity")
    p,transport = adapter(pins)
    modules = transport.load(src)
    _,_,local,weights = modules
    alias = cfg["model"]
    model = local.resolve_model(alias)
    need(local.ROOT==src and local.runtime("cpu",None,{})==src/BINARY and
         model.samefile(src/"models"/alias/local.MODEL_FILES[alias]),"Wrong checkout or GGUF")
    rejected = out.with_suffix(".rejected.json")
    need(not any(os.path.lexists(path) for path in (out,rejected)) and out.parent.is_dir(),"New report path required")
    paths = [model,src/BINARY,*[src/("scripts/"+name+".py") for name in p.SCRIPTS]]
    states = [weights.identity(path) for path in paths]

    def check():
        need(sorted(os.sched_getaffinity(0))==CPUS and states==[weights.identity(path) for path in paths],
             "Changed input or CPU placement")

    rounds = []
    data = meta | dict(rounds=rounds)
    ref = reference(proof)
    scores = phase!="time"
    try:
        with model.open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            need(file_digest(f,"sha256").hexdigest()==cfg["model_sha256"],"GGUF hash")
            for order in schedule(alias,phase):
                runs = {}
                rounds.append(dict(order=order,runs=runs))
                for arm in order:
                    check()
                    run = runs[arm] = launch(src,modules,model,cfg,arm,scores,ref,pins)
                    check()
                    rows = check_arm(p,cfg,arm,run,scores,ref)
                    if ref is None:
                        ref = rows
        need(snapshot(src)==pins,"Changed source or server")
        data["summary"] = analyze(meta,rounds,pins,proof)
        body = encode(data)
        validate(body,pins,proof,fallback)
    except BaseException:
        q.publish(rejected,encode(data))
        raise
    q.publish(out,body)


if __name__=="__main__":
    # The five actions and option checks are shared with the partial-prefix study.
    with patch.multiple(q,snapshot=snapshot,identity=identity,check_setup=check_setup,
                        experiment=experiment,live=live,validate=validate,console=console):
        q.main()
