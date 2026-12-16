"""Check 15, 31, 63 and default list forecasts against the four-way width study."""
from argparse import ArgumentParser
from contextlib import chdir
from hashlib import sha256
import gzip
import os
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
DESKTOP = next(k/"results/desktop" for k in HERE.parents if
               (k/"results/desktop/grammar-qwen/forecast/stream/stream.py").is_file())
F = DESKTOP/"grammar-qwen/forecast"
BASE = DESKTOP/"batching/prefix-blocks/dense/partial/launch.sha256"
CHANGED = ("scripts/local.py","tests/test_desktop.py")
DRIVER = "driver/caps.py"
MODELS = {"q2":"qwen2.5-1.5b","q3":"qwen3-0.6b"}
LIMITS = {"15":"seed","31":"medium","63":"both","default":"both"}
REFS = {
    "q2":"ba276b3681d4cd029062f61825125770d03ae4e83bc256648d35140806585b72",
    "q3":"cac39286c50c3ae84c085cfbd65e1a5dd82b35f712e074d9a4508b5de7979052"
}


def pinned(path,h):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=h:
        raise ValueError("Changed control "+str(path))
    return data


def driver(name,h):
    path = F/name/(name+".py")
    obj = ModuleType("caps_"+name)
    obj.__file__ = str(path)
    exec(compile(pinned(path,h),str(path),"exec"),obj.__dict__)
    return obj


cmd = driver("command","e21872582d8a2febdf09a75f161bbd352cbf7e1321c00c323cc2b5891df351be")
stream = driver("stream","cd0dd310858bc2ce7903beafa2a598af4ffa9609c91c8e4db61d63f985627128")
p,runner = stream.p,stream.runner
BINARY,need,digest,encode = p.BINARY,p.need,p.digest,p.encode


def table(raw):
    return {k:h for h,k in (line.split("  ",1) for line in raw.decode().splitlines())}


def ledger(rows):
    return "".join(h+"  "+k+"\n" for k,h in sorted(rows.items())).encode()


def baseline():
    rows = table(pinned(BASE,"09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146"))
    del rows["driver/partial.py"]
    rows[DRIVER] = runner.sha(Path(__file__))
    return rows


def identity(pins):
    old = baseline()
    new = table(pins)
    need(ledger(new)==pins and old.keys()==new.keys() and
         {k for k,h in old.items() if h!=new[k]}==set(CHANGED),"Unexpected launcher, server or source set")
    need(all(len(h)==64 and bytes.fromhex(h).hex()==h for h in new.values()),"Invalid source hash")
    return new


def snapshot(src):
    need(not (src/"build/desktop/bin/llama-server").exists(),"Shadowed server")
    pins = ledger({k:runner.sha(src/k) if k!=DRIVER else h for k,h in baseline().items()})
    identity(pins)
    return pins


def original(model):
    tag, = [k for k,v in MODELS.items() if model==v]
    ref = pinned(F/"stream/raw"/f"stream118-{tag}-proof.json.gz",REFS[tag])
    pins = pinned(F/"stream/launch.sha256","78c72e3648c1e73205cf6df86e197c6310c91ab1431ced320f7e048dbbbbd965")
    doc = p.parse(gzip.decompress(ref))
    summary,tests = p.analyze(doc,pins)
    need(summary==doc["summary"] and doc["config"]["model"]==model and summary["list"]["strict"],
         "Wrong benchmark or answer")
    need(encode(cmd.reference(model))==encode(tests["direct"]["list"]),"Different direct control")
    return doc,tests


def config(model,pins):
    cfg = original(model)[0]["config"]
    return cfg | dict(inputs_sha256=digest(pins),server_sha256=identity(pins)[BINARY])


def argv(model,key):
    args = cmd.args_for(model,"B")
    return args if key=="default" else [*args,"--draft-tokens",key]


def analyze(doc,pins):
    model = doc["model"]
    need(doc["config"]==config(model,pins) and set(doc["runs"])==set(LIMITS) and
         set(doc["scores"])==set(LIMITS.values()),"Missing diagnostic or command")
    _,tests = original(model)
    refs = {}
    for arm,run in doc["scores"].items():
        observed = p.audit_run(doc["config"],"proof",arm,run,["list"])
        for name in ("list","plain"):
            need(encode(observed[name])==encode(tests[arm][name]),"Changed decisions, scores or proposals")
        refs[arm] = observed["list"]
    summary = {}
    end = 0
    for key,arm in LIMITS.items():
        row,ref = doc["runs"][key],refs[arm]
        args = argv(model,key)
        status = " Schema forecast proposed an early list prefix." if key=="15" else cmd.STATUS
        need(row["clock_ns"][0]>=end,"Overlapping commands")
        with patch.object(cmd,"args_for",return_value=args),patch.object(cmd,"STATUS",status):
            cmd.turn(row,model,"B",ref)
        end = row["clock_ns"][-1]
        summary[key] = cmd.describe({"B":ref})
    return summary


def validate(raw,pins):
    doc = p.parse(raw)
    need(set(doc)=={"model","config","runs","scores","summary"} and
         encode(doc["summary"])==encode(analyze(doc,pins)),"Different summary or record")
    return doc


def console(doc):
    lines = [doc["model"]+" "+doc["config"]["server_sha256"]]
    for key in LIMITS:
        r = doc["summary"][key]
        lines.append(f"{key} {r['output']} output IDs, {r['accepted']}/{r['offered']} accepted, "
                     f"{r['fp32']} FP32 scores in {LIMITS[key]} diagnostic")
    return ("\n".join([*lines,"PASS "+digest(encode(doc))])+"\n").encode()


def controls(args,env,limit,model):
    want = {"LLMCPU_SCHEMA_SEED":"1","LLMCPU_SCHEMA_WIDE":str(int(limit>15)),
            "LLMCPU_QWEN_GRAMMAR":model,"LLMCPU_STABLE":"15","LLMCPU_SUFFIX":"schema",
            "LLMCPU_SCHEMA_SOURCE":"1","LLMCPU_SOURCE":"1","LLMCPU_ROW_PROBE":"1","LLMCPU_GREEDY":"1"}
    need(all(env.get(k)==v for k,v in want.items()),"Different native planner controls")
    flag = "--spec-ngram-simple-size-m"
    need(args.count(flag)==1 and args[args.index(flag)+1]==str(limit),"Different native proposal cap")


def preflight(local,src):
    class Intercept(Exception):
        pass
    for model in MODELS.values():
        original(model)
        for key,arm in LIMITS.items():
            def inspect(args,*a,**kw):
                controls(args,kw["env"],p.ARMS[arm][2],model)
                need(args[0]==str(src/BINARY),"Unexpected server")
                raise Intercept
            with chdir(src),patch.dict(os.environ,dict(cmd.ENV,PATH=os.environ["PATH"]),clear=True),\
                    patch.object(sys,"argv",argv(model,key)),patch.object(local.subprocess,"Popen",inspect):
                try:
                    local.main()
                except Intercept:
                    continue
                raise ValueError("Server launch missing")
    print("PASS eight intercepted forecast commands")


def diagnostic(local,gguf,cfg,arm):
    # Use the normal preset to choose switches, ignoring the transport's manual settings.
    running,spawn = local.running,local.subprocess.Popen
    def session(*args,**kw):
        for k in list(os.environ):
            if k.startswith("LLMCPU_") and k!="LLMCPU_TEST_SLOT_LOGITS":
                del os.environ[k]
        return running(*args,**kw,schema_forecast=True)
    def observe(args,*a,**kw):
        controls(args,kw["env"],p.ARMS[arm][2],cfg["model"])
        return spawn(args,*a,**kw)
    with patch.object(local,"running",session),patch.object(local.subprocess,"Popen",observe):
        return runner.launch(local,gguf,cfg,"proof",arm,["list"])


def live(local,src,model,pins,out):
    rejected = out.with_suffix(".rejected.json")
    need(not os.path.lexists(out) and not os.path.lexists(rejected),"Fresh outputs required")
    cfg = config(model,pins)
    gguf = local.resolve_model(model)
    need(gguf.samefile(src/"models"/model/cfg["filename"]),"Wrong model path")
    doc = dict(model=model,config=cfg,scores={},runs={})
    try:
        with runner.inputs(src,gguf,cfg,runner.manifest(src)) as check:
            for key,arm in LIMITS.items():
                if arm not in doc["scores"]:
                    check()
                    doc["scores"][arm] = diagnostic(local,gguf,cfg,arm)
                check()
                args = argv(model,key)
                row = doc["runs"][key] = dict(arm="B")
                with patch.object(cmd,"args_for",return_value=args):
                    cmd.invoke(src,model,row)
        need(snapshot(src)==pins,"Changed sources")
        doc["summary"] = analyze(doc,pins)
        raw = encode(doc)
        validate(raw,pins)
    except BaseException:
        runner.publish(rejected,encode(doc))
        raise
    runner.publish(out,raw)
    return doc


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","audit"))
    for k in ("source","pins","out"):
        cli.add_argument("--"+k,type=Path,required=k=="pins")
    cli.add_argument("--model",choices=tuple(MODELS.values()))
    args = cli.parse_args()
    if args.action=="audit":
        need(args.out and not args.source and not args.model,"Verify report only")
        doc = validate(args.out.read_bytes(),args.pins.read_bytes())
    else:
        src = args.source.resolve(strict=True)
        pins = snapshot(src)
        sys.path.insert(0,str(src/"scripts"))
        import local
        need(local.ROOT==src and local.runtime("cpu",None,{})==src/BINARY,"Wrong checkout or server")
        if args.action!="check":
            need(not args.model and not args.out,"Prepare the launch manifest only")
            preflight(local,src)
            if args.action=="prepare":
                runner.publish(args.pins,pins)
            need(args.pins.read_bytes()==pins,"Changed pins")
            return
        need(args.out and args.model and args.pins.read_bytes()==pins,"Check model with original manifest")
        doc = live(local,src,args.model,pins,args.out)
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
