"""Check Qwen3 4B schema proposals and measure whole commands on the 24-name list."""
from argparse import ArgumentParser
from contextlib import chdir
from hashlib import sha256
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = next(x for x in HERE.parents if (x/"results/desktop/grammar-qwen/forecast/command/command.py").is_file())
D = ROOT/"results/desktop"
PARENT = D/"batching/prefix-blocks/gpt-oss/layer-queue/source.sha256"
PARENT_SHA = "b14b7d3e34a76d75e279a0f4c768c040dec088963651501c130107a5ff130709"
DRIVER = "driver/large.py"
CHANGED = {"src/desktop/schema_forecast.hpp","scripts/local.py","tests/test_desktop.py"}
MODEL = "qwen3-4b"
WEIGHT = ("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,
          "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597")
ARMS = {"direct":(0,0,15),"schema":(0,0,15),"medium":(1,1,31),"both":(1,1,63)}
ORDER = (("direct","schema","both","medium"),("schema","medium","direct","both"),
         ("medium","both","schema","direct"),("both","direct","medium","schema"))
CASES = ("list","reverse","clipped")
PHASES = ("check","avx2","time")


def protocol():
    # command.py loads independent, digest-checked copies of the score
    # protocol and the HTTP transport. Only the model and arm map differ.
    path = D/"grammar-qwen/forecast/command/command.py"
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!="e21872582d8a2febdf09a75f161bbd352cbf7e1321c00c323cc2b5891df351be":
        raise ValueError("Changed command reference")
    tool = ModuleType("four_schema_command")
    tool.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),tool.__dict__)
    tool.p.MODELS = {MODEL:WEIGHT}
    tool.p.ARMS = ARMS
    return tool


cmd = protocol()
p,runner = cmd.p,cmd.runner
BINARY,need,digest,encode = p.BINARY,p.need,p.digest,p.encode


def same(a,b,what):
    need(encode(a)==encode(b),what)


def ledger(files):
    return "".join(h+"  "+k+"\n" for k,h in sorted(files.items())).encode()


def table(raw):
    files = {}
    for line in raw.decode().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)*)",line)
        need(m and not set(m[2].split("/"))&{".",".."},"Invalid path or hash")
        files[m[2]] = m[1]
    need(ledger(files)==raw,"Duplicate or unsorted files")
    return files


def identity(pins):
    parent = PARENT.read_bytes()
    need(digest(parent)==PARENT_SHA,"Different baseline")
    old,files = table(parent),table(pins)
    need(BINARY in files and DRIVER in files,"Missing server or driver")
    server,driver = files.pop(BINARY),files.pop(DRIVER)
    need(driver==runner.sha(Path(__file__)) and files.keys()==old.keys() and len(files)==357 and
         {k for k,h in old.items() if files[k]!=h}==CHANGED,"Wrong driver or edited paths")
    need(files[cmd.SCHEMA]==runner.sha(ROOT/cmd.SCHEMA) and
         json.loads((ROOT/cmd.SCHEMA).read_bytes())==p.TASKS["list"][1],"Wrong schema")
    return dict(server=server,driver=driver,source=digest(ledger(files)),launch=digest(pins))


def snapshot(source,pins):
    hashes = identity(pins)
    need(not (source/"build/desktop/bin/llama-server").exists() and
         os.access(source/BINARY,os.X_OK),"Missing or shadowed server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(runner.sha(source/k)==h,"Changed input "+k)
    return hashes


def prepare(source,folder,server):
    old,code,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(ledger(old)==PARENT.read_bytes() and set(after)==CHANGED and old|after==code,"Different patch inputs")
    pins = ledger({**code,BINARY:server,DRIVER:runner.sha(Path(__file__))})
    snapshot(source,pins)
    return pins


def argv(arm):
    need(arm in ARMS,"Unknown planner")
    if arm=="direct":
        return cmd.args_for(MODEL,"B")[:-1]+["--weights","mapped"]
    if arm=="schema":
        return cmd.args_for(MODEL,"A")
    return cmd.args_for(MODEL,"B")+(["--draft-tokens","31"] if arm=="medium" else [])


def config(phase,pins):
    need(phase in PHASES,"Wrong phase")
    hashes = identity(pins)
    return dict(phase=phase,model=MODEL,filename=WEIGHT[0],size=WEIGHT[1],model_sha256=WEIGHT[2],
                server_sha256=hashes["server"],inputs_sha256=hashes["launch"],source_sha256=hashes["source"],
                cases_sha256=digest(encode(p.TASKS)),temperature=0,ctx=p.CTX,cpus=list(p.CPUS),
                mask=p.MASK,weights="mapped",cache=False,batch_threads=3,ubatch=512,
                vocab=p.VOCAB,arms={k:list(v) for k,v in ARMS.items()},
                commands={arm:argv(arm) for arm in ARMS},environment=cmd.ENV)


def schedule(phase):
    if phase=="time":
        return [(list(row),["list"]) for row in ORDER]
    need(phase in ("check","avx2"),"Unknown diagnostic")
    return [(list(ARMS),list(CASES))]


def approved(summary):
    # A matching wrong list or an idle forecaster cannot qualify timing.
    sample = summary["list"]
    return sample["strict"] and all(
        all(sample["arms"][arm]["selected"][kind]>0 for kind in ("seed","wide"))
        for arm in ("medium","both"))


def score_doc(doc):
    block, = doc["rounds"]
    order,cases = schedule(doc["phase"])[0]
    same(sorted(block),["cases","order","runs"],"Wrong diagnostic fields")
    same([block["order"],block["cases"],sorted(block["runs"])],[order,cases,sorted(order)],"Missing controls")
    arms = {arm:p.audit_run(doc["config"],doc["phase"],arm,block["runs"][arm],cases) for arm in order}
    summary = p.proof_results(arms)
    summary["gate_open"] = approved(summary)
    return summary,arms


def gate(pins,proof,fallback):
    need(proof and fallback,"Two diagnostic records required")
    checks = []
    for raw,phase in zip((proof,fallback),("check","avx2")):
        item = validate(raw,pins)
        need(item["phase"]==phase,"Wrong diagnostic order")
        checks.append(item)
    # Compare CPU paths independently with direct sampling. They must
    # receive the same inputs even if CPU-specific rounding differs.
    for a,b in zip(*(record["rounds"][0]["runs"]["direct"]["rows"] for record in checks),strict=True):
        same(a["prompt"],b["prompt"],"AVX2 control input changed")
    return all(approved(record["summary"]) for record in checks)


def command(row,arm,reference):
    need(set(row)=={"arm","argv","clock_ns","exit","stdout","status","report"} and
         row["arm"]==arm and row["argv"]==argv(arm) and type(row["exit"]) is int and row["exit"]==0,
         "Wrong CLI command")
    status = [MODEL+cmd.STATUS] if arm in ("medium","both") else []
    same(row["status"],status,"Missing forecast marker or unexpected fallback")
    report = row["report"]
    need(report["weights"]=="mapped","Wrong layout")
    same(report["batch"],cmd.POOL,"Wrong prompt pool")
    chat,events = report["chat"],report["evidence"]
    identity,proposal = reference["identity"],reference["proposal"]
    need(chat["finish"]==identity["stop"]=="stop" and chat["text"]==identity["text"] and
         row["stdout"]==chat["text"]+"\n","Different answer or termination")
    t = chat["timings"]
    same([t["prompt_n"],t.get("cache_n",0),t["predicted_n"],t.get("draft_n",0),t.get("draft_n_accepted",0)],
         [len(identity["prompt"]),0,len(identity["output"]),proposal["offered"],proposal["accepted"]],
         "Changed prompt, cache or proposal counts")
    same([s for s in events if s.startswith(p.SCHEMA)],cmd.trace(proposal),"Different proposal trace")
    need(events.count("llmcpu checked grammar head "+MODEL)==int(arm!="direct") and
         (arm=="direct" or "llmcpu verification order 15" in events) and
         any("AVX-512 VNNI" in s for s in events) and
         not any(s.startswith(("using device CUDA","llmcpu grammar ","llmcpu schema rows ",p.SCORE,p.DELIVER))
                 for s in events),"Wrong CPU, scoring or sampling policy")
    start,seen,stop = row["clock_ns"]
    need(all(type(v) is int for v in (start,seen,stop)) and 0<start<seen<stop,"Invalid clock")
    first,visible,request,gap = (chat[k] for k in ("ttft_s","visible_s","wall_s","chunk_gap_max_ms"))
    need(all(type(v) in (int,float) and math.isfinite(v) and v>0
             for v in (first,visible,request,gap,report["setup_s"])) and
         first<=visible<=request and gap<=1000*request and
         report["setup_s"]+request<=(stop-start)/1e9,"Invalid client intervals")
    return dict(first_ms=(seen-start)/1e6,command_ms=(stop-start)/1e6,request_ms=request*1000,gap_ms=gap)


def times(doc,ref):
    runs = []
    end = 0
    need(len(doc["rounds"])==len(ORDER),"Missing a rotation")
    for group,order in zip(doc["rounds"],ORDER,strict=True):
        need(set(group)=={"order","cases","runs"} and group["order"]==list(order)
             and group["cases"]==["list"] and set(group["runs"])==set(ARMS),"Wrong order")
        launch = {}
        for arm in order:
            row = group["runs"][arm]
            launch[arm] = command(row,arm,ref[arm]["list"])
            need(row["clock_ns"][0]>=end,"Overlapping commands")
            end = row["clock_ns"][-1]
        runs.append(launch)
    views = {}
    for field in ("first_ms","command_ms","request_ms","gap_ms"):
        modes = {}
        for arm in ARMS:
            samples = [run[arm][field] for run in runs]
            modes[arm] = dict(samples=samples,median_ms=median(samples))
        pairs = {}
        for a,b in combinations(ARMS,2):
            left,right = modes[a]["samples"],modes[b]["samples"]
            ratios = [x/y for x,y in zip(left,right,strict=True)]
            def by_order(first):
                return median(r for r,order in zip(ratios,ORDER) if (order.index(a)<order.index(b))==first)
            pairs[a+"/"+b] = dict(paired=median(ratios),ratios=ratios,combined=sum(left)/sum(right),
                                  wins=sum(r>1 for r in ratios),a_first=by_order(True),b_first=by_order(False))
        views[field] = dict(arms=modes,pairs=pairs)
    return views


def reference(pins,proof,fallback):
    need(gate(pins,proof,fallback),"Timing gate closed")
    return score_doc(p.parse(proof))[1]


def validate(raw,pins,proof=None,fallback=None):
    doc = p.parse(raw)
    same(sorted(doc),sorted(("phase","config","rounds","summary","proof_sha256","fallback_sha256")),
         "Unexpected report fields")
    phase = doc["phase"]
    same(doc["config"],config(phase,pins),"Changed setup")
    if phase=="time":
        refs = reference(pins,proof,fallback)
        need([doc["proof_sha256"],doc["fallback_sha256"]]==[digest(proof),digest(fallback)],
             "Different prerequisites")
        summary = times(doc,refs)
    else:
        need(proof is fallback is doc["proof_sha256"] is doc["fallback_sha256"] is None,
             "Unexpected diagnostic dependencies")
        summary = score_doc(doc)[0]
    same(doc["summary"],summary,"Changed statistics")
    return doc


def console(doc):
    lines = [f"{MODEL} {doc['phase']} {doc['config']['server_sha256']}"]
    if doc["phase"]=="time":
        for key,m in sorted(doc["summary"].items()):
            lines.append(key+" "+", ".join(f"{arm} {m['arms'][arm]['median_ms']:.3f}" for arm in ARMS))
    else:
        for key in (*CASES,"plain"):
            v = doc["summary"][key]
            lines.append(f"{key} {v['answer']} IDs, {v['fp32_per_arm']} scores, values {v['values']} strict {v['strict']}")
        lines.append("Timing gate "+("OPEN" if approved(doc["summary"]) else "CLOSED"))
    lines.append("PASS "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


def controls(args,env,root,gguf,arm,phase):
    need(args[:3]==[str(root/BINARY),"-m",str(gguf)] and "--no-cache-prompt" in args and
         "--no-repack" in args,"Wrong model, executable, cache or layout")
    flags = {"-c":"2048","--parallel":"1","-t":"3","-tb":"3","--cpu-mask":"0x15",
             "--cpu-mask-batch":"0x15","--load-mode":"mmap","--ubatch-size":"512","-ngl":"0","--device":"none"}
    expected = {"LLMCPU_STOCK":"0","LLMCPU_GREEDY":"1","LLMCPU_TRACE":"1"}
    if arm!="direct":
        expected.update(LLMCPU_SUFFIX="schema",LLMCPU_QWEN_GRAMMAR=MODEL,LLMCPU_STABLE="15",LLMCPU_SCHEMA_SOURCE="1")
        flags["--spec-ngram-simple-size-m"] = str(ARMS[arm][2])
    if arm in ("medium","both"):
        expected.update(LLMCPU_SCHEMA_SEED="1",LLMCPU_SCHEMA_WIDE="1",LLMCPU_ROW_PROBE="1",LLMCPU_SOURCE="1")
    if phase!="time":
        expected.update(LLMCPU_TEST_SLOT_LOGITS="1",LLMCPU_TEST_IDS="1")
    if phase=="avx2":
        expected.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    for k,v in flags.items():
        need(args.count(k)==1 and args[args.index(k)+1]==v,"Wrong server argument "+k)
    switches = {"LLMCPU_SUFFIX","LLMCPU_QWEN_GRAMMAR","LLMCPU_SCHEMA_SOURCE","LLMCPU_ROW_PROBE",
                "LLMCPU_SOURCE","LLMCPU_SCHEMA_SEED","LLMCPU_SCHEMA_WIDE","LLMCPU_GRAMMAR_ROWS","LLMCPU_GRAMMAR_SCAN",
                "LLMCPU_SCREEN","LLMCPU_TEST_IDS","LLMCPU_TEST_SLOT_LOGITS","LLMCPU_AVX512","LLMCPU_VNNI"}
    for k in switches|expected.keys():
        need(env.get(k)==expected.get(k),"Wrong server setting "+k)


def launcher(source):
    sys.path.insert(0,str(source/"scripts"))
    import local
    gguf = local.resolve_model(MODEL)
    need(local.ROOT==source and local.runtime("cpu",None,{})==source/BINARY and
         gguf.samefile(source/"models"/MODEL/WEIGHT[0]),"Different launcher, server or model")
    return local,gguf


def preflight(source):
    local,gguf = launcher(source)
    class Stop(BaseException):
        pass
    for arm in ARMS:
        def intercept(args,*more,**kw):
            controls(args,kw["env"],source,gguf,arm,"time")
            raise Stop
        with chdir(source),patch.dict(os.environ,dict(cmd.ENV,PATH=os.environ["PATH"]),clear=True),\
                patch.object(sys,"argv",argv(arm)),patch.object(local.subprocess,"Popen",intercept):
            try:
                local.main()
            except Stop:
                continue
            raise ValueError("CLI did not launch the server")


def diagnostic(local,source,gguf,cfg,phase,arm):
    # Let the real launcher choose the preset. Retain only the diagnostic
    # and ISA overrides added by the original transport.
    start,spawn = local.running,local.subprocess.Popen
    def session(*args,**kw):
        for key in list(os.environ):
            if key.startswith("LLMCPU_") and key not in ("LLMCPU_TEST_SLOT_LOGITS","LLMCPU_AVX512","LLMCPU_VNNI"):
                del os.environ[key]
        return start(*args,**kw,schema_forecast=arm in ("medium","both"))
    def observe(args,*more,**kw):
        controls(args,kw["env"],source,gguf,arm,phase)
        return spawn(args,*more,**kw)
    with patch.object(local,"running",session),patch.object(local.subprocess,"Popen",observe):
        return runner.launch(local,gguf,cfg,phase,arm,list(CASES))


def live(source,pins,phase,out,proof,fallback):
    rejected = out.with_suffix(".rejected.json")
    need(not os.path.lexists(out) and not os.path.lexists(rejected),"Use fresh paths")
    snapshot(source,pins)
    cfg = config(phase,pins)
    local,gguf = launcher(source)
    timed = phase=="time"
    ref = reference(pins,proof,fallback) if timed else None
    doc = dict(config=cfg,phase=phase,rounds=[],proof_sha256=digest(proof) if proof else None,
               fallback_sha256=digest(fallback) if fallback else None)
    try:
        with runner.inputs(source,gguf,cfg,runner.manifest(source)) as check:
            for order,names in schedule(phase):
                group = dict(order=order,cases=names,runs={})
                doc["rounds"].append(group)
                for arm in order:
                    check()
                    if timed:
                        row = group["runs"][arm] = dict(arm=arm)
                        with patch.object(cmd,"args_for",return_value=argv(arm)):
                            cmd.invoke(source,MODEL,row)
                        command(row,arm,ref[arm]["list"])
                    else:
                        run = diagnostic(local,source,gguf,cfg,phase,arm)
                        group["runs"][arm] = run
                        p.audit_run(cfg,phase,arm,run,names)
                    check()
        snapshot(source,pins)
        doc["summary"] = times(doc,ref) if timed else score_doc(doc)[0]
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        runner.publish(rejected,encode(doc))
        raise
    runner.publish(out,raw)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","time","audit","gate"))
    cli.add_argument("--pins",type=Path,required=True)
    for k in ("source","out","proof","fallback"):
        cli.add_argument("--"+k,type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--avx2",action="store_true")
    arg = cli.parse_args()
    os.umask(0o077)
    if arg.action in ("prepare","preflight"):
        src = arg.source.resolve(strict=True)
        pins = prepare(src,arg.pins.parent,arg.server_sha)
        preflight(src)
        if arg.action=="prepare":
            runner.publish(arg.pins,pins)
        need(arg.pins.read_bytes()==pins,"Changed inputs")
        print("PASS 4 mapped list commands",digest(pins))
        return
    pins = arg.pins.read_bytes()
    proof = arg.proof.read_bytes() if arg.proof else None
    fallback = arg.fallback.read_bytes() if arg.fallback else None
    if arg.action=="gate":
        print("OPEN" if gate(pins,arg.out.read_bytes(),fallback) else "CLOSED")
        return
    if arg.action!="audit":
        phase = "avx2" if arg.avx2 else arg.action
        need(not arg.avx2 or arg.action=="check","AVX2 diagnostic only")
        need((arg.action=="time")==bool(proof)==bool(fallback),"Both proofs only for timing")
        live(arg.source.resolve(strict=True),pins,phase,arg.out,proof,fallback)
    doc = validate(arg.out.read_bytes(),pins,proof,fallback)
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
