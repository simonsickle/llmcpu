"""Check target-verified source proposals on compact JSON tables and time three planners."""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import sys
from types import ModuleType
from unittest.mock import patch


PRIOR = Path("results/desktop/grammar-qwen/forecast/serve")
ROOT = next(d for d in Path(__file__).resolve().parents if (d/PRIOR/"run.py").is_file())


def helper(name, h):
    path = ROOT/PRIOR/(name+".py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=h:
        raise ValueError("Changed score or input helper "+name)
    mod = ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),mod.__dict__)
    return mod


# The existing ordered-graph decoder removes uncommitted candidate rows,
# including suffixes of rejected proposals. Reuse its model and file locks.
p = helper("schema_protocol","cb5e6c5289106350d3d33a515c17d4a471177cc4f94e5f3b6e6150b1000743b8")
with patch.dict(sys.modules,{"schema_protocol":p}):
    runner = helper("run","35bc4ae4dc15e28dab079124aa026de4db36c57eb5eac67a6e3921d997cc7f27")
need, digest, encode, BINARY = p.need,p.digest,p.encode,p.BINARY
DRIVER = "driver/records.py"
PARENT_SHA = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
BEFORE = {"src/desktop/row_forecast.hpp":"d357efafb30781ff37cc8e398bc7ed061c4e8c6c4550d7f9e2117ee84c37648e",
          "src/desktop/suffix.cpp":"5ea3f9d75e856a5862761367ee2fdfd5910726ccc1fb47a738a8ad0aeb4f1190",
          "tests/proposals.inc":"8c002ba243d567c449dee60e53b89f3cf41f2663b25c3423f75ec823e6be2d35"}
CHANGED = set(BEFORE)
MODELS = {"q2":"qwen2.5-1.5b","q3":"qwen3-4b"}
WEIGHTS = {"q2":p.MODELS[MODELS["q2"]],
           "q3":("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,
                 "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597")}
CAP = 127
ARMS = ("direct","old","auto")
ORDER = tuple(permutations(ARMS))
TIMED = ("csv","code")
CASES = (*TIMED,"negative")
MARK = "llmcpu JSON rows"
FOUR = "llmcpu Q4_K dense x4 AVX-512 VNNI"
PROBE = "llmcpu row probe "
FORECAST = "llmcpu row forecast "
TRACE = (*p.TRACE,MARK,"llmcpu splice ","llmcpu copy rejoin")


def tasks():
    names = "Amina Bruno Clara Daniel Elena Fatima Gabriel Hugo Ingrid Jacob Kira Liam Maya Noah Olivia Pedro".split()
    cities = "Paris Turin Vancouver Rome London Berlin Madrid Glasgow Dallas Denver Osaka Tokyo Oakland Brisbane Napoli Sydney".split()
    records = [dict(Name=n,City=c) for n,c in zip(names,cities,strict=True)]
    source = "\n\n"+json.dumps(records,separators=(",",":"))
    csv = "Name,City\n"+"\n".join(r["Name"]+","+r["City"] for r in records)
    code = "\n".join(f'print("{x["City"]}: {x["Name"]}")' for x in records)
    return {
        "plain":(p.TASKS["plain"][0],None,"Paris",32),
        "negative":("What is 6 times 7? Reply with just the number.",None,"42",32),
        "csv":("Convert this JSON array to CSV. Include the header Name,City and one row per object in order. "
               "Separate fields with commas and no spaces. Return only the CSV. No Markdown."+source,None,csv,256),
        "code":('For each object in this JSON array write a Python print statement in the form print("City: Name"). '
                'Use the actual city and name values. Keep the same order. One line per object. '
                'Return just the statements. No Markdown.'+source,None,code,256)}


TASKS = tasks()


def grade(row):
    key,text = row["case"],row["text"]
    target = TASKS[key][2]
    ok = text in (target,target+"\n") if key in TIMED else text.strip()==target
    return row["finish"]=="stop" and ok


def same(a,b,why):
    need(encode(a)==encode(b),why)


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
    files = table(pins)
    need({DRIVER,BINARY,*BEFORE}<=files.keys(),"Missing launch files")
    server,driver = files.pop(BINARY),files.pop(DRIVER)
    need(driver==runner.sha(Path(__file__)) and digest(ledger(files|BEFORE))==PARENT_SHA and
         all(files[k]!=v for k,v in BEFORE.items()),"Wrong driver or edited paths")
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
    need(digest(ledger(old))==PARENT_SHA and set(after)==CHANGED and old|after==code,"Different patch inputs")
    pins = ledger({**code,BINARY:server,DRIVER:runner.sha(Path(__file__))})
    snapshot(source,pins)
    return pins


def config(key,phase,pins):
    need(phase in ("check","avx2","time") and key in MODELS,"Unexpected setup")
    hashes = identity(pins)
    name,size,h = WEIGHTS[key]
    return dict(key=key,model=MODELS[key],filename=name,size=size,model_sha256=h,server_sha256=hashes["server"],
                inputs_sha256=hashes["launch"],source_sha256=hashes["source"],cases_sha256=digest(encode(TASKS)),
                temperature=0,ctx=p.CTX,cpus=list(p.CPUS),mask=p.MASK,weights="mapped",cache=False,
                batch_threads=3,ubatch=512,vocab=p.VOCAB,cap=CAP,stable=15,q4_gemv4=True)


def schedule(phase):
    if phase=="time":
        return [(list(order),list(TIMED[::-1] if i%2 else TIMED)) for i,order in enumerate(ORDER)]
    need(phase in ("check","avx2"),"Unknown diagnostic")
    return [(list(ARMS),list(CASES))]


def audit_run(phase,arm,run,names):
    proof = phase!="time"
    same([run["arm"],run["threads"],run["mask"]],[arm,3,p.MASK],"Arm or workers")
    signals,events = run["signals"],run["events"]
    need(not any(x.startswith(("llmcpu grammar ","llmcpu schema ","using device CUDA")) for x in signals),
         "Unexpected grammar shortcuts or device")
    if phase=="avx2":
        need(any("AVX2" in x for x in signals) and not any("VNNI" in x or "AVX-512" in x for x in signals),
             "Incorrect AVX2 fallback")
    else:
        need(FOUR in signals,"Missing four-row Q4_K AVX-512")
    need(all(x.startswith(TRACE) and not x.startswith(p.SCHEMA) for x in events) and
         any(x.startswith(p.SCORE) for x in events)==proof and
         any(x.startswith(p.VIEW) for x in events)==proof,"Score mode or unexpected event")
    need([r["case"] for r in run["rows"]]==["plain",*names,"plain"],"Changed queue")
    stream,result = iter(events),{}
    for row in run["rows"]:
        key = row["case"]
        t = row["timings"]
        count,budget = t["predicted_n"],TASKS[key][3]
        need(type(count) is int and 0<count<=budget and row["finish"] in ("stop","length") and
             (row["finish"]=="stop" or count==budget),"Invalid completion")
        prompt = row["prompt"]
        need(t["prompt_n"]==len(prompt) and 0<len(prompt)<=p.CTX-budget and not t.get("cache_n",0) and
             all(type(x) is int and 0<=x<p.VOCAB for x in prompt),"Prompt, cache or context")
        trace = p.events_for(stream,count)
        output,posts,notes = [],[],[]
        # Bind each verified graph and source event to its position among delivered IDs.
        for line in trace:
            if line.startswith(p.DELIVER):
                need(re.fullmatch(p.DELIVER+r"(0|[1-9]\d*)",line),"Malformed token ID")
                output.append(int(line.split()[2]))
            elif line.startswith(p.BATCH):
                need(re.fullmatch(p.BATCH+r"[1-9]\d*",line),"Malformed batch")
                posts.append([len(output),int(line.split()[3])])
            elif not line.startswith((p.SCORE,p.VIEW)):
                need(line in (MARK,"llmcpu copy rejoin","llmcpu row tokens realigned") or
                     re.fullmatch(r"llmcpu (row probe|row forecast|splice) [1-9]\d* candidate tokens",line),
                     "Malformed source event")
                notes.append([len(output),line])
        need(len(output)==count and all(0<=x<p.VOCAB for x in output),"Output tokens")
        hashes,batches = p.decisions(trace,len(prompt),output) if proof else (None,None)
        offered,accepted = t.get("draft_n",0),t.get("draft_n_accepted",0)
        widths = [v for _,v in posts]
        need(type(offered) is int and type(accepted) is int and 0<=accepted<=min(count,offered) and
             all(2<=v<=CAP+1 for v in widths) and sum(v-1 for v in widths)==offered and
             (not widths or (arm!="direct" and "llmcpu verification order 15" in signals)),
             "Unverified proposal or incorrect counts")
        if proof:
            need(posts==[[n,v[0]] for n,v in batches.items()] and accepted==sum(v[1] for v in batches.values()),
                 "Proposal counts disagree with committed scores")
        markers = sum(x==MARK for _,x in notes)
        need(markers==int(arm=="auto" and key in TIMED) and
             (not notes or (arm!="direct" and key in TIMED)),"Incorrect JSON source dispatch or reset")
        first,visible,wall,gap = row["ttft_s"],row["visible_s"],row["wall_s"],row["chunk_gap_max_ms"]
        need(all(type(v) in (int,float) and math.isfinite(v) for v in (first,visible,wall)) and
             0<first<=visible<=wall and (gap is None or 0<=gap<=1000*wall),"Invalid clocks")
        result_row = dict(identity=dict(prompt=prompt,output=output,text=row["text"],stop=row["finish"]),
                          hashes=hashes,strict=grade(row),notes=notes,posts=posts,
                          stats=dict(offered=offered,accepted=accepted,widths=widths,markers=markers,
                                     probes=sum(x.startswith(PROBE) for _,x in notes),
                                     forecasts=sum(x.startswith(FORECAST) for _,x in notes)))
        if key in result:
            same(result[key],result_row,"Warm-up and reset differ")
        result[key] = result_row
    need(next(stream,None) is None,"Trailing evidence")
    return result


def scores(runs):
    summary = {}
    for key,ref in runs["direct"].items():
        arms = {}
        for arm,cases in runs.items():
            row = cases[key]
            same(row["identity"],ref["identity"],arm+"/"+key+" changed IDs, text or termination")
            matches = sum(x==y for x,y in zip(row["hashes"],ref["hashes"],strict=True))
            arms[arm] = dict(row["stats"],matches=matches)
        count = len(ref["hashes"])
        summary[key] = dict(strict=ref["strict"],prompt=len(ref["identity"]["prompt"]),answer=count,
                            trajectory=digest(encode([ref["identity"],ref["hashes"]])),
                            fp32_per_arm=count*p.VOCAB,arms=arms)
    return summary


def times(rounds):
    summary = {}
    for key in TIMED:
        arms,pairs = {},{}
        for arm in ARMS:
            rows = [row for g in rounds for row in g["runs"][arm]["rows"] if row["case"]==key]
            samples = [r["wall_s"] for r in rows]
            arms[arm] = dict(samples=samples,median_s=median(samples),visible_s=median(r["visible_s"] for r in rows),
                             gap_ms=median(r["chunk_gap_max_ms"] or 0 for r in rows))
        for ref in ARMS[:2]:
            a,b = arms[ref]["samples"],arms["auto"]["samples"]
            ratios = [x/y for x,y in zip(a,b,strict=True)]
            def split(first):
                return median(v for v,order in zip(ratios,ORDER,strict=True)
                              if (order.index(ref)<order.index("auto"))==first)
            pairs[ref+"/auto"] = dict(ratios=ratios,paired=median(ratios),combined=sum(a)/sum(b),
                                      wins=sum(v>1 for v in ratios),a_first=split(True),b_first=split(False))
        summary[key] = dict(arms=arms,pairs=pairs)
    return summary


def rotation(group,phase,order,names):
    need(set(group)=={"cases","order","runs"} and group["order"]==order and
         group["cases"]==names and set(group["runs"])==set(order),"Changed rotation")
    return {a:audit_run(phase,a,group["runs"][a],names) for a in order}


def diagnostic(doc):
    group, = doc["rounds"]
    return rotation(group,doc["phase"],*schedule(doc["phase"])[0])


def reference(pins,key,proof,fallback):
    need(proof and fallback,"Missing diagnostic")
    refs = {}
    for raw,phase in ((proof,"check"),(fallback,"avx2")):
        doc = validate(raw,pins)
        need(doc["phase"]==phase and doc["config"]["key"]==key,"Wrong diagnostic")
        refs[phase] = diagnostic(doc)
    for case in ("plain",*CASES):
        same(*(v["direct"][case]["identity"]["prompt"] for v in refs.values()),"Changed AVX2 input")
    return refs["check"]


def analyze(doc,pins,proof=None,fallback=None):
    phase,key = doc["phase"],doc["config"]["key"]
    need(set(doc)=={"phase","config","proof_sha256","fallback_sha256","rounds","summary"},"Unexpected fields")
    same(doc["config"],config(key,phase,pins),"Changed setup")
    if phase!="time":
        need(proof is fallback is doc["proof_sha256"] is doc["fallback_sha256"] is None,"Unexpected proof")
        return scores(diagnostic(doc))
    ref = reference(pins,key,proof,fallback)
    need([doc["proof_sha256"],doc["fallback_sha256"]]==[digest(proof),digest(fallback)],"Proof hashes")
    for group,(order,names) in zip(doc["rounds"],schedule(phase),strict=True):
        runs = rotation(group,phase,order,names)
        for arm in order:
            for name,row in runs[arm].items():
                base = ref[arm][name]
                for field in ("identity","stats","notes","posts"):
                    same(row[field],base[field],"Changed timed workload "+field)
    return times(doc["rounds"])


def validate(raw,pins,proof=None,fallback=None):
    doc = p.parse(raw)
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Recorded summary")
    return doc


def console(doc):
    lines = [f"{doc['config']['model']} {doc['phase']} {doc['config']['server_sha256']}"]
    for key,s in sorted(doc["summary"].items()):
        if doc["phase"]=="time":
            lines.append(key+" "+", ".join(f"{a} {s['arms'][a]['median_s']:.4f} s" for a in ARMS))
        else:
            lines.append(f"{key} {s['answer']} IDs, strict {s['strict']}, "+", ".join(
                f"{a} {v['matches']} equal rows, {v['accepted']}/{v['offered']} accepted"
                for a,v in sorted(s["arms"].items())))
    lines.append("PASS "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


def settings(arm,phase):
    env = dict(LLMCPU_STABLE="15",LLMCPU_SOURCE="1",LLMCPU_ROW_PROBE="1",LLMCPU_Q4_GEMV4="1")
    if arm=="old":
        env["LLMCPU_JSON_ROWS"] = "0"
    if phase!="time":
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if phase=="avx2":
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return env


def controls(args,env,source,gguf,arm,phase):
    need(args[:3]==[str(source/BINARY),"-m",str(gguf)] and "--no-cache-prompt" in args and
         "--no-repack" in args,"Wrong model, executable, cache or layout")
    flags = {"-c":"2048","--parallel":"1","-t":"3","-tb":"3","--cpu-mask":"0x15",
             "--cpu-mask-batch":"0x15","--load-mode":"mmap","--ubatch-size":"512","-ngl":"0","--device":"none"}
    expected = dict(settings(arm,phase),LLMCPU_STOCK="0",LLMCPU_GREEDY="1",LLMCPU_TRACE="1",LLMCPU_TEST_IDS="1")
    if arm!="direct":
        expected["LLMCPU_SUFFIX"] = "splice"
        flags["--spec-ngram-simple-size-m"] = str(CAP)
    for k,v in flags.items():
        need(args.count(k)==1 and args[args.index(k)+1]==v,"Wrong server argument "+k)
    for k in expected.keys()|{"LLMCPU_JSON_ROWS","LLMCPU_SUFFIX","LLMCPU_SCREEN","LLMCPU_TEST_SLOT_LOGITS",
                              "LLMCPU_AVX512","LLMCPU_VNNI","LLMCPU_QWEN_GRAMMAR","LLMCPU_LOOKUP_BUDGET"}:
        need(env.get(k)==expected.get(k),"Wrong setting "+k)


def launcher(source):
    sys.path.insert(0,str(source/"scripts"))
    import local
    need(local.ROOT==source and local.runtime("cpu",None,{})==source/BINARY,"Wrong launcher or server")
    return local


def launch(local,source,gguf,phase,arm,names,dry=False):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(settings(arm,phase))
    spawn = local.subprocess.Popen
    class Checked(BaseException):
        pass
    def observe(cmd,*args,**kw):
        controls(cmd,kw["env"],source,gguf,arm,phase)
        if dry:
            raise Checked
        return spawn(cmd,*args,**kw)
    rows = []
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(local.subprocess,"Popen",observe),local.running(
                gguf,"cpu",3,p.CTX,weights="mapped",mask=p.MASK,batch_mask=p.MASK,batch_threads=3,
                ubatch_size=512,bench=True,record_ids=True,draft=None if arm=="direct" else "splice",
                draft_tokens=CAP,extra=("-lv","4")) as client:
            need(not dry and client.binary.samefile(source/BINARY) and client.weights=="mapped" and
                 client.checkpoints_disabled and client.ubatch_size==512,"Server setup")
            need(client.json("/props")["default_generation_settings"]["n_ctx"]==p.CTX,"Wrong context")
            for key in ["plain",*names,"plain"]:
                prompt,_,_,steps = TASKS[key]
                result = local.chat(client,local.user_turn([],prompt),steps,cache=False,display=False,record_limit=True)
                rows.append(dict(case=key,**result))
            # Diagnostic requests run after the timed answers and never prime the prefix cache.
            for row in rows:
                prompt = TASKS[row["case"]][0]
                data = local.chat_template(client,local.user_turn([],prompt),False,None)
                text = client.json("/apply-template",data)["prompt"]
                row["prompt"] = client.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
    except Checked:
        return
    keep = ("llmcpu checked grammar head ","llmcpu verification order ","llmcpu grammar ","llmcpu schema ",
            "using device CUDA")
    signals = [s for s in client.evidence if s.startswith(keep) or
               (s.startswith("llmcpu ") and any(x in s for x in ("AVX2","AVX-512","VNNI")))]
    return dict(arm=arm,threads=client.batch["threads"],mask=client.batch["mask"],signals=signals,
                events=[s for s in client.evidence if s.startswith(TRACE)],rows=rows)


def resolve(local,source,key):
    gguf = local.resolve_model(MODELS[key])
    need(gguf.samefile(source/"models"/MODELS[key]/WEIGHTS[key][0]),"Wrong model path")
    return gguf


def preflight(source):
    local = launcher(source)
    for key in MODELS:
        gguf = resolve(local,source,key)
        for phase in ("check","avx2","time"):
            for arm in ARMS:
                launch(local,source,gguf,phase,arm,[],dry=True)


def live(source,pins,key,phase,out,proof,fallback):
    rejected = out.with_suffix(".rejected.json")
    need(not os.path.lexists(out) and not os.path.lexists(rejected),"Use fresh paths")
    snapshot(source,pins)
    cfg = config(key,phase,pins)
    local = launcher(source)
    gguf = resolve(local,source,key)
    doc = dict(config=cfg,phase=phase,rounds=[],summary={},proof_sha256=digest(proof) if proof else None,
               fallback_sha256=digest(fallback) if fallback else None)
    if phase=="time":
        reference(pins,key,proof,fallback)
    try:
        with runner.inputs(source,gguf,cfg,runner.manifest(source)) as check:
            for order,names in schedule(phase):
                group = dict(order=order,cases=names,runs={})
                doc["rounds"].append(group)
                for arm in order:
                    check()
                    run = launch(local,source,gguf,phase,arm,names)
                    group["runs"][arm] = run
                    audit_run(phase,arm,run,names)
                    check()
        snapshot(source,pins)
        doc["summary"] = analyze(doc,pins,proof,fallback)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        runner.publish(rejected,encode(doc))
        raise
    runner.publish(out,raw)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","time","audit","question"))
    for key in ("source","out","proof","fallback","pins"):
        cli.add_argument("--"+key,type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--model",choices=MODELS)
    cli.add_argument("--case",choices=TASKS)
    cli.add_argument("--avx2",action="store_true")
    a = cli.parse_args()
    if a.action=="question":
        need(a.case in TASKS,"Choose a case")
        print(TASKS[a.case][0])
        return
    os.umask(0o077)
    if a.action in ("prepare","preflight"):
        source = a.source.resolve(strict=True)
        pins = prepare(source,a.pins.parent,a.server_sha)
        preflight(source)
        if a.action=="prepare":
            runner.publish(a.pins,pins)
        need(a.pins.read_bytes()==pins,"Changed inputs")
        print("PASS 18 launch controls",digest(pins))
        return
    pins = a.pins.read_bytes()
    proof = a.proof.read_bytes() if a.proof else None
    fallback = a.fallback.read_bytes() if a.fallback else None
    if a.action!="audit":
        phase = "avx2" if a.avx2 else a.action
        need(not a.avx2 or a.action=="check","AVX2 diagnostic only")
        need((a.action=="time")==bool(proof)==bool(fallback),"Both proofs only for timing")
        live(a.source.resolve(strict=True),pins,a.model,phase,a.out,proof,fallback)
    doc = validate(a.out.read_bytes(),pins,proof,fallback)
    need(not a.model or a.model==doc["config"]["key"],"Wrong model")
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
