"""Compare bounded and full grammar-constrained label choices on one mapped CPU slot."""
from argparse import ArgumentParser
from contextlib import chdir, redirect_stderr, redirect_stdout
import fcntl
from hashlib import file_digest, sha256
from io import StringIO
from itertools import combinations, pairwise
import json
import os
from pathlib import Path
import select
import signal
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryFile
from time import monotonic_ns
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
REF = Path("results/desktop/batching/prefix-blocks/dense/window/window.py")
ROOT = next(d for d in HERE.parents if (d/REF).is_file())
SOURCE = HERE/"cases.py" if (HERE/"cases.py").is_file() else HERE.parent/"cases.py"
CASES_SHA = "5e9895d7237ab395a51aba479acb8cbc80afc8cffc6eb7761a11681df8340e7d"
PARENT_SHA = "e6a449b2d1e2c05eef9741f4ddc3fe9a63a8622351be12e47cc306d1befe8715"
SOURCE_SHA = "076b8625582d0bedd421ce0826e06f276ebb4ce95209634c1e18480538c75873"
CHANGED = {"scripts/label_prompts.py","tests/test_label_prompts.py"}


def helper(path,h):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=h:
        raise ValueError("Changed helper "+path.name)
    mod = ModuleType("choice_"+path.stem)
    mod.__file__ = str(path)
    exec(compile(data,str(path),"exec"),mod.__dict__)
    return mod


w = helper(ROOT/REF,"f723ad422e433d5bd251e14f08a62d15a8b2265504be71c54732d52e7149cf2e")
QUESTIONS = list(helper(SOURCE,CASES_SHA).cases())
encode,digest,need,same,table,ledger = w.encode,w.digest,w.need,w.same,w.table,w.ledger
BINARY,DRIVER,CPUS = w.BINARY,"driver/labels.py",w.CPUS
MODELS = {"granite":"granite-moe","q3":"qwen3-0.6b","q2":"qwen2.5-1.5b"}
FILES = {"granite":("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",821845024),
         "q3":("Qwen3-0.6B-Q8_0.gguf",639446688),"q2":w.FILES["q2"][:2]}
ARMS = ("full","bounded")
ORDER = ("AB","BA","BA","AB")
METRICS = dict(first=1,route=12,last=16,whole=17)
GROUPS = {"route":slice(0,12),"shared":slice(12,16),"total":slice(0,16)}


def inputs(reset=False):
    items = QUESTIONS+QUESTIONS[:1] if reset else QUESTIONS
    return "".join(json.dumps(q,separators=(",",":"))+"\n" for q,_ in items).encode()


def identity(pins):
    files = table(pins)
    need({DRIVER,BINARY}<=files.keys(),"Missing driver or server")
    driver,server = files.pop(DRIVER),files.pop(BINARY)
    need(driver==digest(Path(__file__).read_bytes()) and digest(SOURCE.read_bytes())==CASES_SHA,
         "Changed driver or questions")
    need(digest(ledger(files))==SOURCE_SHA and len(files)==360,"Different client or sources")
    return dict(pins_sha256=digest(pins),server_sha256=server,driver_sha256=driver,source_sha256=SOURCE_SHA)


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for key,h in table(pins).items():
        if key!=DRIVER:
            need(digest((root/key).read_bytes())==h,"Changed file "+key)
    return ids


def prepare(root,folder,server):
    base,source,after = (table((folder/(f+".sha256")).read_bytes()) for f in ("parent","source","after"))
    need(digest(ledger(base))==PARENT_SHA and not CHANGED&base.keys() and set(after)==CHANGED and
         base|after==source,"Expected the label client and tests only")
    pins = ledger(source|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(key in MODELS and phase in ("check","avx2","time"),"Unknown model or phase")
    model = MODELS[key]
    filename,size = FILES[key]
    width,h = w.audit.MODELS[model]
    return dict(**identity(pins),key=key,model=model,filename=filename,model_bytes=size,model_sha256=h,
                avx2=phase=="avx2",threads=3,mask="0x15",cpus=CPUS,width=width,weights="mapped",context=512,
                cases_sha256=CASES_SHA,stdin_sha256=digest(inputs(phase!="time")),reset=phase!="time")


def schedule(phase):
    if phase=="time":
        for i,order in enumerate(ORDER,1):
            for letter in order:
                yield i,"full" if letter=="A" else "bounded"
    else:
        for arm in ARMS:
            yield 0,arm


def command(m,arm):
    return ["scripts/label_prompts.py",m["model"],"--threads","3","--mask","0x15"]+(["--full"] if arm=="full" else [])


def contract(m):
    flags = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
             "-c 512 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
             "--ubatch-size 512 --batch-size 512 --cont-batching --no-kv-unified --threads-http 2 --slots "
             "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15 "
             "--load-mode mmap --no-repack --no-warmup").split()
    controls = w.g.contract(dict(pairs=1,avx2=m["avx2"]),"plain")["controls"]
    slot = dict(id=0,n_ctx=512,is_processing=False,speculative=False)
    return dict(flags=flags,controls=controls,slot=slot,affinity=CPUS,probes=w.PROBES,extra=w.EXTRA)


def prompt(q):
    return ("Message: "+q["prompt"]+"\n\nWhich of the following labels best describes this message?\n"+
            "\n".join("- "+x for x in q["choices"])+"\n\nReply with the exact label and nothing else.")


def policy(q,arm):
    choices = q["choices"]
    grammar = "root ::= "+" | ".join(map(json.dumps,choices))
    # Independently check every pair, including the shorter literal when
    # it is a prefix of a longer one. One more token can be EOS.
    if arm=="full":
        return grammar,1+max(map(len,choices))
    def common(a,b):
        return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    return grammar,1+max(common(a,b) for a,b in combinations(choices,2))


def output(q,label,text,stop,n,count):
    return dict(id=q["id"],label=label,model_text=text,stop=stop,prompt_tokens=n,generated_tokens=count)


def inspect(e,m,arm):
    need(set(e)=={"pair","arm","argv","rows","launch","stdout","markers"},"Diagnostic fields")
    same(e["launch"],contract(m),"Wrong CPU server configuration")
    markers = e["markers"]
    need(sorted(set(markers))==markers and all(x.startswith("llmcpu ") and not x.startswith(
        (*w.g.TAGS,"llmcpu greedy ","llmcpu prefix ","llmcpu grammar rows ","llmcpu verified batch "))
        for x in markers),"Unexpected trace, shortcut or draft")
    if m["avx2"]:
        need(any("AVX2" in x for x in markers) and not any("VNNI" in x or "AVX-512" in x for x in markers),
             "Wrong AVX2 fallback")
    else:
        need(any("AVX-512 VNNI" in x for x in markers),"Missing AVX-512 VNNI")
    answers,rows = [],e["rows"]
    for row,(q,_) in zip(rows,QUESTIONS+QUESTIONS[:1],strict=True):
        need(set(row)=={"id","ids","template","grammar","steps","answer","trace"} and
             row["id"]==q["id"] and row["template"]!=prompt(q) and row["template"].count(prompt(q))==1,
             "Wrong question or chat template")
        grammar,steps = policy(q,arm)
        same([row["grammar"],row["steps"]],[grammar,steps],"Different grammar or prediction limit")
        ids = row["ids"]
        need(type(ids) is list and 0<len(ids)<=510-policy(q,"full")[1] and
             all(type(t) is int and 0<=t<m["width"] for t in ids),"Invalid prompt IDs")
        a = row["answer"]
        label,text,count,stop = (a[k] for k in ("label","model_text","generated_tokens","stop"))
        need(label in q["choices"] and type(text) is str and text and label.startswith(text) and
             type(count) is int and 1<=count<=steps,"Invalid label, text or work")
        if stop=="eos":
            need(text==label and count>=2,"EOS before complete literal")
        else:
            need(arm=="bounded" and stop=="limit" and count==steps and
                 [c for c in q["choices"] if c.startswith(text)]==[label],"Ambiguous or truncated answer")
        answers.append(output(q,label,text,stop,len(ids),count))
        same(answers[-1],a,"Answer identity")
        with patch.object(w,"WIDTH",m["width"]):
            w.score_trace(row|{"cached":0})
    need(len({tuple(r["ids"]) for r in rows})==16,"Expected distinct inputs followed by one reset")
    same(rows[-1],rows[0],"Reset changed answer or score")
    same(e["stdout"],w.stdout(answers),"Output fields or order")
    return rows[:-1]


def compare(rows,width):
    full,short = rows["full"],rows["bounded"]
    for a,b in zip(full,short,strict=True):
        x,y = a["answer"],b["answer"]
        for key in ("id","template","ids","grammar"):
            same(a[key],b[key],"Changed request "+key)
        count = y["generated_tokens"]
        need(x["label"]==y["label"] and x["model_text"].startswith(y["model_text"]) and
             count==min(x["generated_tokens"],b["steps"]),"Changed label or output length")
        if y["stop"]=="eos":
            same(x,y,"Different completed label")
        same(a["trace"][:3*count],b["trace"],"Different token IDs or vocabulary scores")
    def group(span):
        a,b = ([r["answer"] for r in values[span]] for values in (full,short))
        n = sum(x["generated_tokens"] for x in b)
        return dict(rows=len(a),correct=sum(x["label"]==gold for x,(_,gold) in zip(a,QUESTIONS[span],strict=True)),
                    prompts=sum(x["prompt_tokens"] for x in a),fp32=width*n,
                    full=sum(x["generated_tokens"] for x in a),bounded=n,
                    full_eos=sum(x["stop"]=="eos" for x in a),bounded_eos=sum(x["stop"]=="eos" for x in b))
    return {key:group(span) for key,span in GROUPS.items()}


def gold(m,pins,proof,fallback):
    need(proof and fallback,"Both CPU checks required")
    docs = []
    for phase,raw in (("check",proof),("avx2",fallback)):
        doc = validate(raw,pins)
        need(doc["phase"]==phase and doc["config"]["key"]==m["key"],"Wrong prerequisite")
        docs.append(doc)
    same(*([[r["ids"],r["template"],r["grammar"]] for r in d["launches"][0]["rows"]] for d in docs),
         "Different questions across CPU paths")
    return {e["arm"]:"".join(e["stdout"].splitlines(keepends=True)[:16]) for e in docs[0]["launches"]}


def statistic(a,b):
    deltas = [x/y for x,y in zip(a,b,strict=True)]
    return dict(full=median(a)/1e6,bounded=median(b)/1e6,ratios=deltas,paired=median(deltas),
                wins=sum(t>1 for t in deltas),combined=sum(a)/sum(b),full_first=median(deltas[::3]),
                bounded_first=median(deltas[1:3]))


def analyze(doc,pins,proof=None,fallback=None):
    phase,m = doc["phase"],doc["config"]
    timed = phase=="time"
    need(set(doc)=={"phase","config","launches","summary"}|({"proofs"} if timed else set()),"Report fields")
    same(m,config(m["key"],pins,phase),"Configuration")
    if timed:
        expected = gold(m,pins,proof,fallback)
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Proof hashes")
    else:
        need(proof is fallback is None,"Unexpected proof")
    previous,rows,clocks = 0,{},dict(full=[],bounded=[])
    for e,(i,arm) in zip(doc["launches"],schedule(phase),strict=True):
        same([e[k] for k in ("pair","arm","argv")],[i,arm,command(m,arm)],"Command or order")
        if not timed:
            rows[arm] = inspect(e,m,arm)
            continue
        need(set(e)=={"pair","arm","argv","clock_ns","exit","stdout","stderr"} and type(e["exit"]) is int
             and not e["exit"] and not e["stderr"] and e["stdout"]==expected[arm],"Timed output changed")
        t = e["clock_ns"]
        need(len(t)==18 and all(type(v) is int for v in t) and previous<t[0]<t[1] and
             all(x<=y for x,y in pairwise(t)),"Overlapping or missing clocks")
        clocks[arm].append(t)
        previous=t[-1]
    if not timed:
        return compare(rows,m["width"])
    return {key+"_ms":statistic(*([t[i]-t[0] for t in clocks[arm]] for arm in ARMS))
            for key,i in METRICS.items()}


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(encode(doc)==raw,"Noncanonical report")
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Summary")
    return doc


def line(e):
    if e["pair"]:
        return w.line(e)
    return f"{e['arm']} with reset, {sum(row['answer']['generated_tokens'] for row in e['rows'])} tokens"


def console(doc):
    return "".join(line(e)+"\n" for e in doc["launches"]).encode()+f"PASS {digest(encode(doc))}\n".encode()


def diagnostic(root,app,model,m,e,dry=False):
    # Use the actual CLI parser and validate the arguments before adding
    # the two test traces. Never record the server key or process environment.
    local = app.local
    spawn,http = sp.Popen,local.Client.json
    out,err = StringIO(),StringIO()
    expected,env = contract(m),w.clean()
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    launch,clients,templates,tokenized = {},[],[],[]
    e.update(rows=[],launch=launch)
    items = QUESTIONS+QUESTIONS[:1]

    def start(argv,**kw):
        need(not launch and argv[:3]==[str(root/BINARY),"-m",str(model)],"Wrong server or model")
        flags = argv[3:]
        i = flags.index("--port")+1
        need(flags[i].isdecimal() and 0<int(flags[i])<65536,"Invalid port")
        flags[i] = "PORT"
        child = kw["env"]
        controls = {k:v for k,v in child.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
        launch.update(flags=flags,controls=controls,extra=w.EXTRA,probes=w.PROBES)
        for k,v in launch.items():
            same(v,expected[k],"Different launcher "+k+" "+repr(v))
        if dry:
            raise w.DryStop
        child.update(w.PROBES)
        return spawn(argv+w.EXTRA,**kw)

    def request(client,route,payload=None):
        result = http(client,route,payload)
        if route=="/props":
            need(not clients and client.binary==root/BINARY and os.path.samefile(root/BINARY,f"/proc/{client.pid}/exe")
                 and client.weights=="mapped" and client.ubatch_size==512 and client.checkpoints_disabled and
                 client.batch["threads"]==3 and client.batch["mask"]=="0x15" and
                 model.samefile(result["model_path"]),"Unexpected runtime")
            clients.append(client)
            launch["affinity"] = sorted(os.sched_getaffinity(client.pid))
            return result
        need(clients==[client],"Different client")
        if route=="/slots":
            slot, = result
            need("slot" not in launch,"Repeated slot query")
            launch["slot"] = {k:v for k,v in slot.items() if k in expected["slot"] or k.startswith("llmcpu_")}
            same(launch,expected,"Wrong slot or pool")
        elif route=="/apply-template":
            q = items[len(templates)][0]
            same(payload,dict(messages=[dict(role="user",content=prompt(q))],reasoning_effort="none"),
                 "Unexpected template request")
            templates.append(result["prompt"])
        elif route=="/tokenize":
            text = templates[len(tokenized)]
            same(payload,dict(content=text,add_special=True,parse_special=True),"Tokenizer options")
            tokenized.append(result["tokens"])
        elif route=="/completion":
            i = len(e["rows"])
            q,ids = items[i][0],tokenized[i]
            grammar,steps = policy(q,e["arm"])
            same(payload,dict(id_slot=0,prompt=ids,n_predict=steps,grammar=grammar,seed=1,temperature=0,
                              cache_prompt=False,ignore_eos=False),"Completion policy")
            need(sorted(os.sched_getaffinity(client.pid))==CPUS,"Worker placement changed")
            text,stop = result["content"],result["stop_type"]
            if stop=="eos":
                label = text
            else:
                label, = [c for c in q["choices"] if c.startswith(text)]
            answer = output(q,label,text,stop,len(ids),result["tokens_predicted"])
            e["rows"].append(dict(id=q["id"],ids=ids,template=templates[i],grammar=grammar,steps=steps,answer=answer))
        else:
            raise ValueError("Unexpected route "+route)
        return result

    with (chdir(root),patch.dict(os.environ,env,clear=True),patch.object(sys,"argv",e["argv"]),
          patch.object(sys,"stdin",StringIO(inputs(True).decode())),redirect_stdout(out),redirect_stderr(err),
          patch.object(local.Client,"json",request),patch.object(sp,"Popen",start)):
        try:
            app.main()
        except w.DryStop:
            need(dry,"Unexpected interrupted launch")
            return
        except SystemExit as exc:
            raise RuntimeError("Label command failed. "+err.getvalue()[-300:]) from exc
    need(not dry and not err.getvalue() and len(clients)==1 and
         len(templates)==len(tokenized)==len(e["rows"])==17,"Incomplete diagnostic")
    lines = clients[0].evidence
    need(not any("using device CUDA" in s or s.startswith("offloaded ") for s in lines),"GPU use")
    tags = w.g.TAGS
    e["stdout"] = out.getvalue()
    e["markers"] = sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(tags)})
    evidence = iter(x for x in lines if x.startswith(tags))
    for row in e["rows"]:
        row["trace"] = [next(evidence,"") for _ in range(3*row["answer"]["generated_tokens"])]
    need(next(evidence,None) is None,"Trailing score trace")


def timed(root,e):
    # Start with all inputs available. Timestamp complete lines as the
    # parent receives them, allowing several lines to arrive in one read.
    argv = [sys.executable,"-B",*e["argv"]]
    env = w.clean()
    with TemporaryFile() as src,TemporaryFile() as log:
        src.write(inputs())
        src.seek(0)
        data = bytearray()
        times = [monotonic_ns()]
        child = sp.Popen(argv,cwd=root,stdin=src,stdout=sp.PIPE,stderr=log,env=env,bufsize=0,start_new_session=True)
        try:
            while True:
                need(select.select([child.stdout],[],[],420)[0],"No response before timeout")
                chunk = os.read(child.stdout.fileno(),65536)
                now = monotonic_ns()
                if not chunk:
                    break
                times.extend([now]*chunk.count(b"\n"))
                data.extend(chunk)
            code = child.wait(timeout=120)
            times.append(monotonic_ns())
        finally:
            child.stdout.close()
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        log.seek(0)
        e.update(clock_ns=times,stdout=data.decode(),stderr=log.read().decode(),exit=code)
    need(not code and not e["stderr"] and len(times)==18,"Incomplete timed command")


def launcher(root):
    batch = w.launcher(root)
    import label_prompts as app
    need(app.batch is batch and app.local is batch.local and
         Path(app.__file__).resolve()==root/"scripts/label_prompts.py","Wrong label client")
    return app


def preflight(root,pins):
    app = launcher(root)
    for key in MODELS:
        for phase in ("check","avx2"):
            m = config(key,pins,phase)
            model = w.resolve(app,root,m)
            for i,arm in schedule(phase):
                e = dict(pair=i,arm=arm,argv=command(m,arm))
                diagnostic(root,app,model,m,e,dry=True)


def live(root,pins,doc,proof,fallback):
    snapshot(root,pins)
    phase,m = doc["phase"],doc["config"]
    if phase=="time":
        expected = gold(m,pins,proof,fallback)
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    app = launcher(root)
    model = w.resolve(app,root,m)
    paths = [model,Path(__file__),SOURCE,ROOT/REF,w.FOUR,w.BASE/"audit.py",
             *(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    initial = state()
    with model.open("rb") as gguf:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(gguf.fileno()),model.stat()) and
             file_digest(gguf,"sha256").hexdigest()==m["model_sha256"],"Wrong GGUF")
        for i,arm in schedule(phase):
            e = dict(pair=i,arm=arm,argv=command(m,arm))
            doc["launches"].append(e)
            need(state()==initial,"Changed inputs before launch")
            if i:
                timed(root,e)
                need(e["stdout"]==expected[arm],"Different timed output")
            else:
                diagnostic(root,app,model,m,e)
                inspect(e,m,arm)
            need(state()==initial,"Changed inputs during launch")
            print(line(e),flush=True)
    snapshot(root,pins)
    doc["summary"] = analyze(doc,pins,proof,fallback)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","time","audit"))
    cli.add_argument("--pins",required=True,type=Path)
    for k in ("source","proof","fallback","out"):
        cli.add_argument("--"+k,type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--model",choices=MODELS)
    cli.add_argument("--avx2",action="store_true")
    a = cli.parse_args()
    if a.action in ("prepare","preflight"):
        root = a.source.resolve(strict=True)
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as f:
                f.write(pins)
        else:
            need(a.pins.read_bytes()==pins,"Changed pins")
            preflight(root,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof = a.proof.read_bytes() if a.proof else None
    fallback = a.fallback.read_bytes() if a.fallback else None
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof,fallback)))
        return
    need(not a.avx2 or a.action=="check","AVX2 only on diagnostics")
    need((a.action=="time")==bool(proof)==bool(fallback),"Both proofs only for timing")
    rejected = a.out.with_suffix(".rejected.json")
    need(a.out.suffix==".json" and not any(os.path.lexists(k) for k in (rejected,a.out)),"Need fresh outputs")
    phase = "avx2" if a.avx2 else a.action
    doc = dict(phase=phase,config=config(a.model,pins,phase),launches=[],summary={})
    try:
        live(a.source.resolve(strict=True),pins,doc,proof,fallback)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        with rejected.open("xb") as f:
            f.write(encode(doc))
        raise
    with a.out.open("xb") as f:
        f.write(raw)
    print("PASS",digest(raw))


if __name__=="__main__":
    main()
