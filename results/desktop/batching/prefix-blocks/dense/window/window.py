"""Measure interleaved document questions on the original mapped Qwen GGUFs."""
from argparse import ArgumentParser
from contextlib import chdir, redirect_stderr, redirect_stdout
import fcntl
from hashlib import file_digest, sha256
from io import StringIO
from itertools import pairwise, permutations
import json
import os
from pathlib import Path
import re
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
PRE = Path("results/desktop/batching/prefix-blocks")
ROOT = next(p for p in HERE.parents if (p/PRE/"audit.py").is_file())
BASE = ROOT/PRE
GAP = BASE.parent/"eight/gaps/command/launch.sha256"
FOUR = ROOT/"results/desktop/avx512/q4-decode/four/gemv.py"
SOURCE = BASE/"window/scores/questions.py"
STAFF = ROOT/"results/desktop/document-alignment/staff.csv"
PRIOR = "4b8d3f0f35d62277789f4d402e443da055f9fcc46eff93f028341f00ac42fb62"
EDITED = {"scripts/batch_prompts.py","tests/test_prefix_blocks.py"}
STAFF_SHA = "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
QUESTIONS_SHA = "d9a17f25722c10ba75fcd38ab696466b8212209510e77bfbe277709bf9f497c8"


def helper(path,h):
    body = path.read_bytes()
    if sha256(body).hexdigest()!=h:
        raise ValueError("Different helper "+path.name)
    mod = ModuleType("window_"+path.stem)
    mod.__file__ = str(path)
    exec(compile(body,str(path),"exec"),mod.__dict__)
    return mod


g = helper(FOUR,"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b")
audit = helper(BASE/"audit.py","462b71d143a7e03df7e45f7608bbad4e374ffa1c74999e194fb62131bbd9e0ca")
q = helper(SOURCE,QUESTIONS_SHA)
encode,digest,need,same,table,ledger = g.encode,g.digest,g.need,g.same,g.table,g.ledger
BINARY,DRIVER = g.BINARY,"driver/window.py"
MODELS,FILES,CPUS = g.MODELS,g.FILES,g.CPUS
WIDTH,STEPS = 151936,16
CASES = {"eight":2048,"tail":4096}
ARMS = ("plain","window")
ORDER = ("AB","BA","BA","AB")
PREFIX = "llmcpu prefix blocks "
EXTRA = ["--no-log-prefix","--no-log-timestamps"]
PROBES = dict(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
METRICS = dict(first=1,second=2,last=8,whole=9)


def questions(case):
    need(q.SOURCE==STAFF and digest(STAFF.read_bytes())==STAFF_SHA,"Changed directory")
    docs = q.documents()
    need(len(docs)==8 and all(prompt.endswith("\nAnswer") for _,prompt in docs),"Changed questions")
    indices = range(8) if case=="eight" else (0,2,3,5)
    return [dict(id=docs[i][0],prompt=docs[i][1].removesuffix("\nAnswer")) for i in indices]


def inputs(case):
    return b"".join(encode(item) for item in questions(case))


def identity(pins):
    previous = GAP.read_bytes()
    need(digest(previous)==PRIOR,"Earlier deployment changed")
    files = table(previous)
    files.pop(BINARY)
    files.pop("driver/gaps.py")
    code = table(pins)
    need({DRIVER,BINARY}<=code.keys(),"Incomplete launch")
    driver = code.pop(DRIVER)
    server = code.pop(BINARY)
    need(driver==digest(Path(__file__).read_bytes()),"Driver changed")
    need(len(code)==357 and set(code)==set(files) and {k for k in code if code[k]!=files[k]}==EDITED,
         "Expected only client and prefix tests to change")
    return dict(pins_sha256=digest(pins),server_sha256=server,driver_sha256=driver,source_sha256=digest(ledger(code)))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for name,h in table(pins).items():
        if name!=DRIVER:
            need(digest((root/name).read_bytes())==h,"Changed file "+name)
    return ids


def prepare(root,folder,server):
    parent,source,edits = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(set(edits)==EDITED and parent|edits==source and
         ledger(parent)==GAP.with_name("source.sha256").read_bytes(),"Wrong base or edits")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(key in MODELS and phase in ("check","avx2","time"),"Unknown model or phase")
    filename,size,sha = FILES[key]
    return dict(**identity(pins),key=key,model=MODELS[key],filename=filename,model_bytes=size,model_sha256=sha,
                avx2=phase=="avx2",threads=3,mask="0x15",cpus=CPUS,window=8,steps=STEPS,weights="mapped",
                contexts=CASES,width=WIDTH,questions_sha256=QUESTIONS_SHA,staff_sha256=STAFF_SHA,
                stdin_sha256={case:digest(inputs(case)) for case in CASES})


def schedule(phase):
    if phase=="time":
        for i,order in enumerate(ORDER,1):
            for arm in order:
                yield i,"eight","plain" if arm=="A" else "window"
    else:
        for case in CASES:
            for arm in ARMS:
                yield 0,case,arm


def command(m,case,arm):
    argv = ["scripts/batch_prompts.py",m["model"],"--threads","3","--mask","0x15","--ctx",str(CASES[case]),
            "--steps",str(STEPS),"--weights","mapped","--reuse-prefix"]
    return argv + (["--prefix-window","8"] if arm=="window" else [])


def contract(m,case):
    ctx = CASES[case]
    # Adapt the pinned mapped single-slot control to the complete-block launcher.
    flags = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
             f"-c {ctx} -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
             f"--ubatch-size 256 --batch-size {ctx} --cont-batching --no-kv-unified --threads-http 2 --slots "
             "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15 "
             "--load-mode mmap --no-repack --no-warmup").split()
    slot = dict(id=0,n_ctx=ctx,is_processing=False,speculative=False,
                llmcpu_prefix_block=256,llmcpu_prefix_dense=m["model"])
    controls = g.contract(dict(pairs=1,avx2=m["avx2"]),"plain")["controls"]
    controls.update(LLMCPU_PREFIX_BLOCKS="1",LLMCPU_PREFIX_DENSE=m["model"])
    return dict(flags=flags,controls=controls,slot=slot,affinity=CPUS,probes=PROBES,extra=EXTRA)


def credit(a,b):
    common = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    return max(0,min(common,len(a)-1,len(b)-1))//256*256


def optimum(rows,case):
    # Check the deployed greedy order against every legal permutation.
    ids = [r["ids"] for r in rows]
    cost = [[credit(x,y) for y in ids] for x in ids]
    end = (len(rows)-1,) if case=="eight" else ()
    return max(sum(cost[i][j] for i,j in pairwise((0,)+p+end))
               for p in permutations(range(1,len(rows)-len(end))))


def score_trace(row):
    first = len(row["ids"])
    trace = row["trace"]
    count = row["answer"]["generated_tokens"]
    need(type(trace) is list and len(trace)==count*3 and all(type(s) is str for s in trace),
         "Missing token or score")
    tokens,scores = [],[]
    for j in range(count):
        pos,pp = first-1+j,int(j==0)
        start = row["cached"] if pp else pos
        n = first-start if pp else 1
        view,score,token = trace[j*3:j*3+3]
        need(view==f"llmcpu slots view 0 {n} 0 {start} {pp} 1 {n*pp}","Graph boundary")
        hit = re.fullmatch(f"llmcpu slots scores 0 {pos} {pp} {WIDTH} ([0-9a-f]{{64}})",score)
        tok = re.fullmatch(r"llmcpu delivered ([0-9]+)",token)
        need(hit and tok and int(tok[1])<WIDTH,"Invalid score position, digest or delivered ID")
        scores.append(hit[1])
        tokens.append(int(tok[1]))
    return tokens,scores


def stdout(answers):
    return "".join(json.dumps(a,allow_nan=False)+"\n" for a in answers)


def inspect(e,m,case,arm):
    need(set(e)=={"pair","case","arm","argv","rows","prefix","launch","stdout","markers"},"Diagnostic fields")
    same(e["launch"],contract(m,case),"Server configuration")
    g.dispatch(m,"plain",e["markers"])
    need(not any(line.startswith(("llmcpu profile","llmcpu grouped KV","llmcpu paired KV",
             "llmcpu tiled attention")) for line in e["markers"]),"Unexpected profile or attention")
    source = questions(case)
    rows = e["rows"]
    n = len(source)
    order = [r["index"] for r in rows]
    need(all(type(i) is int for i in order) and sorted(order)==list(range(n)) and order[0]==0 and
         (case!="eight" or order[-1]==n-1) and (arm!="plain" or order==list(range(n))),"Execution order")
    markers,cached = [],[]
    by_id,prior = {},None
    for r in rows:
        need(set(r)=={"index","ids","template","cached","answer","trace"},"Request fields")
        index,ids = r["index"],r["ids"]
        q = source[index]
        need(type(ids) is list and 512<len(ids)<=CASES[case]-STEPS-2 and
             all(type(k) is int and 0<=k<WIDTH for k in ids),"Prompt tokens")
        need(isinstance(r["template"],str) and r["template"].count(q["prompt"])==1 and
             r["template"]!=q["prompt"],"Wrong chat prompt")
        credit_n,marker = audit.reuse(prior,ids,"blocks")
        if marker:
            markers.append(marker)
        need(type(r["cached"]) is int and r["cached"]==credit_n,"Incorrect cache credit")
        cached.append(credit_n)
        a = r["answer"]
        reply = dict(id=q["id"],response=a["response"],stop=a["stop"],
                     prompt_tokens=len(ids),generated_tokens=a["generated_tokens"])
        same(a,reply,"Answer identity and work")
        need(type(a["response"]) is str and a["response"].strip() and
             type(a["generated_tokens"]) is int and 1<=a["generated_tokens"]<=STEPS and
             a["stop"] in ("eos","limit","word") and (a["stop"]!="limit" or a["generated_tokens"]==STEPS),
             "Unexpected completion")
        tokens,scores = score_trace(r)
        prior = dict(ids=ids,tokens=tokens)
        by_id[index] = dict(answer=reply,ids=ids,tokens=tokens,scores=scores,template=r["template"])
    need(len({tuple(row["ids"]) for row in rows})==n,"Repeated question")
    same(e["prefix"],markers,"Different native block traces")
    ordered = [by_id[i] for i in range(n)]
    answers = [row["answer"] for row in ordered]
    need(e["stdout"]==stdout(answers),"Reply order, line bytes or fields changed")
    if arm=="window":
        need(sum(cached)==optimum(ordered,case),"Missed maximum available reuse")
    return dict(order=order,cached=cached,total=sum(cached)),ordered


def statistic(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(plain=median(a)/1e6,window=median(b)/1e6,ratios=ratios,wins=sum(t>1 for t in ratios),
                paired=median(ratios),combined=sum(a)/sum(b),plain_first=median(ratios[::3]),
                window_first=median(ratios[1:3]))


def gold(m,pins,proof,fallback):
    need(proof and fallback,"Timing requires both score checks")
    for phase,raw in (("check",proof),("avx2",fallback)):
        d = validate(raw,pins)
        need(d["phase"]==phase and d["config"]["key"]==m["key"],"Wrong proof")
    return json.loads(proof)["launches"][0]["stdout"]


def analyze(doc,pins,proof=None,fallback=None):
    phase,m = doc["phase"],doc["config"]
    timed = phase=="time"
    fields = {"phase","config","summary","launches"} | ({"proofs"} if timed else set())
    need(set(doc)==fields,"Report fields")
    same(m,config(m["key"],pins,phase),"Changed configuration")
    if timed:
        expected = gold(m,pins,proof,fallback)
        same(doc["proofs"],dict(check=digest(proof),avx2=digest(fallback)),"Changed proof bytes")
    else:
        need(proof is None and fallback is None,"Unexpected prerequisite")
    results,refs = {},{}
    previous = 0
    for e,(pair,case,arm) in zip(doc["launches"],schedule(phase),strict=True):
        same([e[k] for k in ("pair","case","arm","argv")],
             [pair,case,arm,command(m,case,arm)],"Launch order or command")
        if timed:
            need(set(e)=={"pair","case","arm","argv","exit","clock_ns","stdout","stderr"} and
                 type(e["exit"]) is int and e["exit"]==0 and e["stdout"]==expected and e["stderr"]=="",
                 "Timed answers or completion")
            t = e["clock_ns"]
            need(type(t) is list and len(t)==10 and all(type(v) is int for v in t) and
                 previous<t[0]<t[1] and all(x<=y for x,y in pairwise(t)),"Timing order")
            previous = t[-1]
        else:
            stats,ordered = inspect(e,m,case,arm)
            same(ordered,refs.setdefault(case,ordered),"Prompt, score or answer changed")
            results.setdefault(case,{})[arm] = stats
    if timed:
        by_arm = {arm:[e["clock_ns"] for e in doc["launches"] if e["arm"]==arm] for arm in ARMS}
        return {key+"_ms":statistic(*([t[i]-t[0] for t in by_arm[a]] for a in ARMS))
                for key,i in METRICS.items()}
    for case,data in results.items():
        answers = [v["answer"] for v in refs[case]]
        generated = sum(a["generated_tokens"] for a in answers)
        need(data["window"]["total"]>data["plain"]["total"],"No additional reuse")
        data.update(prompt=sum(a["prompt_tokens"] for a in answers),generated=generated,
                    eos=sum(a["stop"]=="eos" for a in answers),fp32=WIDTH*generated,answers=answers)
    return results


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    same(doc["summary"],analyze(doc,pins,proof,fallback),"Summary mismatch")
    need(raw==encode(doc),"Changed capture bytes")
    return doc


def line(e):
    if e["pair"]:
        t = e["clock_ns"]
        return f"{e['pair']} {e['arm']} first {(t[1]-t[0])/1e9:.3f} s, whole {(t[-1]-t[0])/1e9:.3f} s"
    rows = e["rows"]
    return (f"{e['case']} {e['arm']} cached {sum(r['cached'] for r in rows)}, "
            f"generated {sum(r['answer']['generated_tokens'] for r in rows)}")


def console(doc):
    return "".join(line(e)+"\n" for e in doc["launches"]).encode()+f"PASS {digest(encode(doc))}\n".encode()


def clean():
    return dict(LC_ALL="C.UTF-8",PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"),
                PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")


class DryStop(BaseException):
    pass


def diagnostic(root,batch,model,m,e,dry=False):
    # Observe requests at the native server boundary, leaving the actual
    # argument parser, scheduling, tokenization and answer formatting in place.
    local = batch.local
    spawn,http = sp.Popen,local.Client.json
    source = questions(e["case"])
    out,err = StringIO(),StringIO()
    expected = contract(m,e["case"])
    env = clean()
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    launch,clients,templates,tokenized = {},[],[],[]
    e.update(rows=[],launch=launch)

    def start(argv,**kw):
        need(not launch and argv[:3]==[str(root/BINARY),"-m",str(model)],"Wrong server or model")
        flags = argv[3:]
        idx = flags.index("--port")+1
        need(flags[idx].isdecimal() and 0<int(flags[idx])<65536,"Invalid port")
        flags[idx] = "PORT"
        child = kw["env"]
        settings = {k:v for k,v in child.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
        launch.update(flags=flags,controls=settings,extra=EXTRA,probes=PROBES)
        for k,v in launch.items():
            same(v,expected[k],"Different launcher "+k+" "+repr(v))
        if dry:
            raise DryStop
        child.update(PROBES)
        return spawn(argv+EXTRA,**kw)

    def request(client,route,payload=None):
        result = http(client,route,payload)
        if route=="/props":
            need(not clients and client.binary==root/BINARY and os.path.samefile(root/BINARY,f"/proc/{client.pid}/exe")
                 and client.weights=="mapped" and client.ubatch_size==256 and client.checkpoints_disabled and
                 client.batch["threads"]==3 and client.batch["mask"]=="0x15" and
                 model.samefile(result["model_path"]),"Unexpected runtime")
            clients.append(client)
            launch["affinity"] = sorted(os.sched_getaffinity(client.pid))
            return result
        need(clients==[client],"Unexpected client")
        if route=="/slots":
            slot, = result
            need("slot" not in launch,"Repeated slot query")
            launch["slot"] = {k:v for k,v in slot.items() if k in expected["slot"] or k.startswith("llmcpu_prefix_")}
            same(launch,expected,"Wrong slot or pool")
        elif route=="/apply-template":
            q = source[len(templates)]
            same(payload,dict(messages=[dict(role="user",content=q["prompt"])],reasoning_effort="none"),
                 "Unexpected template request")
            templates.append(result["prompt"])
        elif route=="/tokenize":
            text = templates[len(tokenized)]
            same(payload,dict(content=text,add_special=True,parse_special=True),"Tokenizer options")
            tokenized.append(result["tokens"])
        elif route=="/completion":
            ids = payload["prompt"]
            i = tokenized.index(ids)
            same(payload,dict(id_slot=0,prompt=ids,n_predict=STEPS,seed=1,temperature=0,
                              cache_prompt=bool(e["rows"]),ignore_eos=False),"Completion policy")
            count = result["tokens_predicted"]
            t = result["timings"]
            need(t["prompt_n"]+t["cache_n"]==len(ids) and t["predicted_n"]==count and not t.get("draft_n")
                 and sorted(os.sched_getaffinity(client.pid))==CPUS,"Work counts or thread placement")
            answer = dict(id=source[i]["id"],response=result["content"],stop=result["stop_type"],
                          prompt_tokens=len(ids),generated_tokens=count)
            e["rows"].append(dict(index=i,ids=ids,template=templates[i],answer=answer,cached=t["cache_n"]))
        else:
            raise ValueError("Unexpected route "+route)
        return result

    with (chdir(root), patch.dict(os.environ,env,clear=True), patch.object(sys,"argv",e["argv"]),
          patch.object(sys,"stdin",StringIO(inputs(e["case"]).decode())), redirect_stdout(out), redirect_stderr(err),
          patch.object(local.Client,"json",request), patch.object(sp,"Popen",start)):
        try:
            batch.main()
        except DryStop:
            need(dry,"Unexpected intercepted launch")
            return
        except SystemExit as exc:
            raise RuntimeError("Batch command failed. "+err.getvalue()[-300:]) from exc
    need(not dry and not err.getvalue() and len(clients)==1 and
         len(templates)==len(tokenized)==len(e["rows"])==len(source),"Incomplete diagnostic")
    lines = clients[0].evidence
    need(not any("using device CUDA" in s or s.startswith("offloaded ") for s in lines),"GPU use")
    tags = (*g.TAGS,PREFIX)
    markers = sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(tags)})
    evidence = iter(s for s in lines if s.startswith(tags))
    e.update(markers=markers,stdout=out.getvalue(),prefix=[])
    for i,r in enumerate(e["rows"]):
        if i:
            e["prefix"].append(next(evidence,""))
        r["trace"] = [next(evidence,"") for _ in range(3*r["answer"]["generated_tokens"])]
    need(next(evidence,None) is None,"Trailing score trace")


def timed(root,e):
    # Read each line from the normal command's stdout pipe. A single read
    # can complete several answers which then share an arrival timestamp.
    argv = [sys.executable,"-B",*e["argv"]]
    env = clean()
    with TemporaryFile() as src, TemporaryFile() as log:
        src.write(inputs(e["case"]))
        src.seek(0)
        output = bytearray()
        clocks = [monotonic_ns()]
        child = sp.Popen(argv,cwd=root,stdin=src,stdout=sp.PIPE,stderr=log,env=env,bufsize=0,start_new_session=True)
        try:
            while True:
                need(select.select([child.stdout],[],[],420)[0],"No reply before deadline")
                chunk = os.read(child.stdout.fileno(),65536)
                seen = monotonic_ns()
                if not chunk:
                    break
                clocks.extend([seen]*chunk.count(b"\n"))
                output.extend(chunk)
            rc = child.wait(timeout=120)
            clocks.append(monotonic_ns())
        finally:
            child.stdout.close()
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        log.seek(0)
        e.update(clock_ns=clocks,stdout=output.decode(),stderr=log.read().decode(),exit=rc)
    need(not rc and not e["stderr"] and len(clocks)==10,"Incomplete timed command")


def launcher(root):
    local = g.operators(root)
    import batch_prompts as bp
    need(bp.local is local and Path(bp.__file__).resolve()==root/"scripts/batch_prompts.py","Wrong client")
    return bp


def resolve(batch,root,m):
    model = batch.local.resolve_model(m["model"])
    need(model==(root/"models"/m["model"]/m["filename"]).resolve() and model.name==m["filename"]
         and model.stat().st_size==m["model_bytes"],"Model path or byte count")
    return model


def preflight(root,pins):
    batch = launcher(root)
    for key in MODELS:
        for phase in ("check","avx2"):
            m = config(key,pins,phase)
            model = resolve(batch,root,m)
            for pair,case,arm in schedule(phase):
                e = dict(pair=pair,case=case,arm=arm,argv=command(m,case,arm))
                diagnostic(root,batch,model,m,e,dry=True)


def live(root,pins,doc,proof,fallback):
    snapshot(root,pins)
    phase,m = doc["phase"],doc["config"]
    if phase=="time":
        reference = gold(m,pins,proof,fallback)
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    batch = launcher(root)
    model = resolve(batch,root,m)
    paths = [model,Path(__file__),FOUR,GAP,STAFF,SOURCE,BASE/"audit.py",*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    initial = state()
    refs = {}
    with model.open("rb") as gguf:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(gguf.fileno()),model.stat()) and
             file_digest(gguf,"sha256").hexdigest()==m["model_sha256"],"Wrong model file")
        for pair,case,arm in schedule(phase):
            e = dict(pair=pair,case=case,arm=arm,argv=command(m,case,arm))
            doc["launches"].append(e)
            need(initial==state(),"Changed inputs before launch")
            if pair:
                timed(root,e)
                need(e["stdout"]==reference,"Different command output")
            else:
                diagnostic(root,batch,model,m,e)
                _,ordered = inspect(e,m,case,arm)
                same(ordered,refs.setdefault(case,ordered),"Answer or scores changed")
            need(initial==state(),"Changed inputs during launch")
            print(line(e),flush=True)
    snapshot(root,pins)
    doc["summary"] = analyze(doc,pins,proof,fallback)


def main():
    p = ArgumentParser(description=__doc__)
    verbs = p.add_subparsers(dest="action",required=True)
    for action in ("questions","prepare","preflight","check","time","audit"):
        cli = verbs.add_parser(action)
        if action=="questions":
            cli.add_argument("--tail",action="store_true")
            continue
        cli.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cli.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            cli.add_argument("--server-sha",required=True)
            continue
        cli.add_argument("--out",type=Path,required=True)
        if action!="audit":
            cli.add_argument("--model",choices=MODELS,required=True)
        if action=="check":
            cli.add_argument("--avx2",action="store_true")
        else:
            for dep in ("--proof","--fallback"):
                cli.add_argument(dep,type=Path,required=action=="time")
    a = p.parse_args()
    if a.action=="questions":
        sys.stdout.buffer.write(inputs("tail" if a.tail else "eight"))
        return
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as out:
                out.write(pins)
        else:
            need(pins==a.pins.read_bytes(),"Changed pins")
            preflight(root,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof,fallback = (path.read_bytes() if (path:=getattr(a,k,None)) else None for k in ("proof","fallback"))
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof,fallback)))
        return
    fail = a.out.with_suffix(".rejected.json")
    need(a.out.suffix==".json" and not any(os.path.lexists(k) for k in (fail,a.out)),"Need fresh outputs")
    phase = "avx2" if getattr(a,"avx2",False) else a.action
    doc = dict(phase=phase,config=config(a.model,pins,phase),launches=[],summary={})
    try:
        live(root,pins,doc,proof,fallback)
        raw = encode(doc)
        validate(raw,pins,proof,fallback)
    except BaseException:
        with fail.open("xb") as out:
            out.write(encode(doc))
        raise
    with a.out.open("xb") as out:
        out.write(raw)
    print("PASS",digest(raw))


if __name__=="__main__":
    main()
