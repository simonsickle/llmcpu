"""Check and time online directory questions with one or four retained CPU prefixes."""
from argparse import ArgumentParser
from contextlib import chdir, redirect_stderr, redirect_stdout
import fcntl
from hashlib import file_digest, sha256
from io import StringIO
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
REL = Path("results/desktop/batching/prefix-blocks")
ROOT = next(p for p in HERE.parents if (p/REL/"audit.py").is_file())
BASE = ROOT/REL
GE = ROOT/"results/desktop/avx512/q4-decode/four/gemv.py"
INVENTORY = ROOT/"results/desktop/kv-wide/pages/source.sha256"
STAFF = ROOT/"results/desktop/document-alignment/staff.csv"
SOURCE = BASE/"window/scores/questions.py"
STAFF_SHA = "b67edd9570c129e62f84cdf768481b226336f989af3480b6260e1a86e4b8552c"
QUESTIONS_SHA = "d9a17f25722c10ba75fcd38ab696466b8212209510e77bfbe277709bf9f497c8"


def helper(path,h):
    body = path.read_bytes()
    if sha256(body).hexdigest()!=h:
        raise ValueError("Changed helper "+path.name)
    mod = ModuleType("holds_"+path.stem)
    mod.__file__ = str(path)
    exec(compile(body,str(path),"exec"),mod.__dict__)
    return mod


g = helper(GE,"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b")
audit = helper(BASE/"audit.py","462b71d143a7e03df7e45f7608bbad4e374ffa1c74999e194fb62131bbd9e0ca")
q = helper(SOURCE,QUESTIONS_SHA)
encode,digest,need,same,table,ledger = g.encode,g.digest,g.need,g.same,g.table,g.ledger
BINARY,DRIVER = g.BINARY,"driver/holds.py"
MODELS = {"granite":"granite-moe","q3":"qwen3-0.6b"}
FILES = {"granite":("granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",821845024),
         "q3":("Qwen3-0.6B-Q8_0.gguf",639446688)}
CPUS,STEPS = [0,2,4],16
ARMS = {"one":1,"four":4}
ORDER = ("AB","BA","BA","AB")
SLOTS = dict(eight=[0,1,2,0,1,2,0,1],edges=[0,1,2,3,0,1,2])
EXTRA = ["--no-log-prefix","--no-log-timestamps"]
PROBES = dict(LLMCPU_TEST_IDS="1",LLMCPU_TEST_SLOT_LOGITS="1")
PREFIX = "llmcpu prefix blocks "
PAGES = "llmcpu KV pages "
METRICS = dict(first=(0,1),second=(0,2),last=(0,8),whole=(0,9),follow=(1,8))


def questions(case):
    need(q.SOURCE==STAFF and digest(STAFF.read_bytes())==STAFF_SHA,"Changed directory")
    docs = q.documents()
    need(len(docs)==8 and all(s.endswith("\nAnswer") for _,s in docs),"Changed questions")
    if case=="eight":
        return [dict(id=k,prompt=s.removesuffix("\nAnswer")) for k,s in docs]
    need(case=="edges","Unknown scenario")
    # Five distinct prefixes. Refresh A before E replaces B, then revisit B.
    rows = STAFF.read_text(encoding="utf-8").splitlines()
    out = []
    for branch,(who,_) in zip("ABCDAEB",docs):
        directory = "\n".join([rows[0],*(f"{branch} branch {line}" for line in rows[1:])])
        text = (f"Branch {branch}. Use this directory to answer with just a city.\n{directory}\n\n"
                f"What is the city for {branch} branch {who}?")
        out.append(dict(id=who,prompt=text))
    return out


def inputs(case):
    return b"".join(map(encode,questions(case)))


def identity(pins):
    entries = table(pins)
    driver,server = entries.pop(DRIVER),entries.pop(BINARY)
    names = INVENTORY.read_bytes()
    need(digest(names)=="8ef63846587afa735bd371b03ff6927726661603027fe9a1515a659d7286e371"
         and len(entries)==358 and set(entries)==set(table(names)),"Source inventory")
    need(driver==digest(Path(__file__).read_bytes()),"Different client observer")
    return dict(pins_sha256=digest(pins),server_sha256=server,driver_sha256=driver,
                source_sha256=digest(ledger(entries)))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            raw = (root/k).read_bytes()
            need(digest(raw)==h,"Changed file "+k)
            if k==BINARY:
                need(b"llmcpu_prefix_slots" in raw and b"llmcpu profile %lld weights=" not in raw,
                     "Expected a release server with prefix slots")
    return ids


def prepare(root,folder,server):
    parent,source,edits = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need({"scripts/local.py","scripts/batch_prompts.py","src/desktop/prefix_blocks.cmake"}<=edits.keys()
         and parent.keys()==source.keys() and parent|edits==source and all(parent[k]!=h for k,h in edits.items()),
         "Source changes")
    pins = ledger(source|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(key in MODELS and phase in ("check","avx2","time"),"Unknown setting")
    model = MODELS[key]
    filename,size = FILES[key]
    width,h = audit.MODELS[model]
    return dict(**identity(pins),key=key,model=model,filename=filename,model_bytes=size,model_sha256=h,
                avx2=phase=="avx2",threads=3,mask="0x15",cpus=CPUS,steps=STEPS,weights="mapped",width=width,
                context=2048,block=256,questions_sha256=QUESTIONS_SHA,staff_sha256=STAFF_SHA,
                stdin_sha256={k:digest(inputs(k)) for k in SLOTS})


def schedule(phase):
    if phase=="time":
        for i,order in enumerate(ORDER,1):
            for letter in order:
                yield i,"eight","one" if letter=="A" else "four"
    else:
        for case in SLOTS:
            for arm in ARMS:
                yield 0,case,arm


def command(m,arm):
    return ["scripts/batch_prompts.py",m["model"],"--threads","3","--mask","0x15","--ctx","2048",
            "--steps",str(STEPS),"--weights","mapped","--reuse-prefix","--slots",str(ARMS[arm])]


def contract(m,arm):
    n = ARMS[arm]
    flags = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT "
             f"--parallel {n} -c {n*2048} -t 3 -tb 3 --fit off --no-context-shift --reasoning off "
             f"--no-cache-prompt --ubatch-size 256 --batch-size {n*2048} --cont-batching --no-kv-unified "
             f"--threads-http {2*n} --slots --ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none "
             "--cpu-mask 0x15 --cpu-mask-batch 0x15 --load-mode mmap --no-repack --no-warmup").split()
    controls = g.contract(dict(pairs=1,avx2=m["avx2"]),"plain")["controls"]
    controls["LLMCPU_PREFIX_BLOCKS"] = "1"
    row = dict(n_ctx=2048,is_processing=False,speculative=False,llmcpu_prefix_block=256)
    if n==4:
        controls.update(LLMCPU_PREFIX_SLOTS="4",LLMCPU_KV_PAGES="1")
        row.update(llmcpu_prefix_slots=4)
    return dict(flags=flags,controls=controls,slots=[dict(id=i,**row) for i in range(n)],
                affinity=CPUS,probes=PROBES,extra=EXTRA)


def credit(a,b):
    return min(audit.lcp(a,b),len(a)-1,len(b)-1)//256*256 if a and b else 0


def assign(old,last,ids):
    hits = [credit(prev,ids) for prev in old]
    best = max(range(len(old)),key=lambda k:(hits[k],last[k]))
    if not hits[best] or hits[best] < (min(len(ids),len(old[best]))-1)//256*256:
        free = [i for i,p in enumerate(old) if len(p)<=256]
        if free:
            return min(free,key=last.__getitem__)
    return best if hits[best] else last.index(min(last))


def score_trace(row,width):
    first,slot = len(row["ids"]),row["slot"]
    trace = row["trace"]
    count = row["answer"]["generated_tokens"]
    need(type(trace) is list and len(trace)==3*count and all(type(s) is str for s in trace),"Trace length")
    tokens,scores = [],[]
    for i in range(count):
        pos,pp = first-1+i,int(i==0)
        start = row["cached"] if pp else pos
        n = first-start if pp else 1
        view,score,token = trace[3*i:3*i+3]
        need(view==f"llmcpu slots view 0 {n} {slot} {start} {pp} 1 {n*pp}","Graph ownership or width")
        match = re.fullmatch(f"llmcpu slots scores {slot} {pos} {pp} {width} ([a-f0-9]{{64}})",score)
        tok = re.fullmatch(r"llmcpu delivered ([0-9]+)",token)
        need(match and tok and int(tok[1])<width,"Score position or output ID")
        scores.append(match[1])
        tokens.append(int(tok[1]))
    return tokens,scores


def stdout(answers):
    return "".join(json.dumps(a,allow_nan=False)+"\n" for a in answers)


def inspect(e,m):
    need(set(e)=={"pair","case","arm","argv","rows","prefix","launch","stdout","markers","vmhwm_kib"},
         "Diagnostic fields")
    arm,case = e["arm"],e["case"]
    same(e["launch"],contract(m,arm),"Server configuration")
    events = e["markers"]
    audit.products(events,m)
    need(not any(s.startswith(("llmcpu profile","llmcpu grouped KV","llmcpu paired KV","llmcpu tiled attention",
             "llmcpu indexed ")) for s in events),"Unexpected operator")
    pages = [s for s in events if s.startswith(PAGES)]
    if arm=="four":
        # FP16 K and V, 2,048 positions in each of four independent streams.
        size = (896 if m["key"]=="q3" else 384)*1024**2
        same(pages,[f"{PAGES}cleared {size} bytes",f"{PAGES}mapped {size} bytes"],"KV mapping")
    else:
        need(not pages,"Unexpected mapping")
    peaks = e["vmhwm_kib"]
    need(type(peaks) is list and len(peaks)==len(SLOTS[case]) and all(type(x) is int and x>0 for x in peaks),
         "Server memory")
    prefixes,ordered,cached,slots,best = [],[],[],[],[]
    pool,last = [None]*ARMS[arm],[-1]*ARMS[arm]
    for i,(row,question) in enumerate(zip(e["rows"],questions(case),strict=True)):
        need(set(row)=={"index","ids","template","slot","cached","answer","trace"},"Request fields")
        ids,text = row["ids"],row["template"]
        need(type(row["index"]) is int and row["index"]==i and type(ids) is list and
             256<len(ids)<=2048-STEPS-2 and all(type(t) is int and 0<=t<m["width"] for t in ids),
             "Question order or prompt IDs")
        need(isinstance(text,str) and text.count(question["prompt"])==1 and text!=question["prompt"],
             "Unexpected chat template")
        slot = assign([prev["ids"] if prev else [] for prev in pool],last,ids)
        n,marker = audit.reuse(pool[slot],ids,"blocks")
        same([row["slot"],row["cached"]],[slot,n],"Wrong slot or cache hit")
        best.append(max((credit(r["ids"],ids) for r in ordered),default=0))
        if marker:
            prefixes.append(marker)
        a = row["answer"]
        reply = dict(id=question["id"],response=a["response"],stop=a["stop"],
                     prompt_tokens=len(ids),generated_tokens=a["generated_tokens"])
        same(a,reply,"Answer or work fields")
        count = a["generated_tokens"]
        need(type(a["response"]) is str and type(count) is int and 1<=count<=STEPS and
             a["stop"] in ("eos","limit","word") and (a["stop"]!="limit" or count==STEPS),"Stop condition")
        tokens,scores = score_trace(row,m["width"])
        pool[slot] = dict(ids=ids,tokens=tokens)
        last[slot] = i
        ordered.append(dict(ids=ids,template=text,tokens=tokens,scores=scores,answer=reply))
        cached.append(n)
        slots.append(slot)
    need(len({tuple(r["ids"]) for r in ordered})==len(ordered),"Repeated input")
    same(e["prefix"],prefixes,"Native prefix decisions")
    need(e["stdout"]==stdout(r["answer"] for r in ordered),"Console output")
    if arm=="four":
        same(slots,SLOTS[case],"Branch assignment")
        if case=="eight":
            need(cached[:3]==[0]*3 and cached[3:]==best[3:] and min(cached[3:])>0,"Missed a returning branch")
        else:
            need(cached[:4]==[0]*4 and cached[4]==best[4]>0 and cached[5:]==[0,0] and best[6]>0,
                 "Expected a refresh, eviction and cold return")
    return dict(slots=slots,cached=cached,total=sum(cached),peak_kib=max(peaks),best=best),ordered


def statistic(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(one=median(a)/1e6,four=median(b)/1e6,ratios=ratios,wins=sum(t>1 for t in ratios),
                paired=median(ratios),combined=sum(a)/sum(b),one_first=median(ratios[::3]),
                four_first=median(ratios[1:3]))


def gold(m,pins,proof,fallback):
    need(proof and fallback,"Timing requires both CPU checks")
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
        same([e[k] for k in ("pair","case","arm","argv")],[pair,case,arm,command(m,arm)],"Launch order")
        if timed:
            need(set(e)=={"pair","case","arm","argv","exit","clock_ns","send_ns","stdout","stderr"} and
                 type(e["exit"]) is int and e["exit"]==0 and e["stdout"]==expected and e["stderr"]=="",
                 "Different timed answer or exit")
            t,s = e["clock_ns"],e["send_ns"]
            need(type(t) is list and type(s) is list and len(t)==10 and len(s)==8 and
                 all(type(v) is int for v in t+s) and previous<t[0] and t[-2]<t[-1] and
                 all(t[i]<start<t[i+1] for i,start in enumerate(s)),"Overlapping online requests")
            previous = t[-1]
        else:
            stats,ordered = inspect(e,m)
            same(ordered,refs.setdefault(case,ordered),"Prompt, score or answer changed")
            results.setdefault(case,{})[arm] = stats
    if timed:
        times = {arm:[e["clock_ns"] for e in doc["launches"] if e["arm"]==arm] for arm in ARMS}
        return {k+"_ms":statistic(*([t[j]-t[i] for t in times[arm]] for arm in ARMS))
                for k,(i,j) in METRICS.items()}
    for case,data in results.items():
        answers = [v["answer"] for v in refs[case]]
        generated = sum(a["generated_tokens"] for a in answers)
        need(data["four"]["total"]>data["one"]["total"],"No additional reuse")
        data.update(prompt=sum(a["prompt_tokens"] for a in answers),generated=generated,
                    eos=sum(a["stop"]=="eos" for a in answers),fp32=m["width"]*generated,answers=answers)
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
            f"generated {sum(r['answer']['generated_tokens'] for r in rows)}, peak {max(e['vmhwm_kib'])} KiB")


def console(doc):
    return "".join(line(e)+"\n" for e in doc["launches"]).encode()+f"PASS {digest(encode(doc))}\n".encode()


def clean():
    return dict(LC_ALL="C.UTF-8",PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"),
                PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")


class DryStop(BaseException):
    pass


def diagnostic(root,batch,model,m,e,dry=False):
    local = batch.local
    spawn,http = sp.Popen,local.Client.json
    source = questions(e["case"])
    out,err = StringIO(),StringIO()
    expected = contract(m,e["arm"])
    env = clean()
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    launch,clients,templates,tokenized = {},[],[],[]
    rows,peaks = [],[]
    e.update(rows=rows,launch=launch,vmhwm_kib=peaks)

    def feed():
        for i,item in enumerate(source):
            need(i==len(rows)==out.getvalue().count("\n"),"Client read ahead")
            yield encode(item).decode()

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
        need(clients==[client],"Different client")
        if route=="/slots":
            need("slots" not in launch,"Repeated slot query")
            fields = expected["slots"][0]
            launch["slots"] = [{k:v for k,v in s.items() if k in fields or k.startswith(("llmcpu_prefix_",
                                  "llmcpu_slot_"))} for s in sorted(result,key=lambda r:r["id"])]
            same(launch,expected,"Wrong slot or pool")
        elif route=="/apply-template":
            question = source[len(templates)]
            same(payload,dict(messages=[dict(role="user",content=question["prompt"])],reasoning_effort="none"),
                 "Unexpected template request")
            templates.append(result["prompt"])
        elif route=="/tokenize":
            text = templates[len(tokenized)]
            same(payload,dict(content=text,add_special=True,parse_special=True),"Tokenizer options")
            tokenized.append(result["tokens"])
        elif route=="/completion":
            i = len(rows)
            ids,slot = tokenized[i],result["id_slot"]
            populated = any(r["slot"]==slot for r in rows)
            same(payload,dict(id_slot=slot,prompt=ids,n_predict=STEPS,seed=1,temperature=0,
                              cache_prompt=populated,ignore_eos=False),"Completion policy")
            count = result["tokens_predicted"]
            t = result["timings"]
            need(t["prompt_n"]+t["cache_n"]==len(ids) and t["predicted_n"]==count and not t.get("draft_n")
                 and sorted(os.sched_getaffinity(client.pid))==CPUS,"Work counts or thread placement")
            answer = dict(id=source[i]["id"],response=result["content"],stop=result["stop_type"],
                          prompt_tokens=len(ids),generated_tokens=count)
            status = Path(f"/proc/{client.pid}/status").read_text()
            peak = re.search(r"^VmHWM:\s+([0-9]+) kB$",status,re.M)
            need(peak,"Missing server high-water mark")
            peaks.append(int(peak[1]))
            rows.append(dict(index=i,slot=slot,ids=ids,template=templates[i],answer=answer,cached=t["cache_n"]))
        else:
            raise ValueError("Unexpected route "+route)
        return result

    with (chdir(root), patch.dict(os.environ,env,clear=True), patch.object(sys,"argv",e["argv"]),
          patch.object(sys,"stdin",feed()), redirect_stdout(out), redirect_stderr(err),
          patch.object(local.Client,"json",request), patch.object(sp,"Popen",start)):
        try:
            batch.main()
        except DryStop:
            need(dry,"Unexpected intercepted launch")
            return
        except SystemExit as exc:
            raise RuntimeError("Batch command failed. "+err.getvalue()[-300:]) from exc
    need(not dry and not err.getvalue() and len(clients)==1 and
         len(templates)==len(tokenized)==len(rows)==len(source),"Incomplete diagnostic")
    lines = clients[0].evidence
    need(not any("using device CUDA" in s or s.startswith("offloaded ") for s in lines),"GPU use")
    tags = (*g.TAGS,PREFIX)
    events = sorted({s for s in lines if s.startswith("llmcpu ") and not s.startswith(tags)})
    evidence = iter(s for s in lines if s.startswith(tags))
    e.update(markers=events,stdout=out.getvalue(),prefix=[])
    seen = set()
    for row in rows:
        if row["slot"] in seen:
            e["prefix"].append(next(evidence,""))
        seen.add(row["slot"])
        row["trace"] = [next(evidence,"") for _ in range(3*row["answer"]["generated_tokens"])]
    need(next(evidence,None) is None,"Trailing score trace")


def timed(root,e):
    argv = [sys.executable,"-B",*e["argv"]]
    env = clean()
    prompts = [encode(item) for item in questions(e["case"])]
    clocks,sent,answers = [],[],[]
    with TemporaryFile() as log:
        clocks.append(monotonic_ns())
        child = sp.Popen(argv,cwd=root,stdin=sp.PIPE,stdout=sp.PIPE,stderr=log,env=env,bufsize=0,
                         start_new_session=True)
        try:
            for data in prompts:
                sent.append(monotonic_ns())
                need(child.stdin.write(data)==len(data),"Incomplete line sent")
                answer = bytearray()
                while not answer.endswith(b"\n"):
                    need(select.select([child.stdout],[],[],420)[0],"Timed out waiting for a reply with stdin open")
                    chunk = os.read(child.stdout.fileno(),65536)
                    need(chunk,"Server stopped before replying")
                    answer.extend(chunk)
                clocks.append(monotonic_ns())
                need(answer.count(b"\n")==1,"Multiple replies to one request")
                answers.append(bytes(answer))
            child.stdin.close()
            child.wait(timeout=120)
            extra = child.stdout.read()
            clocks.append(monotonic_ns())
        finally:
            child.stdin.close()
            child.stdout.close()
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()
        log.seek(0)
        e.update(clock_ns=clocks,send_ns=sent,stdout=b"".join(answers).decode(),stderr=log.read().decode(),
                 exit=child.returncode)
    need(child.returncode==0 and not extra and not e["stderr"] and len(clocks)==10,"Incomplete command")


def launcher(root):
    local = g.operators(root)
    import batch_prompts as bp
    need(bp.local is local and Path(bp.__file__).resolve()==root/"scripts/batch_prompts.py","Wrong client")
    return bp


def resolve(batch,root,m):
    model = batch.local.resolve_model(m["model"])
    need(model==(root/"models"/m["model"]/m["filename"]).resolve() and model.name==m["filename"]
         and model.stat().st_size==m["model_bytes"],"Model path or size")
    return model


def preflight(root,pins):
    batch = launcher(root)
    for key in MODELS:
        for phase in ("check","avx2"):
            m = config(key,pins,phase)
            model = resolve(batch,root,m)
            for arm in ARMS:
                diagnostic(root,batch,model,m,dict(arm=arm,case="eight",argv=command(m,arm)),dry=True)


def live(root,pins,doc,proof,fallback):
    snapshot(root,pins)
    phase,m = doc["phase"],doc["config"]
    if phase=="time":
        reference = gold(m,pins,proof,fallback)
        doc["proofs"] = dict(check=digest(proof),avx2=digest(fallback))
    batch = launcher(root)
    model = resolve(batch,root,m)
    paths = [model,Path(__file__),GE,INVENTORY,STAFF,SOURCE,BASE/"audit.py",*(root/k for k in table(pins) if k!=DRIVER)]

    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    initial = state()
    refs = {}
    with model.open("rb") as gguf:
        fcntl.flock(gguf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(gguf.fileno()),model.stat()) and
             file_digest(gguf,"sha256").hexdigest()==m["model_sha256"],"Wrong model")
        for pair,case,arm in schedule(phase):
            e = dict(pair=pair,case=case,arm=arm,argv=command(m,arm))
            doc["launches"].append(e)
            need(initial==state(),"Changed inputs before launch")
            if pair:
                timed(root,e)
                need(e["stdout"]==reference,"Different command output")
            else:
                diagnostic(root,batch,model,m,e)
                _,ordered = inspect(e,m)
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
            cli.add_argument("--edges",action="store_true")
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
        sys.stdout.buffer.write(inputs("edges" if a.edges else "eight"))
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
