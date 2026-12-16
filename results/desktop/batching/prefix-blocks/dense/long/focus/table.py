"""Compare complete directory prompts with exact-key CSV selection through the ordinary CPU client."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import lru_cache
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import selectors
import signal
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryDirectory, TemporaryFile
from time import perf_counter_ns
from types import ModuleType

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/prefix-blocks/dense/long")
LONG = next(p/REL for p in HERE.parents if (p/REL/"chat/chat.py").is_file())
CHAT = LONG/"chat"
OLD = (CHAT/"chat.py").read_bytes()
if sha256(OLD).hexdigest()!="128299aae998010171c3f3d509388cab2bb6e195f5192d94f990d2b2f62e77c9":
    raise ValueError("Different chat verifier")
chat = ModuleType("long_chat")
chat.__file__ = str(CHAT/"chat.py")
exec(compile(OLD, chat.__file__, "exec"), chat.__dict__)
need, encode, digest, ledger, table = chat.need, chat.encode, chat.digest, chat.p.ledger, chat.p.table
BINARY, DRIVER = chat.base.SERVER, "driver/table.py"
CPUS, MODELS = chat.base.CPUS, chat.p.MODELS
BASE = (LONG/"launch.sha256").read_bytes()
SERVER = chat.identity(BASE)
PARENT = {k:h for k,h in table(BASE).items() if not k.startswith(("driver/","build/"))}
FILTER = "scripts/table_prompts.py"
NEW = {FILTER,"tests/test_table_prompts.py"}
INSTRUCTION = "Use this staff directory. Match both the name and the branch. Answer with just the requested field."
HEADER = "Name;City;Team;Desk"
CHECKS = {"q2":"ade1535dc6780fe09e546d2b92a6a57c817100ced8cd5d79b126f7e113e9cb6e",
          "q3":"5bb37c860971d25fa516a72d8a311014f335fb2d67aa1a851f47441d9163d48d"}
ARMS = ("full","focus","extra")
PAIRS = [("full","focus"),("focus","full"),("focus","full"),("full","focus")]
TIMEOUT = 480


def identity(pins):
    files = table(pins)
    need(ledger(files)==pins and all(re.fullmatch("[0-9a-f]{64}",h) for h in files.values()), "Manifest syntax")
    need(files.keys()==set(PARENT)|NEW|{BINARY,DRIVER} and len(PARENT)==352, "Two new files required")
    server, driver = files.pop(BINARY), files.pop(DRIVER)
    need(server==SERVER and driver==digest(Path(__file__).read_bytes()) and PARENT.items()<=files.items(),
         "Expected the long-context server, launcher and current driver")
    return dict(server_sha256=server, driver_sha256=driver, source_sha256=digest(ledger(files)), pins_sha256=digest(pins))


def snapshot(src,pins):
    info = identity(pins)
    need(not (src/"build/desktop/bin/llama-server").exists() and os.access(src/BINARY,os.X_OK),"CPU server choice")
    for path,h in table(pins).items():
        if path!=DRIVER:
            need(chat.base.sha(src/path)==h, "Changed source or binary "+path)
    return info


def prepare(src,folder,server):
    code = (folder/"source.sha256").read_bytes()
    pins = ledger(table(code)|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    need(snapshot(src,pins)["source_sha256"]==digest(code), "Invalid source manifest")
    return pins


@lru_cache(None)
def reference(key):
    data = gzip.decompress((CHAT/"raw"/f"chat136-{key}-check.json.gz").read_bytes())
    need(digest(data)==CHECKS[key], "Wrong full-directory reference")
    doc = chat.validate(data,BASE)
    need(doc["summary"]["alias"]==MODELS[key] and doc["summary"]["natural"],"Earlier chat identity")
    return doc


@lru_cache(None)
def dataset():
    original = chat.questions(BASE)
    first = original[0][1].split("\n\n")[0]
    instruction, directory = first.split("\n",1)
    lines = directory.splitlines()
    need(instruction==INSTRUCTION and len(lines)==145 and lines[0]==HEADER, "Six-branch CSV")
    questions = []
    for k,text in original:
        prefix,question = text.split("\n\n")
        need(prefix==first,"Different directories")
        questions.append(dict(id=k,prompt=question))
    # Two other people per branch, all twelve names distinct. Rotate fields
    # so every column is tested four times. This set is never timed.
    additional = []
    for i in range(12):
        row = lines[1+(i//2)*24+(3+7*i)%24]
        person = row.split(";")[0]
        field = ("city","team","desk")[i%3]
        additional.append(dict(id=i+1,prompt=f"What is the {field} for {person}?"))
    return (directory+"\n").encode(),chat.base.encode(questions).encode(),chat.base.encode(additional).encode()


def inputs(arm):
    need(arm in ARMS,"Unknown arm")
    csv, primary, extra = dataset()
    return csv,extra if arm=="extra" else primary


@lru_cache(None)
def expected(arm):
    # Independent of table_prompts. Reconstruct the complete, unmodified
    # source row from a known exact lookup. The program never sees labels.
    data,questions = inputs(arm)
    lines = data.decode().splitlines()
    records = [s.split(";") for s in lines[1:]]
    payload,values = [],[]
    for raw in questions.splitlines():
        request = json.loads(raw)
        query = request["prompt"]
        field,person = re.fullmatch(r"What is the (city|team|desk) for (.+)\?",query).groups()
        row, = [r for r in records if r[0]==person]
        values.append(row[lines[0].split(";").index(field.title())])
        chosen = data.decode().rstrip("\n") if arm=="full" else HEADER+"\n"+";".join(row)
        payload.append(dict(id=request["id"],prompt=INSTRUCTION+"\n"+chosen+"\n\n"+query))
    if arm!="extra":
        need(tuple(values)==chat.ANSWERS,"Original answers changed")
    return chat.base.encode(payload).encode(),values


def materialize(folder):
    folder.mkdir()
    for name,data in zip(("staff.csv","questions.jsonl","extra.jsonl"),dataset(),strict=True):
        (folder/name).write_bytes(data)


def filter_command(arm):
    path = "extra.jsonl" if arm=="extra" else "questions.jsonl"
    return [FILTER,"staff.csv",path,"--delimiter",";","--instruction",INSTRUCTION]+(
        ["--all-rows"] if arm=="full" else ["--key","Name"])


def command(key):
    return chat.command(MODELS[key],"reuse")


def config(key,pins):
    model = MODELS[key]
    filename,size,h = chat.MODELS[model]
    old = reference(key)
    need(expected("full")[0]==old["stdin"].encode(), "Unexpected full input bytes")
    return dict(**identity(pins),key=key,model=model,filename=filename,model_bytes=size,model_sha256=h,
                cpus=CPUS,context=4096,threads=3,mask="0x15",weights="mapped",steps=16,
                inputs_sha256=list(map(digest,dataset())),reference_sha256=CHECKS[key])


def schedule(phase):
    if phase=="check":
        return [(0,k) for k in ARMS]
    need(phase=="time","Unknown phase")
    return [(n,arm) for n,pair in enumerate(PAIRS,1) for arm in pair]


def status(key,arm,largest):
    if key=="q2" or arm=="full":
        return [chat.status(MODELS[key],"reuse")]
    # Short prompts cannot use the >2048-key paired decoder. The prompt
    # path can still see a partial final tile when the input reaches 64.
    def lines(prompt):
        fallback = chat.p.q.t.status(dict(model=MODELS[key],context=2048,avx2=True),"tuned")
        return (MODELS[key]+" "+prompt+"\n" if prompt else fallback[0]+"\n")+fallback[1]+"\n"
    if largest<64:
        return [lines(None)]
    return [lines("Prompt attention used AVX-512, key transpose"+mask+".") for mask in ("",", uniform masks")]


def grade(key,arm,stdout,stderr):
    raw,values = expected(arm)
    q = [json.loads(line) for line in raw.splitlines()]
    answers = [json.loads(line) for line in stdout.splitlines()]
    need(len(answers)==len(q) and stdout==chat.base.encode(answers),"Unexpected JSON Lines")
    if arm=="full":
        need(stdout==reference(key)["runs"][1]["stdout"],"Full-directory reply changed")
    for question,row in zip(q,answers,strict=True):
        need(list(row)==["id","response","stop","prompt_tokens","generated_tokens"] and
             encode(row["id"])==encode(question["id"]) and isinstance(row["response"],str) and
             type(row["generated_tokens"]) is int and 1<=row["generated_tokens"]<=16 and
             row["stop"] in ("eos","word","limit") and (row["stop"]!="limit" or row["generated_tokens"]==16) and
             type(row["prompt_tokens"]) is int and
             (2048<row["prompt_tokens"]<=4078 if arm=="full" else 0<row["prompt_tokens"]<256),
             "Reply identity or token counts")
    sizes = [x["prompt_tokens"] for x in answers]
    need(stderr in status(key,arm,max(sizes)),"Unexpected launcher diagnostics "+stderr[:400])
    words = [x["response"] for x in answers]
    return dict(prompts=sum(sizes),generated=sum(x["generated_tokens"] for x in answers),
                exact=sum(v.strip()==w for v,w in zip(words,values,strict=True)),
                eos=sum(x["stop"]=="eos" for x in answers),expected=values,answers=words)


def compare(values):
    a,b = values["full"],values["focus"]
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(full=median(a)/1e9,focus=median(b)/1e9,paired=median(ratios),wins=sum(r>1 for r in ratios),
                overall=sum(a)/sum(b),ratios=ratios,full_first=median([ratios[0],ratios[3]]),
                focus_first=median(ratios[1:3]))


def analyze(key,phase,launches,baseline):
    stats = {}
    clocks = {k:dict(full=[],focus=[]) for k in ("first","last","finish")}
    for row,(pair,arm) in zip(launches,schedule(phase),strict=True):
        need(set(row)=={"pair","arm","filter","command","stdin","stdout","stderr","exit","line_ns","finish_ns"},
             "Launch fields")
        need(type(row["pair"]) is int and (row["pair"],row["arm"])==(pair,arm) and
             row["filter"]==filter_command(arm) and row["command"]==command(key) and
             row["stdin"]==digest(expected(arm)[0]) and type(row["exit"]) is int and row["exit"]==0,
             "Wrong launch, preprocessor or input")
        stats[arm] = grade(key,arm,row["stdout"],row["stderr"])
        times,end = row["line_ns"],row["finish_ns"]
        need(len(times)==len(stats[arm]["answers"]) and all(type(t) is int and t>0 for t in [*times,end])
             and times==sorted(times) and times[-1]<=end,"Inconsistent line clocks")
        if baseline is not None:
            ref = baseline["launches"][ARMS.index(arm)]
            need((row["stdout"],row["stderr"])==(ref["stdout"],ref["stderr"]),"Timed reply or dispatch changed")
            for k,t in zip(clocks,(times[0],times[-1],end),strict=True):
                clocks[k][arm].append(t)
    return stats if phase=="check" else {k:compare(pairs) for k,pairs in clocks.items()}


def header(key,phase,pins,proof):
    need((phase=="time")==bool(proof),"Wrong proof requirement")
    cfg = config(key,pins)
    baseline = validate(proof,pins) if proof else None
    if proof:
        need(baseline["phase"]=="check" and baseline["config"]==cfg,"Wrong comparison proof")
    return dict(config=cfg,phase=phase,proof=digest(proof) if proof else None,launches=[]),baseline


def validate(raw,pins,proof=None):
    doc = json.loads(raw)
    key,phase = doc["config"]["key"],doc["phase"]
    fresh,baseline = header(key,phase,pins,proof)
    fresh["launches"] = doc["launches"]
    fresh["summary"] = analyze(key,phase,fresh["launches"],baseline)
    need(encode(fresh)==raw,"Modified report, launch or summary")
    return doc


def console(doc):
    key,phase,s = doc["config"]["key"],doc["phase"],doc["summary"]
    if phase=="check":
        lines = [f"{k} {v['prompts']} prompt IDs, {v['generated']} generated, {v['exact']}/{len(v['expected'])} exact, "
                 f"{v['eos']} EOS" for k,v in s.items()]
    else:
        lines = [f"{k} {v['full']:.6f} s vs {v['focus']:.6f} s, paired {v['paired']:.4f}x, {v['wins']}/4 wins"
                 for k,v in s.items()]
    return ("\n".join(sorted(lines)+[f"PASS focus143-{key}-{phase} "+digest(encode(doc)),""])).encode()


def environment():
    return dict(PATH=os.environ["PATH"], LC_ALL="C.UTF-8", TMPDIR=os.environ.get("TMPDIR","/tmp"),
                OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")


def preprocess(src,folder,arm):
    args = filter_command(arm)
    proc = sp.run([sys.executable,"-B",src/args[0],*args[1:]],cwd=folder,env=environment(),
                  capture_output=True,timeout=30)
    need(proc.returncode==0 and not proc.stderr,"Table command failed "+proc.stderr.decode(errors="replace")[:400])
    return proc.stdout


def launch(src,folder,key,pair,arm,entry):
    # Write the full byte stream on a separate thread. A blocking write
    # could otherwise hide the first answer if the kernel pipe fills.
    entry.update(pair=pair,arm=arm,filter=filter_command(arm),command=command(key),line_ns=[])
    chunks = []
    with TemporaryFile() as errors, selectors.DefaultSelector() as selector, ThreadPoolExecutor(max_workers=1) as pool:
        start = perf_counter_ns()
        payload = preprocess(src,folder,arm)
        proc = sp.Popen([sys.executable,"-B",*entry["command"]],cwd=src,env=environment(),
                        stdin=sp.PIPE,stdout=sp.PIPE,stderr=errors,start_new_session=True)
        def feed():
            with proc.stdin:
                proc.stdin.write(payload)
        try:
            writer = pool.submit(feed)
            selector.register(proc.stdout,selectors.EVENT_READ)
            while True:
                left = TIMEOUT-(perf_counter_ns()-start)/1e9
                need(left>0 and selector.select(left),"Timed out waiting for replies")
                data = os.read(proc.stdout.fileno(),65536)
                elapsed = perf_counter_ns()-start
                if not data:
                    break
                chunks.append(data)
                entry["line_ns"].extend([elapsed]*data.count(b"\n"))
            entry["exit"] = proc.wait(timeout=TIMEOUT-(perf_counter_ns()-start)/1e9)
            entry["finish_ns"] = perf_counter_ns()-start
            writer.result()
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            proc.stdout.close()
            errors.seek(0)
            entry.update(stdin=digest(payload),stdout=b"".join(chunks).decode(),stderr=errors.read().decode())
    need(payload==expected(arm)[0],"Different preprocessed input")
    need(entry["exit"]==0,"Batch command failed "+entry["stderr"][:400])


def preflight(src,pins):
    snapshot(src,pins)
    for key in MODELS:
        config(key,pins)
        grade(key,"full",reference(key)["runs"][1]["stdout"],chat.status(MODELS[key],"reuse"))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"inputs"
        materialize(folder)
        for arm in ARMS:
            need(preprocess(src,folder,arm)==expected(arm)[0],"Table command changed input "+arm)


def collect(src,key,phase,pins,out,proof):
    doc,baseline = header(key,phase,pins,proof)
    rejected = out.with_suffix(".rejected.json")
    need(out.parent.is_dir() and not any(os.path.lexists(f) for f in (out,rejected)),"Fresh output path required")
    cfg = doc["config"]
    model = chat.base.model_path(src,cfg["model"])
    state = model.stat()
    def check():
        current = model.stat()
        need(sorted(os.sched_getaffinity(0))==CPUS and chat.base.model_path(src,cfg["model"])==model and
             all(getattr(current,k)==getattr(state,k) for k in ("st_dev","st_ino","st_size","st_mtime_ns","st_ctime_ns")),
             "Changed model or affinity")
        snapshot(src,pins)
    try:
        with model.open("rb") as f, TemporaryDirectory() as tmp:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            need(file_digest(f,"sha256").hexdigest()==cfg["model_sha256"],"Different model file")
            folder = Path(tmp)/"inputs"
            materialize(folder)
            for pair,arm in schedule(phase):
                check()
                row = {}
                doc["launches"].append(row)
                launch(src,folder,key,pair,arm,row)
                check()
                grade(key,arm,row["stdout"],row["stderr"])
        doc["summary"] = analyze(key,phase,doc["launches"],baseline)
        body = encode(doc)
        validate(body,pins,proof)
    except BaseException:
        chat.p.q.publish(rejected,encode(doc))
        raise
    chat.p.q.publish(out,body)
    return body


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("example").add_argument("--dest",type=Path,required=True)
    for action in ("prepare","preflight","check","time","audit"):
        p = sub.add_parser(action)
        p.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            p.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            p.add_argument("--server-sha",required=True)
            continue
        p.add_argument("--out",type=Path,required=True)
        if action!="audit":
            p.add_argument("--model",choices=[*MODELS,*MODELS.values()],required=True)
        if action in ("time","audit"):
            p.add_argument("--proof",type=Path,required=action=="time")
    a = cli.parse_args()
    if a.action=="example":
        materialize(a.dest)
        return
    if a.action!="audit":
        src = a.source.resolve(strict=True)
    if a.action in ("prepare","preflight"):
        pins = prepare(src,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            chat.p.q.publish(a.pins,pins)
        else:
            need(pins==a.pins.read_bytes(),"Different manifest")
            preflight(src,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof = a.proof.read_bytes() if getattr(a,"proof",None) else None
    if a.action=="audit":
        raw = a.out.read_bytes()
    else:
        key = next(k for k,model in MODELS.items() if a.model in (k,model))
        raw = collect(src,key,a.action,pins,a.out,proof)
    sys.stdout.buffer.write(console(validate(raw,pins,proof)))


if __name__=="__main__":
    main()
