"""Observe ordinary 4,096-position Qwen chat commands on the six-branch directory."""
from argparse import ArgumentParser
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/prefix-blocks/dense")
BASE = next(r/REL for r in HERE.parents if (r/REL/"long/launch.sha256").is_file())
PARENT = BASE/"long"
CHAT = BASE/"combined/chat"
MANIFEST = "6e6413a5a519509ca2fecac70c3478acc8bc00150a0113a8f9328dbf5709e546"
OBSERVER = "cbe45f6d1850e26a3437f8c51f4b5b60e22f4bd4b91ef5d3805a5fcd8da6933d"
ARMS = ("recompute","reuse")
ANSWERS = ("Paris","R201","Kite")


def load(path, pin):
    body = path.read_bytes()
    if sha256(body).hexdigest()!=pin:
        raise ValueError("Different helper "+path.name)
    module = ModuleType("long_chat_"+path.stem)
    module.__file__ = str(path)
    exec(compile(body,str(path),"exec"),module.__dict__)
    return module


def observe():
    # The original observer records JSON bodies, never headers. Also read the
    # launcher's final attention markers, after the server has exited.
    observer = load(CHAT/"observe.py",OBSERVER)
    original = observer.observe

    def record(doc):
        event = original(doc)
        def profile(frame,kind,value):
            event(frame,kind,value)
            if (kind=="return" and value is None and frame.f_code.co_qualname=="running" and
                    Path(frame.f_code.co_filename).name=="local.py"):
                lines = frame.f_locals["client"].evidence
                if "attention" in doc or any("using device CUDA" in s for s in lines):
                    raise ValueError("Repeated server or CUDA")
                doc["attention"] = sorted(s for s in lines if s.startswith(
                    ("llmcpu tiled attention","llmcpu paired KV","llmcpu grouped KV")))
        return profile

    observer.observe = record
    del sys.argv[1]
    observer.main()


if __name__=="__main__" and sys.argv[1:2]==["observe"]:
    observe()
    raise SystemExit(0)


p = load(PARENT/"longdense.py","e654203ea7e5d4cee05180aad84af88d0334cb44e9be32368f3c12bb12798626")
base = load(CHAT/"check.py","844e3974f3bb911905a6a09ea18211fa24894a9f17c87c353a2b0162becc9848")
need,encode,digest,MODELS = p.need,p.encode,p.digest,base.MODELS


def identity(pins):
    need(digest(pins)==MANIFEST and pins==(PARENT/"launch.sha256").read_bytes(),"Changed build manifest")
    need(base.sha(CHAT/"observe.py")==OBSERVER,"Changed observer")
    return p.identity(pins)[base.SERVER]


def questions(pins):
    # Preserve the same directory and remove just the raw completion cue.
    protocol,_ = p.adapter(pins)
    docs = protocol.documents(p.CTX)
    need(tuple(protocol.BRANCHES)==("East","West","North","South","Lake","Hill"),"Directory branches")
    items = []
    for (person,prompt),key,want in zip(docs,protocol.QUESTIONS,ANSWERS,strict=True):
        name,b,field = key
        who = name+" "+protocol.BRANCHES[b]
        before,after = prompt.split("\n\n")
        need(person==name and after==f"What is the {field} for {who}?\nAnswer","Directory question")
        rows = [line.split(";") for line in before.splitlines()[1:]]
        row, = [r for r in rows[1:] if r[0]==who]
        need(len(rows)==145 and row[rows[0].index(field.title())]==want,"Expected field")
        items.append((person,prompt.removesuffix("\nAnswer")))
    return items


def tuned(alias,arm):
    return alias==p.MODELS["q3"] and arm=="reuse"


def command(alias,arm):
    need(alias in MODELS and arm in ARMS,"Command arm")
    cmd = base.command(alias,arm)
    cmd[cmd.index("--ctx")+1] = str(p.CTX)
    if tuned(alias,arm):
        cmd.append("--tuned-ops")
    return cmd


def status(alias,arm):
    if not tuned(alias,arm):
        return ""
    return "".join(s+"\n" for s in p.status(dict(model=alias,avx2=False,context=p.CTX),"tuned"))


def audit_run(run,alias,arm,items):
    need(run["exit"]==0 and run["stderr"]==status(alias,arm),"Command failure or dispatch report")
    obs = run["observer"]
    need(obs["argv"]==command(alias,arm) and obs["server_exit"] in ([0],[-15]),"Command or server exit")
    expected = sorted(p.FEATURES.values()) if tuned(alias,arm) else []
    need(obs["attention"]==expected,"Attention dispatch")
    slot, = obs["slots"]
    need(slot["alias"]==alias and slot["model"]==MODELS[alias][0] and slot["id"]==0 and slot["total"]==1
         and slot["context"]==p.CTX and slot["width"]==slot["ubatch"]==256 and slot["weights"]=="mapped",
         "Slot policy")
    need(slot["client_cpus"]==base.CPUS and slot["server_cpus"] and set(slot["server_cpus"])<=set(base.CPUS)
         and slot["batch"]["mask"]=="0x15" and slot["batch"]["threads"]==3,"Worker settings")
    http = obs["http"]
    need(len(http)==9 and len(items)==3,"Expected three chat requests")
    matched,rows,cached = [],[],[]
    last = []
    for i,(key,prompt) in enumerate(items):
        template,tokenize,complete = http[3*i:3*i+3]
        chat = dict(messages=[dict(role="user",content=prompt)],reasoning_effort="none")
        text = base.exchange(template,"/apply-template",chat)["prompt"]
        need(prompt in text and text!=prompt,"Chat template")
        ids = base.exchange(tokenize,"/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
        need(base.valid(ids) and 2048<len(ids)<=p.CTX-base.STEPS-2,"Unexpected directory length")
        reuse = arm=="reuse" and i>0
        payload = dict(id_slot=0,prompt=ids,n_predict=base.STEPS,seed=1,temperature=0,
                       cache_prompt=reuse,ignore_eos=False)
        reply = base.exchange(complete,"/completion",payload)
        t,g = reply["timings"],reply["generation_settings"]
        n,stop = reply["tokens_predicted"],reply["stop_type"]
        need(reply["id_slot"]==reply["index"]==0 and reply["stop"] is True and reply["truncated"] is False
             and type(n) is int and 1<=n<=base.STEPS and n==t["predicted_n"] and stop in ("eos","word","limit")
             and (stop!="limit" or n==base.STEPS) and not t.get("draft_n",0) and g["temperature"]==0
             and g["n_predict"]==base.STEPS and g["ignore_eos"] is False and g["backend_sampling"] is False,
             "Completion policy")
        credit = base.credit(last,ids) if reuse else 0
        need((not reuse or credit>=2048) and type(t["cache_n"]) is int and t["cache_n"]==credit and
             type(t["prompt_n"]) is int and t["prompt_n"]==len(ids)-credit,"Cache credit")
        cached.append(credit)
        last = ids
        tokens = reply.get("tokens",[])
        need(base.valid(tokens) and (not tokens or len(tokens)==n),"Generation IDs")
        need(type(reply["content"]) is str and reply["content"].strip(),"Empty answer")
        row = dict(id=key,response=reply["content"],stop=stop,prompt_tokens=len(ids),generated_tokens=n)
        rows.append(row)
        matched.append(dict(chat=text,ids=ids,tokens=tokens,answer=row))
    need(run["stdout"]==base.encode(rows),"Output order or fields")
    need(len({tuple(r["ids"]) for r in matched})==3,"Duplicate questions")
    return matched,cached,slot["batch"]


def document(alias,pins):
    return dict(inputs=base.identity(alias,pins,identity(pins)),driver=base.sha(Path(__file__)),
                stdin=base.encode(dict(id=k,prompt=v) for k,v in questions(pins)),runs=[])


def analyze(doc,pins):
    model = doc["inputs"]["alias"]
    template = document(model,pins)
    need(set(doc)==set(template)|{"summary"} and all(doc[k]==v for k,v in template.items() if k!="runs"),
         "Changed deployment or input")
    runs = doc["runs"]
    items = questions(pins)
    need(isinstance(runs,list) and len(runs)==len(ARMS),"Two fresh commands required")
    (a,x,batch),(b,y,second) = [audit_run(run,model,arm,items) for arm,run in zip(ARMS,runs,strict=True)]
    need(a==b and batch==second and runs[0]["stdout"]==runs[1]["stdout"],
         "Different prompts, replies, stop reasons or workers")
    text = [row["answer"]["response"] for row in a]
    stop = [row["answer"]["stop"] for row in a]
    correct = [value.strip()==want for value,want in zip(text,ANSWERS,strict=True)]
    return dict(alias=model,prompt=[len(r["ids"]) for r in a],generated=[r["answer"]["generated_tokens"] for r in a],
                stop=stop,text=text,expected=correct,cached=dict(recompute=x,reuse=y),
                attention=runs[1]["observer"]["attention"],stdout=digest(runs[0]["stdout"].encode()),
                natural=stop==["eos"]*3)


def validate(raw,pins):
    doc = json.loads(raw)
    need(raw==encode(doc),"Noncanonical chat report")
    need(encode(doc["summary"])==encode(analyze(doc,pins)),"Changed chat summary")
    return doc


def console(doc):
    s = doc["summary"]
    return (f"{s['alias']} {sum(s['prompt'])} prompt IDs, {sum(s['cached']['reuse'])} reused\n"
            f"{sum(s['expected'])}/3 exact fields, {s['stop'].count('eos')}/3 EOS, identical stdout\n"
            f"PASS parity {digest(encode(doc))}\n").encode()


def preflight(src,pins):
    server = identity(pins)
    need(p.snapshot(src)==pins and os.access(src/base.SERVER,os.X_OK),"Source or executable differs")
    for alias in MODELS:
        document(alias,pins)
    return server


def live(src,alias,pins,path):
    server = preflight(src,pins)
    rejected = path.with_suffix(".rejected.json")
    need(path!=rejected and path.parent.is_dir() and not any(os.path.lexists(k) for k in (path,rejected)),
         "Need fresh output paths")
    doc = document(alias,pins)
    try:
        model = base.model_path(src,alias)
        original = model.stat()

        def check():
            st = model.stat()
            need(sorted(os.sched_getaffinity(0))==base.CPUS and base.model_path(src,alias)==model and
                 (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)==
                 (original.st_dev,original.st_ino,original.st_size,original.st_mtime_ns,original.st_ctime_ns),
                 "Changed model or CPU placement")
            need(p.snapshot(src)==pins and base.identity(alias,pins,server)==doc["inputs"]
                 and base.sha(Path(__file__))==doc["driver"],"Changed launch inputs")

        with model.open("rb") as f:
            fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
            need(file_digest(f,"sha256").hexdigest()==MODELS[alias][2],"Different GGUF")
            for arm in ARMS:
                check()
                with TemporaryDirectory() as tmp:
                    trace = Path(tmp)/"trace.json"
                    args = [sys.executable,"-BS","-X","utf8",str(Path(__file__).resolve()),"observe",
                            str(trace),*command(alias,arm)[1:]]
                    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1")
                    proc = sp.run(args,cwd=src,input=doc["stdin"].encode(),capture_output=True,env=env)
                    need(proc.returncode==0,"Batch client failed "+proc.stderr.decode(errors="replace")[-1500:])
                    record = dict(stdout=proc.stdout.decode(),stderr=proc.stderr.decode(),exit=proc.returncode,
                                  observer=json.loads(trace.read_bytes()))
                    doc["runs"].append(record)
                    audit_run(record,alias,arm,questions(pins))
                check()
        doc["summary"] = None
        doc["summary"] = analyze(doc,pins)
        raw = encode(doc)
        validate(raw,pins)
    except BaseException:
        p.q.publish(rejected,encode(doc))
        raise
    p.q.publish(path,raw)
    return doc


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","audit","preflight"))
    cli.add_argument("--pins",required=True,type=Path)
    cli.add_argument("--model",choices=tuple(MODELS))
    cli.add_argument("--source",type=Path)
    cli.add_argument("--out",type=Path)
    args = cli.parse_args()
    pins = args.pins.read_bytes()
    if args.action=="preflight":
        need(args.source and not args.model and not args.out,"Supply source and pins")
        print("PASS long chat inputs",preflight(args.source.resolve(strict=True),pins))
        return
    need(args.out,"Supply --out")
    if args.action=="audit":
        need(not args.source and not args.model,"Only pins and report")
        doc = validate(args.out.read_bytes(),pins)
    else:
        need(args.source and args.model,"Need source and model")
        doc = live(args.source.resolve(strict=True),args.model,pins,args.out)
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
