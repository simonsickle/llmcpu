"""Exercise two unmodified Qwen chat commands against the same trimmed directory."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from types import ModuleType
import sys

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/batching/prefix-blocks/dense/partial")
PARENT = next(r/PATH for r in HERE.parents if (r/PATH/"launch.sha256").is_file())
CHAT = PARENT.parent/"combined/chat"
ARMS = ("blocks","partial")
ANSWERS = ("Paris","Vancouver","4","Paris")


def pinned(path,h):
    body = path.read_bytes()
    if sha256(body).hexdigest()!=h:
        raise ValueError("Different input "+path.name)
    return body


def load(path,h):
    module = ModuleType("partial_chat_"+path.stem)
    module.__file__ = str(path)
    exec(compile(pinned(path,h),str(path),"exec"),module.__dict__)
    return module


def original():
    return load(CHAT/"check.py","844e3974f3bb911905a6a09ea18211fa24894a9f17c87c353a2b0162becc9848")


p = load(PARENT/"partial.py","48bbf3ed8f5c045ce959284d4d4cac149abfc9b372bd563c96752515d9acb897")
base = original()
need, encode, digest, MODELS = p.need, p.encode, p.digest, base.MODELS


def identity(pins):
    expected = pinned(PARENT/"launch.sha256","09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146")
    need(pins==expected,"Different partial-prefix build")
    pinned(CHAT/"observe.py","cbe45f6d1850e26a3437f8c51f4b5b60e22f4bd4b91ef5d3805a5fcd8da6933d")
    return p.identity(pins)[base.SERVER]


def questions():
    # Keep the original East branch and questions. Removing the last two
    # West rows places both chat templates inside their final 256-ID block.
    items = []
    for key,prompt in base.questions():
        if key!="short":
            before,after = prompt.split("\n\n")
            lines = before.splitlines()
            need([row.split(";")[0] for row in lines[-2:]]==["Willem West","Xavier West"],"West rows")
            prompt = "\n".join(lines[:-2])+"\n\n"+after
        items.append((key,prompt))
    return items


def credit(previous,current):
    # Enumerate possible cut points, independently of the incremental
    # equality loop in the launcher and the server's common-prefix count.
    full = base.credit(previous,current)
    if max(len(previous),len(current))>full+256:
        return full
    for cut in range(full+192,full,-32):
        if cut+64<=min(len(previous),len(current)) and previous[:cut]==current[:cut]:
            return cut
    return full


def setting(arm):
    # A private instance of the earlier recorder selects only its reuse
    # command. The separate observer still runs the real CLI in a child.
    need(arm in ARMS,"Unknown comparison")
    adapter = original()
    adapter.ORDER = ("reuse",)
    adapter.questions = questions
    adapter.source = p.snapshot
    if arm=="partial":
        adapter.credit = credit
        adapter.command = lambda alias,mode: base.command(alias,mode)+["--partial-prefix"]
    return adapter


def document(model,pins):
    return dict(inputs=base.identity(model,pins,identity(pins)),driver=base.sha(Path(__file__)),
                stdin=base.encode(dict(id=k,prompt=v) for k,v in questions()),runs=[])


def analyze(doc,pins):
    model = doc["inputs"]["alias"]
    template = document(model,pins)
    need(set(doc)==set(template)|{"summary"} and
         all(doc[k]==v for k,v in template.items() if k!="runs"),"Different deployment or questions")
    runs = doc["runs"]
    need(isinstance(runs,list) and len(runs)==2, "Two fresh commands required")
    results = [setting(arm).audit_run(run,model,"reuse",questions())
               for arm,run in zip(ARMS,runs,strict=True)]
    (a,x,batch),(b,y,second) = results
    need(a==b and batch==second and runs[0]["stdout"]==runs[1]["stdout"],
         "Different prompts, replies, stop reasons or workers")
    need(x==[0,512,0,0] and y[1]>=x[1]+32,"No additional reuse on second question")
    text = [row["answer"]["response"] for row in a]
    stop = [row["answer"]["stop"] for row in a]
    correct = [value.strip()==want for value,want in zip(text,ANSWERS,strict=True)]
    return dict(alias=model,prompt=[len(r["ids"]) for r in a],generated=[r["answer"]["generated_tokens"] for r in a],
                stop=stop,text=text,expected=correct,cached=dict(blocks=x,partial=y),
                stdout=digest(runs[0]["stdout"].encode()),
                verdict="pass" if all(correct) and stop==["eos"]*4 else "reject")


def validate(raw,pins):
    doc = json.loads(raw)
    need(raw==encode(doc),"Noncanonical chat report")
    need(encode(doc["summary"])==encode(analyze(doc,pins)),"Different chat summary")
    return doc


def console(doc):
    s = doc["summary"]
    a,b = (sum(s["cached"][k]) for k in ARMS)
    return (f"{s['alias']} {sum(s['prompt'])} prompt IDs, {a} vs {b} cached\n"
            f"{sum(s['expected'])}/4 exact fields, {s['stop'].count('eos')}/4 EOS, identical stdout\n"
            f"{s['verdict'].upper()} {digest(encode(doc))}\n").encode()


def preflight(src,pins):
    server = identity(pins)
    need(p.snapshot(src)==pins and os.access(src/base.SERVER,os.X_OK),"Source or executable differs")
    for alias in MODELS:
        document(alias,pins)
    return server


def live(src,model,pins,path):
    server = preflight(src,pins)
    rejected = path.with_suffix(".rejected.json")
    need(path!=rejected and path.parent.is_dir() and
         not any(os.path.lexists(k) for k in (path,rejected)),"Need fresh output paths")
    doc = document(model,pins)
    try:
        for arm in ARMS:
            setting(arm).launch(src,doc,pins,server)
        doc["summary"] = None
        doc["summary"] = analyze(doc,pins)
        raw = encode(doc)
        validate(raw,pins)
    except BaseException:
        p.publish(rejected,encode(doc))
        raise
    p.publish(path,raw)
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
        print("PASS partial chat inputs",preflight(args.source.resolve(strict=True),pins))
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
