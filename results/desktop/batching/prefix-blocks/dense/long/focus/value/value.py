"""Check one exact-value instruction through the published CSV and batch commands."""
from argparse import ArgumentParser
import csv
import fcntl
from functools import lru_cache
import gzip
from hashlib import file_digest, sha256
import io
import json
import os
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import ModuleType


HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/prefix-blocks/dense/long/focus")
FOCUS = next(p/REL for p in HERE.parents if (p/REL/"table.py").is_file())
t = ModuleType("focused_table")
t.__file__ = str(FOCUS/"table.py")
data = Path(t.__file__).read_bytes()
if sha256(data).hexdigest()!="538034086b8d1e133162ccbc5a5bdf5639f62cbdb48d0e097ac3b0ec67fb03a6":
    raise ValueError("Different CSV driver")
exec(compile(data,t.__file__,"exec"),t.__dict__)
need,encode,digest = t.need,t.encode,t.digest
PINS = (FOCUS/"launch.sha256").read_bytes()
PIN = "f4494c256d6ecdbc39830b5db94a4d0bd7e892ab3607624280450753701e1587"
CHECKS = {"q2":"bbf01d6a0280f6d5f181d234eb59665afe3f2a45f1c566bb63f777c1c8357d5c",
          "q3":"cfda27ce98483be3973f39a605da77513780066ce09aeccbf82c6ef0ad3b8a76"}
VALUE = ("Find the requested field in the matching row. Return only its exact value, "
         "without a field name, label, or explanation.")
CASES = [("focus","original"),("focus","value"),("extra","original"),("extra","value"),("stock","value")]
lines = t.chat.base.encode


@lru_cache(None)
def previous(key):
    raw = gzip.decompress((FOCUS/"raw"/f"focus143-{key}-check.json.gz").read_bytes())
    need(digest(raw)==CHECKS[key],"Earlier focused comparison")
    record = t.validate(raw,PINS)
    need(record["config"]["key"]==key and record["phase"]=="check","Wrong earlier command")
    return {row["arm"]:row for row in record["launches"]}


def inventory():
    # Fictitious stock sheet. Choose ten distinct keys in a different
    # order from the CSV, including positions near both ends of the file.
    cities = ("Zürich","Seoul","Riga","Lyon","Bogotá","Lima","Bath","Montréal","Brno","Lisbon")
    rows = [f"PX-{310+i}.{chr(65+i%5)};{cities[i%10]};{(17*i+5)%131};B-{(23*i+3)%97:02}"
            for i in range(24)]
    stock = ("SKU;Warehouse;Units;Bin\n"+"\n".join(rows)+"\n").encode()
    questions = []
    for k,i in enumerate((0,19,8,14,9,2,17,22,6,23)):
        name = rows[i].split(";")[0]
        field = ("Warehouse","Units","Bin")[k%3]
        questions.append(dict(id=name,prompt=f"What is the {field} value for SKU {name}?"))
    return stock,lines(questions).encode()


def inputs(case):
    return inventory() if case=="stock" else t.inputs(case)


def materialize(folder):
    t.materialize(folder)
    for name,raw in zip(("inventory.csv","stock.jsonl"),inventory(),strict=True):
        (folder/name).write_bytes(raw)


@lru_cache(None)
def setup(case,arm):
    need((case,arm) in CASES,"Invalid case or instruction")
    text = VALUE if arm=="value" else t.INSTRUCTION
    if case=="stock":
        opts = [t.FILTER,"inventory.csv","stock.jsonl","--delimiter",";","--instruction",text,"--key","SKU"]
        csv_bytes,qs = inputs(case)
        items = {r["SKU"]:r for r in csv.DictReader(io.StringIO(csv_bytes.decode()),delimiter=";")}
        prompts,expected = [],[]
        for raw in qs.splitlines():
            item = json.loads(raw)
            field = item["prompt"].split()[3]
            row = items[item["id"]]
            expected.append(row[field])
            item["prompt"] = "\n".join([text,";".join(row),";".join(row.values()),"",item["prompt"]])
            prompts.append(item)
        return opts,lines(prompts).encode(),expected
    opts = t.filter_command(case)
    opts[opts.index("--instruction")+1] = text
    payload,expected = t.expected(case)
    # Only the first line of each prompt may change.
    records = [json.loads(line) for line in payload.splitlines()]
    for r in records:
        prefix,rest = r["prompt"].split("\n",1)
        need(prefix==t.INSTRUCTION,"Original instruction")
        r["prompt"] = text+"\n"+rest
    return opts,lines(records).encode(),expected


def command(key,case,arm):
    opts,raw,_ = setup(case,arm)
    return dict(case=case,arm=arm,filter=opts,command=t.command(key),stdin=digest(raw))


def grade(key,case,arm,run):
    spec = command(key,case,arm)
    need(encode(spec|dict(stdout=run["stdout"],stderr=run["stderr"],exit=0))==encode(run),
         "Wrong command, input bytes or exit code")
    if arm=="original":
        earlier = previous(key)[case]
        need(all(earlier[k]==run[k] for k in ("filter","command","stdin","stdout","stderr")),
             "Earlier command bytes differ")
    if case!="stock":
        return t.grade(key,case,run["stdout"],run["stderr"])
    replies = [json.loads(line) for line in run["stdout"].splitlines()]
    questions = [json.loads(line) for line in inventory()[1].splitlines()]
    need(len(replies)==10 and lines(replies)==run["stdout"],"Inventory JSON Lines")
    for q,row in zip(questions,replies,strict=True):
        need(list(row)==["id","response","stop","prompt_tokens","generated_tokens"] and row["id"]==q["id"]
             and isinstance(row["response"],str) and type(row["prompt_tokens"]) is int and 0<row["prompt_tokens"]<256
             and type(row["generated_tokens"]) is int and 1<=row["generated_tokens"]<=16
             and row["stop"] in ("eos","limit","word") and (row["stop"]!="limit" or row["generated_tokens"]==16),
             "Inventory reply or budget")
    need(run["stderr"] in t.status(key,case,max(r["prompt_tokens"] for r in replies)),"Inventory dispatch")
    expected = setup(case,arm)[2]
    actual = [r["response"] for r in replies]
    return dict(prompts=sum(r["prompt_tokens"] for r in replies),generated=sum(r["generated_tokens"] for r in replies),
                exact=sum(a.strip()==v for a,v in zip(actual,expected,strict=True)),
                eos=sum(r["stop"]=="eos" for r in replies),answers=actual,expected=expected)


def config(key,pins):
    need(pins==PINS and digest(pins)==PIN,"Different launch manifest")
    return dict(key=key,model=t.MODELS[key],driver=digest(Path(__file__).read_bytes()),pins=PIN,
                comparison=CHECKS[key],inventory=list(map(digest,inventory())),server=t.SERVER)


def analyze(key,runs):
    return {case+"-"+arm:grade(key,case,arm,run)
            for (case,arm),run in zip(CASES,runs,strict=True)}


def validate(raw,pins=PINS):
    doc = json.loads(raw)
    key,runs = doc["config"]["key"],doc["runs"]
    expected = dict(config=config(key,pins),runs=runs,summary=analyze(key,runs))
    need(encode(expected)==raw,"Changed grade or record")
    return doc


def console(doc):
    stats = doc["summary"]
    messages = [f"{k} {v['exact']}/{len(v['expected'])} exact, {v['eos']} EOS, {v['prompts']} prompt IDs"
                for k,v in sorted(stats.items())]
    return ("\n".join([*messages,"PASS value147-"+doc["config"]["key"]+"-check "+digest(encode(doc)),""])).encode()


def preprocess(src,folder,case,arm):
    cmd,expected,_ = setup(case,arm)
    run = sp.run([sys.executable,"-B",src/cmd[0],*cmd[1:]],cwd=folder,env=t.environment(),capture_output=True,timeout=30)
    need(run.returncode==0 and not run.stderr and run.stdout==expected,"Unexpected filtered row or question")
    return run.stdout


def exercise(src,pins,out=None,key=None):
    t.snapshot(src,pins)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)/"queries"
        materialize(folder)
        if out is None:
            for k in t.MODELS:
                config(k,pins)
                previous(k)
            for case,arm in CASES:
                preprocess(src,folder,case,arm)
            print("PASS both earlier commands and all five filter inputs")
            return
        rejected = out.with_suffix(".rejected.json")
        need(out.parent.is_dir() and not any(os.path.lexists(k) for k in (out,rejected)),"Fresh report required")
        doc = dict(config=config(key,pins),runs=[])
        model = t.chat.base.model_path(src,t.MODELS[key])
        state = model.stat()

        def check():
            st = model.stat()
            need(sorted(os.sched_getaffinity(0))==t.CPUS and t.chat.base.model_path(src,t.MODELS[key])==model and
                 all(getattr(st,n)==getattr(state,n) for n in ("st_ino","st_dev","st_size","st_mtime_ns","st_ctime_ns")),
                 "Changed model or worker placement")
            t.snapshot(src,pins)

        try:
            with model.open("rb") as f:
                fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
                need(file_digest(f,"sha256").hexdigest()==t.chat.MODELS[t.MODELS[key]][2],"Changed GGUF")
                for case,arm in CASES:
                    check()
                    entry = command(key,case,arm)
                    doc["runs"].append(entry)
                    payload = preprocess(src,folder,case,arm)
                    run = sp.run([sys.executable,"-B",*entry["command"]],cwd=src,env=t.environment(),
                                 input=payload,capture_output=True,timeout=t.TIMEOUT)
                    entry.update(stdout=run.stdout.decode(),stderr=run.stderr.decode(),exit=run.returncode)
                    check()
                    grade(key,case,arm,entry)
            doc["summary"] = analyze(key,doc["runs"])
            raw = encode(doc)
            validate(raw,pins)
        except BaseException:
            t.chat.p.q.publish(rejected,encode(doc))
            raise
        t.chat.p.q.publish(out,raw)
        sys.stdout.buffer.write(console(doc))


def main():
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action",required=True)
    sub.add_parser("example").add_argument("--dest",type=Path,required=True)
    for name in ("check","preflight","audit"):
        p = sub.add_parser(name)
        p.add_argument("--pins",type=Path,required=True)
        if name!="audit":
            p.add_argument("--source",type=Path,required=True)
        if name!="preflight":
            p.add_argument("--out",type=Path,required=True)
        if name=="check":
            p.add_argument("--model",choices=[*t.MODELS,*t.MODELS.values()],required=True)
    a = cli.parse_args()
    if a.action=="example":
        materialize(a.dest)
    elif a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),a.pins.read_bytes())))
    elif a.action=="preflight":
        exercise(a.source.resolve(strict=True),a.pins.read_bytes())
    else:
        key = next(k for k,alias in t.MODELS.items() if a.model in (k,alias))
        exercise(a.source.resolve(strict=True),a.pins.read_bytes(),a.out,key)


if __name__=="__main__":
    main()
