"""Check the CSV filter change, replay the original commands and recompute grades and timings."""
from argparse import ArgumentParser
import csv
import gzip
from html import escape
import io
import json
from math import isclose
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
if not (HERE/"table.py").is_file():
    sys.path.insert(0, str(HERE.parent/"proof"))
import table as t
from table import digest, need

LONG = Path("results/desktop/batching/prefix-blocks/dense/long")
ROOT = next(p for p in HERE.parents if (p/LONG/"launch.sha256").is_file())
BASE = ROOT/LONG
PARENT = "6e6413a5a519509ca2fecac70c3478acc8bc00150a0113a8f9328dbf5709e546"
NEW = ("scripts/table_prompts.py", "tests/test_table_prompts.py")
TOOLS = ("collect.py","test_collect.py","table.py","test_table.py","README.md")
META = dict(pins="launch.sha256", parent="parent.sha256", code="source.sha256",
            after="after.sha256", patch="release.patch.gz")
CASES = {f"{tag}-{phase}":(tag,phase) for tag in ("q2","q3") for phase in ("check","time")}
OUTPUTS = ("captures.json","summary.md","SHA256SUMS")


def additions(delta):
    # Read just the two new files. No checkout or code execution is necessary.
    lines = iter(delta.splitlines(keepends=True))
    def line():
        return next(lines,b"").decode()
    out = {}
    for path in NEW:
        need(line()==f"diff --git a/{path} b/{path}\n" and line()=="new file mode 100644\n" and
             re.fullmatch("index 0{7,64}\\.\\.[0-9a-f]{7,64}\n",line()) and
             line()=="--- /dev/null\n" and line()==f"+++ b/{path}\n","Expected new "+path)
        size = re.fullmatch(r"@@ -0,0 \+1,([1-9]\d*) @@\n",line())
        need(size and int(size[1])<=len(delta),"New file line count")
        body = []
        for _ in range(int(size[1])):
            row = next(lines,b"")
            need(row.startswith(b"+") and row.endswith(b"\n"),"Expected complete added line")
            body.append(row[1:])
        out[path] = digest(b"".join(body))
    need(not line(),"Extra patch content")
    return out


def manifest(meta,source=None,history=False):
    base = (BASE/"launch.sha256").read_bytes()
    need(digest(base)==PARENT,"Unexpected long-context build")
    parent = t.table(base)
    server = parent.pop(t.BINARY)
    parent.pop("driver/longdense.py")
    need(len(parent)==352 and t.ledger(parent)==meta["parent.sha256"],"Parent files")
    patch = gzip.decompress(meta["release.patch.gz"])
    added = additions(patch)
    need(t.ledger(added)==meta["after.sha256"] and not parent.keys() & added.keys(),"Added files")
    src = parent | added
    pins = meta["launch.sha256"]
    need(len(src)==354 and meta["source.sha256"]==t.ledger(src) and pins==t.ledger({
        **src,t.BINARY:server,t.DRIVER:digest(Path(t.__file__).read_bytes())}),"Source or command changed")
    t.identity(pins)
    if source:
        t.snapshot(source.resolve(),pins)
    if history:
        sp.run([sys.executable,"-BS",BASE/"collect.py","--history"],cwd=ROOT,check=True)
    return dict(parent=digest(base),source=digest(meta["source.sha256"]),server=server,
                launch=digest(pins),patch=digest(patch))


def name(key,ext):
    return f"focus143-{key}.{ext}"


def pair(path):
    rejected = path.with_suffix(".rejected.json")
    need(path.name in {name(k,"json") for k in CASES} and not (rejected.exists() or rejected.is_symlink()),
         "Unknown or rejected capture")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def grade(launch,summary):
    # Read the expected field directly from the original CSV, independently
    # of the filter's index, its output, or the driver's expected-answer list.
    arm = launch["arm"]
    directory,questions = t.inputs(arm)
    rows = list(csv.DictReader(io.StringIO(directory.decode()),delimiter=";"))
    entries = {r["Name"]:r for r in rows}
    qs = [json.loads(line) for line in questions.splitlines()]
    replies = [json.loads(line) for line in launch["stdout"].splitlines()]
    need(len(entries)==len(rows)==144 and len(qs)==len(replies)==(12 if arm=="extra" else 3),"Request count")
    expected = []
    for q,row in zip(qs,replies,strict=True):
        matched = re.fullmatch(r"What is the (city|team|desk) for (.+)\?",q["prompt"])
        need(matched and row["id"]==q["id"] and matched[2] in entries,"Question or answer order")
        expected.append(entries[matched[2]][matched[1].title()])
    if arm!="extra":
        need(expected==["Paris","R201","Kite"],"Earlier questions")
    answers = [r["response"] for r in replies]
    exact = sum(a.strip()==b for a,b in zip(answers,expected,strict=True))
    stops = sum(r["stop"]=="eos" for r in replies)
    need(summary["expected"]==expected and summary["answers"]==answers and summary["exact"]==exact and
         summary["eos"]==stops and summary["prompts"]==sum(r["prompt_tokens"] for r in replies) and
         summary["generated"]==sum(r["generated_tokens"] for r in replies),"Incorrect grade or token total")


def clocks(doc):
    order = ("full","focus","focus","full")
    runs = {(e["pair"],e["arm"]):e for e in doc["launches"]}
    need(len(doc["launches"])==len(runs)==8 and
         [e["arm"] for e in doc["launches"][::2]]==list(order),"Timing design")
    for metric,i in (("first",0),("last",-1),("finish",None)):
        def clock(item):
            return item["finish_ns"] if i is None else item["line_ns"][i]
        a,b = ([clock(runs[n,arm]) for n in range(1,5)] for arm in ("full","focus"))
        ratios = [x/y for x,y in zip(a,b)]
        summary = doc["summary"][metric]
        expected = dict(full=median(a)/1e9,focus=median(b)/1e9,paired=median(ratios),
                        full_first=median((ratios[0],ratios[3])),focus_first=median(ratios[1:3]),
                        overall=sum(a)/sum(b))
        need(summary["wins"]==sum(x>y for x,y in zip(a,b)) and
             all(isclose(x,y,rel_tol=1e-12) for x,y in zip(summary["ratios"],ratios,strict=True)) and
             all(isclose(summary[k],v,rel_tol=1e-12) for k,v in expected.items()),"Incorrect interval "+metric)


def replay(packed,pins):
    raw = {k:gzip.decompress(body) for k,body in packed.items()}
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,ext) for k in keys for ext in ("json","log")},"Unexpected capture group")
    records = {}
    for key in keys:
        tag,phase = CASES[key]
        body,log = (raw[name(key,k)] for k in ("json","log"))
        proof = raw.get(name(tag+"-check","json")) if phase=="time" else None
        need(phase=="check" or proof,"Timing requires the matching model check")
        doc = t.validate(body,pins,proof)
        cfg = doc["config"]
        need(cfg["key"]==tag and cfg["model"]==t.MODELS[tag] and doc["phase"]==phase and
             t.console(doc)==log,"Wrong model, phase or transcript")
        if phase=="check":
            for launch in doc["launches"]:
                grade(launch,doc["summary"][launch["arm"]])
        else:
            clocks(doc)
        records[key] = dict(json_sha256=digest(body),log_sha256=digest(log),summary=doc["summary"])
    return records


def report(records):
    lines = ["# Selecting directory rows before inference","",
             "[Method](README.md) · [Statistics and answers](captures.json) · [New files](release.patch.gz) · "
             "[Launch hashes](launch.sha256)","",
             "The full and selected commands ask the same three questions. Only the amount of source text changes. "
             "Both commands enable prefix reuse. The extra set contains twelve other lookups using selected rows only.",
             "", "| Model | Command | Prompt IDs | Generated IDs | Exact answers | Natural stops | Log |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    def links(key):
        return f"[Report](raw/{name(key,'json')}.gz) · [Console](raw/{name(key,'log')}.gz)"
    for key,record in records.items():
        tag,phase = CASES[key]
        if phase=="check":
            for arm,label,n in (("full","Full",3),("focus","Selected",3),("extra","Selected, extra questions",12)):
                s = record["summary"][arm]
                lines.append(f"| {t.MODELS[tag]} | {label} | {s['prompts']:,} | {s['generated']:,} | "
                             f"{s['exact']}/{n} | {s['eos']}/{n} | {links(key)} |")
    lines.extend(["", "Prompt IDs include cache hits. Each answer is compared with the exact requested CSV value "
                  "after trimming outer whitespace. A changed prompt can change the generated answer or its length. "
                  "This test makes no score equivalence claim."])
    def cell(value):
        return "<code>"+escape(value.strip()).replace("|","&#124;").replace("\r","\\r").replace("\n","\\n")+"</code>"
    questions = [json.loads(q)["prompt"] for q in t.inputs("full")[1].splitlines()]
    lines.extend(["","## Answers to the original questions","",
                  "| Model | Question | CSV value | Full | Selected |",
                  "| --- | --- | --- | --- | --- |"])
    for key,record in records.items():
        tag,phase = CASES[key]
        if phase=="check":
            a,b = (record["summary"][k] for k in ("full","focus"))
            for q,expected,x,y in zip(questions,a["expected"],a["answers"],b["answers"],strict=True):
                lines.append(f"| {t.MODELS[tag]} | {q} | {cell(expected)} | {cell(x)} | {cell(y)} |")
    for key,record in records.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        lines.extend(["", "## "+t.MODELS[tag], "", links(key),"",
                      "Each clock starts before preprocessing. The times are median seconds. Ratios divide full "
                      "time by selected time, so values over one favor selection. Each order column gives the "
                      "median ratio for its two pairs. Overall divides the two sums.","",
                      "| Endpoint | Full s | Selected s | Median paired ratio | Selected wins | Full first | Selected first | Overall |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for key2,label in (("first","First complete answer"),("last","Third complete answer"),("finish","Exit")):
            s = record["summary"][key2]
            lines.append(f"| {label} | {s['full']:.3f} | {s['focus']:.3f} | {s['paired']:.3f}× | {s['wins']}/4 | "
                         f"{s['full_first']:.3f}× | {s['focus_first']:.3f}× | {s['overall']:.3f}× |")
        elapsed = record["summary"]["finish"]["ratios"]
        lines.extend(["","Process exit ratios in launch order were "+", ".join(f"{r:.3f}×" for r in elapsed)+"."])
    return ("\n".join(lines)+"\n").encode()


def generate(folder,meta,build,packed):
    records = replay(packed,meta["launch.sha256"])
    data = dict(build,captures=records)
    output = {"summary.md":report(records),
              "captures.json":(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()}
    files = {k:(folder/k).read_bytes() for k in TOOLS} | meta | output | {"raw/"+k+".gz":v for k,v in packed.items()}
    output["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return output,records


def main(argv=None,folder=HERE):
    p = ArgumentParser(description=__doc__)
    for k in (*META,"source","compare","add"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--history",action="store_true")
    p.add_argument("--complete",action="store_true")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--require",choices=CASES)
    a = p.parse_args(argv)
    new = not (folder/"SHA256SUMS").exists()
    meta = {}
    for k,f in META.items():
        original = getattr(a,k)
        if new:
            need(original,"Missing --"+k)
            data = original.read_bytes()
            meta[f] = gzip.compress(data,mtime=0) if k=="patch" else data
        else:
            data = meta[f] = (folder/f).read_bytes()
            if original:
                need((gzip.decompress(data) if k=="patch" else data)==original.read_bytes(),"Changed "+f)
    build = manifest(meta,a.source,a.history)
    if a.preflight:
        need(new and not (a.add or a.complete or a.compare or a.require),"Preflight only")
        print("PASS launch and two-file addition")
        return
    raw = folder/"raw"
    old = {}
    if new:
        need(a.add and not any((folder/k).exists() for k in (*META.values(),*OUTPUTS,"raw")),"Unsealed archive")
    else:
        need(all(f.is_file() and f.suffix==".gz" for f in raw.iterdir()),"Raw archive members")
        old = {f.stem:f.read_bytes() for f in raw.iterdir()}
        out,records = generate(folder,meta,build,old)
        need(out=={k:(folder/k).read_bytes() for k in OUTPUTS},"Changed archive")
    packed = old.copy()
    if a.add:
        for k,v in pair(a.add).items():
            packed.setdefault(k,gzip.compress(v,mtime=0))
            need(gzip.decompress(packed[k])==v,"Conflicting original "+k)
    if packed!=old:
        out,records = generate(folder,meta,build,packed)
    need(not a.complete or set(records)==set(CASES),"Missing check or timing")
    need(not a.require or a.require in records,"Missing "+str(a.require))
    if a.compare:
        for key in records:
            for k,v in pair(a.compare/name(key,"json")).items():
                need(gzip.decompress(packed[k])==v,"Different source "+k)
    if packed!=old:
        if new:
            raw.mkdir()
            for k,v in meta.items():
                with (folder/k).open("xb") as f:
                    f.write(v)
        for k in packed.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,v in out.items():
            (folder/k).write_bytes(v)
        need(out=={k:(folder/k).read_bytes() for k in OUTPUTS},"Archive readback")
    print("PASS full and selected rows",list(records))


if __name__=="__main__":
    main()
