"""Repeat the short chat command without interleaved article launches."""
from argparse import ArgumentParser
import fcntl
import gzip
from hashlib import file_digest
import os
from pathlib import Path
import re
import resource
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0, str(PARENT))
import chat

ORDER = ("AB", "BA", "BA", "AB") * 4
ARMS = {"A": "plain", "B": "auto"}
FIELDS = ("utime", "stime", "minflt", "majflt", "inblock", "nvcsw", "nivcsw")
DEC = r"([0-9]+\.[0-9]{2})s"
PATTERN = (r"First output " + DEC + r", first visible text " + DEC + r", finished " + DEC +
           r", [0-9]+\.[0-9]{2} tokens/s\nFrom launch to visible text " + DEC +
           r", to completed answer " + DEC + r" \(" + DEC + r" loading, repack\)\n")


def refs(n, pins, folder):
    m = chat.config(n, pins, "time")
    out = {}
    for kind in ("check", "avx2"):
        name = f"chat133-{n}-{kind}.json"
        data = (gzip.decompress((PARENT/"raw"/(name+".gz")).read_bytes())
                if folder is None else (folder/name).read_bytes())
        doc = chat.validate(data, pins)
        chat.same(doc["config"], dict(m, avx2=kind=="avx2"), "Reference configuration")
        chat.need(doc["phase"]==kind, "Reference phase")
        turn, = doc["summary"]["short"]["turns"]
        chat.need(turn["text"]=="Paris" and turn["predicted"]==2 and
                  turn["prompt"]==26 and turn["finish"]=="stop", "Unexpected reference answer")
        out[kind] = chat.digest(data)
    return dict(config=m, proofs=out, driver=chat.digest(Path(__file__).read_bytes()))


def rows(m):
    for i, order in enumerate(ORDER, 1):
        for arm in map(ARMS.get, order):
            yield dict(case="short", arm=arm, pair=i, argv=chat.command(m, "short", arm))


def usage():
    info = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {k:getattr(info, "ru_"+k) for k in FIELDS}


def analyze(doc, ref):
    chat.same(select_fields(doc, ref), ref, "Configuration or proof")
    chat.need(set(doc)==set(ref)|{"launches", "summary"}, "Unexpected fields")
    end = 0
    arms = {arm:[] for arm in ARMS.values()}
    for row, expected in zip(doc["launches"], rows(ref["config"]), strict=True):
        chat.same(select_fields(row, expected), expected, "Launch command or order")
        chat.need(set(row)==set(expected)|{"clock_ns","stdout","stderr","exit","usage"} and
                  type(row["exit"]) is int and row["exit"]==0 and row["stdout"]=="Paris\n", "Failed command")
        start, first, stop = row["clock_ns"]
        chat.need(all(type(x) is int for x in (start,first,stop)) and end<start<first<=stop, "Clocks")
        end = stop
        status = "".join(line+"\n" for line in chat.status(ref["config"], "short", row["arm"]))
        diag = re.fullmatch(PATTERN+re.escape(status), row["stderr"])
        chat.need(diag, "Unexpected status, timing or dispatch")
        output, visible, finished, seen, total, loading = map(float, diag.groups())
        chat.need(0<output<=visible<=finished and 0<loading<seen<=total and
                  seen>=loading+visible-.016 and total>=loading+finished-.016 and
                  seen<=(first-start)/1e9+.006 and total<=(stop-start)/1e9+.006, "Timing consistency")
        u = row["usage"]
        chat.need(set(u)==set(FIELDS) and all(type(v) is (float if k.endswith("time") else int)
                  and v>=0 for k,v in u.items()), "Usage counters")
        arms[row["arm"]].append(dict(first_ms=(first-start)/1e6, whole_ms=(stop-start)/1e6,
                                    loading_ms=round(loading*1000), visible_ms=round(visible*1000),
                                    cpu_ms=(u["utime"]+u["stime"])*1000))
    summary = {}
    for field in arms["plain"][0]:
        a, b = ([r[field] for r in arm] for arm in arms.values())
        ratios = [x/y for x,y in zip(a,b,strict=True)]
        summary[field] = dict(plain=median(a), auto=median(b), paired=median(ratios),
                              overall=sum(a)/sum(b), wins=sum(x>1 for x in ratios),
                              order={order:median(r for r,o in zip(ratios,ORDER,strict=True) if o==order)
                                     for order in ("AB","BA")}, range=[min(a+b),max(a+b)])
    summary["loading_share"] = sum(r["loading_ms"] for arm in arms.values() for r in arm) / sum(
        r["first_ms"] for arm in arms.values() for r in arm)
    return summary


def select_fields(row, expected):
    return {k:row[k] for k in expected}


def verify(raw, ref):
    doc = chat.json.loads(raw)
    chat.same(doc["summary"], analyze(doc, ref), "Summary")
    chat.need(chat.encode(doc)==raw, "Noncanonical record")
    return doc


def live(root, pins, doc):
    chat.snapshot(root, pins)
    chat.preflight(root, pins)
    m = doc["config"]
    files = [root/chat.FILE, Path(__file__), Path(chat.__file__),
             *(root/k for k in chat.table(pins) if k!=chat.DRIVER)]

    def state():
        chat.need(sorted(os.sched_getaffinity(0))==m["cpus"], "Unexpected CPU set")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,files)]

    with (root/chat.FILE).open("rb") as model:
        fcntl.flock(model, fcntl.LOCK_EX|fcntl.LOCK_NB)
        before = state()
        chat.need(file_digest(model,"sha256").hexdigest()==chat.GGUF, "Model")
        for row in rows(m):
            doc["launches"].append(row)
            chat.need(state()==before, "Input changed before command")
            earlier = usage()
            chat.timed(root, m, row, None)
            row["usage"] = {k:v-earlier[k] for k,v in usage().items()}
            chat.need(state()==before, "Input changed during command")
            print(chat.summary_line(row),flush=True)
    chat.snapshot(root, pins)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["time","audit"])
    parser.add_argument("threads", type=int, choices=chat.CPUS)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--refs", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    pins = ((args.refs or PARENT)/"launch.sha256").read_bytes()
    ref = refs(args.threads, pins, args.refs)
    if args.action=="time":
        chat.need(args.out and args.source, "Need --out and --source")
        fail = args.out.with_suffix(".rejected.json")
        chat.need(not any(os.path.lexists(p) for p in (fail,args.out)), "Need fresh outputs")
        doc = dict(**ref,launches=[],summary={})
        try:
            live(args.source.resolve(strict=True), pins, doc)
            doc["summary"] = analyze(doc,ref)
            raw = chat.encode(doc)
            verify(raw, ref)
        except BaseException:
            with fail.open("xb") as f:
                f.write(chat.encode(doc))
            raise
        with args.out.open("xb") as f:
            f.write(raw)
    else:
        raw = (args.out or HERE/f"short-{args.threads}.json").read_bytes()
        doc = verify(raw,ref)
        for row in doc["launches"]:
            print(chat.summary_line(row))
    print("PASS",chat.digest(raw))


if __name__=="__main__":
    main()
