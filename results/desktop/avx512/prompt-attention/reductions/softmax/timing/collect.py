"""Validate 32 paired 64-column softmax measurements and the exact executable."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PERIODS = (0,1,8,64)
COUNT = 4096*16
HEADER = "tail_period,round,first,rows,avx2_ns,avx512_ns"
FIXED = ("README.md","collect.py","test_collect.py")
OUTPUT = ("time.csv","metadata.json","summary.md")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def ledger(table):
    return "".join(h+"  "+name+"\n" for name,h in sorted(table.items())).encode()


def hashes(raw):
    pairs = [line.split("  ",1) for line in raw.decode("utf-8").splitlines()]
    result = {key:h for h,key in pairs}
    need(len(result)==len(pairs), "Duplicate hash entry")
    return result


def identity(direct=None):
    # The timed code and original accuracy probe are in the same executable.
    expected = hashes((STUDY/"SHA256SUMS").read_bytes())
    for name in ("native.json.gz","build.json","probe.cpp","softmax.sh"):
        need(digest((STUDY/name).read_bytes())==expected[name],name)
    parent = json.loads((STUDY/"build.json").read_bytes())
    obj = json.loads(gzip.decompress((STUDY/"native.json.gz").read_bytes()))["direct"]
    receipt = {k:obj[k].encode() for k in ("receipts.sha256","inputs.sha256","run.log")}
    need(hashes(receipt["receipts.sha256"])=={k:digest(receipt[k]) for k in ("inputs.sha256","run.log")},
         "Invalid accuracy receipts")
    files = hashes(receipt["inputs.sha256"])
    executable, = [name for name in files if Path(name).name=="softmax"]
    need(files[executable]==parent["direct"]["executable"], "Changed executable")
    for name in ("probe.cpp","softmax.sh"):
        need([h for p,h in files.items() if Path(p).name==name]==[expected[name]],name)
    if direct:
        for name,body in receipt.items():
            need((direct/name).read_bytes()==body,name)
        need(digest((direct/"softmax").read_bytes())==files[executable], "Original executable")
    return dict(executable=files[executable], source=expected["probe.cpp"],
                inputs=digest(receipt["inputs.sha256"]), parent=expected["build.json"])


def parse(raw):
    lines = raw.decode("ascii").splitlines()
    need(len(lines)==33 and lines[0]==HEADER, "Expected header and 32 measured pairs")
    data = {}
    ordered = [HEADER]
    for period in PERIODS:
        group = data[period] = []
        for n in range(8):
            first = "avx512" if n%4 in (1,2) else "avx2"
            p,i,order,count,a,b = lines[len(ordered)].split(",")
            a,b = int(a),int(b)
            need(0<a<2**63 and 0<b<2**63, "Invalid duration")
            line = f"{period},{n},{first},{COUNT},{a},{b}"
            need(line==lines[len(ordered)], "Unexpected workload, ordering or row count")
            ordered.append(line)
            group.append((first,a,b))
    need(raw==("\n".join(ordered)+"\n").encode(), "Noncanonical CSV")
    return data


def describe(group):
    totals = [sum(row[k] for row in group) for k in (1,2)]
    ratios = [a/b for _,a,b in group]
    return {
        "pairs":len(group),
        "wins":sum(b<a for _,a,b in group),
        "ties":sum(a==b for _,a,b in group),
        "avx2_ns_per_row":median(a for _,a,_ in group)/COUNT,
        "avx512_ns_per_row":median(b for _,_,b in group)/COUNT,
        "paired":median(ratios),
        "avx2_first":median(a/b for who,a,b in group if who=="avx2"),
        "avx512_first":median(a/b for who,a,b in group if who=="avx512"),
        "combined":totals[0]/totals[1],
    }


def render(raw, parent):
    data = parse(raw)
    summary = {str(p):describe(group) for p,group in data.items()}
    meta = dict(parents=parent, raw=digest(raw), rows_per_sample=COUNT,
                rows_per_path=COUNT*sum(len(group) for group in data.values()), results=summary)
    lines = [
        "# Softmax time on 64-column attention rows",
        "",
        "[Method](README.md) · [Original intervals](time.csv) · [Source and executable hashes](metadata.json)",
        "",
        "A calls the original AVX2 function. B enables the wider implementation with per-row fallback. "
        "Each path processes 65,536 rows in each measured round. Per-row times are separate medians. "
        "The paired ratio divides A time by B time within each round before taking the median. "
        "A ratio above one favors B. Each order split has four rounds. Combined divides the total times.",
        "",
        "| Triangular tiles | Eligible rows | A ns/row | B ns/row | Paired | B wins | A first | B first | Combined |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for period in PERIODS:
        group = summary[str(period)]
        fraction = 1 if period==0 else 1-63/(period*64)
        label = "None" if not period else f"1 in {period}"
        lines.append(f"| {label} | {fraction:.2%} | {group['avx2_ns_per_row']:.2f} | "
                     f"{group['avx512_ns_per_row']:.2f} | {group['paired']:.4f}× | {group['wins']}/8 | "
                     f"{group['avx2_first']:.4f}× | {group['avx512_first']:.4f}× | {group['combined']:.4f}× |")
    lines.extend(["", "Both paths processed 2,097,152 measured rows each. The harness compared all 134,217,728 "
                  "FP32 outputs and 2,097,152 FP64 sums after paired execution. The comparison runs outside "
                  "the clocks. These timings cover the row operation on synthetic inputs."])
    return {"time.csv":raw,"metadata.json":(json.dumps(meta,sort_keys=True,indent=2)+"\n").encode(),
            "summary.md":("\n".join(lines)+"\n").encode()}


def main():
    cli = ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--record",type=Path)
    source.add_argument("--compare",type=Path)
    args = cli.parse_args()
    origin = args.record or args.compare
    parent = identity(origin)
    raw = ((origin or HERE)/"time.csv").read_bytes()
    files = render(raw,parent)
    need(tuple(files)==OUTPUT, "Output files")
    files["SHA256SUMS"] = ledger({k:digest(v) for k,v in files.items()} |
                                  {k:digest((HERE/k).read_bytes()) for k in FIXED})
    if args.record:
        need(all(not (HERE/k).exists() for k in files), "Use a fresh archive")
        for name,body in files.items():
            with (HERE/name).open("xb") as f:
                f.write(body)
    for name,body in files.items():
        need((HERE/name).read_bytes()==body,"Changed "+name)
    print("PASS 32 timed pairs and the original direct probe",parent["executable"])


if __name__=="__main__":
    main()
