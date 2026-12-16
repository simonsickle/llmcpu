"""Validate a second Q8_0 comparison against the original server, controls and timings."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
import gzip
import json
import sys

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/q8-rows/prefetch/serve")
PARENT = next(d/PATH for d in HERE.parents if (d/PATH/"stream.py").is_file())
SEAL = "68d968ad9c6a1caa40df5ac6c2a0ba088cc81e7eaf291e7f5c731745c79bef0d"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def original():
    sums = (PARENT/"SHA256SUMS").read_bytes()
    need(digest(sums)==SEAL, "Different original study")
    for line in sums.decode().splitlines():
        value, name = line.split("  ", 1)
        need(digest((PARENT/name).read_bytes())==value, "Changed original input "+name)
    return {p.name[:-3]:gzip.decompress(p.read_bytes()) for p in (PARENT/"raw").glob("*.gz")}


RAW = original()
sys.path.insert(0, str(PARENT))
import collect as archive
import stream

PINS = (PARENT/"launch.sha256").read_bytes()
ARMS = ("plain", "unroll", "t0_8", "t1_16")
MODES = ("repack", "mapped")
NAMES = ("body", "wall", "first")
LABELS = dict(body="Generation", wall="Request", first="First token")
COUNTS = {"cache":48,"brief":64}
PAIRS = tuple((a,b) for i,a in enumerate(ARMS) for b in ARMS[i+1:])


def parent_key(mode,ext):
    return f"hint206-{mode}-time.{ext}"


def ledgers(run):
    previous = None
    rounds = []
    for pair,order in enumerate(archive.ORDER,1):
        group = {}
        for place,letter in enumerate(order):
            arm = archive.LABELS[letter]
            seen = {}
            for task in (COUNTS if pair%2 else reversed(COUNTS)):
                row = run["rows"][12+(pair-1)*8+2*place+len(seen)]
                need((row["pair"],row["place"],row["arm"],row["name"])==(pair,place,arm,task),
                     "Wrong order or rollout")
                t = row["clock"]
                need(len(t)==COUNTS[task]+2 and (previous is None or previous<t[0]) and
                     all(a<b for a,b in zip(t,t[1:])), "Overlapping requests or bad clocks")
                previous = t[-1]
                seen[task] = dict(body=t[-2]-t[1], wall=t[-1]-t[0], first=t[1]-t[0])
            group[arm] = {k:sum(v[k] for v in seen.values()) for k in NAMES}
        rounds.append(group)
    need(len(run["rows"])==76, "Expected 12 setup and 64 measured requests")
    return rounds


def compare(rows,k,a,b):
    x = [r[a][k] for r in rows]
    y = [r[b][k] for r in rows]
    relative = [u/v for u,v in zip(x,y,strict=True)]
    def subgroup(first):
        part = [q for r,q in zip(rows,relative,strict=True) if (list(r).index(a)<list(r).index(b))==first]
        need(len(part)*2==len(rows), "Unbalanced order")
        return median(part)
    return dict(paired=median(relative),wins=sum(t>1 for t in relative),n=len(rows),
                left_first=subgroup(True),right_first=subgroup(False),overall=sum(x)/sum(y))


def gate(tables,arm):
    # The repeat is the independent decision set. Totals guard against a
    # large reversal in a small number of the 32 observed pairs.
    key = "plain/"+arm
    for metric in ("body","wall"):
        for tag in ("repack-repeat","mapped-repeat"):
            if tables[tag][metric][key]["paired"]<=1:
                return False
        held = tables["repeat"][metric][key]
        all_runs = tables["combined"][metric][key]
        if not (held["paired"]>1.03 and held["wins"]>=11 and held["left_first"]>1 and
                held["right_first"]>1 and all_runs["wins"]>=21 and all_runs["overall"]>1.02):
            return False
    return tables["repeat"]["first"][key]["paired"]>=0.97


def evaluate(fresh):
    old = archive.replay(RAW,PINS)
    traces = [json.loads(raw)["launches"][arm]["trace"] for name,raw in RAW.items()
              if name.endswith(("-avx2.json","-check.json")) for arm in ARMS]
    need(len(traces)==16 and all(t==traces[0] and len(t)==390 for t in traces), "Different CPU checks")
    combined = dict(RAW)
    need(set(fresh)=={f"{mode}.{ext}" for ext in ("json","log") for mode in MODES},"Unexpected reports")
    for mode in MODES:
        for ext in ("json","log"):
            combined[parent_key(mode,ext)] = fresh[mode+"."+ext]
    new = archive.replay(combined,PINS)
    rounds = {}
    prev = 0
    for mode,group,raw,reports in (("mapped","initial",RAW,old),("repack","initial",RAW,old),
                                   ("repack","repeat",combined,new),("mapped","repeat",combined,new)):
        d = json.loads(raw[parent_key(mode,"json")])
        need(d["rows"][12]["clock"][0]>prev, "Reused or out-of-order captures")
        prev = d["rows"][-1]["clock"][-1]
        checked = reports[mode+"-time"]
        need(checked["evidence"]["repacked"]==0 and
             checked["evidence"]["markers"]==dict(plain=0,unroll=1,t0_8=1,t1_16=1), "Wrong loop or layout")
        units = ledgers(d)
        rounds[mode+"-"+group] = units
        for k in NAMES:
            for a,b in PAIRS:
                metrics = checked["summary"]["total"][k]["comparisons"][a+"/"+b]
                need(compare(units,k,a,b)=={t:v for t,v in metrics.items() if t!="ratios"}|{"n":8},
                     "Independent clock calculation disagrees")
    rounds["initial"] = rounds["mapped-initial"] + rounds["repack-initial"]
    rounds["repeat"] = rounds["repack-repeat"] + rounds["mapped-repeat"]
    rounds["combined"] = rounds["initial"] + rounds["repeat"]
    tables = {label:{k:{a+"/"+b:compare(rows,k,a,b) for a,b in PAIRS} for k in NAMES}
              for label,rows in rounds.items()}
    return dict(original=SEAL,pins=digest(PINS),inputs={k:digest(v) for k,v in fresh.items()},
                tables=tables,pass_gate={a:gate(tables,a) for a in ARMS[1:]})


def render(rec):
    lines = ["# Repeating the Q8_0 loop comparison","","[Protocol](README.md) · [Statistics](counts.json) · "
             "[First comparison](../summary.md) · [Repack repeat](repack.json.gz) · [Mapped repeat](mapped.json.gz)","",
             "The first comparison ran mapped followed by repack. The repeat ran repack followed by mapped. "
             "All four settings used the same decoder family. No server reported a repacked buffer. The score and token "
             "traces agreed across all 16 diagnostics. Every timed output matched its untimed reference.","",
             "| Loop | Meets the repeat rule |","| --- | --- |"]
    for a,value in rec["pass_gate"].items():
        lines.append(f"| {a} | {'Yes' if value else 'No'} |")
    lines += ["","Ratios above one favor the right loop. Each pair includes both questions. "
              "The order columns split the pairs according to which loop ran earlier in the round. "
              "Overall divides the sums of the original durations.",""]
    for label in ("combined","repeat","initial","mapped-initial","repack-initial","repack-repeat","mapped-repeat"):
        lines += ["## "+label.replace("-"," ").capitalize(),"","| Interval | Left | Right | Median ratio | "
                  "Right wins | Left first | Right first | Overall |","| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for k in NAMES:
            for a,b in PAIRS:
                row = rec["tables"][label][k][a+"/"+b]
                lines.append(f"| {LABELS[k]} | {a} | {b} | {row['paired']:.4f}× | {row['wins']}/{row['n']} | "
                             f"{row['left_first']:.4f}× | {row['right_first']:.4f}× | {row['overall']:.4f}× |")
        lines.append("")
    return "\n".join(lines).encode()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--check-parent",action="store_true")
    cli.add_argument("--input",type=Path)
    cli.add_argument("--write",type=Path)
    a = cli.parse_args()
    if a.check_parent:
        archive.replay(RAW,PINS)
        for m in MODES:
            ledgers(json.loads(RAW[parent_key(m,"json")]))
        print("PASS original server, scores and clocks")
        return
    need(bool(a.write)==bool(a.input),"Provide both capture folders")
    fresh = {}
    for name in (m+"."+k for m in MODES for k in ("json","log")):
        fresh[name] = (a.input/name).read_bytes() if a.input else gzip.decompress((HERE/(name+".gz")).read_bytes())
    rec = evaluate(fresh)
    files = {name:(HERE/name).read_bytes() for name in ("README.md","repeat.py","test_repeat.py")}
    files.update({name+".gz":gzip.compress(data,compresslevel=9,mtime=0) for name,data in fresh.items()})
    files["counts.json"] = json.dumps(rec,indent=2,sort_keys=True,allow_nan=False).encode()+b"\n"
    files["summary.md"] = render(rec)
    if a.write:
        a.write.mkdir()
        for k,v in files.items():
            with (a.write/k).open("xb") as f:
                f.write(v)
        (a.write/"SHA256SUMS").write_bytes("".join(digest(files[k])+"  "+k+"\n" for k in sorted(files)).encode())
    else:
        # Compressed bytes vary with the Python and zlib release.
        expected = {}
        for key in files:
            raw = (HERE/key).read_bytes()
            need(gzip.decompress(raw)==fresh[key[:-3]] if key.endswith(".gz") else raw==files[key],"Changed "+key)
            expected[key] = digest(raw)
        need((HERE/"SHA256SUMS").read_bytes()=="".join(expected[k]+"  "+k+"\n" for k in sorted(files)).encode(),
             "Different archive manifest")
    print("PASS",rec["pass_gate"])


if __name__=="__main__":
    main()
