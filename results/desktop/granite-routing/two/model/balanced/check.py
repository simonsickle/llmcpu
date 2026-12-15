"""Independent opposite-order comparisons from the two original sets of launch clocks."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
if not (PARENT/"archive.py").is_file():
    PARENT=PARENT/"release"
COLD="cold15x32"
WARM=("15x32","15x64","128x32","509x32")
ORDER=("prior","rows","rows","prior")
OFFSETS=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
CASES={"All five":(COLD,*WARM),"Four warm":WARM,**{k:(k,) for k in (COLD,*WARM)}}


def require(test,message):
    if not test:
        raise ValueError(message)


def clocks(trials):
    """Check pair order, request positions and raw wall/first-token clocks."""
    require(len(trials)==16,"Expected eight launch pairs")
    pairs=[]
    for i in range(8):
        a,b=trials[2*i:2*i+2]
        arms=("prior","rows") if ORDER[i%4]=="prior" else ("rows","prior")
        if i>=4:
            arms=arms[::-1]
        require((a["arm"],b["arm"])==arms,"Wrong process order")
        expected=[COLD,*[WARM[j] for j in OFFSETS[i%4]]]
        pair={}
        for launch in (a,b):
            requests=launch["requests"]
            require(launch["round"]==i+1 and [r["case"] for r in requests]==expected,"Wrong case order")
            row=pair[launch["arm"]]={}
            for r in requests:
                t,f=r["wall_ms"],r["ttft_ms"]
                require(all(type(n) in (float,int) and math.isfinite(n) for n in (t,f)) and 0<f<t,
                        "Invalid request clocks")
                row[r["case"]]=(t,t-f)
        pairs.append(pair)
    return pairs


def blocks(pairs,cases,metric):
    # Each tuple is one four-launch comparison. Pool times first so both
    # schedules incur each launch position once, with the same case order.
    def total(i,arm):
        return sum(pairs[i][arm][c][metric] for c in cases)
    ratios=[]
    strict=0
    for i in range(4):
        p,q=total(i,"prior"),total(i+4,"prior")
        x,y=total(i,"rows"),total(i+4,"rows")
        ratios.append((p+q)/(x+y))
        strict+=int(p>x and q>y)
    return ratios,median(ratios),sum(v>1 for v in ratios),strict


def render(data):
    out=["# Two workers with opposite launch orders","",
         "This check reads the original request clocks from the [main study](../README.md). "
         "It pairs rounds 1 and 5, 2 and 6, 3 and 7, and 4 and 8. "
         "Each block repeats the same request order with each scheduler launching first once. "
         "The ratio divides the sum of the two prior times by the sum of the two rows times. "
         "Above one favors rows. A block can favor rows even when one round was slower. "
         "The last column counts blocks where rows won both rounds.","",
         "Request covers the entire stream. After first subtracts time to the first ID. "
         "Aggregates sum those intervals without process setup or gaps between requests. "
         "The four blocks reuse all eight pairs. They balance launch position and leave host drift possible.",""]
    for layout,(raw,proof_digest) in data.items():
        doc=json.loads(raw)
        require(doc["kind"]=="time" and doc["rounds"]==8 and doc["proof_sha256"]==proof_digest
                and doc["identity"]["settings"]["weights"]==layout,"Wrong timing identity")
        pairs=clocks(doc["trials"])
        out.extend([f"## [{layout.capitalize()}](../raw/rows257-time-{layout}.json)","",
                    "| Requests | Interval | 1 + 5 | 2 + 6 | 3 + 7 | 4 + 8 | Median | Block wins | Both rounds |",
                    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for group,cases in CASES.items():
            # The full per-case request timings appear in the main table.
            for metric,title in enumerate(("Request","After first")):
                if len(cases)==1 and metric==0:
                    continue
                ratios,center,wins,both=blocks(pairs,cases,metric)
                speeds=" | ".join(f"{x:.4f}×" for x in [*ratios,center])
                out.append(f"| {group} | {title} | {speeds} | {wins}/4 | {both}/4 |")
        out.extend(["",f"Timing SHA-256 is `{sha256(raw).hexdigest()}`.",""])
    out.extend(["Run the [parent audit](../README.md) with both timing reports first. "
                "From this directory, run Python 3.11 or later with the commands below.","",
                "~~~bash","python3 -BS check.py","python3 -BS test_balanced.py","~~~",""])
    return "\n".join(out).encode()


def load():
    expected={path:h for h,path in (s.split("  ",1) for s in (PARENT/"SHA256SUMS").read_text().splitlines())}
    def report(kind,layout):
        path=f"raw/rows257-{kind}-{layout}.json"
        raw=(PARENT/path).read_bytes()
        h=sha256(raw).hexdigest()
        require(h==expected.get(path),"Original capture differs from the parent archive")
        return raw,h
    return {layout:(report("time",layout)[0],report("scores",layout)[1]) for layout in ("mapped","repack")}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true",help="Create summary.md once from the complete parent archive")
    args=p.parse_args()
    summary=render(load())
    target=HERE/"summary.md"
    if args.write:
        with target.open("xb") as f:f.write(summary)
    require(target.read_bytes()==summary,"Stale block results")
    print("Verified both sets of four opposite-order blocks from the original request clocks.")
