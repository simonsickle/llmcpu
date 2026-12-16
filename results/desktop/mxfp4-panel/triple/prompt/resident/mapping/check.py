"""Validate the model mapping, all page samples, and comparisons with earlier runs."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import median
import sys

import hold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import collect as previous
import resident as r

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
RAW = ("resident.json","resident.log","mapping.json")


def validate_memo(memo, raw, report):
    record=json.loads(memo)
    start,end=report["observations"][0]["before"]["ns"],report["observations"][-1]["after"]["ns"]
    r.need(r.encode(record)==memo and record["driver"]==r.digest(hold.HERE.read_bytes()) and
           record["report"]==r.digest(raw) and record["sha256"]==r.p.GGUF and record["bytes"]==r.p.SIZE,
           "Different capture or mapping driver")
    r.need(0<record["start"]<start<end<record["end"],"Mapping must surround all observations")
    for name in ("before","after"):
        n=record[name]
        r.need(type(n) is int and 0<=n<=r.PAGES,"Outer page count")
    return record


def summaries(packed):
    source={k:gzip.decompress(packed["raw/"+k+".gz"]) for k in RAW}
    memo=source.pop("mapping.json")
    evidence=previous.replay(source)
    raw=source["resident.json"]
    doc=r.validate(raw)
    extra=validate_memo(memo,raw,doc)
    start=json.loads((HERE/"initial.json").read_bytes())
    read=json.loads((HERE/"read.json").read_bytes())
    r.need(start["config"]==doc["config"] and start["observations"]==[] and start["loaded"]==r.PAGES-1 and
           start["error"]=="ValueError" and read["after"]==r.PAGES and read["sha256"]==r.p.GGUF,
           "Pre-launch checks")
    previous.archive(PARENT)
    first,second=(r.validate(gzip.decompress((folder/"raw/resident.json.gz").read_bytes()))
                  for folder in (PARENT,PARENT/"repeat"))
    for run in (first,second):
        previous.same_work(doc["trial"],run["trial"])
    r.need(first["observations"][-1]["after"]["ns"] < second["observations"][0]["before"]["ns"]
           and second["observations"][-1]["after"]["ns"] < extra["start"],"Out-of-order captures")
    all_samples=all(extra[k]==r.PAGES for k in ("before","after"))
    summary=previous.report(evidence).decode().replace(
        "[Pilot](../summary.md)", "[Pilot](../../summary.md) · [First repeat](../summary.md) · [Second repeat](../repeat/summary.md)")
    leading, tables=summary.split("## Prompt processing in each run")
    counts=(f"The separate read-only view saw {extra['before']:,} model pages before the run and "
            f"{extra['after']:,} after it. These observations bracket the original 61 page checks.")
    if doc["summary"]["full"] and not all_samples:
        counts+=" At least one outer check had missing pages."
    lines=tables.splitlines()
    offset=next(i for i,s in enumerate(lines) if s.startswith("| 128 | Pilot |"))
    rows=[]
    for n in r.p.LENGTHS:
        for label,trial in [("Pilot",r.ORIGINAL),("First repeat",first["trial"]),
                            ("Second repeat",second["trial"]),("Mapped view",doc["trial"])]:
            d=trial["summary"]["metrics"][str(n)]["prompt_ms"]
            rows.append(f"| {n} | {label} | {1000*n/d['plain_ms']:.2f} | {1000*n/d['triple_ms']:.2f} | "
                        f"{d['median_ratio']:.4f}× | {d['wins']}/6 | {d['plain_first']:.4f}× | {d['triple_first']:.4f}× |")
    lines[offset:offset+4]=rows
    text=leading+counts+"\n\n## Prompt processing in each run"+"\n".join(lines)+"\n"
    pooled=["## Paired results across four runs","",
            "Each interval pools the 24 within-pair ratios at that prompt length. Order columns "
            "contain 12 pairs each. The pairs span different cache conditions.","",
            "| Prompt | Interval | Median ratio | B wins | A first | B first |",
            "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for n in r.p.LENGTHS:
        for field,label in previous.old.INTERVALS.items():
            values=[]
            for trial in (r.ORIGINAL,first["trial"],second["trial"],doc["trial"]):
                m=trial["summary"]["metrics"][str(n)][field]
                r.need(len(m["ratios"])==len(r.p.ORDER)==6,"Pair count")
                values.extend(zip(m["ratios"], r.p.ORDER, strict=True))
            rates=[v for v,_ in values]
            a,b=(median(v for v,arm in values if arm==k) for k in r.p.ARMS)
            pooled.append(f"| {n} | {label} | {median(rates):.4f}× | {sum(v>1 for v in rates)}/24 | "
                          f"{a:.4f}× | {b:.4f}× |")
    text+="\n"+"\n".join(pooled)+"\n"
    return {"summary.md":text.replace("## Follow-up intervals","## Intervals with an open mapping").encode(),
            "captures.json":(json.dumps(evidence,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()}


def original(path):
    hold.checked(path)
    return previous.pair(path)|{"mapping.json":path.with_suffix(".mapping.json").read_bytes()}


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    args=cli.parse_args()
    if args.add:
        packed={"raw/"+k+".gz":gzip.compress(v,mtime=0) for k,v in original(args.add).items()}
    else:
        packed={str(p.relative_to(HERE)):p.read_bytes() for p in (HERE/"raw").iterdir()}
    r.need(set(packed)=={"raw/"+k+".gz" for k in RAW},"Raw capture inventory")
    outputs=summaries(packed)
    files=outputs|packed|{name:(HERE/name).read_bytes() for name in ("README.md","check.py","hold.py","test_mapping.py","initial.json","read.json")}
    products=outputs|packed
    products["SHA256SUMS"]="".join(r.digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    if args.add:
        (HERE/"raw").mkdir()
        for name,body in products.items():
            with (HERE/name).open("xb") as f:f.write(body)
    for name,body in products.items():
        r.need((HERE/name).read_bytes()==body,"Changed "+name)
    if args.compare:
        for k,v in original(args.compare).items():
            r.need(gzip.decompress(packed["raw/"+k+".gz"])==v,"Changed raw "+k)
    print("PASS archived comparison across four runs")


if __name__=="__main__":
    main()
