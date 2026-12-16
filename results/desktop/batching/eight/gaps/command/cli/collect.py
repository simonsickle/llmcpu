"""Replay complete CLI launches and generate the delivery comparison."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from statistics import median

import commands as c
from commands import digest, need

HERE = Path(__file__).resolve().parent
FIXED = ("README.md","commands.py","test_commands.py","collect.py","test_collect.py")
CASES = {f"cli140-{tag}-{phase}":(tag,phase) for tag in ("granite","q3") for phase in ("check","time")}


def pair(path):
    need(path.stem in CASES and path.suffix==".json","Unknown capture")
    bad = path.with_suffix(".rejected.json")
    need(not bad.exists() and not bad.is_symlink(),"Rejected capture")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def intervals(doc):
    """Recompute from data grouped by arm and pair, independently of launch order."""
    runs = {(e["pair"],e["arm"]):e for e in doc["launches"]}
    for name,index in (("first",0),("last",-1),("whole",None)):
        def clock(e):
            return e["wall_ns"] if index is None else e["line_ns"][index]
        a,b = ([clock(runs[i,arm]) for i in range(1,5)] for arm in ("pool8","gaps"))
        r = [x/y for x,y in zip(a,b)]
        c.equal(doc["summary"][name],dict(a_ns=median(a),b_ns=median(b),ratios=r,
                paired=median(r),overall=sum(a)/sum(b),wins=sum(x>y for x,y in zip(a,b)),
                AB=median((r[0],r[3])),BA=median(r[1:3])),"Different paired times")


def generate(folder,packed):
    src = {k:gzip.decompress(v) for k,v in packed.items()}
    cases = {k for k in CASES if k+".json" in src}
    need(cases and set(src)=={k+ext for k in cases for ext in (".json",".log")},"Missing or extra source file")
    stats = {}
    lines = ["# Complete command times for 32 independent chats","",
             "[Method](README.md) · [Statistics](captures.json) · [Scored build](../launch.sha256)","",
             "Each model returned the same 32 ordered JSON Lines on one slot, eight slots and eight slots "
             "with indexed attention. Every command requesting indexed attention reported using it. "
             "The remaining responses after natural stops hit their individual output limits.","",
             "| Model | Prompt tokens | Generated tokens | Natural stops | Serial and parallel checks |",
             "| --- | ---: | ---: | ---: | --- |"]
    timings = []
    for k,(tag,phase) in CASES.items():
        if k not in cases:
            continue
        raw,log = src[k+".json"],src[k+".log"]
        proof = src.get("cli140-"+tag+"-check.json") if phase=="time" else None
        need(phase!="time" or proof,"Missing command check for "+tag)
        doc = c.validate(raw,proof)
        need(doc["config"]["key"]==tag and doc["phase"]==phase and c.console(doc)==log,"Wrong model or console")
        s = doc["summary"]
        stats[k] = dict(json_sha256=digest(raw),log_sha256=digest(log),summary=s)
        label = f"[Report](raw/{k}.json.gz) · [Log](raw/{k}.log.gz)"
        if phase=="check":
            lines.append(f"| {c.LABELS[tag]} | {s['prompt']} | {s['generated']} | {s['eos']}/32 | {label} |")
            continue
        intervals(doc)
        timings.extend(["","## "+c.LABELS[tag],"",label,"",
                        "| End point | A s | B s | Paired ratio | B wins | A first | B first | Overall |",
                        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for metric,title in (("first","First complete answer"),("last","Last complete answer"),("whole","Process exit")):
            d = s[metric]
            timings.append(f"| {title} | {d['a_ns']/1e9:.3f} | {d['b_ns']/1e9:.3f} | {d['paired']:.3f}× | "
                           f"{d['wins']}/4 | {d['AB']:.3f}× | {d['BA']:.3f}× | {d['overall']:.3f}× |")
        timings += ["", "Process exit ratios in pair order were "+", ".join(f"{x:.3f}×" for x in s["whole"]["ratios"])+"."]
    if timings:
        lines += ["","A uses the ordinary eight slots. B adds indexed attention. Both times start before the "
                  "client launches. A and B columns give separate medians. The paired ratio is the median "
                  "of each A time divided by its B time. Above one favors B. The order columns split the pairs "
                  "by which ran first. Overall divides the sums of the four times."]+timings
    index = dict(launch_sha256=digest(c.PINS),captures=stats)
    out = {"summary.md":("\n".join(lines)+"\n").encode(),
           "captures.json":(json.dumps(index,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()}
    files = {k:(folder/k).read_bytes() for k in FIXED}|out|{"raw/"+k+".gz":v for k,v in packed.items()}
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return out,cases


def main(argv=None,folder=HERE):
    p = ArgumentParser(description=__doc__)
    p.add_argument("--add",type=Path)
    p.add_argument("--compare",type=Path)
    p.add_argument("--complete",action="store_true")
    args = p.parse_args(argv)
    raw = folder/"raw"
    old = {}
    if (folder/"SHA256SUMS").is_file():
        need(all(k.is_file() and k.suffix==".gz" for k in raw.iterdir()),"Unexpected raw file")
        old = {p.stem:p.read_bytes() for p in raw.iterdir()}
        checked,_ = generate(folder,old)
        need(checked=={k:(folder/k).read_bytes() for k in checked},"Changed archive")
    else:
        need(args.add and not any((folder/k).exists() for k in ("raw","summary.md","captures.json")),
             "Fresh archive required")
    packed = old.copy()
    if args.add:
        for k,v in pair(args.add).items():
            if k in old:
                need(gzip.decompress(old[k])==v,"Changed original "+k)
            else:
                packed[k] = gzip.compress(v,mtime=0)
    output,cases = generate(folder,packed)
    need(not args.complete or cases==CASES.keys(),"Incomplete models or timings")
    if args.compare:
        for k in cases:
            for name,body in pair(args.compare/(k+".json")).items():
                need(gzip.decompress(packed[name])==body,"Original mismatch "+name)
    if old!=packed:
        raw.mkdir(exist_ok=True)
        for k in packed.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,v in output.items():
            (folder/k).write_bytes(v)
    print("PASS complete JSON Lines commands",sorted(cases))


if __name__=="__main__":
    main()
