"""Replay fixed-length Q4_K runs and check the independent repeat decision."""
from argparse import ArgumentParser
import gzip
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/avx512/q4-decode/four/byte")
STUDY = next(p/BASE for p in HERE.parents if (p/BASE/"gemv.py").is_file())
sys.path.insert(0,str(STUDY))
import collect as c
import gemv as g

ORDER = ("q2-1","q3-1","q3-2","q2-2")
HEAD = ["# Repeating the four-row Q4_K comparison", "",
        "[Decision rule](README.md) · [First eight pairs](../summary.md)", "",
        "Each repeat uses the original measured build. A uses the original four-row decoder. "
        "B uses byte dot products. Times are medians in milliseconds, summed over the two "
        "requests before pairing. Ratios divide A by B within pairs except for the ratio of sums. "
        "Values above one favor byte dots. Only the two new repeats count toward the decision.", ""]


def measurements(runs,case,interval):
    a,b,first = [],[],[]
    for i in range(0,len(runs),2):
        x,y = runs[i:i+2]
        first.append(x["arm"])
        for launch in (x,y):
            t = 0
            for r in launch["rows"][1:]:
                if case in ("total",r["name"]):
                    v = r["clock"]
                    t += {"first":v[1]-v[0],"body":v[-2]-v[1],"wall":v[-1]-v[0]}[interval]
            (a if launch["arm"]=="plain" else b).append(t)
    g.need(len(a)==len(b)==len(first)==len(runs)//2 and len(a) in (8,16,24),"Pair count")
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    ab,ba = [median(z for z,o in zip(ratios,first,strict=True) if o==arm) for arm in g.ARMS]
    return median(a)*1000,median(b)*1000,median(ratios),sum(x>1 for x in ratios),ab,ba,sum(a)/sum(b)


def decide(runs):
    g.need(len(runs)==32,"Expected sixteen fresh pairs")
    _,_,speed,wins,ab,ba,total = measurements(runs,"total","body")
    wall = measurements(runs,"total","wall")
    floor = min(measurements(runs,task,"body")[2] for task in ("cache","brief"))
    return dict(generation=speed>1.03,wins=wins>=12,both_orders=min(ab,ba)>1,
                summed_generation=total>1.01,complete=wall[2]>1.015 and wall[-1]>1,
                both_tasks=floor>=0.97)


def record(path,key,compare):
    model = key.split("-")[0]
    def earlier(phase,ext="json"):
        return gzip.decompress((STUDY/"raw"/(c.name(model+"-"+phase,ext)+".gz")).read_bytes())
    if key==model:
        data,log = earlier("time"),earlier("time","log")
    else:
        data,log = blobs = [gzip.decompress((path/"raw"/f"{key}.{ext}.gz").read_bytes())
                            for ext in ("json","log")]
        if compare:
            for raw,ext in zip(blobs,("json","log"),strict=True):
                g.need(raw==(compare/f"{key}.{ext}").read_bytes(),"Different local capture "+key)
    doc = g.validate(data,(STUDY/"launch.sha256").read_bytes(),earlier("check"),earlier("avx2"))
    g.need(doc["phase"]=="time" and doc["config"]["key"]==model and g.console(doc)==log,"Model, mode or transcript")
    c.verify_times(doc)
    return doc["launches"]


def times(runs):
    return runs[0]["rows"][1]["clock"][0],runs[-1]["rows"][-1]["clock"][-1]


def summary(path,compare=None,complete=False):
    raw = path/"raw"
    keys = [key for key in ORDER if (raw/(key+".json.gz")).is_file()]
    g.need(keys and keys==list(ORDER[:len(keys)]) and (not complete or len(keys)==len(ORDER)),"Missing repeat")
    g.need({p.name for p in raw.iterdir()}=={k+"."+e+".gz" for k in keys for e in ("json","log")},"Capture set")
    original = {k:record(path,k,None) for k in ("q2","q3")}
    new = {k:record(path,k,compare) for k in keys}
    end = max(times(v)[1] for v in original.values())
    for key in keys:
        start,last = times(new[key])
        g.need(start>end and last>start,"Overlapping or repeated run")
        end = last
    lines = HEAD.copy()
    for model in ("q2","q3"):
        if model+"-1" not in new:
            continue
        group = {k:v for k,v in new.items() if k.startswith(model+"-")}
        fresh = sum(group.values(),[])
        lines.extend(["## "+g.MODELS[model],""])
        if len(group)==2:
            tests = decide(fresh)
            misses = ", ".join(k.replace("_"," ") for k,v in tests.items() if not v)
            lines.extend(["**All repeat conditions passed.**" if not misses else "**Missed conditions**\n\n"+misses.capitalize()+".",""])
        for k in group:
            lines.extend([f"[Repeat {k[-1]}](raw/{k}.json.gz) · [Transcript](raw/{k}.log.gz)",""])
        lines.extend(["| Pairs | Work | Interval | A ms | B ms | Paired | B wins | AB | BA | Sums |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        groups = [("Original",original[model])]+[("Repeat "+k[-1],v) for k,v in group.items()]
        if len(group)==2:
            groups.extend([("New",fresh),("All",original[model]+fresh)])
        for label,runs in groups:
            for case in ("total","cache","brief"):
                for metric,interval in (("first","First token"),("body","Generation"),("wall","Complete")):
                    if metric=="first" and case!="total":
                        continue
                    a,b,s,w,ab,ba,t = measurements(runs,case,metric)
                    lines.append(f"| {label} | {case} | {interval} | {a:,.2f} | {b:,.2f} | {s:.4f}× | {w}/{len(runs)//2} | {ab:.4f}× | {ba:.4f}× | {t:.4f}× |")
        lines.append("")
    return ("\n".join(lines).rstrip()+"\n").encode()


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    args = cli.parse_args()
    sys.stdout.buffer.write(summary(HERE,args.compare,args.complete))
