"""Verify historical singleton traces, clocks and guard logs or append new captures."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import run
from proof import HERE, RAW, JOBS, check_native, digest, get, parse, need, validate

FILES = ("README.md","receipt.json","archive.py","proof.py","test_archive.py",*run.FILES)
NAMES = {run.QWEN:"Qwen3 0.6B Q8_0",run.OSS:"GPT-OSS 20B MXFP4"}
TITLES = ("Current","Reuse","Head 512","Both")


def read_pair(path):
    need(path.name==path.stem+".json" and path.stem in JOBS,"Unexpected capture name")
    return get(path),get(path.with_suffix(".log"))


def existing():
    need(not RAW.is_symlink(),"Linked raw directory")
    if not RAW.exists():
        return {}
    records = {p.stem:read_pair(p) for p in RAW.glob("*.json")}
    files = {name+suffix for name in records for suffix in (".json",".log")}
    need(files=={p.name for p in RAW.iterdir()},"Unexpected raw artifact or incomplete pair")
    return records


def take(records,paths):
    data=dict(records)
    for path in paths:
        pair=read_pair(path)
        need(data.setdefault(path.stem,pair)==pair,"Refusing to change an existing receipt")
    return data


def count(doc):
    c=doc["settings"]
    return (len(doc["records"])-1)*(c["steps"]+1)*c["width"]


def interval(doc,arm,key):
    rows=[r[key] for r in doc["records"] if r["arm"]==arm and r["round"]>=0]
    need(len(rows)==4 and all(len(x)==8 for x in rows),"Four rounds of eight singleton graphs")
    return median(sum(x) for x in rows)/(8*1e6)


def spread(doc,prior,candidate):
    values={r["round"]:{} for r in doc["records"] if r["round"]>=0}
    for r in doc["records"]:
        if r["round"]>=0:
            values[r["round"]][run.NAMES[r["arm"]]]=sum(r["wall_ns"])
    pairs=[v[prior]/v[candidate] for v in values.values()]
    need(len(pairs)==4 and median(pairs)==doc["summary"][candidate+"/"+prior]["paired"],"Round ratios")
    return f"{min(pairs):.4f}–{max(pairs):.4f}×"


def show(data):
    lines=["# AVX-512 activation reuse in single-token graphs","",
           "[Protocol](README.md) · [Native checks](native/build.log) · [Build identities](receipt.json) · "
           "[File hashes](SHA256SUMS)","",
           "The linked guard checked 233,696 FP32 scores, 180 refusals and 16 replacements at the same "
           "activation address. Eleven separate disabled-control processes declined the product.",""]
    if data:
        total=sum(count(doc) for doc in data.values())
        lines += [f"Across these captures, **{total:,} FP32 values** matched the corresponding position in "
                  "the original dispatch reference byte for byte. This counts repeated positions, warm-ups and "
                  "prefill. The timer covers only the single-token graphs.",""]
    for model,title in NAMES.items():
        tag=f"q8single62-{model}"
        first=tag+"-trace"
        clock=tag+"-time"
        if first not in data:
            continue
        trace=data[first]
        time=data.get(clock)
        rows=trace["records"]
        lines += ["## "+title,"",
                  f"[Instrumented trace](raw/{first}.json) · [Console](raw/{first}.log) · "
                  f"{count(trace):,} FP32 values compared","",
                  "The trace checks every dispatched weight matrix and output interval. Counts below are "
                  "per singleton graph. They exclude the eight-token prefill.","",
                  "| Arm | Row tickets | Activation preparations | Eight-row products |",
                  "| --- | ---: | ---: | ---: |"]
        for arm,record in enumerate(rows[1:]):
            tickets,packs,kernels=record["trace"][0]
            lines.append(f"| {TITLES[arm]} | {tickets:,} | {packs:,} | {kernels:,} |")
        lines.append("")
        if not time:
            continue
        lines += [f"[Paired clocks](raw/{clock}.json) · [Console](raw/{clock}.log) · "
                  f"{count(time):,} FP32 values compared","",
                  "Each arm runs eight singleton graphs in each of four rounds. Milliseconds are the "
                  "median of the four per-round averages.","",
                  "| Arm | Wall ms per graph | Process CPU ms per graph |",
                  "| --- | ---: | ---: |"]
        for arm,label in enumerate(TITLES):
            lines.append(f"| {label} | {interval(time,arm,'wall_ns'):.3f} | {interval(time,arm,'cpu_ns'):.3f} |")
        lines += ["","Each ratio divides the first arm’s total time by the second’s within a round. "
                  "Values above one favor the second arm. Wins count strictly shorter wall intervals "
                  "for the second arm. The range covers all four individual wall ratios. "
                  "The order columns separate rounds by which arm ran first.","",
                  "| First arm | Second arm | Paired wall (wins) | Round range | CPU | First earlier | Second earlier |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for key,res in time["summary"].items():
            b,a=key.split("/")
            labels=[TITLES[run.NAMES.index(k)] for k in (a,b)]
            lines.append(f"| {labels[0]} | {labels[1]} | {res['paired']:.4f}× ({res['wins']}/4) | {spread(time,a,b)} | "
                         f"{res['cpu']:.4f}× | {res['prior_first']:.4f}× | {res['candidate_first']:.4f}× |")
        lines.append("")
    lines += ["Physical call counts come from a separate trace executable. The timer keeps the common "
              "matrix wrapper and worker checks. Four rounds give two observations per order. "
              "These graph timings do not establish a production server speedup.",""]
    return ("\n".join(lines).rstrip()+"\n").encode()


def outputs(records,bound):
    data=validate(records,bound)
    report=show(data)
    files={name:digest(get(HERE/name)) for name in FILES}
    files.update(parse(get(HERE/"receipt.json"))["native"])
    files["summary.md"]=digest(report)
    for name,(doc,log) in records.items():
        files[f"raw/{name}.json"]=digest(doc)
        files[f"raw/{name}.log"]=digest(log)
    checks="".join(f"{h}  {name}\n" for name,h in sorted(files.items())).encode()
    return {"summary.md":report,"SHA256SUMS":checks}


def verify(records,bound):
    for name,expected in outputs(records,bound).items():
        need(get(HERE/name)==expected,"Changed "+name)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,help="Check native headers and source files in this checkout")
    p.add_argument("--complete",action="store_true",help="Require trace and timing records for both models")
    p.add_argument("--add",nargs="+",default=[],type=Path,help="Complete JSON captures with adjoining console logs")
    a=p.parse_args()
    bound=check_native(a.source)
    old=existing()
    if old or (HERE/"SHA256SUMS").exists() or (HERE/"summary.md").exists():
        verify(old,bound)
    new=take(old,a.add)
    need(not a.complete or set(new)==set(JOBS),"Missing real-model captures")
    if new.keys()!=old.keys():
        outputs_new=outputs(new,bound)
        RAW.mkdir(exist_ok=True)
        for key in new.keys()-old.keys():
            for ext,raw in zip((".json",".log"),new[key]):
                with (RAW/(key+ext)).open("xb") as out:
                    out.write(raw)
        for name,raw in outputs_new.items():
            tmp=HERE/(name+".new")
            with tmp.open("xb") as out:
                out.write(raw)
            tmp.replace(HERE/name)
        verify(existing(),bound)
    print("Verified native guards and",len(new),"model captures")


if __name__=="__main__":
    main()
