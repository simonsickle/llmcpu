"""Append exact server captures to this directory or verify the compressed archive."""
import argparse
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

import protocol as p
from protocol import req,need,equal

HERE=p.HERE
KNOWN={"README.md","preflight.py","pack.py","test_protocol.py",*p.DRIVERS}
INDEX={"summary.md","captures.json","SHA256SUMS"}


def sha(data):
    return sha256(data).hexdigest()


def transcript(doc,h):
    buf=StringIO()
    with redirect_stdout(buf):
        if doc["kind"]=="proof":
            for arm,run in doc["fixed"].items():
                print("fixed",arm,run["values"]["logits"],"Granite markers",len(run["granite"]))
        for t in doc["trials"]:
            print(t["round"],t["arm"],"verified",*[r["case"] for r in t["requests"]])
        if doc["kind"]=="proof":
            for case,r in doc["replay"].items():
                print("replay",case,r["values"]["logits"],"scores")
        p.show(doc)
        print("PASS",h)
    return buf.getvalue().encode()


def markdown(reports):
    out=["# Mapped Granite CPU server measurements","",
         "[Method](README.md) · [Capture digests](captures.json) · [Verifier](pack.py)","",
         "Each worker count passed three one-slot launches of five text requests each. "
         "The default, rows-only and fused arms matched the historical mapped reference "
         "on every output ID, answer digest and complete vocabulary row digest. "
         "Each arm also matched the independent upstream checker on the fixed inputs. "
         "A separate upstream replay covered every distinct continuation after the first output.","",
         "| Workers | Fixed scores per arm | HTTP scores per arm | Upstream continuation scores | Fused Q4_K layers | Fused Q6_K layers |",
         "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    timed=[]
    for n in p.CPUS:
        item=reports.get(f"{n}-proof")
        if not item:
            continue
        doc=item[0]
        fixed=doc["fixed"]["upstream"]["values"]["logits"]
        fused=doc["trials"][-1]
        http=sum(map(len,fused["scores"].values()))*p.s.WIDTH
        steps=sum(x["values"]["logits"] for x in doc["replay"].values())
        trace=fused["trace"]
        out.append(f"| [{n}](raw/{n}-proof.json.gz) | {fixed:,} | {http:,} | {steps:,} | "
                   f"{trace['q4']:,} | {trace['q6']:,} |")
        if f"{n}-time" in reports:
            timed.append(n)
    if timed:
        out.extend(["","## Eight process pairs per worker count","",
            "Times are medians in milliseconds. Ratios divide rows-only time by fused time in each pair. "
            "A ratio above one favors fusion. The two order columns each use four pairs. "
            "Sequence time sums five request intervals, excluding setup and work between requests. "
            "The post-first interval subtracts first-token latency in each request. "
            "Launch to end starts with server setup and includes gaps between requests.",""])
    for n in timed:
        table=reports[f"{n}-time"][0]["summary"]
        out.extend([f"### {n} CPU workers","",
             f"[Requests and all clocks](raw/{n}-time.json.gz) · [Console](raw/{n}-time.log.gz)","",
             "| Request | Interval | Rows ms | Fused ms | Median ratio | Wins | Rows first | Fused first | Combined ratio |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for case in ("sequence",req.COLD,*req.WARM,p.s.LATE):
            for key,title in (("setup_ms","Setup"),("launch_to_end_ms","Launch to end"),
                    ("wall_ms","Request"),("ttft_ms","First token"),("after_first_ms","Post-first"),
                    ("itl_p95_ms","p95 gap")):
                if key not in table[case]:
                    continue
                r=table[case][key]
                out.append(f"| {case} | {title} | {r['rows_ms']:.2f} | {r['pipe_ms']:.2f} | "
                           f"{r['paired']:.3f}× | {r['wins']}/{r['pairs']} | {r['rows_first']:.3f}× | "
                           f"{r['pipe_first']:.3f}× | {r['combined']:.3f}× |")
        out.append("")
    return ("\n".join(out).rstrip()+"\n").encode()


def parse(data):
    doc=json.loads(data,object_pairs_hook=req.unique)
    name=f"{doc['config']['threads']}-{doc['kind']}"
    need(re.fullmatch("[24]-(proof|time)",name),"Unknown capture type")
    return name,doc,sha(data)


def records(raw,complete):
    reports,index={},{}
    for path in sorted(raw):
        need(re.fullmatch(r"raw/[24]-(proof|time)\.(json|log)\.gz",path),"Unknown archive member")
        if path.endswith(".log.gz"):
            continue
        data=gzip.decompress(raw[path])
        name,doc,h=parse(data)
        need(path==f"raw/{name}.json.gz" and name not in reports,"Capture identity")
        reports[name]=(doc,h)
        log=gzip.decompress(raw[f"raw/{name}.log.gz"])
        need(log==transcript(doc,h),"Console changed "+name)
        index[name]=dict(json_sha256=h,log_sha256=sha(log),server=doc["files"]["server"],
                         checker=doc["files"]["checker"],upstream=doc["files"]["upstream"])
    need(reports and len(raw)==2*len(reports),"Empty or orphaned capture")
    need(not complete or len(reports)==4,"Incomplete worker coverage")
    first=next(iter(reports.values()))[0]["files"]
    for name,(doc,h) in reports.items():
        equal(first,doc["files"],"Different binaries or sources between worker counts")
        proof=() if doc["kind"]=="proof" else reports[f"{doc['config']['threads']}-proof"]
        p.verify(doc,*proof)
    return dict({"captures.json":(json.dumps(index,sort_keys=True,indent=2)+"\n").encode(),
                 "summary.md":markdown(reports)})


def build(raw,complete):
    generated=records(raw,complete)
    files={k:(HERE/k).read_bytes() for k in KNOWN}
    sealed={**files,**generated,**raw}
    generated["SHA256SUMS"]="".join(f"{sha(data)}  {k}\n" for k,data in sorted(sealed.items())).encode()
    return generated


def check(complete):
    present={str(f.relative_to(HERE)) for f in HERE.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    raw={k:(HERE/k).read_bytes() for k in present if k.startswith("raw/")}
    equal(sorted(present),sorted(set(raw)|KNOWN|INDEX),"File coverage")
    for name,data in build(raw,complete).items():
        need(data==(HERE/name).read_bytes(),"Changed archive "+name)
    return raw


def append(captures,complete):
    raw={}
    if (HERE/"SHA256SUMS").exists():
        raw=check(False)
    else:
        need(not any((HERE/k).exists() for k in (*INDEX,"raw")),"Partial archive present")
    new={}
    for path in captures:
        data=path.read_bytes()
        name,doc,h=parse(data)
        log=path.with_suffix(".log").read_bytes()
        need(path.suffix==".json" and log==transcript(doc,h),"Invalid JSON or transcript")
        for ext,body in (("json",data),("log",log)):
            key=f"raw/{name}.{ext}.gz"
            need(key not in raw and key not in new,"Already captured "+key)
            new[key]=gzip.compress(body,mtime=0)
    docs=build(raw|new,complete)
    (HERE/"raw").mkdir(exist_ok=True)
    for name,data in new.items():
        with (HERE/name).open("xb") as f:
            f.write(data)
    for name,data in docs.items():
        (HERE/name).write_bytes(data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add",nargs="+",type=Path)
    parser.add_argument("--complete",action="store_true")
    args=parser.parse_args()
    if args.add:
        append(args.add,args.complete)
    raw=check(args.complete)
    print("Verified",len(raw)//2,"complete server captures, controls, digests and transcribed clocks.")


if __name__=="__main__":
    main()
