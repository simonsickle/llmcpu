"""Seal only measured quad replays, their corresponding clocks and unedited logs."""
import argparse
import gzip
import io
import json
from pathlib import Path
import re

import compare as c
from compare import HERE, eq, need, r

CORE = (*c.FILES,"compare.py","archive.py","test_compare.py","test_archive.py","README.md","fresh.py")
RAW = HERE/"raw"
MANIFEST = HERE/"manifest.json"
SHA = HERE/"SHA256SUMS"
TABLE = HERE/"summary.md"


def packed(data):
    buf=io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as out:
        out.write(data)
    blob=buf.getvalue()
    need(gzip.decompress(blob)==data,"Failed compression")
    return blob


def rendered(doc):
    cfg=doc["settings"]
    lines=[f"All three paths matched for {cfg['lengths']} at all {r.STEPS} steps"]
    if cfg["check"]:
        if doc["primary_sha256"]:
            lines.append("Matched scores linked to earlier upstream comparison "+doc["primary_sha256"])
        else:
            lines.extend(f"Fresh upstream comparison {n} {r.STEPS*r.WIDTH} values" for n in cfg["lengths"])
        s=doc["summary"]
        lines.append(f"PASS {s['values_per_arm']} FP32 per arm, {s['upstream_fp32']} linked to b13171")
    else:
        for n,stats in doc["summary"].items():
            for metric,data in stats.items():
                lines.append(f"{n} {metric} ms per token "+json.dumps(data["median_ms"],sort_keys=True))
                for key,s in data.items():
                    if key=="median_ms":
                        continue
                    lines.append(f"{key} {s['paired']:.4f}x {s['wins']}/12 wins, first "
                                 f"{s['baseline_first']:.4f}x second {s['candidate_first']:.4f}x, "
                                 f"total {s['combined']:.4f}x")
        lines.append("PASS balanced singleton triplets with exact score comparisons")
    return ("\n".join(lines)+"\n").encode()


def summary(records):
    lines=["# Four-head AVX-512 attention on Qwen3 4B", "",
           "[Method and reproduction](README.md) · [Artifact identities](manifest.json)", "",
           "The native guard matched 149,760 partial values per arm over 36 worker chunks, including "
           "all-masked ranges and masked KV rows filled with NaNs. "
           "Ten negative settings declined the experiment.", ""]
    checked=[(k,v) for k,v in records.items() if v["settings"]["check"]]
    timed=[(k,v) for k,v in records.items() if not v["settings"]["check"]]
    if checked:
        lines.extend(["## Integrated score comparisons", "",
                      "| Capture | Prefix IDs | FP32 per arm | b13171 FP32 | Reference |",
                      "| --- | --- | ---: | ---: | --- |"])
        for label,doc in checked:
            s=doc["summary"]
            lengths=" and ".join(f"{v:,}" for v in doc["settings"]["lengths"])
            how="[Earlier proof](raw/primary.json.gz)" if doc["primary_sha256"] else "Fresh replay"
            lines.append(f"| [{label}](raw/{label}.json.gz) | {lengths} | {s['values_per_arm']:,} | "
                         f"{s['upstream_fp32']:,} | {how} |")
        lines.extend(["","The local count includes one shared final prompt vector per length. "
                      "The independent reference covers all 16 following full-vocabulary vectors.",""])
    if timed:
        lines.extend(["## Model execution per singleton", "",
                      "Milliseconds are medians of per-trial means. Ratios compare times within triplets. "
                      "A ratio above one favors the four-head candidate. The two order columns give the "
                      "plain-first and four-head-first median ratios for the plain comparison.", "",
                      "| Log | Prefix | Plain ms | Pair ms | Four ms | Plain / four | Wins | Plain first | "
                      "Four first | Pair / four | Wins |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for label,doc in timed:
            for n,stats in doc["summary"].items():
                w=stats["wall_ns"]
                ms=w["median_ms"]
                a,b=w["plain_over_quad"],w["pair_over_quad"]
                lines.append(f"| [{label}](raw/{label}.log) | {int(n):,} | {ms['plain']:.3f} | "
                             f"{ms['pair']:.3f} | {ms['quad']:.3f} | {a['paired']:.4f}× | {a['wins']}/12 | "
                             f"{a['baseline_first']:.4f}× | {a['candidate_first']:.4f}× | "
                             f"{b['paired']:.4f}× | {b['wins']}/12 |")
        lines.extend(["","Each log also includes CPU time, both order splits and combined ratios. The process "
                      "was warm. Prompt work, startup, checking and delivery lie outside these intervals.",""])
    return "\n".join(lines).encode()


def valid_label(label):
    need(re.fullmatch("[a-zA-Z0-9_-]+",label) and label!="primary","Invalid capture label")


def generate(native, inputs):
    c.verify_build(native)
    guard=r.hashes(c.gen.BASE.parent/"receipts/guard/binary.sha256")
    eq(native["inputs"]["build/kvwide65/kvwide.o"],guard["kvwide.o"],"Different paired object")
    entries,documents={},{}
    primary=None
    pending=set(inputs)
    if "primary.json.gz" in inputs:
        primary=gzip.decompress(inputs["primary.json.gz"])
        pending.remove("primary.json.gz")
        need(r.read(primary)["settings"]["check"] is True,"Earlier proof required")
        r.verify(r.read(primary))
    seen={}
    for name,blob in sorted(inputs.items()):
        if not name.endswith(".json.gz") or name=="primary.json.gz":
            continue
        label=name.removesuffix(".json.gz")
        valid_label(label)
        log_name=label+".log"
        need(log_name in inputs,"Missing console "+label)
        raw=gzip.decompress(blob)
        h=r.sha(raw)
        need(h not in seen,"Duplicate trajectory")
        seen[h]=raw
        doc=r.read(raw)
        eq(doc["build"],native,"Changed native build")
        documents[label]=doc
        pending.difference_update((name,log_name))
        entries[label]=dict(sha256=h,bytes=len(raw),compressed_sha256=r.sha(blob),
                            log_sha256=r.sha(inputs[log_name]),proof_sha256=doc["proof_sha256"],
                            primary_sha256=doc["primary_sha256"])
    need(not pending,"Unexpected files in raw directory")
    for label,doc in documents.items():
        digest=doc["proof_sha256"]
        need(not digest or digest in seen,"Prior score check absent")
        c.verify(doc,seen.get(digest),primary if doc["primary_sha256"] else None)
        need(rendered(doc)==inputs[label+".log"],"Different console "+label)
    if primary:
        need(any(d["primary_sha256"] for d in documents.values()),"Unused earlier proof")
    root=dict(build=native,controller=r.digest(HERE/"compare.py"),captures=entries)
    generated={"manifest.json":(json.dumps(root,indent=2,allow_nan=False)+"\n").encode(),
               "summary.md":summary(documents)}
    names={k:r.digest(HERE/k) for k in CORE}
    names.update({"raw/"+k:r.sha(v) for k,v in inputs.items()})
    names.update({k:r.sha(v) for k,v in generated.items()})
    generated["SHA256SUMS"]="".join(f"{v}  {k}\n" for k,v in sorted(names.items())).encode()
    return generated,documents


def existing():
    need(MANIFEST.is_file() and SHA.is_file() and TABLE.is_file(),"Uninitialized archive")
    raw={p.name:p.read_bytes() for p in RAW.iterdir()} if RAW.exists() else {}
    native=r.read(MANIFEST.read_bytes())["build"]
    generated,docs=generate(native,raw)
    for name,data in generated.items():
        need((HERE/name).read_bytes()==data,"Changed "+name)
    return native,raw,docs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",type=Path,help="Original build directory for a native-only release")
    parser.add_argument("--add",type=Path,nargs="+")
    parser.add_argument("--primary",type=Path)
    parser.add_argument("--complete",action="store_true")
    args=parser.parse_args()
    if args.native or args.add:
        if MANIFEST.exists():
            native,old,_=existing()
        else:
            need(not RAW.exists() and not SHA.exists() and not TABLE.exists(),"Partially initialized archive")
            native=c.build(args.native) if args.native else r.read(args.add[0].read_bytes())["build"]
            old={}
        if args.native:
            eq(c.build(args.native),native,"Different native release")
        incoming=old.copy()

        def put(name,data):
            if name in incoming:
                need(incoming[name]==data,"Changed input "+name)
            else:
                incoming[name]=data
        if args.primary:
            source=args.primary.read_bytes()
            put("primary.json.gz",packed(gzip.decompress(source) if args.primary.suffix==".gz" else source))
        for source in args.add or []:
            need(source.suffix==".json","Use capture JSON with the matching console")
            valid_label(source.stem)
            put(source.name+".gz",packed(source.read_bytes()))
            put(source.stem+".log",source.with_suffix(".log").read_bytes())
        generated,_=generate(native,incoming)
        if incoming:
            RAW.mkdir(exist_ok=True)
        for name,body in incoming.items():
            if name not in old:
                with (RAW/name).open("xb") as f:
                    f.write(body)
        for name,body in generated.items():
            (HERE/name).write_bytes(body)
    native,_,reports=existing()
    if args.complete:
        need(any(not doc["settings"]["check"] and doc["settings"]["lengths"]==list(c.LENGTHS)
                 for doc in reports.values()),"Need the two-length timing report and proof")
    print("Verified",native["binary"]["quad"],"and",len(reports),"captures")


if __name__=="__main__":
    main()
