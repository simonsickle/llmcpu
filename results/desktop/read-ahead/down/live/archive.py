"""Audit and append the frozen Linux GPT-OSS demand diagnostics without running a model."""
import argparse
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
import importlib.util
from io import StringIO
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
NATIVE=next(d for d in (HERE.parent,HERE.parent/"study") if (d/"candidate.patch.gz").is_file())
RAW=HERE/"raw"
SOURCE=HERE/"source"
RECEIPTS=HERE/"receipts"
BUILD="014fa4763ec1af019c880a9cf6c47042eeb8b78f500a240ab810a84ccdb1970c"
MODEL="27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
BINS={"check-desktop-logits":"37cc706d8ecf574f6698f13d021485d67354500859b7ab14ac18f286d862c5bb",
      "llama-server":"6ed77d53bdc50d62c5eb7157a08ae25a279d4a53313d28e8bad45fbfb5d1a961"}
BASELINES={f"demand75-baseline-{task}" for task in ("code","short","tiny")}
ALL=BASELINES|{s.replace("-baseline-","-compare-") for s in BASELINES}|{"demand75-full","demand75-decode"}
MANIFEST=HERE/"manifest.json"
SUMMARY=HERE/"summary.md"
CHECKSUMS=HERE/"SHA256SUMS"


def need(test,msg):
    if not test:raise ValueError(msg)


def sha(raw):
    return sha256(raw).hexdigest()


def parse(raw):
    def pairs(rows):
        obj=dict(rows)
        need(len(obj)==len(rows),"Repeated JSON field")
        return obj
    def number(v):
        n=float(v)
        need(math.isfinite(n),"Nonfinite JSON number")
        return n
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=number,parse_float=number)


def encode(obj):
    return (json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def eq(a,b,label):
    need(encode(a)==encode(b),label)


def hashes(folder):
    return {p.name:sha(p.read_bytes()) for p in folder.iterdir() if p.is_file()}


def seal():
    files=[p for p in HERE.rglob("*") if p.is_file() and p!=CHECKSUMS and "__pycache__" not in p.parts]
    return "".join(f"{sha(p.read_bytes())}  {p.relative_to(HERE)}\n" for p in sorted(files)).encode()


def logbook(path,steps,labels,final):
    lines=iter(path.read_text().splitlines())
    for label in labels:
        need(re.fullmatch(r"\d\d:\d\d:\d\d demand75 "+label,next(lines,"")),"Build stage "+label)
        for expected in steps[label+".log"].splitlines()[-2:]:
            need(next(lines,None)==expected[:153],"Wrong console for "+label)
    need(re.fullmatch(final,next(lines,"")) and next(lines,None) is None,"Unexpected build end")


def build(bin_dir=None):
    payload=(HERE/"build.json").read_bytes()
    need(sha(payload)==BUILD,"Wrong build")
    meta=parse(payload)
    eq(meta["source"],hashes(SOURCE),"Different controller source")
    eq(meta["receipts"],hashes(RECEIPTS),"Build receipt drift")
    for name in ("base","tree"):
        value=(RECEIPTS/name).read_text().strip()
        need(value==meta[name]==(NATIVE/"raw"/name).read_text().strip(),name)
    for name,file in (("author","candidate.patch.gz"),("applied","raw/release.patch.gz")):
        need(sha(gzip.decompress((NATIVE/file).read_bytes()))==meta[name],"Wrong "+name+" patch")
    candidate=(SOURCE/"candidate.json").read_bytes()
    need(candidate==(NATIVE/"candidate.json").read_bytes(),"Candidate differs from the native study")
    source=parse(candidate)
    need(source["base"]==meta["base"] and source["patch"]==meta["author"],"Invalid source pins")
    steps=parse(gzip.decompress((RECEIPTS/"steps.json.gz").read_bytes()))
    eq(meta["logs"],{k:sha(v.encode()) for k,v in steps.items()},"Altered build step")
    logbook(RECEIPTS/"priority-pre.log",steps,["python","hash"],"Preflight complete")
    labels="hash park sync compile version guard wide-marker demand-marker identity window-build window blocks-build blocks ungrouped kv512 binaries"
    logbook(RECEIPTS/"priority-build.log",steps,labels.split(),r"\d\d:\d\d:\d\d demand75 complete")
    for key in ("version.log","identity.log","demand-marker.log"):
        need(steps[key]==(RECEIPTS/key).read_text(),key)
    need("88405c1af" in steps["version.log"] and "CMAKE_BUILD_TYPE=Release" in steps["compile.log"],
         "Compiler or upstream mismatch")
    need(steps["identity.log"]==f'Verified 7 overlay files {meta["author"]}\n' and
         sorted(steps["sync.log"].splitlines())==sorted(source["after"]),"Missing overlay file")
    need("LLMCPU_RAW_DOWN_TIME" in steps["demand-marker.log"] and
         "LLMCPU_RAW_DOWN\n" in steps["demand-marker.log"] and
         "llmcpu raw down " in steps["demand-marker.log"],"Missing marker")
    manifest=""
    for name,h in BINS.items():
        need("Linking CXX executable bin/"+name in steps["compile.log"],"No link step for "+name)
        manifest+=f"{h}  build/demand75/{name}\n"
        if bin_dir is not None:need(sha((bin_dir/name).read_bytes())==h,"Wrong executable "+name)
    need((RECEIPTS/"binaries.sha256").read_text()==manifest,"Wrong executable hashes")
    return meta


def restore(dst):
    dst.mkdir()
    for item in SOURCE.iterdir():
        (dst/item.name).write_bytes(item.read_bytes())
    (dst/"candidate.patch").write_bytes(gzip.decompress((NATIVE/"candidate.patch.gz").read_bytes()))


def read_history(repo,target,base):
    pins=parse((SOURCE/"sources.json").read_bytes())
    requests="".join(base+":"+key+"\n" for key in pins)
    data=subprocess.check_output(["git","-C",repo,"cat-file","--batch"],input=requests.encode())
    for name,h in pins.items():
        head,data=data.split(b"\n",1)
        oid,kind,n=head.split()
        body=data[:int(n)]
        need(kind==b"blob" and data[int(n):int(n)+1]==b"\n" and sha(body)==h,"History drift "+name)
        need(sha(b"blob "+n+b"\0"+body)==oid.decode(),"Wrong Git blob "+name)
        out=target/name
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(body)
        data=data[int(n)+1:]
    need(not data,"Extra history records")


def helpers(tmp,repo,meta,history,source):
    driver=tmp/"driver"
    restore(driver)
    if history:
        subprocess.run([sys.executable,"-BS",NATIVE/"verify.py","--history","--repo",repo],check=True)
        read_history(repo,tmp/"inputs",meta["base"])
        repo=tmp/"inputs"
    spec=importlib.util.spec_from_file_location("diagnostic",driver/"diagnose.py")
    d=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    d.files(repo,False)
    if source:d.files(source,True)
    sys.path.insert(0,str(repo/"scripts"))
    import bench_gguf_reads as b
    return d,b,repo


def name_for(spec,name):
    phase=spec["phase"]
    scores=phase in ("full","decode")
    need(scores or phase in ("baseline","compare"),"Unexpected phase")
    need((scores and spec["prompt"] is None) or
         (not scores and spec["prompt"] in ("code","short","tiny")),"Question mismatch")
    base="demand75-"+phase+("" if scores else "-"+spec["prompt"])
    need(base in ALL and type(spec["drop_gguf"]) is bool,"Unexpected capture")
    need(name in (base,base+("-cold" if spec["drop_gguf"] else "-warm")),"Name or cache setting drift")
    expected=BINS["check-desktop-logits" if scores else "llama-server"]
    need(spec["binary_sha256"]==expected and spec["model_sha256"]==MODEL,"Different executable or GGUF")
    return scores


def inspect(h,name,body,log):
    d,b,repo=h
    doc=parse(body)
    need(set(doc)=={"config","arms"},"Unexpected capture fields")
    spec=doc["config"]
    scores=name_for(spec,name)
    d.check(b,repo,doc)
    output=StringIO()
    with redirect_stdout(output):d.show(doc)
    need(output.getvalue().encode()==log,"Console drift "+name)
    rows=[]
    for arm,row in doc["arms"].items():
        stats=row["summary"]
        need(type(row["resident"]) is int and 0<=row["resident"]<=2956438,"Invalid residency")
        if scores:
            need(row["scores"]["logits"]==(91696128 if spec["phase"]=="full" else 3217408),"Score count")
        else:
            need(row["first"]["ttft_s"]<=row["first"]["wall_s"]<=row["launch"]["wall_s"] and
                 row["first"]["ttft_s"]<=row["launch"]["ttft_s"],"Invalid startup times")
        if "groups" not in stats:continue
        groups=stats["groups"]
        if not scores:groups=groups[:1]
        totals={k:sum(g[k] for g in groups) for k in d.FIELDS if k!="clocks"}
        if not scores:
            totals.update(ttft_s=row["first"]["ttft_s"],fraction=stats["first_down_fraction"],
                          repeat_down_ns=stats["groups"][8]["down_ns"])
        rows.append(dict(arm=arm,**totals))
    return dict(body_sha256=sha(body),log_sha256=sha(log),bytes=len(body),
                phase=spec["phase"],prompt=spec["prompt"],drop=spec["drop_gguf"],rows=rows)


def paths(name):
    need(re.fullmatch(r"demand75-[a-z-]+",name),"Invalid capture name")
    return RAW/(name+".json.gz"),RAW/(name+".log")


def summary(records):
    lines=["# GPT-OSS down-projection diagnostics","",
           "[Protocol](README.md) · [Build identities](build.json) · [All captures](manifest.json)","",
           "Each request row describes the first graph of an eight-token answer. First-pair time covers the gate and up submissions together. Down time covers the last projection. Both clocks run on worker zero for eligible layers and include page checks. TTFT starts with the request after setup. The last column shows down time on the repeated prompt.","",
           "These times measure the cost of submitting advice. They cannot establish a speedup or how much work can overlap.","",
           "| Capture | Mode | Cache before launch | Eligible | Cold | Deferred | First pair ms | Down ms | Request TTFT ms | Down / TTFT | Repeat down ms |",
           "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    score_rows=[]
    for name,r in sorted(records.items()):
        link=f"[{name.removeprefix('demand75-')}](raw/{name}.json.gz)"
        cache="Dropped" if r["drop"] else "Retained"
        for s in r["rows"]:
            mode=s["arm"]
            if r["phase"] in ("full","decode"):
                size=91696128 if r["phase"]=="full" else 3217408
                score_rows.append(f"| {link} | {mode} | {cache} | {size:,} | {s['eligible']} | {s['cold']} | {s['finished']} |")
            else:
                lines.append(f"| {link} | {mode} | {cache} | {s['eligible']} | {s['cold']} | {s['finished']} | "
                             f"{s['first_ns']/1e6:.3f} | {s['down_ns']/1e6:.3f} | {s['ttft_s']*1e3:.2f} | "
                             f"{100*s['fraction']:.3f}% | {s['repeat_down_ns']/1e6:.3f} |")
    if score_rows:
        lines.extend(["","## Full-vocabulary checks","",
                      "Counts cover all checker graphs per arm. A zero in the last column means no deferred submission was observed.","",
                      "| Capture | Mode | Cache | FP32 values | Eligible | Cold | Deferred |",
                      "| --- | --- | --- | ---: | ---: | ---: | ---: |",*score_rows])
    lines.extend(["","The ordinary reader in comparison and score runs has no diagnostic clocks. Only instrumented arms have rows above. Each [console log](raw/) is paired with its compressed JSON by exact basename.",""])
    return "\n".join(lines).encode()


def check(h,complete=False,all_runs=False):
    need(CHECKSUMS.read_bytes()==seal(),"Archive checksum drift")
    index=parse(MANIFEST.read_bytes())
    need(index["build_sha256"]==BUILD and set(index)=={"build_sha256","reports"},"Different build")
    records=index["reports"]
    expected=set()
    for name,receipt in records.items():
        report,log=paths(name)
        expected.update((report,log))
        actual=inspect(h,name,gzip.decompress(report.read_bytes()),log.read_bytes())
        eq(receipt,actual,"Summary drift "+name)
    need(set(RAW.iterdir())==expected,"Missing capture or extra file")
    need(SUMMARY.read_bytes()==summary(records),"Stale table")
    if complete:need(BASELINES<=set(records),"Missing baseline")
    if all_runs:need(ALL<=set(records),"Missing diagnostic arm")
    return index


def write(index):
    MANIFEST.write_bytes(encode(index))
    SUMMARY.write_bytes(summary(index["reports"]))
    CHECKSUMS.write_bytes(seal())


def add(h,index,inputs):
    records=index["reports"]
    pending={}
    for f in inputs:
        name=f.stem
        report,log=paths(name)
        need(f.suffix==".json" and name not in pending and name not in records and
             not report.exists() and not log.exists(),"Repeated capture "+name)
        raw=f.read_bytes()
        console=f.with_suffix(".log").read_bytes()
        pending[name]=inspect(h,name,raw,console),gzip.compress(raw,mtime=0),console
    for name,(receipt,compressed,console) in pending.items():
        report,log=paths(name)
        with report.open("xb") as out:out.write(compressed)
        with log.open("xb") as out:out.write(console)
        records[name]=receipt
    write(index)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--history",action="store_true",help="Restore original helpers in temporary storage from Git")
    p.add_argument("--source",type=Path,help="Check candidate source root")
    p.add_argument("--bin-dir",type=Path,help="Require exact measured server and checker files")
    p.add_argument("--complete",action="store_true",help="Require all three baseline records")
    p.add_argument("--require-all",action="store_true",help="Require all baselines, both score checks and all comparisons")
    p.add_argument("--prepare",type=Path,help="Restore unmodified driver source to a new folder")
    p.add_argument("--add",type=Path,nargs="+",help="Append new original JSON and matching console logs")
    a=p.parse_args()
    meta=build(a.bin_dir)
    with TemporaryDirectory() as q:
        h=helpers(Path(q),a.repo.resolve(),meta,a.history,a.source)
        index=check(h)
        if a.add:add(h,index,a.add)
        index=check(h,a.complete,a.require_all)
    if a.prepare:restore(a.prepare)
    print("Verified demand75 build and",len(index["reports"]),"diagnostic captures")


if __name__=="__main__":main()
