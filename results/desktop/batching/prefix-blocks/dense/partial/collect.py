"""Verify the linked build and replay partial-prefix checks and timings, including the logs."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

import partial as t

HERE = Path(__file__).resolve().parent
REFERENCE = Path("results/desktop/qwen-commands/launch.sha256")
ROOT = next(p for p in HERE.parents if (p/"results/desktop/batching/prefix-blocks/audit.py").is_file())
MODELS = {"q3":"qwen3-4b","q2":"qwen2.5-1.5b"}
CASES = {f"{tag}-{phase}":(tag,phase) for tag in MODELS for phase in ("check","avx2","time")}
TOOLS = ("README.md","collect.py","test_collect.py","partial.py","test_partial.py","link.py",
         "patch.py","cases.inc","limit.cpp")
INPUTS = {"pins":"launch.sha256","before":"before.sha256","after":"after.sha256",
          "patch":"release.patch.gz","link":"link.json","limit":"limit.log"}
GENERATED = ("captures.json","summary.md","SHA256SUMS")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def replay_patch(root,before,after,delta):
    with TemporaryDirectory() as work:
        versions = [Path(work)/tag for tag in ("recorded","generated")]
        for k,h in before.items():
            data = sp.check_output(["git","show",root+":"+k],cwd=ROOT)
            need(digest(data)==h,"Wrong base file "+k)
            for version in versions:
                p = version/k
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(data)
        script = HERE/"patch.py" if (HERE/"patch.py").is_file() else HERE.parent/"partial/patch.py"
        patch = Path(work)/"candidate.patch"
        sp.run([sys.executable,"-BS",script,versions[1],patch],check=True)
        for version,body in zip(versions,(delta,patch.read_bytes()),strict=True):
            sp.run(["git","apply","--no-index","--whitespace=error-all","-"],cwd=version,input=body,check=True)
            files = {str(p.relative_to(version)):digest(p.read_bytes()) for p in version.rglob("*") if p.is_file()}
            need(files==after,"Unexpected patch result "+version.name)


def native_counts():
    # A hit needs 32 shared positions and at least 64 left on each side.
    # In the first sweep both tail lengths must be in [96,256]. For each
    # such pair the two calls with common=min(a,b) or common=b both hit.
    edges = [e+d for e in range(0,257,32) for d in (-1,0,1)]
    tails = range(96,257)
    hits = 8*len(tails)*sum(2+sum(32<=c<=b for c in edges) for b in tails)
    # Two zero tails at a positive block boundary share the previous
    # block. Offsets -1 and 0, min(a,b) and b all allow partial reuse.
    hits += 7*4
    prior = (0,1,63,64,96,256,511,512,513,741,768,769,2048,2049,4096)
    current = (0,64,256,480,512,742,769,770,2048,2049,4096)
    for start in range(0,2048,256):
        for n in prior:
            for m in current:
                if n-start in tails and m-start in tails:
                    # All common lengths in [start+32,m] qualify.
                    hits += m-start-31
    cases = 8*258*258*(len(edges)+2)+len(prior)*sum(m+1 for m in current)
    return cases,hits


def manifest(meta,link,source=None,history=False):
    total,hits = native_counts()
    need(meta["limit.log"]==f"PASS {total} dense prompt cuts, {hits} partial hits\n".encode(),
         "Unexpected native test transcript")
    pins = meta["launch.sha256"]
    launch = t.identity(pins)
    ref = t.table((ROOT/REFERENCE).read_bytes())
    parent = {k:h for k,h in ref.items() if not k.startswith(("build/","driver/"))}
    need(len(parent)==352 and parent==t.baseline(),"Combined source manifest")
    edited = set(t.CHANGED)
    need(len(edited)==7 and edited<=parent.keys(),"Expected seven edits")
    before = {k:parent[k] for k in edited}
    after = {k:launch[k] for k in edited}
    for label,items in (("before",before),("after",after)):
        need(meta[label+".sha256"]==t.ledger(items),"Changed "+label+" hashes")
    need(all(before[k]!=after[k] for k in edited),"Unchanged file")
    record = json.loads(meta["link.json"])
    root = record["root"]
    need(re.fullmatch("[a-f0-9]{64}",root),"Expected the original SHA-256 revision")
    server = launch["build/linux/bin/llama-server"]
    need(record["products"]["bin/llama-server"]==server and
         record["products"]["control"]==ref["build/linux/bin/llama-server"] and
         record["products"]["control"]!=server,"Different native binary")
    need(record["changed"]==after and record["source"]==digest(t.ledger(parent|after)),"Wrong source or build")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(record["patch"]==digest(delta),"Different source patch")
    headers = [line for line in delta.decode().splitlines() if line.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in sorted(edited)],"Patch edits different files")
    need(link.read_bytes()==meta["link.json"],"Link record mismatch")
    verifier = HERE/"link.py" if (HERE/"link.py").is_file() else HERE.parent/"link.py"
    sp.run([sys.executable,"-BS",verifier,link],check=True)
    if source:
        need(t.snapshot(source.resolve())==pins,"Different source export or server")
    if history:
        replay_patch(root,before,after,delta)
    return dict(base=root,server=server,manifest=digest(pins),patch=digest(delta),
                source=record["source"],link=digest(meta["link.json"]),
                native=dict(cases=total,partial_hits=hits,transcript=digest(meta["limit.log"])))


def name(key,ext):
    return "partial116-"+key+"."+ext


def pair(path):
    rejected = path.with_suffix(".rejected.json")
    need(path.name in {name(k,"json") for k in CASES} and not rejected.exists() and not rejected.is_symlink(),
         "Unknown or rejected comparison")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def replay(raw,pins):
    keys = [key for key in CASES if name(key,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown raw file")
    captures = {}
    for key in keys:
        tag,phase = CASES[key]
        refs = []
        if phase=="time":
            for mode in ("check","avx2"):
                proof = f"{tag}-{mode}"
                need(proof in captures,"Missing "+proof)
                refs.append(raw[name(proof,"json")])
        doc = t.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["context"]==2048 and doc["config"]["model"]==MODELS[tag],
             "Model, context or phase mismatch")
        need(t.console(doc)==raw[name(key,"log")],"Console transcript mismatch "+key)
        captures[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                             summary=doc["summary"])
    return captures


def report(captures):
    lines = ["# Reusing part of a prompt block on dense Qwen models","",
             "[Method](README.md) · [Statistics](captures.json) · [Build](link.json) · [Launch manifest](launch.sha256)","",
             "A reuses complete 256-token blocks. B can reuse additional groups of 32 tokens. "
             "Each queue has three questions, with no cache hit on the first question. "
             "Counts cover the entire queue. The FP32 total counts vocabulary scores for one setting.","",
             "| Check | Log | Model | Input IDs | Reused A | Reused B | Evaluated A | Evaluated B | Output IDs | FP32 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,record in captures.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = record["summary"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | {MODELS[tag]} | "
                     f"{s['inputs']:,} | {s['cached']['blocks']:,} | {s['cached']['partial']:,} | "
                     f"{s['evaluated']['blocks']:,} | {s['evaluated']['partial']:,} | {s['output_ids']:,} | "
                     f"{s['fp32_per_arm']:,} |")
    lines.extend(["","Each check compares output IDs and score digests within one CPU setting."])
    for tag,model in MODELS.items():
        a,b = f"{tag}-check",f"{tag}-avx2"
        if a in captures and b in captures:
            same = captures[a]["summary"]["trajectory"]==captures[b]["summary"]["trajectory"]
            lines.append(f"On {model}, the automatic and AVX2 trajectories "+("matched." if same else "differed."))
    for key,record in captures.items():
        tag,phase = CASES[key]
        if phase!="time":
            continue
        lines.extend(["",f"## {MODELS[tag]} at 2,048 positions","",
                      f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                      "Times are separate medians in milliseconds. Ratios divide A’s time by B’s. Above one favors B. "
                      "AB and BA show paired medians for each order. Overall divides the sums of the four intervals.","",
                      "| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k,label in (("queue_s","Complete queue"),("first_s","First question to first token"),
                        ("follow_s","Two follow-up waits to first token, summed"),("prompt_ms","Server prompt processing, summed")):
            m = record["summary"][k]
            scale = 1 if k.endswith("_ms") else 1000
            lines.append(f"| {label} | {m['blocks']*scale:,.2f} | {m['partial']*scale:,.2f} | {m['paired']:.4f}× | "
                         f"{m['wins']}/{len(m['ratios'])} | {m['blocks_first']:.4f}× | {m['partial_first']:.4f}× | "
                         f"{m['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


def generate(folder,meta,build,packed):
    captures = replay({k:gzip.decompress(v) for k,v in packed.items()},meta["launch.sha256"])
    index = dict(build,captures=captures)
    out = {"captures.json":(json.dumps(index,indent=2,sort_keys=True,allow_nan=False)+"\n").encode(),
           "summary.md":report(captures)}
    all_files = {k:(folder/k).read_bytes() for k in TOOLS} | out | meta
    all_files.update({"raw/"+k+".gz":v for k,v in packed.items()})
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(all_files.items())).encode()
    return out,captures


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    for k in (*INPUTS,"compare","source"):
        cli.add_argument("--"+k,type=Path)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--preflight",action="store_true")
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--require",choices=CASES)
    cli.add_argument("--complete",action="store_true")
    args = cli.parse_args(argv)
    fresh = not (folder/"SHA256SUMS").exists()
    meta = {}
    for key,file in INPUTS.items():
        path = getattr(args,key)
        if fresh:
            need(path,"Supply --"+key)
            data = path.read_bytes()
            meta[file] = gzip.compress(data,mtime=0) if key=="patch" else data
        else:
            data = meta[file] = (folder/file).read_bytes()
            if path:
                expected = gzip.decompress(data) if key=="patch" else data
                need(expected==path.read_bytes(),"Changed "+file)
    build = manifest(meta,args.link if fresh else folder/"link.json",args.source,args.history)
    if args.preflight:
        need(not (args.add or args.compare or args.require or args.complete),"Preflight checks only the build")
        print("PASS source, controller and server")
        return
    raw = folder/"raw"
    if fresh:
        need(args.add and not any((folder/k).exists() for k in (*INPUTS.values(),*GENERATED,"raw")),"Fresh archive required")
        old = {}
    else:
        need(all(f.is_file() and f.suffix==".gz" for f in raw.iterdir()),"Unexpected raw file")
        old = {f.stem:f.read_bytes() for f in raw.iterdir()}
        output,captures = generate(folder,meta,build,old)
        need(output=={k:(folder/k).read_bytes() for k in GENERATED},"Archive changed")
    packed = old.copy()
    for path in args.add:
        for k,body in pair(path).items():
            if k in packed:
                need(gzip.decompress(packed[k])==body,"Conflicting "+k)
            else:
                packed[k] = gzip.compress(body,mtime=0)
    if packed!=old:
        output,captures = generate(folder,meta,build,packed)
    need(not args.complete or set(captures)==set(CASES),"Missing checks or timings")
    need(not args.require or args.require in captures,"Required case missing")
    if args.compare:
        for key in captures:
            for k,body in pair(args.compare/name(key,"json")).items():
                need(gzip.decompress(packed[k])==body,"Different local file "+k)
    if old!=packed:
        if fresh:
            raw.mkdir()
            for k,body in meta.items():
                with (folder/k).open("xb") as f:
                    f.write(body)
        for k in packed.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,body in output.items():
            (folder/k).write_bytes(body)
        need(output=={k:(folder/k).read_bytes() for k in GENERATED},"Archive readback")
    print("PASS original reports and transcripts",list(captures))


if __name__=="__main__":
    main()
