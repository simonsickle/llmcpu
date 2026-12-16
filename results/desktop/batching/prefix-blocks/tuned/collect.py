"""Replay shared-document comparisons and archive the original reports and console output."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
from tempfile import TemporaryDirectory

import tuned as t

HERE = Path(__file__).resolve().parent
BUILD = Path("results/desktop/avx512/prompt-attention/variants")
ROOT = next(p for p in HERE.parents if (p/BUILD/"source.sha256").is_file())
BASE = "546928c0073fa4e9a1a1e464a2504470ba46da16ddaeb1fcc53edf2f3b647113"
CHANGES = ("scripts/batch_prompts.py","scripts/local.py","tests/test_prefix_blocks.py")
MODELS = {2048:"qwen3-4b",4096:"qwen3-0.6b",8192:"qwen3-0.6b"}
CASES = {f"{n}-{k}":(n,k) for n in MODELS for k in ("check","avx2","time")}
TOOLS = ("README.md","collect.py","test_collect.py","tuned.py","test_tuned.py")
FILES = ("launch.sha256","after.sha256","release.patch.gz")
GENERATED = ("captures.json","summary.md","SHA256SUMS")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def hashes(data):
    rows = [s.split("  ",1) for s in data.decode().splitlines()]
    result = {k:h for h,k in rows}
    need(len(result)==len(rows),"Duplicate pin")
    return result


def manifest(pins,after,delta,source=None,history=False):
    launch = t.identity(pins)
    base = hashes((ROOT/BUILD/"source.sha256").read_bytes())
    changes = hashes(after)
    need(set(changes)==set(CHANGES) and all(changes[k]!=base[k] for k in CHANGES),"Expected three CLI changes")
    need(json.loads((ROOT/BUILD/"control.json").read_bytes())["binaries"]["joint"]==t.SERVER,"Server")
    need(all(launch[k]==changes[k] for k in CHANGES),"Different changed file hashes")
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in CHANGES],"Patch file set")
    if source:
        need(t.snapshot(source.resolve())==pins,"Changed source or server")
    if history:
        with TemporaryDirectory() as work:
            for k in CHANGES:
                raw = sp.check_output(["git","show",BASE+":"+k],cwd=ROOT)
                need(digest(raw)==base[k],"Base file "+k)
                path = Path(work)/k
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(raw)
            sp.run(["git","apply","--no-index","--whitespace=error-all","-"],cwd=work,input=delta,check=True)
            need({str(p.relative_to(work)):digest(p.read_bytes()) for p in Path(work).rglob("*") if p.is_file()}
                 ==changes,"Different patch output")


def name(key,ext):
    return "batch110-"+key+"."+ext


def pair(path):
    need(path.name in {name(k,"json") for k in CASES} and not path.with_suffix(".rejected.json").exists(),
         "Unknown or rejected comparison")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def replay(raw,pins):
    keys = [key for key in CASES if name(key,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown files")
    result = {}
    for key in keys:
        n,phase = CASES[key]
        refs = []
        if phase=="time":
            for tag in ("check","avx2"):
                ref = f"{n}-{tag}"
                need(ref in result,"Missing "+ref)
                refs.append(raw[name(ref,"json")])
        doc = t.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==phase and doc["config"]["context"]==n and doc["config"]["model"]==MODELS[n],
             "Different context, phase or model")
        need(t.console(doc)==raw[name(key,"log")],"Different console "+key)
        result[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                           summary=doc["summary"])
    return result


def report(captures):
    lines = ["# Qwen3 shared documents with tuned CPU attention","",
             "[Method](README.md) · [Full statistics](captures.json) · [Launcher patch](release.patch.gz) · [Launch manifest](launch.sha256)","",
             "Both settings reuse complete blocks in one mapped slot. A uses ordinary attention. B requests tuned attention. "
             "Each row covers three questions per setting. The first question has no cached input.","",
             "| Check | Log | Model | Context | Input IDs | Reused | Evaluated | Output IDs | FP32 scores per setting |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,record in captures.items():
        n,phase = CASES[key]
        if phase=="time":
            continue
        s = record["summary"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | {MODELS[n]} | "
                     f"{n:,} | {s['inputs']:,} | {s['cached']:,} | {s['evaluated']:,} | {s['output_ids']:,} | "
                     f"{s['fp32_per_arm']:,} |")
    lines.extend(["","Each check compares prompt work, output IDs and score digests within one CPU setting."])
    for n,model in MODELS.items():
        a,b = f"{n}-check",f"{n}-avx2"
        if a in captures and b in captures:
            same = captures[a]["summary"]["trajectory"]==captures[b]["summary"]["trajectory"]
            lines.append(f"At {n:,} positions the automatic and AVX2 trajectories "+("matched." if same else "differed."))
    lines.extend(["","| Model | Context | Tuned operations observed with automatic CPU selection |",
                  "| --- | ---: | --- |"])
    for n,model in MODELS.items():
        if f"{n}-check" in captures:
            selected = captures[f"{n}-check"]["summary"]["markers"]
            lines.append(f"| {model} | {n:,} | {', '.join(selected)} |")
    for key,record in captures.items():
        n,phase = CASES[key]
        if phase!="time":
            continue
        lines.extend(["",f"## {MODELS[n]} at {n:,} positions","",
                      f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                      "Times are separate medians in milliseconds. Ratios divide A's time by B's. Above one favors B. "
                      "AB and BA show the paired medians in each order. Overall divides the sums of the four intervals.","",
                      "| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k,label in (("queue_s","Complete queue"),("first_s","First question to first token"),
                        ("follow_s","Two follow-up waits to first token, summed"),("prompt_ms","Server prompt processing, summed")):
            m = record["summary"][k]
            scale = 1 if k.endswith("_ms") else 1000
            lines.append(f"| {label} | {m['plain']*scale:,.2f} | {m['tuned']*scale:,.2f} | {m['paired']:.4f}× | "
                         f"{m['wins']}/{len(m['ratios'])} | {m['plain_first']:.4f}× | {m['tuned_first']:.4f}× | "
                         f"{m['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


def generate(folder,meta,packed):
    captures = replay({k:gzip.decompress(v) for k,v in packed.items()},meta[FILES[0]])
    index = dict(base=BASE,server=t.SERVER,patch=digest(gzip.decompress(meta[FILES[2]])),
                 manifest=digest(meta[FILES[0]]),captures=captures)
    out = {"captures.json":(json.dumps(index,indent=2,sort_keys=True,allow_nan=False)+"\n").encode(),
           "summary.md":report(captures)}
    all_files = {k:(folder/k).read_bytes() for k in TOOLS} | out | meta
    all_files.update({"raw/"+k+".gz":v for k,v in packed.items()})
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(all_files.items())).encode()
    return out,captures


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    for k in ("pins","after","patch","compare","source"):
        cli.add_argument("--"+k,type=Path)
    cli.add_argument("--history",action="store_true")
    cli.add_argument("--preflight",action="store_true")
    cli.add_argument("--add",type=Path,nargs="+",default=[])
    cli.add_argument("--require",choices=CASES)
    cli.add_argument("--complete",action="store_true")
    args = cli.parse_args(argv)
    fresh = not (folder/"SHA256SUMS").exists()
    paths = (args.pins,args.after,args.patch)
    if fresh:
        need(all(paths),"Supply launch manifest, changed file hashes and patch")
        meta = {k:p.read_bytes() for k,p in zip(FILES,paths,strict=True)}
        meta[FILES[2]] = gzip.compress(meta[FILES[2]],mtime=0)
    else:
        meta = {k:(folder/k).read_bytes() for k in FILES}
        for k,p in zip(FILES,paths,strict=True):
            if p:
                expected = gzip.decompress(meta[k]) if k==FILES[2] else meta[k]
                need(expected==p.read_bytes(),"Changed "+k)
    manifest(meta[FILES[0]],meta[FILES[1]],gzip.decompress(meta[FILES[2]]),args.source,args.history)
    if args.preflight:
        need(not (args.add or args.compare or args.require or args.complete),"Preflight checks only the build")
        print("PASS launcher, controller and server")
        return
    raw = folder/"raw"
    if fresh:
        need(args.add and not any((folder/k).exists() for k in (*FILES,*GENERATED,"raw")),"Fresh archive required")
        old = {}
    else:
        need(all(f.is_file() and f.suffix==".gz" for f in raw.iterdir()),"Unexpected raw file")
        old = {f.stem:f.read_bytes() for f in raw.iterdir()}
        output,captures = generate(folder,meta,old)
        need(output=={k:(folder/k).read_bytes() for k in GENERATED},"Archive changed")
    packed = old.copy()
    for path in args.add:
        for k,body in pair(path).items():
            if k in packed:
                need(gzip.decompress(packed[k])==body,"Conflicting "+k)
            else:
                packed[k] = gzip.compress(body,mtime=0)
    if packed!=old:
        output,captures = generate(folder,meta,packed)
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
