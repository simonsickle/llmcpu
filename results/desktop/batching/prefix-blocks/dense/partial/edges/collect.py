"""Replay dense boundary checks. A valid comparison can still reject the optimization."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import edges as e

HERE = Path(__file__).resolve().parent
MODELS = {"q2":"qwen2.5-1.5b", "q3":"qwen3-4b"}
JOBS = {f"edges117-{k}-{phase}":(model,phase)
        for k,model in MODELS.items() for phase in ("check","avx2")}
FILES = ("README.md","collect.py","edges.py","test_collect.py","test_edges.py","launch.sha256")
OUTPUT = ("captures.json","summary.md","SHA256SUMS")


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def pair(path):
    need(path.stem in JOBS and path.suffix==".json","Unknown report")
    bad = path.with_suffix(".rejected.json")
    need(not (bad.exists() or bad.is_symlink()),"Invalid run")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def recompute(runs):
    left,right = runs["recompute"]["rows"],runs["partial"]["rows"]
    lengths = [95,96,97,127,128,128,256,257]
    credits = [0,0,32,0,32,64,32,0]
    for rows,hits in ((left,[0]*8),(right,credits)):
        need([len(r["ids"]) for r in rows]==lengths and [r["cache_n"] for r in rows]==hits,
             "Different lengths or credit")
        need(all(len(r["tokens"])==len(r["scores"])==2 for r in rows),"Different output budget")
    stats = dict(inputs=sum(lengths),output_ids=16,cached=dict(recompute=0,partial=sum(credits)),
                 evaluated=dict(recompute=sum(lengths),partial=sum(lengths)-sum(credits)),
                 credits=credits,fp32_per_arm=16*151936,changed_scores=0,changed_tokens=0,
                 changed_text=0,same_history=0,changed_same_history=0)
    for a,b in zip(left,right,strict=True):
        need(a["ids"]==b["ids"],"Changed input")
        stats["changed_text"] += a["text"]!=b["text"]
        for i in range(2):
            same = a["tokens"][:i]==b["tokens"][:i]
            changed = a["scores"][i]!=b["scores"][i]
            stats["same_history"] += same
            stats["changed_same_history"] += changed and same
            stats["changed_scores"] += changed
            stats["changed_tokens"] += a["tokens"][i]!=b["tokens"][i]
    stats["verdict"] = "reject" if any(stats[k] for k in ("changed_scores","changed_tokens","changed_text")) else "pass"
    return stats


def replay(raw,pins):
    jobs = [name for name in JOBS if name+".json" in raw]
    need(jobs and set(raw)=={k+ext for k in jobs for ext in (".json",".log")},"Missing or extra file")
    records = {}
    for job in jobs:
        data,log = raw[job+".json"],raw[job+".log"]
        doc = e.validate(data,pins)
        need((doc["config"]["model"],doc["phase"])==JOBS[job],"Wrong model or dispatch")
        need(e.console(doc)==log,"Console mismatch")
        stats = recompute(doc["runs"])
        need(stats==doc["summary"],"Different result")
        records[job] = dict(summary=stats,json_sha256=digest(data),log_sha256=digest(log))
    return records


def gate(records,complete,passed):
    need(not complete or set(records)==set(JOBS),"Incomplete edge checks")
    if passed:
        need(records and all(r["summary"]["verdict"]=="pass" for r in records.values()),
             "At least one comparison rejects reuse")


def report(records):
    lines = ["# Dense prefix boundary checks","",
             "[Method](README.md) · [Statistics](captures.json) · [Launch manifest](launch.sha256)","",
             "Each model and CPU setting compares partial reuse with recomputation on the same inputs. "
             "Changed rows count differing full vocabulary digests. The same-history column counts those "
             "differences only where the preceding generated IDs still match.","",
             "| Model | Dispatch | Result | FP32 scores per arm | Changed rows | Same history | Changed IDs | Changed texts | Evidence |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for job,record in records.items():
        s = record["summary"]
        model,phase = JOBS[job]
        isa = "AVX2" if phase=="avx2" else "Automatic"
        lines.append(f"| {model} | {isa} | {s['verdict']} | {s['fp32_per_arm']:,} | "
                     f"{s['changed_scores']}/16 | {s['changed_same_history']}/{s['same_history']} | "
                     f"{s['changed_tokens']}/16 | {s['changed_text']}/8 | "
                     f"[Data](raw/{job}.json.gz) · [Log](raw/{job}.log.gz) |")
    return ("\n".join(lines)+"\n").encode()


def generate(folder,packed):
    files = {k:(folder/k).read_bytes() for k in FILES}
    pins = files["launch.sha256"]
    entries = e.identity(pins)
    parent = (folder.parent/"launch.sha256").read_bytes()
    need(entries["driver/edges.py"]==digest(files["edges.py"]) and e.parent(pins)==parent,
         "Wrong driver or parent")
    records = replay({k:gzip.decompress(v) for k,v in packed.items()},pins)
    index = dict(parent_sha256=digest(parent),launch_sha256=digest(pins),captures=records)
    out = {"captures.json":(json.dumps(index,indent=2,sort_keys=True)+"\n").encode(),
           "summary.md":report(records)}
    files.update(out)
    files.update({"raw/"+k+".gz":v for k,v in packed.items()})
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return out,records


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    cli.add_argument("--require-pass",action="store_true")
    args = cli.parse_args(argv)
    raw = folder/"raw"
    if (folder/"SHA256SUMS").exists():
        need(all(p.is_file() and p.suffix==".gz" for p in raw.iterdir()),"Unexpected capture")
        old = {p.stem:p.read_bytes() for p in raw.iterdir()}
        out,records = generate(folder,old)
        need(out=={k:(folder/k).read_bytes() for k in OUTPUT},"Altered archive")
    else:
        need(args.add and not raw.exists() and not any((folder/k).exists() for k in OUTPUT),"Fresh archive required")
        old = {}
    packed = old.copy()
    if args.add:
        for k,v in pair(args.add).items():
            if k in packed:
                need(gzip.decompress(packed[k])==v,"Conflicting "+k)
            else:
                packed[k] = gzip.compress(v,mtime=0)
    if old!=packed:
        out,records = generate(folder,packed)
    gate(records,args.complete,args.require_pass)
    if args.compare:
        for job in records:
            for k,v in pair(args.compare/(job+".json")).items():
                need(gzip.decompress(packed[k])==v,"Different original "+k)
    if old!=packed:
        raw.mkdir(exist_ok=True)
        for k in packed.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,v in out.items():
            (folder/k).write_bytes(v)
    print("Verified original comparisons",{k:r["summary"]["verdict"] for k,r in records.items()})


if __name__=="__main__":
    main()
