"""Check both dense chat commands and append only original, replayable reports."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import chat

HERE = Path(__file__).resolve().parent
JOBS = {"chat121-q2-check":"qwen2.5-1.5b", "chat121-q3-check":"qwen3-4b"}
FIXED = ("README.md","chat.py","collect.py","test_chat.py","test_collect.py")
OUTPUT = ("summary.md","captures.json","SHA256SUMS")


def need(ok,why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def pair(path):
    bad = path.with_suffix(".rejected.json")
    need(path.stem in JOBS and path.suffix==".json" and not (bad.exists() or bad.is_symlink()),
         "Unknown or invalid capture")
    return {p.name:p.read_bytes() for p in (path,path.with_suffix(".log"))}


def measure(s):
    prompt = s["prompt"]
    blocks,partial = (s["cached"][k] for k in ("blocks","partial"))
    need(all(len(s[k])==4 for k in ("prompt","generated","stop","text","expected")), "Four questions required")
    a,b = blocks[1],partial[1]
    need(blocks==[0,a,0,0] and partial==[0,b,0,0] and 0<a<b and a%256==b%32==0, "Cache credit")
    need(all(b+64<=n<=a+256 for n in prompt[:2]), "Changed terminal attention path")
    matches = [t.strip()==v for t,v in zip(s["text"],("Paris","Vancouver","4","Paris"),strict=True)]
    eos = s["stop"].count("eos")
    passed = all(matches) and eos==4
    need(s["expected"]==matches and s["verdict"]==("pass" if passed else "reject"), "Answer grade")
    total = sum(prompt)
    return total-a,total-b,eos,sum(matches)


def generate(folder,packed):
    raw = {k:gzip.decompress(body) for k,body in packed.items()}
    pins = (folder.parent/"launch.sha256").read_bytes()
    calls = [key for key in JOBS if key+".json" in raw]
    need(calls and set(raw)=={key+ext for key in calls for ext in (".json",".log")}, "Incomplete report pair")
    records = {}
    lines = ["# Shared directory chat with partial prompt reuse","",
             "[Method](README.md) · [Measurements](captures.json) · [Source and server](../launch.sha256)","",
             "Both commands produced identical JSON Lines output on each listed model. "
             "Only the second question reused input. Evaluated counts cover all four prompts.","",
             "| Model | Evaluated with blocks | Evaluated with partial reuse | Saved IDs | Natural stops | Exact answers |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key in calls:
        data,log = raw[key+".json"],raw[key+".log"]
        doc = chat.validate(data,pins)
        s = doc["summary"]
        need(s["alias"]==JOBS[key] and chat.console(doc)==log, "Wrong model or transcript")
        a,b,eos,correct = measure(s)
        records[key] = dict(summary=s,json_sha256=digest(data),log_sha256=digest(log))
        lines.append(f"| [{s['alias']}](raw/{key}.json.gz) · [Log](raw/{key}.log.gz) | "
                     f"{a:,} | {b:,} | {a-b:,} | {eos}/4 | {correct}/4 |")
    index = dict(launch_sha256=digest(pins),captures=records)
    out = {"summary.md":("\n".join(lines)+"\n").encode(),
           "captures.json":(json.dumps(index,sort_keys=True,indent=2,ensure_ascii=False)+"\n").encode()}
    files = {k:(folder/k).read_bytes() for k in FIXED} | out | {"raw/"+k+".gz":v for k,v in packed.items()}
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return out,{k:v["summary"]["verdict"] for k,v in records.items()}


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    cli.add_argument("--require-pass",action="store_true")
    args = cli.parse_args(argv)
    raw = folder/"raw"
    old = {}
    if (folder/"SHA256SUMS").exists():
        need(all(p.is_file() and p.suffix==".gz" for p in raw.iterdir()), "Unexpected capture")
        old = {p.stem:p.read_bytes() for p in raw.iterdir()}
        need(generate(folder,old)[0]=={k:(folder/k).read_bytes() for k in OUTPUT}, "Changed archive")
    else:
        need(args.add and not raw.exists() and not any((folder/k).exists() for k in OUTPUT), "Fresh archive required")
    packed = old.copy()
    if args.add:
        for k,v in pair(args.add).items():
            if k in old:
                need(gzip.decompress(old[k])==v, "Conflicting "+k)
            else:
                packed[k] = gzip.compress(v,mtime=0)
    out,results = generate(folder,packed)
    need(not args.complete or results.keys()==JOBS.keys(), "Missing model")
    need(not args.require_pass or all(v=="pass" for v in results.values()), "Failed chat check")
    if args.compare:
        for key in results:
            for k,v in pair(args.compare/(key+".json")).items():
                need(gzip.decompress(packed[k])==v, "Changed original "+k)
    if old!=packed:
        raw.mkdir(exist_ok=True)
        for k in packed.keys()-old.keys():
            with (raw/(k+".gz")).open("xb") as f:
                f.write(packed[k])
        for k,v in out.items():
            (folder/k).write_bytes(v)
    print("Verified dense chat checks",results)


if __name__=="__main__":
    main()
