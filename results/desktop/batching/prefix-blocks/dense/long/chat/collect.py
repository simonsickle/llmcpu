"""Check two long directory chat commands and append only original, replayable reports."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import chat

HERE = Path(__file__).resolve().parent
JOBS = {"chat136-q2-check":"qwen2.5-1.5b", "chat136-q3-check":"qwen3-4b"}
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
    a,b = (s["cached"][k] for k in ("recompute","reuse"))
    need(all(len(s[k])==3 for k in ("prompt","generated","stop","text","expected")),"Three questions")
    need(a==[0,0,0] and len(b)==3 and b[0]==0 and min(b[1:])>=2048 and all(n%256==0 for n in b),"Cache credit")
    need(all(2048<n<=4078 for n in prompt) and all(b[i]<min(prompt[i-1:i+1]) for i in (1,2)),"Prompt length")
    matches = [t.strip()==v for t,v in zip(s["text"],("Paris","R201","Kite"),strict=True)]
    eos = s["stop"].count("eos")
    need(s["expected"]==matches and s["natural"]==(eos==3),"Answer grade")
    need(len(s["attention"])==(6 if s["alias"]=="qwen3-4b" else 0),"Dispatch")
    return sum(prompt),sum(prompt)-sum(b),eos,sum(matches)


def generate(folder,packed):
    raw = {k:gzip.decompress(body) for k,body in packed.items()}
    pins = (folder.parent/"launch.sha256").read_bytes()
    calls = [key for key in JOBS if key+".json" in raw]
    need(calls and set(raw)=={key+ext for key in calls for ext in (".json",".log")}, "Incomplete report pair")
    records = {}
    lines = ["# Three chat questions about a six-branch directory","",
             "[Method](README.md) · [Measurements](captures.json) · [Source and server](../launch.sha256)","",
             "Both commands produced identical JSON Lines output on each listed model. "
             "The first request had an empty cache. Each follow-up reused at least 2,048 tokens. "
             "On Qwen3 4B the reuse command also requested tuned attention.","",
             "| Model | Evaluated from scratch | Evaluated with reuse | Saved IDs | Natural stops | Exact fields |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key in calls:
        data,log = raw[key+".json"],raw[key+".log"]
        doc = chat.validate(data,pins)
        s = doc["summary"]
        need(s["alias"]==JOBS[key] and chat.console(doc)==log, "Wrong model or transcript")
        a,b,eos,correct = measure(s)
        records[key] = dict(summary=s,json_sha256=digest(data),log_sha256=digest(log))
        lines.append(f"| [{s['alias']}](raw/{key}.json.gz) · [Log](raw/{key}.log.gz) | "
                     f"{a:,} | {b:,} | {a-b:,} | {eos}/3 | {correct}/3 |")
    lines.extend(["", "A model can give the same incorrect answer in both modes. "
                  "The final column compares the three trimmed fields with Paris, R201 and Kite. "
                  "These checks measure prompt work and verify delivery. They do not measure elapsed time."])
    index = dict(launch_sha256=digest(pins),captures=records)
    out = {"summary.md":("\n".join(lines)+"\n").encode(),
           "captures.json":(json.dumps(index,sort_keys=True,indent=2,ensure_ascii=False)+"\n").encode()}
    files = {k:(folder/k).read_bytes() for k in FIXED} | out | {"raw/"+k+".gz":v for k,v in packed.items()}
    out["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k,v in sorted(files.items())).encode()
    return out,{k:v["summary"]["natural"] for k,v in records.items()}


def main(argv=None,folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--add",type=Path)
    cli.add_argument("--compare",type=Path)
    cli.add_argument("--complete",action="store_true")
    cli.add_argument("--require-eos",action="store_true")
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
    need(not args.require_eos or all(results.values()), "A reply did not stop at EOS")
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
    print("PASS chat parity, natural stops by model",results)


if __name__=="__main__":
    main()
