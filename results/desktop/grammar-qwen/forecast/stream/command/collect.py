"""Verify the three explicit forecast limits, their references and the default command."""
import gzip
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"caps.py").exists():
    sys.path.insert(0,str(HERE.parent/"proof"))
import caps
from caps import digest, need

ROOT = next(r for r in HERE.parents if (r/"results/desktop/grammar-qwen/forecast/stream").is_dir())
BASE = ROOT/"results/desktop/batching/prefix-blocks/dense/partial"
STREAM = ROOT/"results/desktop/grammar-qwen/forecast/stream"
MODELS = {"q2-check":"qwen2.5-1.5b","q3-check":"qwen3-0.6b"}
LIMITS = {"15":"seed","31":"medium","63":"both","default":"both"}
FILES = ("scripts/local.py","tests/test_desktop.py")


def original(path,h):
    raw = path.read_bytes()
    need(digest(raw)==h, "Different reference "+path.name)
    return raw


# Reuse the native study's patch replay, original-byte comparisons and gzip writer.
archive = ModuleType("command_archive")
archive.__file__ = str(BASE/"collect.py")
with patch.dict(sys.modules,{"partial":caps}):
    raw = original(BASE/"collect.py","6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d")
    exec(compile(raw,archive.__file__,"exec"),archive.__dict__)
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"cli"
archive.CASES = MODELS
archive.TOOLS = ("README.md","caps.py","test_caps.py","collect.py","test_collect.py","patch.py")
archive.INPUTS = dict(pins="launch.sha256",before="before.sha256",after="after.sha256",
                      patch="release.patch.gz",link="base.txt")


def manifest(meta,_link,source=None,history=False):
    base = meta["base.txt"]
    need(re.fullmatch(b"[0-9a-f]{64}\n",base),"Expected public base commit")
    root = base.decode().strip()
    prior = original(BASE/"launch.sha256","09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146")
    parent = caps.table(prior)
    pins = meta["launch.sha256"]
    launch = caps.identity(pins)
    need(launch[caps.BINARY]==parent[caps.BINARY],"Changed server")
    before,after = ({k:table[k] for k in FILES} for table in (parent,launch))
    need(meta["before.sha256"]==caps.ledger(before) and meta["after.sha256"]==caps.ledger(after),
         "Different changed files")
    delta = gzip.decompress(meta["release.patch.gz"])
    headers = [s for s in delta.decode().splitlines() if s.startswith("diff --git ")]
    need(headers==[f"diff --git a/{k} b/{k}" for k in FILES],"Unexpected patch targets")
    if source:
        need(caps.snapshot(source.resolve())==pins,"Different measured checkout")
    if history:
        archive.replay_patch(root,before,after,delta)
    return dict(base=root,server=parent[caps.BINARY],manifest=digest(pins),patch=digest(delta))


def reference(key):
    raw = original(STREAM/"captures.json","3380827f255fe45eda9ccc0708c86b714f6c1995f8b685092b7637b1966f26c3")
    row = json.loads(raw)["captures"][key.replace("-check","-proof")]["summary"]["list"]
    need(row["strict"] and row["values"] and row["fp32_per_arm"]==151936*row["answer"],"List control")
    result = {}
    for limit,arm in LIMITS.items():
        a = row["arms"][arm]
        result[limit] = dict(prompt=row["prompt"],output=row["answer"],fp32=row["fp32_per_arm"],
                             accepted=a["accepted"],offered=a["offered"],width=max(a["widths"]),**a["selected"])
    return result


def name(key,ext):
    return f"caps122-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in MODELS if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        doc = caps.validate(raw[name(key,"json")],pins)
        need(doc["model"]==MODELS[key] and caps.console(doc)==raw[name(key,"log")],"Wrong model or console")
        need(caps.encode(doc["summary"])==caps.encode(reference(key)),"Different list decisions or forecast")
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"])
    return records


def report(records):
    lines = ["# Qwen list forecasts at three draft limits","",
             "[Method](README.md) · [Statistics](captures.json) · [Launcher patch](release.patch.gz) · [Manifest](launch.sha256)","",
             "All commands returned the 24 names in order. The default command shares the 63-token diagnostic. "
             "The widest batch includes an extra target decision.","",
             "| Model | Limit | Accepted / offered | Widest batch | Output IDs | FP32 scores |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for k,entry in records.items():
        for limit in LIMITS:
            row = entry["summary"][limit]
            count = "Same check" if limit=="default" else f"{row['fp32']:,}"
            lines.append(f"| {MODELS[k]} | {limit} | {row['accepted']} / {row['offered']} | "
                         f"{row['width']} | {row['output']} | {count} |")
    lines.append("")
    for k in records:
        lines.append(f"* [{MODELS[k]}](raw/{name(k,'json')}.gz) · [Console](raw/{name(k,'log')}.gz)")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    argv = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if k=="--base" else k for k in argv],folder)


if __name__=="__main__":
    main()
