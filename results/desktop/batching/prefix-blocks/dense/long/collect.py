"""Verify 4,096-position dense builds, paired score digests and queue times."""
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/prefix-blocks/dense")
DENSE = next(p/REL for p in HERE.parents if (p/REL/"partial/launch.sha256").is_file())
if not (HERE/"longdense.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import longdense as t


# Keep exactly the prior archive writer, original byte comparisons, --history
# patch replay, timestamp-free compression and completeness checks. This
# separate module instance supplies the 4,096-position cases and verifier.
def common():
    source = DENSE/"partial/collect.py"
    data = source.read_bytes()
    if sha256(data).hexdigest()!="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d":
        raise ValueError("Different archive helpers")
    module = module_from_spec(spec_from_file_location("dense_archive",source))
    with patch.dict(sys.modules,{"partial":t}):
        exec(compile(data,str(source),"exec"),module.__dict__)
    module.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"dense"
    module.TOOLS = ("README.md","collect.py","test_collect.py","longdense.py","test_longdense.py",
                    "link.py","patch.py","fixture.py")
    module.INPUTS = dict(pins="launch.sha256",before="before.sha256",after="after.sha256",
                         patch="release.patch.gz",link="link.json",fixture="fixture.log")
    return module


archive = common()
need,digest = archive.need,archive.digest
MODELS,CASES = archive.MODELS,archive.CASES
CHANGES = {"scripts/batch_prompts.py","scripts/local.py","tests/test_prefix_blocks.py",
           "src/desktop/prefix_blocks.cmake","src/desktop/slot_context.inc"}


def manifest(meta,link,source=None,history=False):
    original = (DENSE/"partial/launch.sha256").read_bytes()
    need(digest(original)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146",
         "Unexpected parent build")
    old = t.table(original)
    parent = {k:h for k,h in old.items() if not k.startswith(("build/","driver/"))}
    need(len(parent)==352 and set(t.CHANGED)==CHANGES,"Wrong source list")
    pins = meta["launch.sha256"]
    launch = t.identity(pins)
    before = {k:parent[k] for k in CHANGES}
    after = {k:launch[k] for k in CHANGES}
    need(all(before[k]!=after[k] for k in CHANGES) and
         {k:launch[k] for k in parent}==parent|after,"Different source deltas")
    for key,table in (("before",before),("after",after)):
        need(meta[key+".sha256"]==t.ledger(table),key+" hashes")
    need(link.read_bytes()==meta["link.json"],"Different link record")
    record = json.loads(meta["link.json"])
    root = record["root"]
    need(re.fullmatch("[0-9a-f]{64}",root),"Invalid base revision")
    server = launch[t.BINARY]
    need(record["products"]["bin/llama-server"]==server and server!=old[t.BINARY] and
         record["products"]["control"]==old[t.BINARY],"Wrong linked server")
    need(record["changed"]==after and record["source"]==digest(t.ledger(parent|after)),
         "Changed source inputs")
    delta = gzip.decompress(meta["release.patch.gz"])
    targets = [line for line in delta.decode().splitlines() if line.startswith("diff --git ")]
    need(targets==[f"diff --git a/{k} b/{k}" for k in sorted(CHANGES)] and
         digest(delta)==record["patch"],"Different patch")
    fixture = meta["fixture.log"]
    need(fixture==b"334 synthetic dense prefix gate checks passed\n","Gate fixture output")
    verifier = HERE/"link.py" if (HERE/"link.py").is_file() else HERE.parent/"link.py"
    sp.run([sys.executable,"-BS",verifier,link],check=True)
    if source:
        need(t.snapshot(source.resolve())==pins,"Changed source or server")
    if history:
        archive.replay_patch(root,before,after,delta)
    return dict(base=root,server=server,manifest=digest(pins),patch=digest(delta),source=record["source"],
                link=digest(meta["link.json"]),fixture=digest(fixture))


def name(key,ext):
    return "long120-"+key+"."+ext


def check_work(tag,phase,summary,control=None):
    timed = phase=="time"
    final = "tuned" if tag=="q3" else "reuse"
    arms = {"recompute",final} if timed else {"fresh","recompute","reuse",final}
    inputs,credit = summary["inputs"],summary["cached"]
    need(set(credit)==arms and credit["recompute"]==credit.get("fresh",0)==0,"Recomputation credit")
    hits = credit[final]
    need(4096<=hits<inputs and hits%256==0 and credit.get("reuse",hits)==hits,"Reuse credit")
    need(summary["evaluated"]=={k:inputs-n for k,n in credit.items()},"Prompt work")
    need(summary["output_ids"]==12 and summary["fp32_per_arm"]==(0 if timed else 12*151936),
         "Output or score count")
    requested = ["products","transpose","masks","paired","prefetch","four"]
    need(summary["features"]==(requested if tag=="q3" and phase!="avx2" else []),"Operation list")
    if control is not None:
        need(inputs==control["inputs"] and hits==control["cached"][final],"Changed comparison work")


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
        need(doc["phase"]==phase and doc["config"]["context"]==4096 and doc["config"]["model"]==MODELS[tag],
             "Model, context or phase mismatch")
        need(t.console(doc)==raw[name(key,"log")],"Console transcript mismatch "+key)
        check_work(tag,phase,doc["summary"],captures.get(tag+"-check",{}).get("summary"))
        captures[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                             summary=doc["summary"])
    return captures


def report(captures):
    lines = ["# Shared documents with 4,096 positions on dense Qwen models","",
             "[Method](README.md) · [Statistics](captures.json) · [Build](link.json) · [Launch manifest](launch.sha256)","",
             "Three questions use one mapped slot and three CPU workers. The first prompt has no cache hit. "
             "The comparison checks every vocabulary score for the four generated tokens of each question.","",
             "| CPU | Log | Model | Input IDs | Reused IDs | Evaluated with reuse | Output IDs | FP32 per setting | Tuned operations |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for key,record in captures.items():
        tag,phase = CASES[key]
        if phase=="time":
            continue
        s = record["summary"]
        label = "Automatic" if phase=="check" else "AVX2"
        lines.append(f"| [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | {MODELS[tag]} | "
                     f"{s['inputs']:,} | {s['cached']['reuse']:,} | {s['evaluated']['reuse']:,} | "
                     f"{s['output_ids']:,} | {s['fp32_per_arm']:,} | {', '.join(s['features']) or '—'} |")
    lines.extend(["","Each score check compares fresh requests, recomputation and complete-block reuse "
                  "within the same CPU setting. Qwen3 also checks tuned attention with reuse."])
    for tag,model in MODELS.items():
        a,b = f"{tag}-check",f"{tag}-avx2"
        if a in captures and b in captures:
            same = captures[a]["summary"]["trajectory"]==captures[b]["summary"]["trajectory"]
            lines.append(f"On {model}, automatic and AVX2 trajectories "+("matched." if same else "differed."))
    for tag,model in MODELS.items():
        key = tag+"-time"
        if key not in captures:
            continue
        contrast = ("B reuses full blocks with tuned attention. This comparison combines two changes "
                    "and cannot separate their contributions." if tag=="q3" else "B reuses full blocks.")
        lines.extend(["",f"## {model} queue times","",
                      f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                      "A recomputes each prompt with ordinary attention. "+contrast,"",
                      "A and B show median times on running servers. Ratios divide A’s time by B’s. "
                      "AB and BA split the paired medians by launch order. Overall divides the sums of all four pairs.","",
                      "| Interval | A ms | B ms | Median paired | B wins | AB | BA | Overall |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k,label in (("queue_s","Complete queue"),("first_s","First question to first token"),
                        ("follow_s","Two follow-up waits to first token, summed"),("prompt_ms","Server prompt processing, summed")):
            m = captures[key]["summary"][k]
            scale = 1 if k.endswith("_ms") else 1000
            lines.append(f"| {label} | {m['a']*scale:,.2f} | {m['b']*scale:,.2f} | {m['paired']:.4f}× | "
                         f"{m['wins']}/{len(m['ratios'])} | {m['a_first']:.4f}× | {m['b_first']:.4f}× | "
                         f"{m['combined']:.4f}× |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    archive.main(argv,folder)


if __name__=="__main__":
    main()
