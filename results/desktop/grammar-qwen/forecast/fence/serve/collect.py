"""Reuse the original Qwen proposal protocol, comparing both executions to the prior model decisions."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import gzip
import sys

HERE=Path(__file__).resolve().parent
STUDY=Path("results/desktop/grammar-qwen/forecast/fence")
FENCE=next(root/STUDY for root in HERE.parents if (root/STUDY/"link.json").is_file())
ORIGINAL=FENCE.parent/"serve"
sys.path[:0]=[str(ORIGINAL),str(FENCE)]
import schema_protocol as p
from schema_protocol import need
import pieces

spec=spec_from_file_location("previous_collector",ORIGINAL/"collect.py")
old=module_from_spec(spec)
spec.loader.exec_module(old)
prior_replay=old.replay
prior_summary=old.summary
old.FIXED=("README.md","collect.py","test_collect.py")
old.CASES={k:v for k,v in old.CASES.items() if k!="q3-time"}


def name(key,ext):
    return "schema111-"+key+"."+ext


def manifest(pins):
    need(pins==(FENCE/"launch.sha256").read_bytes(),"Different fenced variant")
    parent=(ORIGINAL/"launch.sha256").read_bytes()
    old_manifest(parent)
    for alias in old.MODELS.values():
        p.config(alias,pins)


def reference(key):
    def body(label,ext):
        path=ORIGINAL/"raw"/("schema108-"+label+"."+ext+".gz")
        return gzip.decompress(path.read_bytes())
    raw=body(key,"json")
    proof=None if key.endswith("-proof") else body(key[:2]+"-proof","json")
    doc=p.validate(raw,(ORIGINAL/"launch.sha256").read_bytes(),proof)
    need(p.console(doc)==body(key,"log"),"Original transcript")
    return doc,p.digest(raw)


def compare(key,now,before):
    # The old checker compares all arms within a run. Its trajectory digest
    # includes the actual prompt, IDs, visible text, finish and score hashes.
    need(now.keys()==before.keys(),"Different requests")
    for task,row in now.items():
        oldrow=before[task]
        need({k:v for k,v in row.items() if k!="arms"}=={k:v for k,v in oldrow.items() if k!="arms"},
             key+" changed target decisions or grades for "+task)
        need(row["arms"].keys()==oldrow["arms"].keys(),"Different settings")
        for arm,a in row["arms"].items():
            if key.startswith("q3-") or arm in ("direct","schema","wide"):
                need(a==oldrow["arms"][arm],key+" changed unaffected proposals for "+arm+"/"+task)


def replay(files,pins):
    captured=prior_replay(files,pins)
    for key,record in captured.items():
        if key.endswith("-time"):
            continue
        original,h=reference(key)
        rows=record["summary"]
        compare(key,rows,original["summary"])
        record["original_sha256"]=h
        if not key.startswith("q2-"):
            continue
        doc=p.parse(files[name(key,"json")])
        proof=files[name("q2-proof","json")] if key.endswith("-avx2") else None
        _,runs=p.analyze(doc,pins,proof)
        first={}
        for task in p.TIMED:
            if task not in rows:
                continue
            ids=runs["direct"][task]["identity"]["output"]
            need(ids[:6]==list(pieces.EXPECTED),"Different Qwen2.5 opening")
            first[task]={}
            for arm,run in runs.items():
                if arm not in ("seed","both"):
                    continue
                starts=[a[0] for a in run[task]["proposal"]["trace"] if a[1]=="seed"]
                first[task][arm]=starts[0] if starts else None
        record["seed_after_ids"]=first
    return captured


def complete(captures):
    need({"q2-proof","q2-avx2","q3-proof"}<=captures.keys(),"Incomplete control set")
    need(bool(captures["q2-proof"]["eligible"])==("q2-time" in captures),"Timing eligibility")


def summary(captures):
    report=prior_summary(captures).decode()
    title="# Qwen JSON list generation"
    need(report.startswith(title),"Previous table changed")
    extra=["# Forecasting fenced JSON lists","",
           "The [earlier checks](../../serve/summary.md) and this variant gave identical target decisions "
           "and answer grades for every listed score test. All settings that leave the early guess off "
           "retained the same proposal counts and widths. The Qwen3 control also checks the early settings.",
           "", "The early guess uses the six generated opening IDs from Qwen2.5. "
           "The table counts accepted guesses from that first attempt alone. A dash indicates no attempt.", "",
           "| Check | Task | Setting | IDs before guess | Early IDs accepted |",
           "| --- | --- | --- | ---: | ---: |"]
    for key,record in captures.items():
        for task,arms in record.get("seed_after_ids",{}).items():
            for arm,start in arms.items():
                n=record["summary"][task]["arms"][arm]["selected"]["seed"]
                extra.append(f"| {key} | {task} | {arm} | {start if start is not None else '—'} | {n} |")
    if not any("seed_after_ids" in record for record in captures.values()):
        extra=extra[:3]
    return ("\n".join(extra)+report[len(title):]).encode()


old_manifest=old.check_manifest
old.name,old.replay,old.check_manifest,old.complete,old.summary=name,replay,manifest,complete,summary


if __name__=="__main__":
    old.main(folder=HERE)
