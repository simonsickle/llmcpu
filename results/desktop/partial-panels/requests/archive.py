"""Check captured padding requests and their paired and independent score proofs."""
import argparse
from contextlib import redirect_stdout
import gzip
import importlib.util
import json
from io import StringIO
from pathlib import Path

import study as s
from study import HERE, equal, need, sha256

SERVER = "a0cb57b888726858c57b821d5bf2ba2a168076ab74903121cff1c506e1a9d155"
CHECKER = "e354bffde26d3f5d362cdd67665ebb8920e9d92db795c34ba8fd5fa55ffcbb69"
DRIVER = "fb19f0281a779e39dbee106ee0a9624389d80e5c34c43554944136199a7c43b8"
TAGS = {"q8":(s.Q8,1),"q4":(s.Q4,3),"q4-1":(s.Q4,1),"q4-2":(s.Q4,2)}
LABELS = {f"pad59-serve-{kind}-{tag}":(kind,tag) for tag in TAGS for kind in s.PAIRS}
RAW = HERE/"raw"


def digest(data):
    return sha256(data).hexdigest()


def inputs(patch,source=None):
    raw = patch.read_bytes()
    need(digest(gzip.decompress(raw) if patch.suffix==".gz" else raw)==s.PATCH,"Changed candidate patch")
    for name,expected in s.SOURCES.items():
        root = s.ROOT if name.startswith("results/") else source
        if root is not None:
            need(digest((root/name).read_bytes())==expected,"Changed helper or measured source "+name)


def linked(directory):
    path = directory/"scores.py"
    need(digest(path.read_bytes())==DRIVER,"Different independent checker")
    spec = importlib.util.spec_from_file_location("logit_audit",path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def verify(tag,link):
        need(link and link["checker_sha256"]==DRIVER,"Independent proof not linked")
        record = directory/"raw"/f"pad59-check-{link['suite']}-{tag}.json"
        need(digest(record.read_bytes())==link["report_sha256"],"Independent proof bytes changed")
        doc = module.audit(record)
        src = doc["source"]
        need((doc["model"],doc["mode"])==TAGS[tag] and doc["suite"]==link["suite"] and
             (src["base"],src["tree"],src["patch_sha256"])==(s.BASE,s.TREE,s.PATCH) and
             doc["checker_sha256"]["candidate"]==CHECKER,"Wrong independent control")
    return verify


def transcript(doc):
    text = StringIO()
    with redirect_stdout(text):
        for trial in doc["trials"]:
            print(trial["round"],trial["arm"],"verified",*[r["case"] for r in trial["requests"]])
        s.show(doc)
    return text.getvalue().encode()


def read(paths):
    records = {}
    for path in paths:
        name = path.stem
        need(path.suffix==".json" and name in LABELS and name not in records,"Unexpected name "+path.name)
        records[name] = path.read_bytes(),path.with_suffix(".log").read_bytes()
    return records


def validate(records,check_link,complete):
    docs,prior,proofs = {},{},{}
    seen = set()
    need(set(records)<=set(LABELS),"Unknown record")
    for name,(kind,tag) in LABELS.items():
        if name not in records:
            continue
        raw,log = records[name]
        doc = json.loads(raw,object_pairs_hook=s.req.unique)
        cfg = doc["settings"]
        need(doc["kind"]==kind and (cfg["model"],cfg["mode"])==TAGS[tag] and
             doc["files"]["server"]==SERVER,"Mislabelled report or different server")
        if kind=="scores":
            s.verify(doc)
            check_link(tag,doc["logits"])
            proofs[tag] = doc,digest(raw)
            off = doc["trials"][0]
            reference = dict(scores=off["scores"],natural=off["natural"],kernels=off["kernels"],
                requests=[{k:r[k] for k in ("case","prompt_sha256","prompt_ids","stream_ids",
                                              "text_sha256","delivered_sha256")} for r in off["requests"]])
            equal(prior.setdefault(cfg["model"],reference),reference,"Baseline answers changed between modes")
        else:
            need(tag in proofs,"Missing server score proof for "+tag)
            s.verify(doc,*proofs[tag])
        need(transcript(doc)==log,"Different console transcript "+name)
        for trial in doc["trials"]:
            clocks = tuple((r["case"],r["ttft_ms"],r["wall_ms"]) for r in trial["requests"])
            need(clocks not in seen,"Reused launch clocks")
            seen.add(clocks)
        docs[tag,kind] = doc
    if complete:
        need(all((tag,"complete") in docs for tag in ("q8","q4")),"Missing Q8 or combined Q4 timings")
    return docs


def render(docs):
    lines = ["# Short prompt padding on the mapped CPU server","",
             "[Protocol](README.md) · [Independent scores](../scores/README.md) · [Candidate](../release.patch.gz)","",
             "Each scored pair compares 32 generated token IDs and 4,861,952 FP32 values per arm. "
             "All recorded completions must match their own model and mode's server proof. "
             "Only complete 12-pair series enter the timing tables.","",
             "| Model | Mode | Server proof | Independent check | Pilot | Timings | English input |",
             "| --- | ---: | --- | --- | --- | --- | ---: |"]
    for tag,(alias,mode) in TAGS.items():
        if (tag,"scores") not in docs:
            continue
        proof = docs[tag,"scores"]
        suite = proof["logits"]["suite"]
        def ref(kind):
            if (tag,kind) not in docs:
                return "—"
            return f"[{kind}](raw/pad59-serve-{kind}-{tag}.json)"
        n = proof["trials"][0]["natural"]["lengths"][-1]
        lines.append(f"| {alias} | {mode} | {ref('scores')} | "
                     f"[{suite}](../scores/raw/pad59-check-{suite}-{tag}.json) | "
                     f"{ref('pilot')} | {ref('complete')} | {n} |")
    if not any(kind=="complete" for _,kind in docs):
        return ("\n".join(lines)+"\n").encode()
    lines += ["","Off and on times are separate medians in milliseconds. Each ratio is the median "
              "of off time divided by on time within a pair. Above one favors padding. "
              "The two order columns each use six pairs. Active and control totals sum request "
              "intervals per launch before division. The English completion runs last and separately.",""]
    names = {"active":"All 28–31","controls":"15 and 32","natural":"English"}
    for tag,(alias,mode) in TAGS.items():
        if (tag,"complete") not in docs:
            continue
        table = docs[tag,"complete"]["summary"]
        lines += [f"## {alias} · mode {mode}","",
                  "| Input | Interval | Off ms | On ms | Median ratio | On wins | Off first | On first |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case in ("active",*s.ACTIVE,"controls",*s.CONTROLS,"natural"):
            for metric,label in (("ttft_ms","First token"),("wall_ms","Whole request"),
                                 ("prompt_ms","Prompt"),("after_first_ms","After first")):
                r = table[case][metric]
                lines.append(f"| {names.get(case,case)} | {label} | {r['off']:.2f} | {r['on']:.2f} | "
                             f"{r['paired']:.4f}× | {r['wins']}/{r['pairs']} | "
                             f"{r['off_first']:.4f}× | {r['on_first']:.4f}× |")
        lines.append("")
    return ("\n".join(lines).rstrip()+"\n").encode()


def blobs(records):
    return {name+ext:data for name,pair in records.items()
            for ext,data in zip((".json",".log"),pair,strict=True)}


def output(records,check_link,complete=False):
    files = {k:(HERE/k).read_bytes() for k in ("run.py","study.py","test_study.py","archive.py",
                                              "test_archive.py","sources.sha256")}
    files.update({"raw/"+k:v for k,v in blobs(records).items()})
    summary = files["summary.md"] = render(validate(records,check_link,complete))
    checks = "".join(f"{digest(files[k])}  {k}\n" for k in sorted(files))
    return {"summary.md":summary,"SHA256SUMS":checks.encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch",type=Path,default=HERE.parent/"release.patch.gz")
    parser.add_argument("--scores-dir",type=Path,default=HERE.parent/"scores")
    parser.add_argument("--source",type=Path,help="Check the patched sources and Python helpers")
    parser.add_argument("--complete",action="store_true",help="Require both primary 12-pair timing series")
    parser.add_argument("--add",type=Path,nargs="+",help="Append original JSON reports with adjoining logs")
    args = parser.parse_args()
    inputs(args.patch,args.source)
    verify_link = linked(args.scores_dir)
    old = read(RAW.glob("*.json"))
    need({p.name for p in RAW.iterdir()}==set(blobs(old)),"Unexpected raw file set")
    def check(files):
        need(all((HERE/name).read_bytes()==raw for name,raw in files.items()),"Summary or checksums changed")
    if old or any((HERE/key).exists() for key in ("summary.md","SHA256SUMS")):
        check(output(old,verify_link,args.complete and not args.add))
    if args.add:
        new = read(args.add)
        need(all(old.get(k,v)==v for k,v in new.items()),"Refusing to replace a captured run")
        result = output({**old,**new},verify_link,args.complete)
        for key,data in blobs({k:v for k,v in new.items() if k not in old}).items():
            with (RAW/key).open("xb") as out:
                out.write(data)
        for key,data in result.items():
            (HERE/key).write_bytes(data)
        need(read(RAW.glob("*.json"))=={**old,**new},"Import round trip")
        check(result)
        old.update(new)
    need(old,"No reports")
    print("Verified",len(old),"server reports with console logs and linked score proofs.")


if __name__=="__main__":
    main()
