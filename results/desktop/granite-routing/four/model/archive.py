"""Audit four-worker Granite reports and transcripts. Does not open models or executables."""
import argparse
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import study as s
import rejected
from study import HERE, need


PROOFS = {"mapped":"2084732e8ea17b47e2316cc919b4c5444f529465964863380efe6f81c6e713ea",
          "repack":"c243e37c596bd17d5c38036dd568258b1f41ed900931b12a1d49a0454a420a33"}
GIT_PATCH = "dfe02049d25131d71057a36392e1c0dad5ace8cd9c535abba345e13f02ff0824"
LABELS = {f"rows456-v2-{kind}-{layout}":(kind,layout) for layout in PROOFS for kind in ("scores","time")}
RAW = HERE/"raw"


def digest(raw):
    return sha256(raw).hexdigest()


def transcript(doc):
    text = StringIO()
    with redirect_stdout(text):
        for arm, test in doc.get("fixed", {}).items():
            print("fixed",arm,test["values"]["logits"],test["events"])
        for row in doc["trials"]:
            print(row["round"],row["arm"],"verified",*[item["case"] for item in row["requests"]])
        for case,item in doc.get("replay",{}).items():
            print("replay",case,item["values"]["logits"],"scores")
        s.show(doc)
    return text.getvalue().encode()


def read(paths):
    records = {}
    for path in paths:
        name = path.stem
        need(path.suffix==".json" and name in LABELS and name not in records,"Unknown report " + path.name)
        records[name] = path.read_bytes(),path.with_suffix(".log").read_bytes()
    return records


def verify(records, complete, source=None):
    docs = {}
    need(not complete or records.keys()==LABELS.keys(), "Missing a timing or score record")
    linked = None
    for name, (kind, layout) in LABELS.items():
        if name not in records:
            need(kind=="time","Missing proof " + layout)
            continue
        raw, log = records[name]
        doc = docs[kind,layout] = json.loads(raw,object_pairs_hook=s.req.unique)
        need(doc["kind"]==kind and doc["identity"]["settings"]["weights"]==layout,"Mislabelled record")
        files = doc["identity"]["files"]
        if linked is None:
            linked = files
        need(files==linked,"Helper or executable changed between launches")
        if kind=="scores":
            need(digest(raw)==PROOFS[layout], "Wrong original score bytes")
            s.verify(doc)
            need(not any(x["sampler_differences"] for x in doc["replay"].values()),"Replay argmax mismatch")
        else:
            need(doc["rounds"]==8,"Expected eight pairs")
            s.verify(doc,docs["scores",layout],PROOFS[layout])
        need(log==transcript(doc),"Console mismatch " + name)
    for root, names in ((HERE,("run.py","study.py")), (s.DESKTOP,s.PUBLIC),
                        (source,(*s.SOURCE,*s.HELPERS))):
        if root is not None:
            for k in names:
                need(digest((root/k).read_bytes())==linked[k],"Changed input " + k)
    return docs


def combined(trials, warm):
    # Same request weights in each launch. Exclude model setup and fixture preparation.
    samples = []
    for trial in trials:
        cases = [x for x in trial["requests"] if not warm or x["case"]!=s.req.COLD]
        values = [s.req.metrics(trial,x["case"]) for x in cases]
        sums = {key:sum(row[key] for row in values) for key in ("wall_ms","after_first_ms")}
        samples.append(("dual" if trial["arm"]=="rows" else "prior",sums))
    return {key:{k.replace("dual","rows"):v for k,v in s.req.contrast(samples,key).items()}
            for key in ("wall_ms","after_first_ms")}


def render(docs):
    lines = ["# Granite 1B A400M · four-worker expert rows", "",
             "All score comparisons and scheduling ratios use matching weight layouts. "
             "See the [protocol](README.md) and [native guards](../native/README.md).", "",
             "| Layout | Fixed scores per checker | Server scores per arm | Upstream replay scores | "
             "Matched sampled IDs per arm |",
             "| --- | ---: | ---: | ---: | ---: |"]
    def prior(layout):
        return docs["scores",layout]["trials"][0]
    for layout in PROOFS:
        proof = docs["scores",layout]
        fixed = proof["fixed"]["upstream"]["values"]["logits"]
        replay = sum(x["values"]["logits"] for x in proof["replay"].values())
        count = sum(len(x) for x in prior(layout)["scores"].values())
        lines.append(f"| [{layout}](raw/rows456-v2-scores-{layout}.json) | {fixed:,} | {count*s.WIDTH:,} | "
                     f"{replay:,} | {count} |")
    lines += ["", "Mapping and repacking can yield different answers. The two disabled controls "
              "received the same inputs. The table below compares those controls across layouts. "
              "After the first different token, subsequent histories may also differ.", "",
              "| Prompt × generation | IDs that differ | Score rows that differ |",
              "| --- | ---: | ---: |"]
    def changed(a,b):
        return sum(i!=j for i,j in zip(a,b,strict=True))
    for k in (s.req.B,s.req.C,s.LATE):
        a,b = [next(x for x in prior(w)["requests"] if x["case"]==k) for w in PROOFS]
        need(a["prompt_ids"]==b["prompt_ids"] and a["prompt_sha256"]==b["prompt_sha256"],"Layout prompt")
        m,n = [prior(w)["scores"][k] for w in PROOFS]
        lines.append(f"| {k} | {changed(a['stream_ids'], b['stream_ids'])} / {len(m)} | "
                     f"{changed(m,n)} / {len(m)} |")
    for layout in PROOFS:
        if ("time",layout) not in docs:
            continue
        lines += ["", f"## {layout.capitalize()} · [eight pairs](raw/rows456-v2-time-{layout}.json)", "",
                  "Times are independently computed medians in milliseconds. Ratios divide prior time by "
                  "candidate time within each pair. Above one favors the new schedule.", "",
                  "| Request | Interval | Prior ms | Rows ms | Median ratio | Rows wins | Prior first | Rows first |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        report = docs["time",layout]
        cases = {**report["summary"], "All requests":combined(report["trials"],False),
                 "Four warm requests":combined(report["trials"],True)}
        for case, row in cases.items():
            for metric, label in (("launch_wall_ms","Launch through finish"),("wall_ms","Request"),
                                  ("ttft_ms","First token"),("after_first_ms","After first"),
                                  ("itl_p95_ms","P95 gap")):
                if metric in row:
                    r = row[metric]
                    lines.append(f"| {case} | {label} | {r['prior']:.2f} | {r['rows']:.2f} | "
                                 f"{r['paired']:.4f}× | {r['wins']}/{r['pairs']} | "
                                 f"{r['prior_first']:.4f}× | {r['rows_first']:.4f}× |")
        lines += ["", "Each aggregate sums the indicated request intervals per launch, "
                  "then compares matching launches. It excludes setup and time between requests."]
    return ("\n".join(lines)+"\n").encode()


def output(records, docs):
    files = {k:(HERE/k).read_bytes() for k in ("run.py","study.py","test_study.py","archive.py")}
    for name in ("sources.json","derive.py","rejected.py",
                 *(f"rejected/rows456-scores-{layout}.log" for layout in PROOFS)):
        files[name] = (HERE/name).read_bytes()
    for key, (raw,log) in records.items():
        files["raw/"+key+".json"] = raw
        files["raw/"+key+".log"] = log
    summary = files["summary.md"] = render(docs)
    checks = "".join(f"{digest(files[k])}  {k}\n" for k in sorted(files))
    return summary, checks.encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--add",type=Path,nargs="+", help="Append complete JSON files with matching adjacent logs")
    p.add_argument("--complete",action="store_true")
    p.add_argument("--source",type=Path,help="Check scripts and patched files in the measured source export")
    p.add_argument("--patch",type=Path,default=HERE.parent/"candidate.patch.gz")
    a = p.parse_args()
    diff = a.patch.read_bytes()
    need(digest(gzip.decompress(diff) if a.patch.suffix==".gz" else diff)==GIT_PATCH,"Different Git patch")
    targets = [HERE/"summary.md",HERE/"SHA256SUMS"]
    old = read(RAW.glob("*.json"))
    need({p.name for p in RAW.iterdir()} == {k+suffix for k in old for suffix in (".json",".log")},
         "Missing or extra files in raw")
    if old or any(p.exists() for p in targets):
        original = output(old,verify(old,a.complete and not a.add,a.source))
        need(tuple(p.read_bytes() for p in targets)==original, "Stored checksums or summary changed")
    if a.add:
        new = read(a.add)
        need(all(old.get(k,pair)==pair for k,pair in new.items()),"Refusing to replace original")
        combined = {**old, **new}
        result = output(combined, verify(combined,a.complete,a.source))
        for k,(raw,log) in new.items():
            if k not in old:
                for suffix, data in ((".json",raw),(".log",log)):
                    with (RAW/(k+suffix)).open("xb") as f:
                        f.write(data)
        for path, data in zip(targets,result,strict=True):
            path.write_bytes(data)
        old = read(RAW.glob("*.json"))
        need(old==combined and tuple(p.read_bytes() for p in targets)==result,"Archive round trip")
    need(old,"No reports")
    print("Verified",len(old),"Granite reports and their console transcripts.")


if __name__=="__main__":
    with s.workload(False):
        main()
        rejected.verify()
