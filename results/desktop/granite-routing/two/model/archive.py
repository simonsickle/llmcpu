"""Audit two-worker Granite reports, transcripts and matched order splits without weights."""
import argparse
import csv
from contextlib import redirect_stdout
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from statistics import median

import study as s
from study import HERE, need


PROOFS = {"mapped":"f8eac748b65faf92faab10a67596e416797284069cd15e4a83d9a3f08d3afe2b",
          "repack":"9c0d3eb5e45c82ed0b8300f6624677ff0c5980118e35e0d94bffacbd3f294cd0"}
GIT_PATCH = "861d8a462abeeb552c5e86460a123a20783441bc5988f76608d0a2407cda210d"
LABELS = {f"rows257-{kind}-{layout}":(kind,layout) for layout in PROOFS for kind in ("scores","time")}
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


def verify(records, complete, source=None, fresh=False):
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
            need(fresh or digest(raw)==PROOFS[layout], "Wrong original score bytes")
            s.verify(doc)
            need(not any(x["sampler_differences"] for x in doc["replay"].values()),"Replay argmax mismatch")
        else:
            need(doc["rounds"]==8,"Expected eight pairs")
            s.verify(doc,docs["scores",layout],digest(records[f"rows257-scores-{layout}"][0]))
            position_check(doc)
        need(log==transcript(doc),"Console mismatch " + name)
    for root, names in ((HERE,("run.py","study.py")), (s.DESKTOP,s.PUBLIC),
                        (source,(*s.SOURCE,*s.HELPERS))):
        if root is not None:
            for k in names:
                need(digest((root/k).read_bytes())==linked[k],"Changed input " + k)
    return docs


def position_check(report):
    # Use an explicit independent table of the eight warm case sequences.
    # The second half repeats the first four permutations in reversed arm order.
    a,b,c,d=s.req.A,s.req.B,s.req.C,s.LATE
    expected=((a,b,d,c),(b,c,a,d),(c,d,b,a),(d,a,c,b))
    first=("prior","rows","rows","prior","rows","prior","prior","rows")
    for case in s.req.CASES:
        pairs=report["positions"][case]["pairs"]
        for i, row in enumerate(pairs):
            sequence=(s.req.COLD,*expected[i%4])
            left,right=report["trials"][i*2:i*2+2]
            for trial in (left,right):
                need(tuple(v["case"] for v in trial["requests"])==sequence,"Case order changed")
            need(left["arm"]==row["first"]==first[i] and row["slot"]==sequence.index(case)
                 and row["round"]==i+1,"Position or order assignment")
            lookup={trial["arm"]:s.req.metrics(trial,case) for trial in (left,right)}
            for key, actual in row["ratios"].items():
                need(actual==lookup["prior"][key]/lookup["rows"][key],"Paired ratio changed")
        for key, summary in report["summary"][case].items():
            ratios=[p["ratios"][key] for p in pairs]
            need(median(ratios)==summary["paired"] and len(ratios)==summary["pairs"]==8 and
                 sum(r>1 for r in ratios)==summary["wins"],"Pooled order statistics")
            for arm in ("rows","prior"):
                subset=[r for r,order in zip(ratios,first,strict=True) if order==arm]
                need(median(subset)==summary[arm+"_first"],"Launch-order median")


def positions_csv(docs):
    out=StringIO()
    table=csv.writer(out,lineterminator="\n")
    table.writerow(["layout","case","round","position","first_arm","metric","prior_ms",
                    "rows_ms","ratio","winner"])
    for layout in PROOFS:
        doc=docs.get(("time",layout))
        if doc is None:
            continue
        for case,data in doc["positions"].items():
            for i,pair in enumerate(data["pairs"]):
                x,y=doc["trials"][2*i:2*i+2]
                lookup={t["arm"]:s.req.metrics(t,case) for t in (x,y)}
                for metric,ratio in pair["ratios"].items():
                    winner="rows" if ratio>1 else "prior" if ratio<1 else "tie"
                    table.writerow([layout,case,pair["round"],pair["slot"],pair["first"],
                                    metric,lookup["prior"][metric],lookup["rows"][metric],ratio,winner])
    return out.getvalue().encode()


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
    lines = ["# Granite 1B A400M · two-worker expert rows", "",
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
        lines.append(f"| [{layout}](raw/rows257-scores-{layout}.json) | {fixed:,} | {count*s.WIDTH:,} | "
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
        lines += ["", f"## {layout.capitalize()} · [eight pairs](raw/rows257-time-{layout}.json)", "",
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
                  "then compares matching launches. It excludes setup and time between requests.",
                  "", "### Warm request positions", "",
                  "Each position contains two rounds with opposite launch orders. "
                  "The first two columns per interval give one prior/rows ratio each. "
                  "The last column gives strict wins. [All samples and metrics](positions.csv).", "",
                  "| Request | Position | Request, prior first | Rows first | Wins | "
                  "After first, prior first | Rows first | Wins |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case,details in report["positions"].items():
            if case==s.req.COLD: continue
            for pos,metrics in details["positions"].items():
                cells=[case,pos]
                for key in ("wall_ms","after_first_ms"):
                    metric=metrics[key]
                    cells.extend((f"{metric['prior_first']:.4f}×",f"{metric['rows_first']:.4f}×",
                                  f"{metric['wins']}/2"))
                lines.append("| "+" | ".join(cells)+" |")
    return ("\n".join(lines)+"\n").encode()


def output(records, docs):
    files = {k:(HERE/k).read_bytes() for k in ("run.py","study.py","test_study.py","archive.py")}
    for name in ("sources.json","test_archive.py"):
        files[name] = (HERE/name).read_bytes()
    for key, (raw,log) in records.items():
        files["raw/"+key+".json"] = raw
        files["raw/"+key+".log"] = log
    summary = files["summary.md"] = render(docs)
    positions = files["positions.csv"] = positions_csv(docs)
    checks = "".join(f"{digest(files[k])}  {k}\n" for k in sorted(files))
    return summary, positions, checks.encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action=p.add_mutually_exclusive_group()
    action.add_argument("--add",type=Path,nargs="+", help="Append measured JSON files with matching adjacent logs")
    action.add_argument("--fresh",type=Path,nargs="+", help="Verify a separate run with new binary fingerprints")
    p.add_argument("--complete",action="store_true")
    p.add_argument("--source",type=Path,help="Check scripts and patched files in the measured source export")
    p.add_argument("--patch",type=Path,default=HERE.parent/"candidate.patch.gz")
    a = p.parse_args()
    diff = a.patch.read_bytes()
    need(digest(gzip.decompress(diff) if a.patch.suffix==".gz" else diff)==GIT_PATCH,"Different Git patch")
    if a.fresh:
        print(render(verify(read(a.fresh),a.complete,a.source,True)).decode(),end="")
        return
    targets = [HERE/"summary.md",HERE/"positions.csv",HERE/"SHA256SUMS"]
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
