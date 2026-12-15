"""Recompute every route, order, winner and logit comparison from the six traces."""
import argparse
from pathlib import Path

from protocol import Controls,HERE,NAMES,need,same


def precise(d):
    return not (d["changed_rows"] or d["changed_winners"] or d["changed_layers"])


def match(doc):
    cmp = doc["comparison"]
    names = [key for key in ("singleton","ordinary") if precise(cmp[key])]
    if cmp["prefill_changes"]:
        return "prefix changed"
    return names[0] if names else "neither"


def load(ref, raw, keys, rebuilt=False):
    data = {}
    for key in keys:
        doc = ref.audit.read(raw/(key+".json"))
        ref.check(key,doc,rebuilt)
        data[key] = doc
    need(len({d["binary_sha256"] for d in data.values()})==1,"mixed checker binaries")
    need(len({tuple(d["cpus"]) for d in data.values()})==1,"mixed CPU affinity")
    return data


def number(changed):
    return str(len(changed)) if not changed else f"{len(changed)} (first {changed[0]})"


def route_change(doc, reference, changes):
    if not changes["first_change"]:
        return "—"
    step,layer = changes["first_change"]
    g = step//2
    def fields(row):
        return tuple(int(row[k][g][layer],16) for k in ("occupied","shared"))
    left,right = fields(reference),fields(doc)
    def count(pair,k):
        return sum((b>>k)&1 for b in pair)
    diff = [f"{k} ({count(left,k)}→{count(right,k)})" for k in range(32)
            if count(left,k)!=count(right,k)]
    need(diff and step%2==0,"route difference coordinates")
    return f"{step}–{step+1} / {layer} / "+", ".join(diff)


def coordinate(v):
    return "—" if v is None else f"{v[0]}–{v[0]+1} / {v[1]}"


def table(ref,data):
    out = ["# Width-two verification settings","",
           "Each row replays the same 64 continuation IDs in 32 groups following 32 prefix IDs. "
           "The comparison uses complete 201,088-value score rows, next-token winners and 32 expert counts per layer. "
           "Every reported run uses three CPU threads.","",
           "| Setting | Mask | Custom F32 allowed | Changed prefix layers | Exact match |",
           "| --- | ---: | --- | ---: | --- |"]
    for key,doc in data.items():
        full = "no" if doc["no_f32"] else "yes"
        out.append(f"| {key} | {doc['stable']} | {full} | {len(doc['comparison']['prefill_changes'])} | {match(doc)} |")
    out.extend(["","An exact match includes all score rows, IDs and expert multiplicities. "
                "The singleton comparison combines the two aligned membership masks per layer. "
                "Ordinary uses the measured width-two control without ordered verification.",
                "","Positions below index the continuation from zero. Add 32 for absolute context positions. "
                "The first changed route is given as input pair / layer."])
    for target,title in (("singleton","Differences from singleton replay"),("ordinary","Differences from ordinary width two")):
        out.extend(["",f"## {title}","",
                    "| Setting | Changed rows | Changed IDs | Changed layer pairs | First route |",
                    "| --- | ---: | ---: | ---: | --- |"])
        for key,doc in data.items():
            d = doc["comparison"][target]
            winners = [v[0] for v in d["changed_winners"]]
            out.append(f"| {key} | {number(d['changed_rows'])} | {number(winners)} | "
                       f"{d['changed_layers']} | {coordinate(d['first_change'])} |")
    out.extend(["","## First observed route changes from singleton","","The final column lists each changed "
                "expert and its count before and after the change. Order within a four-expert selection is unavailable.",
                "","| Setting | Input pair / layer / expert (counts) |","| --- | --- |"])
    for key,doc in data.items():
        change = route_change(doc,ref.stable,doc["comparison"]["singleton"])
        out.append(f"| {key} | {change} |")
    out.extend(["","## Locations within the ordinary width-two control","",
                "Each layer is visited once per input pair. Counts below refer to the original fixed history. "
                "Different next-token winners do not change later inputs.","",
                "| Layer | Changed pairs out of 32 |","| ---: | ---: |"])
    ordinary = ref.plain["comparison"]["route_changes"]
    for layer in range(24):
        out.append(f"| {layer} | {sum(row[1]==layer for row in ordinary)} |")
    return "\n".join(out)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes",type=Path,default=HERE.parent/"routes")
    parser.add_argument("--raw",type=Path,default=HERE/"raw")
    parser.add_argument("--repo",type=Path,default=Path("."))
    parser.add_argument("--only",nargs="+",choices=tuple(NAMES))
    parser.add_argument("--check-table",type=Path)
    parser.add_argument("--rebuilt",action="store_true")
    args = parser.parse_args()
    keys = args.only or list(NAMES)
    need(len(set(keys))==len(keys),"duplicate setting")
    if not args.only:
        need({p.stem for p in args.raw.glob("*.json")}==set(NAMES),"expected exactly six traces")
    ref = Controls(args.routes,args.repo)
    data = load(ref,args.raw,keys,args.rebuilt)
    report = table(ref,data)
    if args.check_table:
        need(args.check_table.read_text()==report,"table changed")
        print("PASS",len(data),"settings, per setting 64 score rows, 768 layer pairs and 2376 projections")
    else:
        print(report,end="")


if __name__=="__main__":
    main()
