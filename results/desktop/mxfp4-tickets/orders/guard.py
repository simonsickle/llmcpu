"""Fail closed unless the FP32 intervention and all counter-controls reproduce the study."""
import argparse
from pathlib import Path

import analyze
from protocol import Controls,HERE,NAMES,need


def verify(ref,data):
    need(set(data)==set(NAMES),"all six cases required")
    for key,doc in data.items():
        expected = "singleton" if key=="f32" else "ordinary"
        need(analyze.match(doc)==expected,f"{key} did not reproduce {expected}")
        target = ref.stable if expected=="singleton" else ref.plain
        need(doc["occupied"]==target["occupied"] and doc["shared"]==target["shared"] and
             doc["order"]==target["order"] and doc["hint_sha256"]==target["hint_sha256"],
             f"{key} route order or multiplicities changed")
        other = doc["comparison"]["ordinary" if expected=="singleton" else "singleton"]
        need(other["changed_rows"]==list(range(2,64)) and
             [change[0] for change in other["changed_winners"]]==[25,27] and
             other["changed_layers"]==53 and other["first_change"]==[8,17],
             f"{key} did not preserve the measured counterexample")
    return True


def run(args):
    need({p.name for p in args.raw.glob("*.json")}=={k+".json" for k in NAMES},"study files")
    ref = Controls(args.routes,args.repo)
    data = analyze.load(ref,args.raw,NAMES,args.rebuilt)
    verify(ref,data)
    if args.table:
        need(args.table.read_text()==analyze.table(ref,data),"table does not reproduce")
    print("PASS six settings, 64 rows and 768 layer pairs each, split by ordered FP32 dispatch")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--routes",type=Path,default=HERE.parent/"routes")
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--raw",type=Path,default=HERE/"raw")
    p.add_argument("--table",type=Path)
    p.add_argument("--rebuilt",action="store_true")
    run(p.parse_args())
