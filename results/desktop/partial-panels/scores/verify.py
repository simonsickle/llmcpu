"""Cross-check published PP28–31 captures against the private Release build."""
import argparse
from pathlib import Path

import scores

CANDIDATE = "e354bffde26d3f5d362cdd67665ebb8920e9d92db795c34ba8fd5fa55ffcbb69"
DRIVER = "fb19f0281a779e39dbee106ee0a9624389d80e5c34c43554944136199a7c43b8"


def validate_many(docs):
    seen,shared,handled = set(),{},[]
    for doc in docs:
        scores.need(doc["checker_sha256"]["candidate"]==CANDIDATE and doc["driver_sha256"]==DRIVER,
                    "Unexpected candidate checker or driver")
        model,mode,suite = key = doc["model"],doc["mode"],doc["suite"]
        scores.need(key not in seen,"Repeated model, mode and suite")
        seen.add(key)
        records = doc["results"]
        for row in records:
            case = model,row["kind"],row["n"]
            # All inputs and scores must be identical across modes. The positive
            # marker can legitimately differ between Q4_0 modes on target widths.
            fixed = {k:v for k,v in row.items() if k!="evidence"}
            fixed["evidence"] = {k:v for k,v in row["evidence"].items() if k!="on"}
            scores.need(shared.setdefault(case,fixed)==fixed,f"Overlapping receipt mismatch {case}")
        totals = sum(r["logits"] for r in records)
        active = sum(bool(scores.expected(model,mode,r["n"],"on")) for r in records)
        handled.append((model,mode,suite,len(records),active,totals))
    scores.need(handled,"No score records")
    return sorted(handled),len(shared)


def verify(receipts):
    return validate_many(scores.audit(path) for path in receipts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("receipts",nargs="+",type=Path)
    a = p.parse_args()
    rows,cases = verify(a.receipts)
    print("| Model | Mode | Suite | Cases | Padded cases | FP32 values per arm |")
    print("| --- | ---: | --- | ---: | ---: | ---: |")
    for model,mode,suite,count,active,total in rows:
        print(f"| {model} | {mode} | {suite} | {count} | {active} | {total:,} |")
    print(f"\n{cases} distinct model, graph and length combinations. Overlaps count once.")


if __name__=="__main__":
    main()
