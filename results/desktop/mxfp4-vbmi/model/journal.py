"""Compare each exported study against the original launch journal, including its final digest."""
import argparse
import json
from pathlib import Path

import audit


def rebuild(doc,raw):
    timing = doc["case"]=="time"
    heading = dict(doc)
    records = []
    if timing:
        del heading["summary"]
        heading["rounds"] = []
        records.append(dict(diagnostic=heading.pop("diagnostic")))
        for i,group in enumerate(doc["rounds"],1):
            records.extend(dict(round=i,arm=k,data=v) for k,v in group.items())
    else:
        heading["runs"] = {}
        records.extend(dict(arm=k,data=v) for k,v in doc["runs"].items())
    values = [dict(header=heading),*records,dict(complete=audit.digest(raw))]
    return b"".join((json.dumps(r,allow_nan=False,separators=(",",":"))+"\n").encode() for r in values)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports",nargs="+",type=Path)
    parser.add_argument("--detached",action="store_true",
                        help="Allow missing journals but still recompute their digests")
    args = parser.parse_args()
    for p in args.reports:
        data = audit.load(p)
        raw = p.read_bytes()
        expected = rebuild(data,raw)
        source = p.with_name(p.name+".rows")
        verified = "reconstructed"
        if source.exists() or not args.detached:
            audit.require(expected==source.read_bytes(),f"Journal mismatch on {p.name}")
            verified="verified"
        print(p.name,audit.digest(raw),verified,"journal",audit.digest(expected))


if __name__=="__main__":
    main()
