"""Preserve a failed launch check and pin the two prompts that missed JSON recognition."""
import gzip
import json
from pathlib import Path

import examples


def verify():
    r = examples.r
    here = Path(__file__).resolve().parent
    pins = (here/"launch.sha256").read_bytes()
    raw = gzip.decompress((here/"rejected.json.gz").read_bytes())
    r.need(r.digest(raw)=="68d32722acd8db2d720f869b17d8a9a883fae9de0f27c100156b6d946f36d971",
           "Changed rejected run")
    doc = json.loads(raw)
    r.need(examples.original(pins)==examples.OLD and doc["config"]==r.config("q2","check",pins)
           and not doc["summary"],"Different inputs or completed report")
    group, = doc["rounds"]
    r.need(group["cases"]==list(r.CASES) and group["order"]==list(r.ARMS),"Order")
    runs = group["runs"]
    for arm in ("direct","old"):
        r.audit_run("check",arm,runs[arm],group["cases"])
    candidate = runs["auto"]
    r.need(not any(t==r.MARK for t in candidate["events"]),"Expected missing JSON marker")
    try:
        r.audit_run("check","auto",candidate,group["cases"])
    except ValueError as exc:
        r.need(str(exc)=="Incorrect JSON source dispatch or reset",str(exc))
    else:
        raise ValueError("Expected a rejection")
    for key in r.TIMED:
        prompt = r.TASKS[key][0]
        prefix,source = prompt.split("\n\n")
        pos = prefix.index(":\n")
        r.need(prompt[pos+2:].startswith('print("') and len(json.loads(source))==16,"Boundary")
    print("Reproduced missing JSON recognition in the rejected run.")


if __name__=="__main__":
    verify()
