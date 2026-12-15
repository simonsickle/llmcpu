"""Estimate grouping opportunities from earlier four-slot traces. No timings."""
from collections import Counter, deque
import gzip
import json
import sys

from native4 import native, need, read

RELEASE = native.PARENT
read(RELEASE/"guard.py","415f9f936bd44c72d3e7064425977da652b35b4c5392eb304821ff556c351ff2")
read(RELEASE.parent/"protocol.py","6dd25660ae93423741156295d1bcf3306f7fb6a604f7ad46324065085df4812a")
sys.path.insert(0,str(RELEASE))
import guard

PINS = {
    "queue-q3": "94529042559b8d96de65b20f6e786d925c1c641d564d37037b36920614593d54",
    "queue-granite": "d648e8639f4b888d63b99b479712d76d008a79c93bb6ebac5c37cc9e9eeabc6c",
    "natural-q3": "bd73293054486e5bb2f6a3af0f5040f93353b5e844f43024e67a6ef1b5791e54",
    "natural-granite": "edec577d15117669503eb9eb17c4286349b3c6f12dea6fb8a300953e3121bcad",
}


def count(run):
    views = [list(map(int,s.split()[3:])) for s in run["trace"] if s.startswith("llmcpu slots view ")]
    # The original lineage check verifies eight four-output warm and reset requests apiece.
    views = deque(views[32:-32])
    need(len(views)==run["calls"] and run["slots"]==4,"Expected four-slot views")
    pending = [deque(row for row in run["rows"] if row["slot"]==s) for s in range(4)]
    live = {}
    shapes = Counter()
    while views:
        _,_,slot,_,prompt,_,_ = views[0]
        if prompt:
            views.popleft()
            need(slot not in live and pending[slot],"Invalid prompt")
            left = pending[slot].popleft()["output_n"]-1
            if left:
                live[slot] = left
            continue
        ids = []
        while views:
            _,n,slot,_,prompt,_,_ = views[0]
            if prompt or (ids and slot<=ids[-1]):
                break
            need(not ids or slot>ids[-1]+1,"Unexpected adjacent split")
            ids.extend(range(slot,slot+n))
            views.popleft()
        need(ids==sorted(live),"Inferred step disagrees with active requests")
        shapes[tuple(ids)] += 1
        for slot in ids:
            live[slot] -= 1
            if not live[slot]:
                del live[slot]
    need(not live and not any(pending),"Missing rows")
    sparse = Counter()
    for ids,n in shapes.items():
        if ids[-1]-ids[0]+1 > len(ids):
            sparse[len(ids)] += n
    need(shapes.total()+sparse.total()+len(run["rows"])==run["calls"],"Call ledger")
    return run["calls"],shapes.total(),sparse[2],sparse[3]


def inspect(label):
    packed = read(RELEASE/"raw"/("eight60-"+label+".json.gz"), PINS[label])
    doc = json.loads(gzip.decompress(packed))
    run = doc["rounds"][0]["exact"]
    guard.lineage(run,"exact",guard.MODELS[doc["model"]][0],doc["scenario"])
    return count(run)


if __name__=="__main__":
    print("Earlier trace | all calls | inferred generation steps | sparse pairs | sparse triples")
    for label in PINS:
        print(label, *inspect(label), sep=" | ")
