"""Add the observed 257/255 rewind failure and a nine-ID follow-up to the frozen score protocol."""
import argparse
from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import cases
from cases import a, HERE
import gate
import study

PRIOR = "dbdb8be20739ee8f54dfb451ec18ab7e33a3fc34d6ba2f3012ce6b1c6366bde5"
BASE_TOOLS, BASE_EVALUATE = gate.tools, gate.evaluate


@lru_cache(None)
def controls():
    raw = (HERE.parent/"ring/raw/oss-ring57-768-257-255.json").read_bytes()
    a.need(sha256(raw).hexdigest() == PRIOR, "Different unguarded control")
    rejected = a.parse(raw)
    a.need(not rejected["result"]["passed"] and rejected["result"]["distances"] == [257,255],
           "Wrong rewind case")
    return rejected["launches"][0], cases.control("aligned")["launches"][0]


def tools():
    return {**BASE_TOOLS(), "recovery.py":sha256(Path(__file__).read_bytes()).hexdigest(),
            "oss-ring57-768-257-255.json":PRIOR}


def plans(name, data, staff, prior=()):
    a.need(name == "recovery" and not data and not prior, "Unexpected recovery case")
    original, aligned = controls()
    prompts = [r["payload"]["prompt"] for r in original["rows"]] + [aligned["rows"][0]["payload"]["prompt"]]
    a.need(list(map(len,prompts)) == [1022,1020,774,775], "Unexpected recovery lengths")
    a.inputs(cases.control("aligned")["tokenization"], staff, 768)
    return [(p,4,True) for p in prompts]


def evaluate(doc, staff):
    result = BASE_EVALUATE(doc,staff)
    requests = plans("recovery",[],staff)
    original, aligned = controls()
    reference = []
    for old in (original,aligned):
        old_inputs = [r["payload"]["prompt"] for r in old["rows"]]
        rows = a.trace(old,old_inputs,dict(steps=4,boundary=768))
        reference.extend(rows if old is original else rows[:1])
    current, _ = gate.trace(doc["launches"][0],"original",requests,False,a.digest([]))
    delta = gate.compare([dict(row,stop="limit") for row in reference],current)
    result["differences"]["prior_release"] = delta
    result["passed"] = result["passed"] and not delta and result["cache_n"] == [0,0,768,768]
    return result


@contextmanager
def profile():
    # Register only this extra fixture. The original verifier still checks
    # every slot, cache calculation and delivered score before the extra
    # cross-release comparison. The original scripts remain byte-identical.
    with (patch.object(cases,"SCENARIOS",("recovery",)), patch.object(cases,"plans",plans),
          patch.object(gate,"tools",tools), patch.object(gate,"evaluate",evaluate)):
        yield


def main():
    with profile():
        if sys.argv[1:2] != ["check"]:
            return study.main()
        p = argparse.ArgumentParser()
        p.add_argument("report",type=Path)
        p.add_argument("--fixture",type=Path,default=a.FIXTURE)
        p.add_argument("--review",action="store_true")
        args = p.parse_args(sys.argv[2:])
        return gate.check(args.report,args.fixture,args.review)


if __name__ == "__main__":
    sys.exit(main())
