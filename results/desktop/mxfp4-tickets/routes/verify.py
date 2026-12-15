"""Validate singleton and grouped replay evidence. Run from the project root."""
import argparse
from pathlib import Path

import audit
from audit import require

HERE = Path(__file__).resolve().parent


def multiplicities(single, group, layer):
    if not group:
        return single["prefill"][layer], (1 if layer==23 else 32)
    i = 2*(group-1)
    left, right = [int(single["masks"][s][layer],16) for s in (i,i+1)]
    return [((left>>e)&1)+((right>>e)&1) for e in range(32)], 2


def reconstruct(single, orders, lines=None):
    """Generate the expected bytes without using any observed grouped counts."""
    require(len(orders)==1+single["steps"]//2, "group count")
    expected = []
    for g, order in enumerate(orders):
        require(isinstance(order,str) and len(order)==24 and set(order)<={"g","u"},
                "grouped order")
        for layer, first in enumerate(order):
            counts, tokens = multiplicities(single,g,layer)
            for op in ("gud" if first=="g" else "ugd"):
                i = len(expected)
                record = audit.line(i,layer,op,counts,tokens).encode()
                if lines is not None and lines[i]!=record:
                    raise ValueError(f"group {g}, layer {layer}, {op} expected {record!r}, got {lines[i]!r}")
                expected.append(record)
    return audit.sha(b"".join(expected))


def grouped_events(single, raw):
    lines = raw.splitlines(keepends=True)
    require(len(lines)==72*(1+single["steps"]//2), f"grouped hint count {len(lines)}")
    orders = ["".join("g" if b".ffn_gate_" in lines[i] else "u" for i in range(base,base+72,3))
              for base in range(0,len(lines),72)]
    require(reconstruct(single,orders,lines)==audit.sha(raw),"grouped event bytes")
    return dict(order=orders, hints=len(lines), hint_sha256=audit.sha(raw))


def base(single, digest):
    return dict(format=1, single_sha256=digest, verify_width=2, steps=single["steps"],
                history_sha256=single["history_sha256"], cpus=single["cpus"],
                model_sha256=audit.GGUF, compared_f32=single["compared_f32"])


def validate(single, digest, paired):
    """Call after audit.validate(single). The digest binds the exact singleton file."""
    expected = base(single,digest)
    require(set(paired)==set(expected)|{"order","hints","hint_sha256","observed","swa_tokens"} and
            audit.canonical({k:paired[k] for k in expected})==audit.canonical(expected),
            "wrong singleton, model, history or CPUs")
    n = single["steps"]
    swa = paired["swa_tokens"]
    require(swa is None or (type(swa) is int and swa>0), "invalid sliding window metadata")
    require(type(paired["hints"]) is int and paired["hints"]==72*(1+n//2), "grouped callback count")
    require(reconstruct(single,paired["order"])==paired["hint_sha256"],
            "grouped multiplicities or execution order changed")
    obs = paired["observed"]
    require(set(obs)=={"markers","binary_sha256","scores_sha256","rows"} and
            audit.digest(obs["binary_sha256"]) and
            all(obs["binary_sha256"]!=r["binary_sha256"] for r in single["runs"].values()),
            "different checker required")
    audit.markers("observed",n,obs["markers"])
    for arm, run in single["runs"].items():
        require(obs["scores_sha256"]==run["scores_sha256"] and
                audit.canonical(obs["rows"])==audit.canonical(run["rows"]),
                f"width-two row mismatch against {arm}")
    return single["overlap"]["aligned"]["histogram"]


def verify(one, two, repo=Path(".")):
    single = audit.read(one)
    audit.validate(single,repo)
    return validate(single, audit.sha(one.read_bytes()), audit.read(two))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--single",type=Path,default=HERE/"database.json")
    p.add_argument("--paired",type=Path,default=HERE/"paired.json")
    args = p.parse_args()
    hist = verify(args.single,args.paired,args.repo)
    print("PASS",sum(hist),"layer pairs,",sum(hist)*3,"grouped projection counts,",
          sum(hist)//12*audit.WIDTH,"FP32 scores, overlap [0..4]",hist)
