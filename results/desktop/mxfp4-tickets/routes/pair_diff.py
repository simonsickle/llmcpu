"""Audit width-two traces without assuming equivalent singleton routing."""
import argparse
from pathlib import Path
import re

import audit
from audit import require
from verify import multiplicities, base

HERE = Path(__file__).resolve().parent


def bits(counts, target):
    return f"{sum((v>=target)<<e for e,v in enumerate(counts)):08x}"


def actual(single, raw):
    """Check every event, allowing a different route in the width-two execution."""
    lines = raw.splitlines(keepends=True)
    n = single["steps"]//2
    require(len(lines)==72*(1+n), "width-two hint count")
    occupied, shared, order = [],[],[]
    for g in range(n+1):
        used, overlap, first = [],[], ""
        for layer in range(24):
            i = 72*g+layer*3
            fields = lines[i].split()
            require(len(fields)==5, f"event {i} format")
            counts = bytes.fromhex(fields[4].decode())
            expected, tokens = multiplicities(single,g,layer)
            if g:
                require(len(counts)==32 and sum(counts)==8 and max(counts)<=2, f"event {i} fanout")
                used.append(bits(counts,1))
                overlap.append(bits(counts,2))
            else:
                require(list(counts)==expected, "prefix route changed")
            ops = "gud" if b".ffn_gate_" in fields[1] else "ugd"
            first += ops[0]
            for j, op in enumerate(ops):
                require(lines[i+j]==audit.line(i+j,layer,op,counts,tokens).encode(),
                        f"group {g}, layer {layer}, {op} mismatch")
        order.append(first)
        if g:
            occupied.append(used)
            shared.append(overlap)
    return dict(occupied=occupied, shared=shared, order=order, hints=len(lines),hint_sha256=audit.sha(raw))


def score_delta(left,right):
    rows = list(zip(left["rows"],right["rows"],strict=True))
    return dict(changed_scores=[i for i,(x,y) in enumerate(rows) if x[1]!=y[1]],
                changed_winners=[[i,x[0],y[0]] for i,(x,y) in enumerate(rows) if x[0]!=y[0]])


def compare(single, grouped):
    changes, hist, shared_total = [],[0]*5,0
    for g in range(single["steps"]//2):
        for layer in range(24):
            expected,_ = multiplicities(single,g+1,layer)
            used, shared = grouped["occupied"][g][layer],grouped["shared"][g][layer]
            k = int(shared,16).bit_count()
            hist[k] += 1
            shared_total += k
            if used!=bits(expected,1) or shared!=bits(expected,2):
                changes.append([2*g,layer,bits(expected,1),bits(expected,2),used,shared])
    a,b = grouped["runs"]["upstream"],grouped["runs"]["observed"]
    s = single["runs"]["upstream"]
    return dict(route_changes=changes, histogram=hist, shared=shared_total,
                singleton_vs_upstream=score_delta(s,a),singleton_vs_observed=score_delta(s,b),
                upstream_vs_observed=score_delta(a,b))


def reconstruct(single, grouped):
    """Rebuild the width-two event bytes from the actual union and intersection sets."""
    n = single["steps"]//2
    require(len(grouped["occupied"])==len(grouped["shared"])==n and
            len(grouped["order"])==n+1 and type(grouped["hints"]) is int and
            grouped["hints"]==72*(n+1),"group count")
    out = []
    for g,order in enumerate(grouped["order"]):
        require(isinstance(order,str) and re.fullmatch("[gu]{24}",order),"projection order")
        if g:
            used,shared = grouped["occupied"][g-1],grouped["shared"][g-1]
            require(len(used)==len(shared)==24,"layer count")
        for layer,first in enumerate(order):
            if g:
                require(all(isinstance(s,str) and re.fullmatch("[0-9a-f]{8}",s)
                            for s in (used[layer],shared[layer])),"mask syntax")
                a,b = int(used[layer],16),int(shared[layer],16)
                require((a&b)==b and a.bit_count()+b.bit_count()==8,"inconsistent shared experts")
                counts = [((a>>e)&1)+((b>>e)&1) for e in range(32)]
                tokens = 2
            else:
                counts,tokens = multiplicities(single,0,layer)
            for op in ("gud" if first=="g" else "ugd"):
                out.append(audit.line(len(out),layer,op,counts,tokens).encode())
    return audit.sha(b"".join(out))


def same(a,b):
    return audit.canonical(a)==audit.canonical(b)


def check_run(single, arm, run, ordered):
    n = single["steps"]
    require(set(run)=={"markers","binary_sha256","rows","scores_sha256"} and
            audit.digest(run["scores_sha256"]) and audit.digest(run["binary_sha256"]),"run metadata")
    audit.markers(arm,n,run["markers"])
    modes = [s for s in run["markers"] if s.startswith("llmcpu verification order")]
    require(modes==(["llmcpu verification order 15"] if ordered else []),"verification mode")
    if arm=="upstream":
        require(run["binary_sha256"]==single["runs"][arm]["binary_sha256"],"upstream binary")
    else:
        require(all(run["binary_sha256"]!=x["binary_sha256"] for x in single["runs"].values()),
                "observed binary")
    require(len(run["rows"])==n and all(type(top) is int and 0<=top<audit.WIDTH and
            audit.digest(sha) for top,sha in run["rows"]),"score evidence")
    ref = single["runs"]["upstream"]
    require((run["scores_sha256"]==ref["scores_sha256"])==
            (run["rows"]==ref["rows"]),"score stream and row evidence disagree")


def check_common(single, digest, grouped, ordered):
    expected = base(single,digest)
    expected["format"] = 3 if ordered else 2
    extra = {"stable","observed"} if ordered else {"runs","comparison"}
    require(set(grouped)==set(expected)|extra|{"swa_tokens","order","hints","occupied","shared","hint_sha256"}
            and same({k:grouped[k] for k in expected},expected),"grouped metadata")
    window = grouped["swa_tokens"]
    require(window is None or (type(window) is int and window>0),"sliding window")
    require(reconstruct(single,grouped)==grouped["hint_sha256"],"grouped event bytes changed")


def validate(single, digest, grouped):
    check_common(single,digest,grouped,False)
    require(set(grouped["runs"])=={"upstream","observed"},"grouped checker controls")
    for arm,run in grouped["runs"].items():
        check_run(single,arm,run,False)
    a,b = grouped["runs"]["upstream"],grouped["runs"]["observed"]
    require((a["scores_sha256"]==b["scores_sha256"])==(a["rows"]==b["rows"]),
            "width-two stream and rows disagree")
    comparison = compare(single,grouped)
    require(same(comparison,grouped["comparison"]),"diagnostic comparison changed")
    return comparison


def validate_ordered(single, digest, grouped, ordered):
    check_common(single,digest,ordered,True)
    run = ordered["observed"]
    check_run(single,"observed",run,True)
    require(ordered["stable"]==15 and run["binary_sha256"]==grouped["runs"]["observed"]["binary_sha256"]
            and ordered["swa_tokens"]==grouped["swa_tokens"],"ordered control")
    diagnostics = compare(single,dict(ordered,runs={"upstream":single["runs"]["upstream"],"observed":run}))
    return diagnostics


def verify_files(one,two,repo=Path("."),ordered=None):
    single, grouped = audit.read(one),audit.read(two)
    audit.validate(single,repo)
    digest = audit.sha(one.read_bytes())
    result = validate(single,digest,grouped)
    if ordered is not None:
        d = validate_ordered(single,digest,grouped,audit.read(ordered))
        require(not d["route_changes"] and not any(d["singleton_vs_observed"].values()),
                "ordered verification differs from singleton")
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--single",type=Path,default=HERE/"database.json")
    p.add_argument("--paired",type=Path,default=HERE/"paired-v2.json")
    p.add_argument("--stable",type=Path)
    p.add_argument("--repo",type=Path,default=Path("."))
    args = p.parse_args()
    delta = verify_files(args.single,args.paired,args.repo,args.stable)
    print("Validated diagnostics, changed layer pairs",len(delta["route_changes"]),
          "actual width-two overlap",delta["histogram"])
    for name in ("singleton_vs_upstream","singleton_vs_observed","upstream_vs_observed"):
        print(name,len(delta[name]["changed_scores"]),"changed rows, winners",delta[name]["changed_winners"])
    if args.stable:
        print("Ordered width two reproduced singleton scores, winners and multiplicities")
