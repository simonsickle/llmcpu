"""Audit three fresh-process rotations separately from the warm profiler."""
import argparse
from pathlib import Path
from statistics import median
import json

from boundary import PROOF, X1, X2, check_equal, digest, need, old, release_binaries
from check_fresh import ARMS, OFF, ON

LENGTHS = (16,17,31,48,509)
STOCK = "stock"
PROOF_HASH = "5c6a32ae0b70ffbf1473f1cfa6337a5e4b2f26c18785c0774ca54492960be98b"
BENCH_HASH = "0db7cfa4bc42d6285d50e0127f8145c148c2b948bd36a9ff9d2abba839f87598"


def metadata(n):
    path = PROOF / "q40.json"
    need(digest(path)==PROOF_HASH, "Changed b13171 production parity proof")
    fixed = old.load(path)
    fixed["binaries_sha256"]["current_bench"] = release_binaries()["llama-bench"]
    fixed.update(benchmark_mask="0x15",warmup=True,prompt_tokens=n,decode_tokens=8,repeats=1,timing_only=[])
    return fixed


def dispatch(n):
    # A nonempty residual below 16 uses the raw rows function. Full
    # groups of 32 use x2, then another 16 uses x1 when available.
    raw = "llmcpu Q4_0 raw rows AVX-512 VNNI"
    both = {"llmcpu Q4_0 raw GEMV AVX-512 VNNI","llmcpu Q4_0 raw prompt AVX-512 VNNI",
            "llmcpu Q4_0_raw AVX-VNNI","llmcpu Q6_K AVX-VNNI","llmcpu Q6_K dot AVX-512 VNNI",
            "llmcpu Q8_K quantize AVX-512 VNNI","llmcpu VNNI encoding AVX-512VL"}
    on = set(both)
    if n>=32:
        on.add(X2)
    if n%32>=16:
        on.add(X1)
    if n%16:
        on.add(raw)
    return {STOCK:["llmcpu Q4_0_raw stock","llmcpu Q6_K stock","llmcpu Q8_K quantize stock"],
            ON:sorted(on), OFF:sorted(both|{raw})}


def verify(doc, n):
    need(n in LENGTHS, "Unknown fresh workload")
    expected = metadata(n)
    need(doc.keys()==expected.keys()|{"rounds_ns","timing_evidence","prompt","decode"}, "Report keys")
    check_equal({k:doc[k] for k in expected}, expected, "Proof, settings or binaries changed")
    times, evidence = doc["rounds_ns"], doc["timing_evidence"]
    need(type(times) is list and type(evidence) is list and len(times)==len(evidence)==3,
         "Need three CPU rotations")
    observed = dispatch(n)
    for i,(r,e) in enumerate(zip(times,evidence)):
        order = ARMS[i:]+ARMS[:i]
        need(list(r)==list(e)==order and e==observed, "Changed rotation or CPU product markers")
        for arm in order:
            need(set(r[arm])=={"prompt","decode"}, "Workload phases")
            for phase in r[arm].values():
                need(type(phase) is list and len(phase)==1 and type(phase[0]) is int and phase[0]>0,
                     "Expected one positive integer duration")
    results = {}
    for key, count in (("prompt", n),("decode", 8)):
        ns = {arm:[r[arm][key][0] for r in times] for arm in ARMS}
        ratio = {arm:[a/b for a,b in zip(ns[arm], ns[ON])] for arm in (STOCK,OFF)}
        rates = {arm:round(count*1e9/median(ns[arm]),3) for arm in ARMS}
        summary = dict(median_tokens_s=rates,
                       median_paired_avx512_over={arm:round(median(v),4) for arm,v in ratio.items()})
        check_equal(doc[key], summary, "Incorrect fresh summary " + key)
        results[key] = dict(summary=summary, pairs=ratio[OFF], median=median(ratio[OFF]),
                            wins=sum(x>1 for x in ratio[OFF]))
    return results


def transcript(doc):
    proof = doc["parity"]
    lines = [f'{arm} checked {proof["logits"]:,} logits' for arm in proof["matching"]]
    lines += [f'Round {i}  {" ".join(group)}' for i,group in enumerate(doc["rounds_ns"],1)]
    lines.append(json.dumps({k:doc[k] for k in ("prompt","decode")}, indent=2))
    return ("\n".join(lines)+"\n").encode()


def check(path, n):
    doc = old.load(path)
    result = verify(doc,n)
    log = path.with_suffix(".log")
    if log.exists():
        need(log.read_bytes()==transcript(doc), f"Console mismatch at PP{n}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--lengths",type=int,choices=LENGTHS,nargs="+",default=LENGTHS)
    args = parser.parse_args()
    need(len(set(args.lengths))==len(args.lengths), "Repeated workload")
    for n in args.lengths:
        data = check(args.directory/f"split50-{n}.json",n)
        print(f"pp{n}",*(f'{k} {s["median"]:.4f}x {s["wins"]}/3' for k,s in data.items()))


if __name__=="__main__":
    main()
