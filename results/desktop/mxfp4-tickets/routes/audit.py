"""Reconstruct the exact ordered llmcpu_hint observations and validate score evidence."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

GGUF = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SIZE, WIDTH = 12_109_566_624, 201_088
CONTROL = "0229828c82a2dcee1cc1b0423f98a2542a726f9c0b8d93180121f569a4fb473f"
PROOF = "cebab919bc9530065c29ef7b098e794af99c32fc01dd59f8167244d2414875e3"
SOURCE = Path("results/desktop/oss-assistant/raw")
UPSTREAM = "llmcpu checker upstream b13171"
RAW = "llmcpu MXFP4 rows AVX-512 VNNI"
Q8 = "llmcpu Q8_0 rows AVX-512 VNNI"
MAPPED = "llmcpu checker repack disabled"
NAMES = {"g":"gate", "u":"up", "d":"down"}
LAYERS, EXPERTS, FAN = 24, 32, 4


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return sha256(data).hexdigest()


def packed(ids):
    return struct.pack(f"<{len(ids)}i", *ids)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def source(steps, repo=Path(".")):
    require(type(steps) is int and steps in (32, 64), "expected 32 or 64 decode inputs")
    raw = repo/SOURCE
    a, b = (raw/"control.json").read_bytes(), (raw/"proof.json").read_bytes()
    require(sha(a)==CONTROL and sha(b)==PROOF, "published control or proof changed")
    control, proof = json.loads(a), json.loads(b)
    require(control["layout"]=="mapped" and control["model_sha256"]==proof["target"]==GGUF and
            proof["control"]==CONTROL and proof["phase"]=="proof", "source provenance")
    req, = (r for r in control["requests"] if r["key"]=="database")
    base, = (r for r in proof["runs"] if r["key"]=="database" and r["mode"]=="D")
    prefix, output = req["prompt"], req["output"]
    require(len(prefix)==32 and len(output)==64 and len(base["groups"])==63 and
            all(len(g["rows"])==1 and not g["guess"] for g in base["groups"]), "control lengths")
    expected = [base["first"]] + [g["rows"][0] for g in base["groups"]]
    require([r[0] for r in expected]==output, "historical greedy IDs")
    return dict(format=1, key="database", layout="mapped", quant="MXFP4", steps=steps,
                model_sha256=GGUF, model_bytes=SIZE, proof_sha256=PROOF, control_sha256=CONTROL,
                layers=LAYERS, experts=EXPERTS, top_k=FAN, width=WIDTH, verify_width=1,
                prefix_ids=prefix, decode_ids=output[:steps],
                history_sha256=sha(packed(prefix+output[:steps])),
                published_rows=min(63, steps), compared_f32=WIDTH*steps), expected[1:steps+1]


def line(index, layer, op, counts, tokens):
    name = f"blk.{layer}.ffn_{NAMES[op]}_exps.weight"
    return f"{index} {name} {4 if op=='d' else 1} {tokens} {bytes(counts).hex()}\n"


def digest_events(prefill, masks, orders):
    """Rebuild all three projections including the final cropped prompt layer."""
    require(len(prefill)==LAYERS and len(orders)==len(masks)+1, "event dimensions")
    h = sha256()
    for step, order in enumerate(orders):
        require(isinstance(order, str) and len(order)==LAYERS, "projection order length")
        if step:
            require(len(masks[step-1])==LAYERS, "layer count")
        for layer in range(LAYERS):
            if step:
                value = masks[step-1][layer]
                require(isinstance(value, str) and re.fullmatch("[0-9a-f]{8}", value), "mask format")
                counts = [(int(value,16)>>e)&1 for e in range(EXPERTS)]
            else:
                counts = prefill[layer]
            tokens = 1 if step or layer==LAYERS-1 else 32
            require(len(counts)==EXPERTS and all(type(n) is int and 0<=n<=tokens for n in counts)
                    and sum(counts)==FAN*tokens, "invalid expert multiplicities")
            first = order[layer]
            require(first in ("g","u"), "unknown projection")
            for p, op in enumerate("gud" if first=="g" else "ugd"):
                i = (step*LAYERS+layer)*3+p
                h.update(line(i, layer, op, counts, tokens).encode())
    return h.hexdigest()


def decode_events(raw, steps):
    """No inference from aggregate prompt counts. Each decode input has its own graph."""
    lines = raw.decode("ascii").splitlines(keepends=True)
    require(len(lines)==(steps+1)*LAYERS*3, f"unexpected number of hint callbacks {len(lines)}")
    prefill, masks, orders = [], [], []
    for step in range(steps+1):
        order, row = "", []
        for layer in range(LAYERS):
            i = (step*LAYERS+layer)*3
            fields = lines[i].split()
            require(len(fields)==5, f"bad event {i}")
            counts = bytes.fromhex(fields[4])
            tokens = 1 if step or layer==LAYERS-1 else 32
            require(len(counts)==EXPERTS and max(counts)<=tokens and sum(counts)==FAN*tokens,
                    f"invalid fanout at event {i}")
            projections = "gud" if ".ffn_gate_" in fields[1] else "ugd"
            for p, op in enumerate(projections):
                require(lines[i+p]==line(i+p,layer,op,counts,tokens),
                        f"unexpected projection, layer, shape or counts at event {i+p}: {lines[i+p]!r}")
            order += projections[0]
            if step:
                bits = sum(n << e for e,n in enumerate(counts))
                row.append(f"{bits:08x}")
            else:
                prefill.append(list(counts))
        orders.append(order)
        if step:
            masks.append(row)
    return dict(prefill=prefill, masks=masks, order=orders, hint_sha256=sha(raw), hints=len(lines))


def histogram(masks, stride):
    layers = [[0]*5 for _ in range(LAYERS)]
    for i in range(0, len(masks)-1, stride):
        for layer,(a,b) in enumerate(zip(masks[i], masks[i+1], strict=True)):
            layers[layer][(int(a,16)&int(b,16)).bit_count()] += 1
    counts = [sum(col) for col in zip(*layers, strict=True)]
    shared = sum(n*k for k,n in enumerate(counts))
    return dict(by_layer=layers, histogram=counts, shared=shared, union=8*sum(counts)-shared)


def overlaps(masks):
    return {"neighbors":histogram(masks,1), "aligned":histogram(masks,2)}


def markers(arm, steps, lines):
    required = [MAPPED, f"llmcpu replay 32 {steps}"]
    required += [UPSTREAM] if arm=="upstream" else [RAW,Q8]
    require(all(lines.count(s)==1 for s in required), f"{arm} missing or repeated markers: {lines}")
    require(all(s.startswith("llmcpu ") and "packed" not in s.lower() and
                not s.startswith(("llmcpu MXFP4 routed", "llmcpu MXFP4 GEMV",
                                  "llmcpu MXFP4_pack", "llmcpu replay warm")) for s in lines),
            "unexpected packed or warm path")
    if arm=="upstream":
        require(sorted(lines)==sorted(required), "unexpected upstream path")
    else:
        require(UPSTREAM not in lines, "upstream marker in observed checker")


def digest(s):
    return isinstance(s,str) and re.fullmatch("[0-9a-f]{64}",s) is not None


def validate(doc, repo=Path(".")):
    n = doc["steps"]
    base, reference = source(n,repo)
    require(set(doc)==set(base)|{"cpus","runs","prefill","masks","order","hint_sha256","hints","overlap"},
            "capture keys")
    require(canonical({k:doc[k] for k in base})==canonical(base), "history or model metadata changed")
    cpus = doc["cpus"]
    require(len(cpus)==len(set(cpus))==3 and cpus==sorted(cpus) and
            all(type(c) is int and 0<=c<64 for c in cpus), "CPU IDs")
    require(set(doc["runs"])=={"upstream","observed"}, "checker controls")
    for arm, run in doc["runs"].items():
        require(set(run)=={"binary_sha256","markers","rows","scores_sha256"} and
                digest(run["binary_sha256"]) and digest(run["scores_sha256"]), "checker metadata")
        markers(arm,n,run["markers"])
        rows = run["rows"]
        require(len(rows)==n and all(type(t) is int and 0<=t<WIDTH and digest(h) for t,h in rows),
                "logit row count, winner or hash")
        require(rows[:len(reference)]==reference, "published score row mismatch")
    a,b = doc["runs"]["upstream"],doc["runs"]["observed"]
    require(a["binary_sha256"]!=b["binary_sha256"], "identical checker binaries")
    require(a["rows"]==b["rows"] and a["scores_sha256"]==b["scores_sha256"], "score mismatch")
    require(len(doc["masks"])==n and type(doc["hints"]) is int and doc["hints"]==(n+1)*72,
            "decode step or event count")
    require(digest_events(doc["prefill"],doc["masks"],doc["order"])==doc["hint_sha256"],
            "hint event stream mismatch")
    require(canonical(doc["overlap"])==canonical(overlaps(doc["masks"])), "overlap summary mismatch")
    return doc["overlap"]["aligned"]["histogram"]


def read(path):
    def distinct(pairs):
        d = dict(pairs)
        require(len(d)==len(pairs), "duplicate JSON key")
        return d
    return json.loads(path.read_bytes(), object_pairs_hook=distinct)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("--repo",type=Path,default=Path("."))
    args = parser.parse_args()
    doc = read(args.capture)
    hist = validate(doc,args.repo)
    print("PASS",doc["steps"],"decode inputs,",doc["compared_f32"],"FP32 scores,",
          doc["hints"],"projection events, aligned overlap [0..4]",hist)
