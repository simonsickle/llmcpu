"""Verify read-hint evidence using only Python and the recorded launch data."""
import argparse
from pathlib import Path
from statistics import median
import json

from protocol import (ARMS, MODELS, PROMPTS, REF, SOURCE, STEPS, check_hint,
                      digest, is_sha, legacy, load, require, schedule, validate_row, validate_sources)


def validate_meta(meta):
    fields = {"version", "model", "model_sha256", "weights", "threads", "mask", "cpus", "drop_gguf",
              "source_sha256", "checker_sha256", "server_sha256", "kind", "steps", "prompt", "order",
              "proof_sha256"}
    require(set(meta) == fields and meta["version"] == "projection-v1", "Invalid trial metadata")
    model = meta["model"]
    require(model in MODELS and meta["model_sha256"] == MODELS[model]["model_sha256"]
            and meta["weights"] in ("mapped", "stream-gguf") and type(meta["drop_gguf"]) is bool
            and meta["threads"] == 3 and meta["cpus"] == [0, 2, 4] and meta["mask"] == "0x15",
            "Unexpected model, file, layout or worker pool")
    require(meta["source_sha256"] == SOURCE and is_sha(meta["checker_sha256"])
            and is_sha(meta["server_sha256"]) and meta["checker_sha256"] != REF["legacy_checker_sha256"]
            and meta["server_sha256"] != meta["checker_sha256"], "Unexpected build identity")
    kind = meta["kind"]
    if kind == "timing":
        n = len(meta["order"])
        require(meta["prompt"] in PROMPTS and n in (6, 12) and meta["steps"] == STEPS
                and meta["order"] == schedule(meta["prompt"], n) and is_sha(meta["proof_sha256"]),
                "Invalid balanced launch plan")
    else:
        require(kind in ("decode", "full") and meta["steps"] == MODELS[model][kind]["positions"]
                and meta["order"] == [list(ARMS)] and meta["prompt"] is None and meta["proof_sha256"] is None,
                "Invalid score plan")


def verify_proof(meta, proof):
    if meta["kind"] != "timing":
        return None
    require(proof and digest(proof) == meta["proof_sha256"], "Supply the matching --proof decode report")
    data = load(proof)
    require(data["header"]["kind"] == "decode", "Timing needs singleton score proof")
    verify(data)
    for k in ("model", "model_sha256", "weights", "threads", "cpus", "source_sha256",
              "mask", "checker_sha256", "server_sha256"):
        require(data["header"][k] == meta[k], "Different proof identity for " + k)
    return check_hint(data["rounds"][0]["off"]["hint"], meta["model"], "off")


def summarize(groups):
    out = {}
    for base, target in (("off", "early"), ("late", "early"), ("off", "late")):
        pair = {}
        for phase in ("launch", "first", "repeat"):
            for key in ("wall_s", "ttft_s"):
                values = [g[base][phase][key] / g[target][phase][key] for g in groups]
                earlier = [list(g).index(base) < list(g).index(target) for g in groups]
                pair[phase + "_" + key] = dict(
                    median=median(values), wins=sum(r > 1 for r in values),
                    base_first=median(r for i, r in enumerate(values) if earlier[i]),
                    target_first=median(r for i, r in enumerate(values) if not earlier[i]))
        out[target + "_over_" + base] = pair
    return out


def journal_rows(data):
    yield data["header"]
    for i, group in enumerate(data["rounds"], 1):
        for arm, row in group.items():
            yield dict(round=i, arm=arm, row=row)
    yield dict(complete=True)


def serialize(record):
    return json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"


def verify(data, proof=None):
    from hashlib import sha256
    require(set(data) == {"header", "rounds", "summary", "journal_sha256"}, "Unrecognized report")
    meta = data["header"]
    validate_meta(meta)
    region = verify_proof(meta, proof)
    ref = None
    for order, group in zip(meta["order"], data["rounds"], strict=True):
        require(order == list(group), "Incomplete rotation or changed arm order")
        for arm, row in group.items():
            trial = validate_row(meta, arm, row)
            if ref is None:
                ref = trial
            require(trial == ref, "Changed output, requested range or selected expert bytes")
            if region:
                require(trial[0][0] == region, "Head region changed from proof")
    expected = summarize(data["rounds"]) if meta["kind"] == "timing" else None
    require(data["summary"] == expected, "Timing summary changed")
    encoded = "".join(serialize(row) for row in journal_rows(data)).encode()
    require(sha256(encoded).hexdigest() == data["journal_sha256"], "Launch journal differs")
    return data


def read_checked(path, proof=None, detached=False):
    data = verify(load(path), proof)
    journal = path.with_suffix(path.suffix + ".rows")
    if not detached or journal.exists():
        require(digest(journal) == data["journal_sha256"], "Missing or changed original journal")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path, nargs="*")
    p.add_argument("--proof", type=Path, help="Matching decode report required for a timing file")
    p.add_argument("--repo", type=Path, help="Optional pinned source checkout")
    p.add_argument("--patched", action="store_true")
    p.add_argument("--detached", action="store_true", help="Require only journal reconstruction if .rows absent")
    args = p.parse_args()
    validate_sources(args.repo, args.patched)
    legacy()
    print("Checked both historical Granite score files separately")
    for path in args.reports:
        data = read_checked(path, args.proof, args.detached)
        h = data["header"]
        print(path.name, h["model"], h["weights"], h["kind"], len(data["rounds"]), "round(s)")
        if h["kind"] == "timing":
            for key, row in data["summary"].items():
                print(key, "launch to finish", row["launch_wall_s"], "launch to first", row["launch_ttft_s"])
        else:
            print(data["rounds"][0]["off"]["scores"]["logits"], "FP32 values per arm")


if __name__ == "__main__":
    main()
