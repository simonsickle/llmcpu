"""Compare only default decisions reached with identical histories."""
import argparse
from gzip import decompress
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import archive as a
from archive import m, r, need, eq

PRIOR = "kvdirect65-check-qwen3-0.6b"
PRIOR_HASH = "ee9adfd6e5ca286c2b690a039900d783daa5f7e2236e39f48b66016ed8798af4"


def compare(left, right, n):
    eq(left["headers"]["plain"]["tokens"][:n], right["headers"]["plain"]["tokens"][:n],
       "Different input prefix")
    left_ids, left_hashes = m.anchor(n, [v for v in left["records"] if v["prefix"] == n])[n]
    right_ids, right_hashes = m.anchor(n, [v for v in right["records"] if v["prefix"] == n])[n]
    same = []
    first = None
    for j, (x, y) in enumerate(zip(left_ids, right_ids, strict=True)):
        # The token at this decision is the winner, not part of the input yet.
        eq(left_ids[:j], right_ids[:j], "Different history")
        same.append(left_hashes[j] == right_hashes[j])
        if x != y:
            need(not same[-1], "Same FP32 row with different greedy winners")
            first = dict(step=j, position=n-1+j, three=x, other=y)
            break
    return dict(prefix=n, compared=len(same), prompt_equal=same[0],
                continuation_equal=sum(same[1:]), first_difference=first)


def checks():
    # Verify both source archives before comparing their baseline trajectories.
    pairs = a.load()
    blob = (m.PROBE.parent/"raw"/(PRIOR+".json.gz")).read_bytes()
    eq(r.sha(blob), PRIOR_HASH, "Changed three-worker capture")
    reference = r.read(decompress(blob))
    m.c.verify(reference, decompress((m.ROOT/m.HISTORY).read_bytes()))
    eq(reference["settings"], m.c.settings(m.MODEL, True, 0), "Unexpected three-worker settings")
    settings = reference["settings"]
    rows = []
    for cpus, (count, _, _) in m.PLACEMENT.items():
        key = f"kvmulti73-{count}-check"
        doc = r.read(pairs[key][0])
        cfg = doc["settings"]
        eq(cfg, m.settings(cpus, False, True), "Wrong worker proof")
        eq(doc["build"]["inputs"]["build/kvdirect65/direct"], reference["build"]["binary"]["direct"],
           "Wrong parent executable")
        for field in ("model", "model_sha256", "text_sha256", "layers", "heads", "kv_heads", "key_width",
                      "value_width", "kv_type", "vocab", "steps", "strict", "poll", "ctx", "batch",
                      "ubatch", "gpu_layers", "mapped", "repack"):
            eq(cfg[field], settings[field], "Different comparison setting "+field)
        eq({k: v for k, v in cfg["env"]["plain"].items() if not k.startswith("KVMULTI_")},
           settings["env"]["plain"], "Different baseline switches")
        for n in cfg["lengths"]:
            rows.append(dict(workers=count, label=key, **compare(reference, doc, n)))
    return rows


def table(rows):
    lines = ["# Do the default CPU decisions agree across worker counts?", "",
             "These are the default arms of [the placement study](../summary.md) and the earlier "
             f"[three-worker comparison](../../raw/{PRIOR}.json.gz). Each arm uses Qwen3 0.6B Q8_0, "
             "the same input token IDs, mapped weights, FP16 KV storage and the same 256-token prefill "
             "boundaries. The earlier run retained two complete prompt blocks after removing a five-token "
             "tail from a short control. The newer runs began at the 2,048-token input.", "",
             "Each input has one final prompt decision and 16 continuation decisions. The table includes "
             "a decision only if both previous token histories match exactly. It includes the first different "
             "winner and excludes all later rows. Decision zero comes from the last prompt token.", "",
             "| Workers | Prefix | Decisions compared | Prompt hash equal | Continuation hashes equal | First different winner, three → other |",
             "| --- | ---: | ---: | --- | ---: | --- |"]
    for item in rows:
        diff = item["first_difference"]
        label = "None" if diff is None else f"Step {diff['step']}, ID {diff['three']} → {diff['other']}"
        lines.append(f"| [3 vs {item['workers']}](../raw/{item['label']}.json.gz) | {item['prefix']:,} | "
                     f"{item['compared']}/17 | {'Yes' if item['prompt_equal'] else 'No'} | "
                     f"{item['continuation_equal']}/{item['compared']-1} | {label} |")
    lines += ["", "A hash covers all 151,936 FP32 values before sampling. A different hash shows that some "
              "bytes changed. It cannot show the magnitude of the numerical change. The worker count can "
              "change how partial sums are divided and reduced. This is why every kernel comparison uses "
              "its own baseline and independent checker at the same worker count.", "",
              "Verify from this directory with Python 3.11 or newer. No model files are needed.", "",
              "~~~bash", "python3 -BS compare.py --check", "python3 -BS test_compare.py", "~~~", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = table(checks())
    if args.check:
        eq((HERE/"README.md").read_bytes().decode(), text, "Changed comparison")
        print("PASS six baseline comparisons with matching histories")
    else:
        print(text, end="")
