"""Reconcile GPT-OSS target and assistant time at each committed output position."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
if not (BASE/"raw/time.json").is_file():
    BASE = next(p/"results/desktop/oss-assistant" for p in HERE.parents
                if (p/"results/desktop/oss-assistant/raw/time.json").is_file())
sys.path.insert(0, str(BASE))
import integrated
import report as original

DIGESTS = {
    "control": "0229828c82a2dcee1cc1b0423f98a2542a726f9c0b8d93180121f569a4fb473f",
    "screen": "8b1a6a03afed3b4dd2ac4f145d675718811c4caa4b75a27f84cad43c0b510a45",
    "proof": "cebab919bc9530065c29ef7b098e794af99c32fc01dd59f8167244d2414875e3",
    "time": "47d8fb257a9a5f3d56f55cd0835f393a04497c73ba01fc5bccb48b758548d55a",
}
OUTCOMES = ("hit", "miss", "none")
REASONS = {"margin":"First margin below 3", "bridge":"No compatible ID after the margin check",
           "empty":"No screen rollout", "last":"One output position remaining"}


def need(ok, label):
    if not ok:
        raise ValueError(label)


def evidence():
    raw = {k:(BASE/"raw"/f"{k}.json").read_bytes() for k in DIGESTS}
    need({k:sha256(v).hexdigest() for k,v in raw.items()} == DIGESTS, "Changed original evidence")
    data = {k:json.loads(v) for k,v in raw.items()}
    t = data["time"]
    need(t["phase"] == "time" and t["policy"] == "one-gap3", "Unexpected timing policy")
    counts = integrated.audit(raw["control"], raw["screen"], t, raw["proof"])
    need((counts["outputs"], counts["hits"], counts["offers"]) == (416, 47, 63), "Wrong evidence set")
    return data


def offer(step, remaining):
    # Recreate the single-token rule independently, using the recorded screen
    # at the delivered position. The final position never permits an offer.
    if remaining == 1:
        return [], "last"
    if not step["roll"]:
        return [], "empty"
    first = step["roll"][0]
    if first["gap"] < 3:
        return [], "margin"
    if not first["proposal"]:
        return [], "bridge"
    return first["proposal"][:1], None


def measure(d, g, target, screen, verified):
    need(d["mode"] == "D" and g["mode"] == "G" and d["pass"] == g["pass"] in (1, 2),
         "Expected a matched measured pair")
    need(d["key"] == g["key"] == target["key"] == screen["key"] == verified["key"], "Prompt mismatch")
    output = target["output"]
    direct = d["groups"]
    need(len(direct) == len(screen["steps"]) == len(output)-1, "Direct coverage")
    need(d["first"] == g["first"] == [output[0], ""] and verified["first"][0] == output[0], "First token")
    need(d["draft_reset_us"] == 0 and verified["mode"] == "G", "Direct arm used a draft or wrong proof")
    for expected, row in zip(output[1:], direct, strict=True):
        need(not row["guess"] and row["accept"] == row["draft_us"] == 0 and
             row["rows"] == [[expected, ""]] and type(row["target_us"]) is int and row["target_us"] > 0,
             "Direct step mismatch")

    parts = Counter(reset=g["draft_reset_us"], first=d["ttft_us"]-g["ttft_us"],
                    whole=d["total_us"]-g["total_us"])
    pos = 0
    for call, proof in zip(g["groups"], verified["groups"], strict=True):
        step = screen["steps"][pos]
        need(step["id"] == output[pos], "Screen position mismatch")
        guess, reason = offer(step, len(direct)-pos)
        need(call["guess"] == proof["guess"] == guess, "Wrong proposal")
        hit = int(guess == output[pos+1:pos+2])
        need(call["accept"] == proof["accept"] == hit, "Wrong acceptance")
        need(len(call["rows"]) == len(guess)+1 and
             [r[0] for r in call["rows"]] == [r[0] for r in proof["rows"]], "Wrong scored history")
        committed = direct[pos:pos+hit+1]
        need(len(committed) == hit+1 and [r["rows"][0] for r in committed] == call["rows"][:hit+1],
             "Committed outputs disagree")
        need(type(call["target_us"]) is int and call["target_us"] > 0 and
             type(call["draft_us"]) is int and call["draft_us"] >= 0, "Invalid duration")
        outcome = "hit" if hit else "miss" if guess else "none"
        parts[outcome] += 1
        parts[outcome+"_direct"] += sum(row["target_us"] for row in committed)
        parts[outcome+"_grouped"] += call["target_us"]
        parts[outcome+"_draft"] += call["draft_us"]
        if reason:
            parts[reason] += 1
            parts[reason+"_draft"] += call["draft_us"]
        pos += hit+1

    need(pos == len(direct) and pos == 2*parts["hit"]+parts["miss"]+parts["none"], "Position coverage")
    need(sum(parts[k] for k in REASONS) == parts["none"] and
         sum(parts[k+"_draft"] for k in REASONS) == parts["none_draft"], "Unclassified assistant time")
    for name in OUTCOMES:
        parts[name+"_saved"] = parts[name+"_direct"] - parts[name+"_grouped"]
    parts["draft"] = sum(parts[k+"_draft"] for k in OUTCOMES) + parts["reset"]
    parts["decode"] = parts["whole"] - parts["first"]
    parts["other"] = parts["decode"] - sum(parts[k+"_saved"] for k in OUTCOMES) + parts["draft"]

    # The independent grouping above must reconstruct every original timing
    # term once accepted and rejected proposal work is combined.
    old = original.decompose(d, g)
    need(parts["hit_saved"] + parts["miss_saved"] == old["saved"] - old["group"] and
         parts["none_saved"] == -old["singleton"] and parts["draft"] == old["draft"] and
         parts["other"] == -old["residual"] and parts["decode"] == old["net"], "Accounting mismatch")
    return parts


def pairs(data):
    indexed = {(r["pass"],r["key"],r["mode"]):r for r in data["time"]["runs"]}
    targets = {r["key"]:r for r in data["control"]["requests"]}
    steps = {r["key"]:r for r in data["screen"]["runs"]}
    proofs = {r["key"]:r for r in data["proof"]["runs"] if r["mode"] == "G"}
    for index in (1, 2):
        for key in data["time"]["keys"]:
            yield (index, key), (indexed[index,key,"D"], indexed[index,key,"G"], targets[key], steps[key], proofs[key])


def total(parts):
    value = Counter()
    for c in parts:
        value.update(c)  # retain negative savings
    return value


def summary(data):
    rows = {name:measure(*args) for name,args in pairs(data)}
    result = total(rows.values())
    need(len(rows)==12 and [result[k] for k in OUTCOMES]==[94,32,600], "Unexpected measured groups")
    return rows, result


def comparison(label, c):
    times = [c[k+"_saved"] for k in OUTCOMES]+[-c["draft"], c["other"], c["decode"], c["first"], c["whole"]]
    return [label, *(c[k] for k in OUTCOMES), *(f"{v/1000:+,.3f}" for v in times)]


def render(data):
    rows, c = summary(data)
    lines = [
        "# What the assistant cost on each decision",
        "",
        "Each of six GPT-OSS prompts ran twice after warmup, with direct and assisted decoding in opposite "
        "orders. One process handled "
        "both passes. Each assisted step either proposed a token that matched, proposed one that missed, "
        "or offered nothing. This [supplement](../README.md#integrated-timing) compares the same delivered "
        "positions in direct and assisted decoding, including work spent checking rejected guesses.",
        "",
        "## Where time went",
        "",
        original.table(["Outcome", "Calls", "Committed IDs", "Mean direct ms", "Mean assisted target ms",
                        "Target saved ms", "Assistant ms"],
            [[label, c[k], c[k]*(2 if k=="hit" else 1), f"{c[k+'_direct']/c[k]/1000:.2f}",
              f"{c[k+'_grouped']/c[k]/1000:.2f}", f"{c[k+'_saved']/1000:+,.1f}", f"{c[k+'_draft']/1000:,.1f}"]
             for k,label in zip(OUTCOMES, ("Hit","Miss","No offer"))]),
        "",
        "A hit commits two IDs, so its direct time includes two consecutive calls. A miss commits just "
        "the correction and still scores a second, rejected history. No-offer groups make one target call. "
        "Mean times in the table include only the target work. The final two columns are sums over both passes.",
        "",
        f"The {c['hit']} hits saved {c['hit_saved']/1e6:.3f} s of target work. The {c['miss']} misses "
        f"cost {-c['miss_saved']/1e6:.3f} s. The assistant used **{c['draft']/1e6:.3f} s**, including "
        f"{c['reset']/1000:.1f} ms for 12 resets. Of that total, {c['none_draft']/1e6:.3f} s "
        f"({100*c['none_draft']/c['draft']:.1f}%) accrued on steps without an offer.",
        "",
        f"Across both passes the assisted runs took {-c['decode']/1e6:.3f} s longer after the first token. "
        f"First-token time moved the other way by {c['first']/1e6:.3f} s, leaving an overall cost of "
        f"{-c['whole']/1e6:.3f} s on these 12 comparisons.",
        "",
        "## Steps without an offer",
        "",
        original.table(["Screen at the same prefix", "Groups", "Integrated assistant ms"],
                       [[label, c[k], f"{c[k+'_draft']/1000:,.3f}"] for k,label in REASONS.items()]),
        "",
        "The [screen](../raw/screen.json) records the difference between the two largest logits on each "
        "first draft prediction. The [timed driver](../integrated.cpp) records actual assistant time for the group. "
        "Aligning them shows that almost all no-offer assistant time coincided with margins below 3. "
        "The timer includes prefix catch-up, tokenization and bookkeeping. The margin is known only after "
        "running the assistant. These costs cannot simply be removed while keeping all the same hits.",
        "",
        "## Reconciliation by prompt and pass",
        "",
        "All time columns below are signed milliseconds saved by the assisted run. "
        "The three target columns plus assistant and other bookkeeping give the decode difference. "
        "Adding the first-ID difference gives the whole reply difference. Totals use unrounded microseconds.",
        "",
        original.table(["Pass / prompt", "Hits", "Misses", "No offer", "Hit target", "Miss target",
                        "No-offer target", "Assistant", "Other", "Decode", "First ID", "Whole reply"],
                       [comparison(f"{i} / {k}", v) for (i,k),v in rows.items()] +
                       [comparison(f"Pass {i}", total(v for (p,_),v in rows.items() if p==i)) for i in (1,2)] +
                       [comparison("Both", c)]),
        "",
        "The two passes move in opposite directions. On parity the assistant offered no IDs in either "
        "pass, yet both assisted decodes finished sooner. The measured differences include changes in "
        "singleton target time and first-ID latency. Treat these figures as accounting for this run. "
        "A new skip policy would need a fresh comparison on held-out prompts.",
        "",
        "## Verify offline",
        "",
        "Run these commands from this directory with Python 3.11 or newer.",
        "",
        "~~~sh",
        "python3 -BS attribution.py",
        "python3 -BS test_attribution.py",
        "~~~",
        "",
        "The [checker](attribution.py) verifies the original hashes, runs the [integrated audit](../integrated.py), "
        "and independently compares all committed winners against the [HTTP control](../raw/control.json) "
        "and direct calls. Every scored ID, including rejected columns, must match the [proof](../raw/proof.json). "
        "Only measured passes 1 and 2 from [time.json](../raw/time.json) enter these tables. The final "
        "sums must agree with the [original accounting](../report.py) at every prompt in each pass.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--print", action="store_true", dest="show")
    args = p.parse_args()
    markdown = render(evidence())
    if args.show:
        print(markdown, end="")
    else:
        need((HERE/"README.md").read_text(encoding="utf-8")==markdown, "Regenerated tables differ")
        print("PASS original evidence, committed and rejected histories, 12 matched pairs and all timing terms")
