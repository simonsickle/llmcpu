"""Verify paired Q5_0 server records and rebuild the tables. Uses only the standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ARCHIVE = {
    "avx2": "e4eeefa05db90bb5d3b97ad5ebe937abda829e9e81d380055dc6601ffb794717",
    "vnni256": "956f2a18a335f22d72fee3fbca1ee7e3f8acae3e707a4b4bc6f4a9310e240fc2",
}
SERVER = "8014c1788fc587b777c21b2902438f55c3d319bf95f357df2271c0522900317d"
PROBE = "5d1cc3aabc841e2e87f9002fffdd5484126ab7e4c97f5fc15f8dd3d87381a7cb"
MODEL = {"bytes": 105454432, "sha256": "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"}
PROMPTS = (7, 128, 7)
STEPS = 128
PHASES = ("first7", "prompt128", "last7")
FEATURES = ("AVX2", "AVX_VNNI", "VNNI_VL", "VNNI_512")
# The same answer is required in both arms, on both ISAs and on repeated requests.
SIGNATURES = {
    "7": {
        "inputs": 7,
        "outputs": 128,
        "input_sha256": "3626035ba37899cd3686919aa7349f757b815d847d06608d1048d4d3fa882f52",
        "output_sha256": "a32843f1026fe44c87c177e9dd58fbeb4ed717af2cf5c3f7d202a944c6227d18",
        "prefix16_sha256": "11ba2dc818709afddfc8a8fe5e961c287b06e9f9701e83cb869dc5841b6c7745",
        "text_sha256": "e2544481d8bc260ab6f5e7361e64a571b47cd0a1fcfdb6c8e415b509963a16ea",
    },
    "128": {
        "inputs": 128,
        "outputs": 128,
        "input_sha256": "daa54b2e28e3325ac58b5dd70eeabf886ce2ff3fbe797005427c10778873bdd3",
        "output_sha256": "733eaecb367794bbb545f917619608b342079d2a2ed32f2b0173bd582df8d0a3",
        "prefix16_sha256": "dd347640aba28992a5e04a346dac3020fccca75798b5ce29a91ced5e012aeb54",
        "text_sha256": "1ccbfee8eb19d86494251ebe1c26ada812eb5a5877f1305ed431146293c858b7",
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(actual, expected, label):
    # Preserve the distinction between true, 1 and 1.0 in recorded controls.
    require(json.dumps(actual, sort_keys=True, allow_nan=False) ==
            json.dumps(expected, sort_keys=True, allow_nan=False), f"Changed {label}")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "Duplicate JSON key")
    return obj


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def check_features(isa, features):
    require(isa in ARCHIVE and set(features) == set(FEATURES), "Invalid ISA or feature set")
    flags = tuple(features[k] for k in FEATURES)
    # The full-width probe reports VNNI_VL only for an EVEX-only processor.
    # A dual-encoding processor uses VEX for ordinary strips, EVEX for 3x8.
    require(all(type(x) is int for x in flags) and flags in (
        (1, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 1), (1, 1, 0, 1)), "Inconsistent CPU features")
    require(isa == "avx2" or features["VNNI_512"], "This default needs AVX-512VL VNNI. Use --isa avx2.")


def configuration(isa, rounds, cpus, features, server, probe):
    check_features(isa, features)
    require(type(rounds) is int and rounds >= 2 and rounds % 2 == 0, "Use a positive even number of rounds")
    require(type(cpus) is list and 1 <= len(cpus) <= 256 and
            all(type(c) is int and 0 <= c < 512 for c in cpus) and cpus == sorted(set(cpus)),
            "Invalid worker affinity")
    require(all(re.fullmatch("[0-9a-f]{64}", h) for h in (server, probe)) and server != probe,
            "Invalid executable fingerprints")
    return dict(kind="replay", isa=isa, rounds=rounds, prompts=list(PROMPTS), steps=STEPS, weights="mapped",
                gpu_layers=0, threads=len(cpus), affinity=cpus, mask=hex(sum(1 << c for c in cpus)),
                features=features, tool="llama-server", binary_sha256=server, model=MODEL, probe_sha256=probe,
                fresh_process_per_arm=True, automatic_warmup=False, delivery_checked=True, context=4096,
                repetitions=1)


def controls(isa, arm):
    values = {"STOCK": "0", "TRACE": "1", "TEST_IDS": "1"}
    if isa == "avx2":
        values["VNNI"] = "0"
    else:
        values["AVX512"] = "256"
    if arm == "off":
        values["Q50_PROMPT_256"] = "0"
    return values


def check_products(products, isa, arm):
    gemv = "llmcpu Q5_0 raw GEMV " + ("AVX2" if isa == "avx2" else "AVX-VNNI")
    prompt = ("llmcpu Q5_0 raw prompt AVX2-FMA" if isa == "avx2"
              else "llmcpu Q5_0 3x8 mapped prompt AVX-512VL")
    require(len(products) == (1 if arm == "off" else 2), "Unexpected number of product markers")
    delivered, name = products[0]
    require(type(delivered) is int and 0 <= delivered < STEPS and name == gemv, "Missing first singleton")
    if arm == "new":
        same(products[1], [STEPS, prompt], "prompt event or delivery position")


def metrics(record, n):
    signature = SIGNATURES[str(n)]
    measured = ("prompt_ms", "ttft_ms", "wall_ms", "decode_tps")
    same({k: v for k, v in record.items() if k not in (*measured, "gaps_us")},
         dict(prompt_n=n, predicted_n=STEPS, cache_n=0, draft_n=0, draft_n_accepted=0,
              output_sha256=signature["output_sha256"], text_sha256=signature["text_sha256"],
              delivered_sha256=signature["output_sha256"]), "request, cache or answer")
    require(all(positive(record[k]) for k in measured), "Invalid timing")
    gaps = record["gaps_us"]
    require(len(gaps) == STEPS - 1 and all(type(g) is int and g >= 0 for g in gaps),
            "Expected 127 rounded microsecond gaps")
    # Rounding each interval can add up to half a microsecond per gap.
    require(record["prompt_ms"] <= record["wall_ms"] and sum(gaps[:16]) and sum(gaps[-64:]) and
            sum(gaps) <= (record["wall_ms"] - record["ttft_ms"]) * 1000 + 64,
            "Impossible delivery times")
    return dict(prompt_ms=record["prompt_ms"], ttft_ms=record["ttft_ms"], wall_ms=record["wall_ms"],
                server_tps=record["decode_tps"], client_tps=127e6 / sum(gaps),
                early16_tps=16e6 / sum(gaps[:16]), late64_tps=64e6 / sum(gaps[-64:]),
                gap_p95_ms=sorted(gaps)[math.ceil(.95 * len(gaps)) - 1] / 1000, peak_ms=max(gaps) / 1000)


def paired(off, new, *, rate):
    ratios = [b/a if rate else a/b for a, b in zip(off, new)]
    return dict(off=median(off), new=median(new), ratio=median(ratios), wins=sum(r > 1 for r in ratios),
                pairs=len(ratios), off_first=median(ratios[::2]), new_first=median(ratios[1::2]),
                min=min(ratios), max=max(ratios))


def summarize(data):
    isa, rounds = data["isa"], data["rounds"]
    header = configuration(isa, rounds, data["affinity"], data["features"],
                           data["binary_sha256"], data["probe_sha256"])
    same({k: v for k, v in data.items() if k not in ("trials", "signatures", "summary")}, header, "trial settings")
    same(data["signatures"], SIGNATURES, "input or output fingerprints")
    require(len(data["trials"]) == rounds, "Incomplete trial sequence")
    records = {"off": [], "new": []}
    for index, trial in enumerate(data["trials"]):
        order = ["new", "off"] if index % 2 else ["off", "new"]
        require(list(trial) == order, f"Unexpected arm order in round {index+1}")
        for arm, run in trial.items():
            require(set(run) == {"settings", "products", "requests", "setup_ms"} and positive(run["setup_ms"]),
                    "Invalid server record")
            same(run["settings"], controls(isa, arm), "child settings")
            check_products(run["products"], isa, arm)
            require(len(run["requests"]) == len(PROMPTS), "Expected exactly three requests per process")
            records[arm].append([metrics(r, n) for r, n in zip(run["requests"], PROMPTS)])

    summary = {}
    for i, phase in enumerate(PHASES):
        summary[phase] = {}
        for key in records["off"][0][i]:
            off, new = ([s[i][key] for s in records[arm]] for arm in ("off", "new"))
            # A stream that batches many IDs can yield zero-valued gap percentiles.
            if key in ("gap_p95_ms", "peak_ms") and min(off + new) == 0:
                continue
            summary[phase][key] = paired(off, new, rate=key.endswith("_tps"))
    summary["last_vs_first"] = {}
    for key in ("server_tps", "client_tps", "late64_tps"):
        off, new = ([s[2][key] / s[0][key] for s in records[arm]] for arm in ("off", "new"))
        summary["last_vs_first"][key] = paired(off, new, rate=True)
    return summary


def read(path, *, published=False):
    payload = path.read_bytes()
    data = json.loads(payload, object_pairs_hook=unique)
    computed = summarize(data)
    same(data["summary"], computed, "saved summary")
    if published:
        same(hashlib.sha256(payload).hexdigest(), ARCHIVE[data["isa"]], "published file digest")
        same([data["binary_sha256"], data["probe_sha256"]], [SERVER, PROBE], "published binaries")
    return data


LABELS = {
    "setup_ms": "Startup (ms)", "prompt_ms": "Prompt (ms)", "ttft_ms": "First token (ms)",
    "wall_ms": "Completion (ms)", "server_tps": "Server tokens/s", "client_tps": "Client tokens/s",
    "early16_tps": "First 16 gaps (tokens/s)", "late64_tps": "Last 64 gaps (tokens/s)",
    "gap_p95_ms": "Gap p95 (ms)", "peak_ms": "Longest gap (ms)",
}


def table(reports):
    lines = ["# Paired measurements", "",
             "Each row includes every pair. Disabled and default are separate medians. "
             "The ratio column uses the median of within-round ratios. Higher than 1 favors the default. "
             "The two order columns split the ratios by which arm ran first. The range includes the lowest and highest pair.",
             "", "The last section compares the two seven-token requests. Both values are third-request rate divided "
             "by first-request rate in the same process. The ratio compares those changes within each round.", ""]
    for data in reports:
        width = "AVX2" if data["isa"] == "avx2" else "AVX-512VL"
        records = data["trials"]
        startup = paired(*([r[k]["setup_ms"] for r in records] for k in ("off", "new")), rate=False)
        lines.extend([f"## {width}", "", "| Request | Metric | Disabled | Default | Ratio | Wins | Disabled first | Default first | Range |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        sections = [("Server", {"setup_ms": startup})]
        for key, title in zip((*PHASES, "last_vs_first"), ("First 7", "Middle 128", "Final 7", "Final / first")):
            sections.append((title, data["summary"][key]))
        for title, fields in sections:
            for name, s in fields.items():
                label = LABELS[name]
                if title == "Final / first":
                    label = label.replace(" (tokens/s)", "").replace(" tokens/s", "") + " rate change"
                lines.append(f"| {title} | {label} | {s['off']:.3f} | {s['new']:.3f} | {s['ratio']:.4f} | "
                             f"{s['wins']}/{s['pairs']} | {s['off_first']:.4f} | {s['new_first']:.4f} | "
                             f"{s['min']:.3f}–{s['max']:.3f} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="*", help="Fresh reports. Omit to verify the published files.")
    parser.add_argument("--table", type=Path, help="Write a new Markdown table")
    parser.add_argument("--check-table", action="store_true", help="Also verify the published measurements table")
    args = parser.parse_args()
    if args.records and args.check_table:
        parser.error("--check-table checks only the archived reports")
    paths = args.records or [HERE / f"{name}.json" for name in ARCHIVE]
    reports = [read(p, published=not args.records) for p in paths]
    require(len({d["isa"] for d in reports}) == len(reports), "Provide only one record per ISA")
    for data in reports:
        for key in ("affinity", "features", "rounds", "binary_sha256", "probe_sha256"):
            same(data[key], reports[0][key], f"{key} between reports")
        print(f'{data["isa"]} verified {data["rounds"]} rounds, {data["rounds"]*6} completions')
        for name, rows in data["summary"].items():
            cells = [f'{k} {v["ratio"]:.4f}x ({v["wins"]}/{v["pairs"]})'
                     for k, v in rows.items() if k in ("ttft_ms", "wall_ms", "client_tps", "late64_tps")]
            print(name, *cells)
    rendered = table(reports)
    if args.table:
        with args.table.open("x", encoding="utf-8") as f:
            f.write(rendered)
    if args.check_table:
        same((HERE / "MEASUREMENTS.md").read_text(encoding="utf-8"), rendered, "published table")
        print("The published table matches the audited records.")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, IndexError, ValueError, OSError, OverflowError, ZeroDivisionError) as exc:
        sys.exit(f"Verification failed. {exc}")
