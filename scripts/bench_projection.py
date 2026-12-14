"""Check and time MTP and DSpark projections while the target keeps its full vocabulary."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import time
from unittest.mock import patch

import bench_desktop as bench
import local
from prepare_projection import RANKS


PASSAGES = {
    "zh": "给刚开始编程的学生解释为什么计算机需要不同级别的缓存，并举一个生活中的例子。\n\n计算机中的缓存",
    "ja": "初めて京都を訪れる人のために、駅から歩いて回れる場所を紹介する記事を書きます。\n\n京都駅の",
    "es": "Describe cómo preparar un huerto para el verano sin malgastar agua.\n\nAntes de plantar,",
    "ru": "Объясните разницу между погодой и климатом на примере одного города.\n\nПогода и климат",
    "code": bench.CODE,
}


def prompt(client, size):
    if size not in PASSAGES:
        return bench.workload(client, size)
    text = PASSAGES[size]
    return text, client.json("/tokenize", dict(content=text, add_special=True))["tokens"]


def coverage(lines):
    samples = []
    for line in lines:
        if line.startswith("llmcpu projection check "):
            correct, kept, differences, reserved, fixed = map(int, line.split()[3:])
            if (correct not in (-1, 0, 1) or kept < 1 or not 0 <= differences <= kept or
                    reserved not in (0, 1) or fixed not in (0, 1) or
                    (reserved and correct != 1) or (correct < 0 and fixed)):
                raise ValueError("Invalid draft coverage evidence")
            samples.append((correct, kept, differences, reserved, fixed))
    if not samples:
        raise ValueError("The shadow graph never ran")
    return dict(tests=len(samples), ambiguous=sum(x[0] < 0 for x in samples),
                hits=sum(x[0] > 0 for x in samples), kept=sum(x[1] for x in samples),
                different=sum(x[2] for x in samples), reserved=sum(x[3] for x in samples),
                fixed=sum(x[4] for x in samples), additional=sum(x[0] == 1 and not x[4] for x in samples))


def spark_coverage(lines):
    # Each block has an additional base column for the committed anchor.
    groups = {2304: [], 256: []}
    for line in lines:
        if not line.startswith("llmcpu DSpark check "):
            continue
        width, kept, diff, hit = map(int, line.split()[3:])
        if (width not in groups or hit not in (-1,0,1) or
                not 512 <= kept <= 200058 or not 0 <= diff <= kept):
            raise ValueError("Invalid DSpark score comparison")
        groups[width].append((kept,diff,hit))
    base, bias = groups.values()
    blocks = len(base)-len(bias)
    if not (blocks > 0 and blocks <= len(bias) <= 7*blocks):
        raise ValueError("Missing DSpark projection or anchor")
    both = base+bias
    return dict(tests=blocks, base=len(base), bias=len(bias),
                base_kept=sum(k for k,_,_ in base), bias_kept=sum(k for k,_,_ in bias),
                kept=sum(k for k,_,_ in both), different=sum(d for _,d,_ in both))


def validate_shadow(record):
    spark = record.get("name") == "inkling2"
    tests = (spark_coverage if spark else coverage)(record["evidence"])
    responses = [record["first_chat"], *(t for case in record["cases"] for t in case["trials"])]
    # Truncation at EOS or at the output budget may drop proposals. Each
    # pass must still emit at least one token and can use at most n_max
    # projections. This also catches repeated reports by graph workers.
    bound = record["draft_tokens"] * sum(t["timings"]["predicted_n"] for t in responses)
    if spark:
        offered = sum(t["timings"].get("draft_n",0) for t in responses)
        bound //= record["draft_tokens"]
        if tests["bias"] < offered or tests["different"]:
            raise ValueError("Incomplete or unequal DSpark scores")
    if tests["tests"] > bound or tests != record["coverage"]:
        raise ValueError("Inconsistent shadow step count or coverage summary")
    return tests


def check_recent(record):
    settings = record["projection"]
    if not settings or not settings.get("recent"):
        raise ValueError("Missing request-local MTP settings")
    lines = record["evidence"]
    if record.get("name") == "inkling2":
        bench.evidence("cpu-recent",lines)
        if any(f"llmcpu DSpark recent AVX2 {settings['keep']} {layout}" not in lines
               for layout in ("2304 201024","256 200058")):
            raise ValueError("Missing DSpark candidate evidence")
        kind = record.get("panel", "separate")
        actual = [line for line in lines if line.startswith(("llmcpu DSpark panel ", "llmcpu DSpark tiled "))]
        layout = {"five": (4, "llmcpu DSpark panel AVX-VNNI 5"),
                  "tiled": (7, "llmcpu DSpark tiled AVX-VNNI 8")}
        if kind == "separate":
            if actual:
                raise ValueError("Unexpected DSpark panel")
        elif kind not in layout or (record["draft_tokens"], actual) != (layout[kind][0], [layout[kind][1]]):
            raise ValueError("Missing or unexpected DSpark panel")
        return
    if ("llmcpu recent target logits AVX2" not in lines or
            not any(f"llmcpu recent MTP AVX2 {settings['keep']} prefix, {tile} per tile" in lines for tile in (1,8))):
        raise ValueError("Missing recent target selection or MTP dispatch evidence")


def check_q40(record):
    lines = record["evidence"]
    candidate = "llmcpu Q4_0 shortlist AVX-VNNI" in lines
    direct = "llmcpu Q4_0 matrix AVX-VNNI" in lines
    if not record.get("q40"):
        if candidate or direct:
            raise ValueError("Unexpected Q4_0 assembly")
        return
    if (record["name"] != "qwen4" or record["rank"] == -1 or
            "llmcpu Q4_0 AVX-VNNI" not in lines or candidate != (record["rank"] != 0) or
            (record["shadow"] and direct) or (record["rank"] == 0 and not direct)):
        raise ValueError("Missing Q4_0 dispatch or altered full shadow projection")


def run(name, rank, check, args):
    spark = name=="inkling2"
    if spark and rank not in (0,-2):
        raise ValueError("Use --ranks 0 -2 to compare the full and recent Inkling heads.")
    model = local.resolve_model(name)
    th, mask = local.cpu_options(model, None, None)
    q40 = getattr(args,"q40",False)
    flags = {"LLMCPU_Q40": "1" if q40 else "0"}
    if check:
        flags["LLMCPU_PROJECTION_CHECK"] = "1"
    panel = "separate"
    if spark:
        five = getattr(args,"panel",False) and rank == -2
        flags["LLMCPU_DSPARK_PANEL"] = "1" if five else "0"
        if rank == -2:
            panel = "five" if five else "tiled" if args.draft_tokens == 7 else "separate"
    if rank and not check and os.environ.get("LLMCPU_PROJECTION_CHECK"):
        raise ValueError("Clear the projection shadow flag before timing.")
    if rank == -1:
        flags["LLMCPU_MTP_VOCAB"] = "32768"
    settings = dict(draft_rank=rank, draft_candidates=args.candidates, draft_keep=args.keep) if rank > 0 else {}
    if rank == -2:
        settings = dict(draft_recent=True, draft_keep=args.keep)
    with patch.dict(os.environ, flags), local.running(
            model, "cpu", th, 4096, mask=mask, bench=True, draft="dspark" if spark else "mtp", draft_tokens=args.draft_tokens,
            extra=["-lv", "4"], **settings) as client:
        chat = local.chat(client, [dict(role="user", content=bench.QUESTION)], 256, display=False, cache=False)
        if chat["finish"] != "stop" or chat["text"].strip().lower().rstrip(".") != "paris":
            raise ValueError("Incorrect first response")
        cases = []
        for size in args.inputs:
            text, tokens = prompt(client, size)
            trials = []
            for _ in range(1 if check else args.trials):
                t = local.measure(client, text, args.outputs, expected=len(tokens))
                t["output_sha256"] = bench.digest(t.pop("tokens"))
                del t["text"]
                trials.append(t)
            cases.append(dict(case=size, inputs=len(tokens), outputs=args.outputs, trials=trials,
                              input_sha256=bench.digest(tokens), median=bench.summary(trials)))
            print(f"{name} rank {rank} shadow {check} {size} {cases[-1]['median']['wall_s']:.3f}s "
                  f"{trials[-1]['timings'].get('draft_n_accepted',0)} accepted, {trials[-1]['output_sha256'][:12]}", flush=True)
    bench.evidence("cpu", client.evidence)
    if rank > 0 and not any(f"MTP projection rank {rank}," in line for line in client.evidence):
        raise ValueError("No projection evidence")
    if rank == -1 and not any("MTP shortlist 32768" in line for line in client.evidence):
        raise ValueError("No shortlist evidence")
    stats = (spark_coverage if spark else coverage)(client.evidence) if check else None
    if stats:
        print(f"{name} rank {rank} {stats}", flush=True)
    result = dict(name=name, model=model.name, rank=rank, shadow=check, q40=q40, coverage=stats, draft_tokens=args.draft_tokens,
                  projection=client.projection, batch=client.batch, threads=th, mask=mask, setup_s=client.setup,
                  weights=client.weights, first_chat=chat, cases=cases, evidence=client.evidence)
    check_q40(result)
    if rank == -2:
        if spark:
            result["panel"] = panel
        check_recent(result)
    if check:
        validate_shadow(result)
    return result


def report(folder):
    recent = any(folder.glob("*--2*.json"))
    lines = ["# Draft vocabulary search", ""]
    if recent:
        lines += ["Recent includes low-ID and control tokens, the last 2,048 context tokens, and high "
                  "scores from up to 16 target steps in this request. A 4 KiB array stores 1,024 "
                  "approximate winners per step. It keeps the top 192 and rounds repacked Q4_0 rows to "
                  "tiles of eight. Only the draft uses this list. [NanoSpec](https://arxiv.org/abs/2605.26444) "
                  "motivated testing a context-dependent vocabulary.", ""]
    lines += [
             "Each draft starts from the same quantized prediction head. The experiment fits a basis "
             "to the local head weights without prompts or training. A small projection estimates all "
             "remaining vocabulary scores after reserving a common prefix and the last 512 entries. "
             "The CPU scores selected rows again with the original weights. The target always checks "
             "the proposal against its complete vocabulary.", ""]
    shadow_header = [
             "The shadow test computes both versions on the same hidden vector and returns the original "
             "full draft scores. Coverage measures how often the candidate set includes the full head’s "
             "unique winner. Reserved counts wins by the always included IDs. Fixed counts wins that "
             "a static list with the first 32,768 and last 512 IDs would have captured on the same steps. "
             "Beyond fixed counts successful search results outside that list. "
             "The last column checks bitwise equality of all retained FP32 scores.", "",
             "| Model | Rank | Rows per step | Reserved | Fixed | Beyond fixed | Included / steps | Coverage | Different scores |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tables = []
    if not any(folder.glob("qwen*.json")):
        lines = lines[:2]
    for name in ("qwen4", "qwen38", "inkling2"):
        records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob(f"{name}-*.json"))]
        if not records:
            continue
        if any(r.get("q40") for r in records):
            if not all(r.get("q40") for r in records):
                raise ValueError("Mixed Q4_0 settings for one comparison")
            lines[2:2] = ["The [Q4_0 assembly](matrix-methods.md#one-correction-for-eight-draft-rows) "
                          "shares the signed-nibble correction across eight rows. The shadow test retains "
                          "the original full projection as the reference. Timing enables the new kernel "
                          "on the full head and on selected rows.", ""]
        for r in records:
            bench.evidence("cpu", r["evidence"])
            check_q40(r)
            if r["model"] != local.MODELS[name] or r["name"] != name:
                raise ValueError("Inconsistent model")
            if r["rank"] == -2:
                check_recent(r)
            if r["shadow"]:
                c = validate_shadow(r)
                if name=="inkling2":
                    lines += ["", "## Inkling 2 DSpark", "",
                              "The draft shares one recent candidate list across two projections. The first "
                              "also scores the anchor. The other corrects each prediction based on the preceding "
                              "token. The check uses the full scores as inputs to later operations. "
                              "The target still verifies each guess against its complete vocabulary.", "",
                              f"Across {c['tests']:,} blocks, the check compared {c['base_kept']:,} base scores "
                              f"from {c['base']:,} columns and {c['bias_kept']:,} Markov corrections from "
                              f"{c['bias']:,} columns. It found {c['different']:,} bitwise differences. "
                              "This test covers the retained rows only. A token outside the list can win "
                              "the original draft, changing its proposals and the time to finish.", ""]
                    if r.get("panel") in ("five","tiled"):
                        method = ("five inputs with the original row-major reduction" if r["panel"] == "five"
                                  else "eight inputs with one integer reduction per 256 weights")
                        lines += [f"The base projection verified {method}. "
                                  "The [kernel notes](matrix-methods.md#reusing-the-list-inside-a-block-predictor) "
                                  "explain why the two shapes round in a different order.", ""]
                    continue
                if shadow_header:
                    lines.extend(shadow_header)
                    shadow_header.clear()
                unique = c["tests"]-c["ambiguous"]
                rate = f"{c['hits']/unique:.1%}" if unique else "—"
                label = "Recent" if r["rank"] == -2 else r["rank"]
                lines.append(f"| {name} | {label} | {c['kept']/c['tests']:.0f} | "
                             f"{c['reserved']} | {c['fixed']} | {c['additional']} | "
                             f"{c['hits']}/{unique} | {rate} | {c['different']}/{c['kept']} |")
        normal = sorted((r for r in records if not r["shadow"]), key=lambda r: (r["rank"] != 0, r["rank"]))
        if not normal:
            continue
        if normal[0]["rank"] != 0:
            raise ValueError("Missing full vocabulary baseline")
        for r in normal:
            ref = normal[0]
            if any(ref[k] != r[k] for k in ("mask", "threads", "draft_tokens", "weights", "batch")):
                raise ValueError("Inconsistent controls")
            for a, b in zip(ref["cases"], r["cases"], strict=True):
                if any(a[k] != b[k] for k in ("case", "inputs", "outputs", "input_sha256")):
                    raise ValueError("Mismatched prompts")
                ts = b["trials"]
                for t in ts:
                    tm = t["timings"]
                    if (tm.get("cache_n", 0) or tm["predicted_n"] != b["outputs"] or tm["prompt_n"] != b["inputs"]
                            or not 0 < t["ttft_s"] <= t["wall_s"] or not 0 <= tm.get("draft_n_accepted", 0) <= tm.get("draft_n", 0)):
                        raise ValueError("Invalid measurement")
                if b["median"] != bench.summary(ts):
                    raise ValueError("Incorrect medians")
                same = sum(x["output_sha256"] == y["output_sha256"]
                           for x, y in zip(a["trials"], ts, strict=True))
                wall = median(t["wall_s"] for t in ts)
                accepted = sum(t["timings"].get("draft_n_accepted", 0) for t in ts)
                offered = sum(t["timings"].get("draft_n", 0) for t in ts)
                method = {-2: "recent", -1: "fixed 33,280", 0: "full"}.get(r["rank"], f"rank {r['rank']}")
                tables.append(f"| {name} | {method} | {b['case']} → {b['outputs']} | {b['median']['ttft_s']:.3f} | "
                              f"{wall:.3f} | {a['median']['wall_s']/wall:.2f}× | {accepted}/{offered} | {same}/{len(ts)} |")
    if tables:
        lines += ["", "Timing runs disable the shadow comparison and use a fresh, uncached prompt each time. "
                  "Times are medians in seconds. Speedup and ID agreement use the full draft as reference. "
                  "An exact retained score does not imply that the shortlist contains every winner.", "",
                  "| Model | Head | Input → output | TTFT | End | Speedup | Accepted | Same output IDs |",
                  "|---|---|---|---:|---:|---:|---:|---:|", *tables]
    if not any(folder.glob("*.json")):
        raise ValueError("No projection runs")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4", "qwen38", "inkling2"])
    p.add_argument("--ranks", type=int, nargs="+", choices=[-2, -1, 0, *RANKS], default=[0, -1, 128, 256, 512],
                   help="0 for full draft, -1 for static shortlist, -2 for recent target candidates, positive for low rank")
    p.add_argument("--check", action="store_true", help="Retain full draft results and record projection coverage")
    p.add_argument("--candidates", type=int, default=1024)
    p.add_argument("--keep", type=int, default=4096)
    p.add_argument("--q40", action="store_true", help="Use the signed-nibble Q4_0x8 projection on Qwen4")
    p.add_argument("--panel", action="store_true", help="Share the Q6_K unpack across an anchor and four guesses")
    p.add_argument("--draft-tokens", type=int, default=3)
    p.add_argument("--inputs", nargs="+", default=["32", "copy", "series", "zh", "ja", "es", "ru", "code"])
    p.add_argument("--outputs", type=int, default=64)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--out", type=Path, default=local.ROOT / "local-runs" / time.strftime("projection-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(report(args.out), encoding="utf-8")
    else:
        if (not 1 <= args.draft_tokens <= 7 or not 2 <= args.outputs <= 2048 or args.trials < 1 or
                any(t not in ("copy", "edit", "series", *PASSAGES) and
                    (not t.isdecimal() or not 1 <= int(t) <= 2048) for t in args.inputs)):
            p.error("Choose valid input and output sizes, 1–7 draft tokens and positive trials.")
        if args.q40 and (args.models != ["qwen4"] or -1 in args.ranks):
            p.error("Use --q40 with Qwen4 and full, recent or projected candidates.")
        if args.panel and (args.models!=["inkling2"] or -2 not in args.ranks or args.draft_tokens!=4):
            p.error("Use --panel with Inkling, recent candidates and four predictions.")
        args.out.mkdir(parents=True, exist_ok=True)
        for name in args.models:
            for rank in args.ranks:
                if args.check and rank in (-1,0):
                    continue
                file = args.out / f"{name}-{rank}{'-shadow' if args.check else ''}.json"
                if file.exists():
                    raise FileExistsError(file)
                result = run(name, rank, args.check, args)
                file.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
                if args.check and result["coverage"]["different"]:
                    raise ValueError("Some retained candidate scores did not match the full projection")
