"""Compare batched target verification with one-token decoding on the same fixed IDs."""
import argparse
import json
import os
from pathlib import Path
import re
import time
from unittest.mock import patch

import check_desktop
import local


def paired_dispatch(name, lines, active):
    mapped = any(re.match(r"llmcpu mapped dense Q8D [1-9]\d* matrices", line) for line in lines)
    panel = "llmcpu paired Q8_0 prompt AVX-VNNI" in lines
    if mapped != active or panel != active or (active and name != "qwen4"):
        raise ValueError("Missing or unexpected paired Q8_0 verification path")


def pipe_dispatch(name, lines, width, active):
    tag = "llmcpu Q4_K expert pipeline AVX-VNNI "
    calls = [s for s in lines if s.startswith("llmcpu Q4_K expert pipeline ")]
    if (any(s not in {tag+str(i) for i in range(1,9)} for s in calls) or len(set(calls)) != len(calls)
            or (active and (name != "qwen4" or not 2 <= width <= 8 or tag+str(width) not in calls))
            or (not active and calls)):
        raise ValueError("Missing or unexpected joined Q4_K expert dispatch")


# Pair and four-position experiments predate support for odd groups.
# Each run enables only the width being checked, even at the last short group.
TRANSPOSE_BITS = {2: 1, 4: 2, 3: 4, 5: 8, 6: 16, 7: 32, 8: 64}


def transpose_dispatch(name, lines, width, layout):
    marks = [s for s in lines if s.startswith(("llmcpu Q8_0_transpose", "llmcpu Q8_0_dual"))]
    if layout is not None and (layout not in ("transpose","dual") or width not in TRANSPOSE_BITS or
                               name!="qwen4" or (layout=="dual" and width not in (2,4))):
        raise ValueError("Unsupported Qwen4 activation layout or width")
    expected = [f"llmcpu Q8_0_{layout}{width} AVX-VNNI"] if layout else []
    if marks != expected:
        raise ValueError("Missing or unexpected Q8_0 activation layout")


def twin_dispatch(name, lines, width, mode):
    traces = [s for s in lines if s.startswith("llmcpu Q8 two rows mode ")]
    if (type(mode) != int or mode not in (0,1,2) or (mode and (name != "qwen4" or width != 4))
            or traces != ([f"llmcpu Q8 two rows mode {mode}"] if mode else [])
            or lines.count("llmcpu Q8 integer correction AVX-VNNI") != int(mode == 2)):
        raise ValueError("Missing or unexpected two-row Q8_0 kernel")


def bf12_dispatch(name, lines, width, mapped, active):
    bound = [s for s in lines if s.startswith("llmcpu mapped dense BF16 ")]
    if (type(mapped) != bool or type(active) != bool or len(bound) != int(mapped)
            or mapped and (name != "qwen4" or not re.fullmatch(
                r"llmcpu mapped dense BF16 [1-9]\d* matrices, [1-9]\d* bytes",bound[0]))
            or active and (not mapped or not 2 <= width <= 64)):
        raise ValueError("Missing or unexpected mapped BF16 tables")
    kernels = [s for s in lines if s.startswith("llmcpu BF16 lookup ")]
    pair, triple = "llmcpu BF16 lookup pair AVX2", "llmcpu BF16 lookup triple AVX2"
    # Four is computed as two pairs. A final short verification group
    # can also use the other kernel. Require every full-width kernel.
    required = set()
    if active:
        if width % 3:
            required.add(pair)
        if width >= 3 and width != 4:
            required.add(triple)
    if (not required.issubset(kernels) or len(kernels) != len(set(kernels))
            or any(not active or s not in (pair,triple) for s in kernels)):
        raise ValueError("Missing or unexpected grouped BF16 lookup")


def slice_dispatch(name, lines, width, sliced):
    if (type(sliced) != bool or (sliced and (name != "qwen4" or not 3 <= width <= 8))
            or lines.count("llmcpu Q8_0_slice AVX-VNNI") != int(sliced)):
        raise ValueError("Missing or unexpected carried Q8 activation slices")


def compare(name, prefix, widths, masks, grouped_kv=False, paired=False, pipe=False, transpose=False, twin=0, sliced=False, bf12=False):
    model = local.resolve_model(name)
    runs = []
    reference = []
    for width, mask in [(1, 0), *((w, m) for w in widths for m in masks)]:
        options = {"LLMCPU_STABLE": str(mask), "LLMCPU_Q4_PIPE": "8" if pipe and width>1 else "0"}
        options.update(LLMCPU_Q8_TRANSPOSE=str(TRANSPOSE_BITS[width]) if transpose and width>1 else "0",
                       LLMCPU_Q8_DUAL="0", LLMCPU_Q8_TWIN=str(twin if width>1 else 0),
                       LLMCPU_Q8_SLICE=str(int(sliced and width>1)),
                       LLMCPU_BF12_GROUP="3" if bf12 and width>1 else "0")
        if grouped_kv:
            options.update(LLMCPU_GROUPED_KV="1" if width > 1 else "0",
                           LLMCPU_VERIFY_BATCH="2", LLMCPU_PRIVATE_KV="2")
        with patch.dict(os.environ, options):
            record, rows = check_desktop.compute(model, "tuned", width, prefix,
                                                 dense=("bf16" if bf12 else "q8d" if paired else None) if width>1 else None)
        pipe_dispatch(name,record["evidence"],width,pipe and width>1)
        transpose_dispatch(name,record["evidence"],width,"transpose" if transpose and width>1 else None)
        twin_dispatch(name,record["evidence"],width,twin if width>1 else 0)
        slice_dispatch(name,record["evidence"],width,sliced and width>1)
        paired_dispatch(name,record["evidence"],paired and width>1)
        bf12_dispatch(name,record["evidence"],width,bf12 and width>1,bf12 and width>1)
        if mask and f"llmcpu verification order {mask}" not in record["evidence"]:
            raise ValueError("Requested verification order was never selected")
        if grouped_kv and (("llmcpu grouped KV F16C" in record["evidence"]) != (width>1)):
            raise ValueError("Unexpected grouped attention dispatch")
        if not reference:
            reference = rows
        elif any(record[k] != runs[0][k] for k in ("prefix_sha256", "input_sha256", "width", "threads")):
            raise ValueError("Unequal inputs or execution settings")
        tops = [prefix+i for i, (a, b) in enumerate(zip(reference, rows, strict=True)) if a[0] != b[0]]
        logits = [prefix+i for i, (a, b) in enumerate(zip(reference, rows, strict=True)) if a[1] != b[1]]
        print(f"{name} prefix {prefix} group {width} mode {mask} "
              f"changed rows {len(logits)}/64, top IDs {len(tops)}/64", flush=True)
        runs.append(dict(group=width, order=mask, different_top_positions=tops, different_logit_rows=logits,
                         **record))
    return dict(name=name, model=model.name, prefix=prefix, runs=runs, grouped_kv=grouped_kv, paired=paired, pipe=pipe, transpose=transpose, twin=twin, sliced=sliced, bf12=bf12)


def report(folder):
    lines = ["# Verifying several proposed tokens together", "",
             "Each comparison feeds the target the same prompt followed by 64 predetermined input tokens. "
             "The single-token reference and each verification width see the same history, even after a mismatch. "
             "The checker compares the SHA-256 of every complete FP32 vocabulary vector and its top token. "
             "The prefix length counts the prompt only. Indices in the raw files start at zero.", "",
             "Ordinary verification can sum floating-point values in a different order. The ordered mode "
             "shares weight loads while matching the decoding order for small matrix products and attention. "
             "Both use the full target. This test covers the listed histories and batch sizes. "
             "It cannot prove that every possible generation will be identical.", "",
             "| Model | Prefix | Group width | Order | Scores compared | Changed vectors | Changed top IDs |",
             "|---|---:|---:|---|---:|---:|---:|"]
    grouped = paired = pipe = transpose = twin = sliced = bf12 = None
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        name, prefix, runs = data["name"], data["prefix"], data["runs"]
        if grouped is None:
            grouped = data.get("grouped_kv",False)
            paired = data.get("paired",False)
            pipe = data.get("pipe",False)
            transpose = data.get("transpose",False)
            if transpose:
                lines[2:2] = ["Verification interleaves activation vectors in one or two panels and shares "
                              "one scale vector over the stripes in each panel. The direct reference "
                              "uses unmodified single-token Q8_0 products.", ""]
            bf12 = data.get("bf12",False)
            if bf12:
                lines[2:2] = ["The verifier looks up the high byte of each BF16 weight and reuses the "
                              "reconstructed value across two or three columns. The one-token path reads "
                              "the original GGUF without a sidecar.", ""]
            sliced = data.get("sliced",False)
            if sliced:
                lines[2:2] = ["P-cores split wide Q8_0 products into passes over up to 27 KiB of inputs. "
                              "Only the final pass reduces the eight partial sums per token.", ""]
            twin = data.get("twin",0)
            if twin:
                note = (" Wide matrices on P-cores share each input load and convert exact integers directly."
                        if twin == 2 else " Each row starts with the same biased integer correction.")
                lines[2:2] = ["The four-position kernel handles two output rows together."+note, ""]
            if pipe:
                lines[2:2] = ["Joined Q4_K experts run the gate, up, activation and down projections on one worker. "
                              "The one-token reference uses separate operations. Each grouped run must dispatch "
                              "the joined kernel at the stated width.", ""]
            if paired:
                lines[2:2] = ["Verification reads the paired Q8_0 panels from disk. The direct "
                              "reference reads the original GGUF. A one-token prefix forces the "
                              "multi-token kernel to run on the continuation itself.", ""]
            if grouped:
                lines[2:2] = ["The direct reference uses individual attention heads. Verification "
                              "shares each FP16 key and value across two or three FP32 query heads. "
                              "Eligible multi-token runs use the larger worker pool and private "
                              "reduction with the reference partition boundaries.", ""]
        if (type(data.get("bf12",False)) != bool or bf12 != data.get("bf12",False)
                or bf12 and (transpose or pipe or paired or grouped)):
            raise ValueError("Do not mix BF16 lookup with other checks")
        if paired != data.get("paired",False):
            raise ValueError("Cannot combine paired and ordinary Q8_0 checks")
        if transpose != data.get("transpose",False) or (transpose and (paired or grouped or pipe)):
            raise ValueError("Cannot mix transposed verification with other checks")
        if (type(data.get("sliced",False)) != bool or sliced != data.get("sliced",False)
                or sliced and (not transpose or twin)):
            raise ValueError("Use a single slice setting and a transposed verifier without two-row dispatch")
        if (twin != data.get("twin",0) or (twin and
                (not transpose or [r["group"] for r in runs] != [1,4]))):
            raise ValueError("Use one two-row mode and the four-position verifier")
        if pipe != data.get("pipe",False):
            raise ValueError("Cannot combine joined and separate expert checks")
        if grouped != data.get("grouped_kv",False):
            raise ValueError("Cannot combine grouped and ordinary attention checks")
        if local.MODELS[name] != data["model"] or not runs or runs[0]["group"] != 1:
            raise ValueError(f"Invalid reference in {path}")
        seen = set()
        for r in runs:
            key = (r["group"], r["order"])
            if (key in seen or r["prefix"] != prefix or r["positions"] != 64 or r["logits"] != 64*r["width"]
                    or any(r[k] != runs[0][k] for k in ("input_sha256", "prefix_sha256", "width", "threads"))):
                raise ValueError(f"Invalid measurements in {path}")
            seen.add(key)
            transpose_dispatch(name,r["evidence"],r["group"],"transpose" if transpose and r["group"]>1 else None)
            twin_dispatch(name,r["evidence"],r["group"],twin if r["group"]>1 else 0)
            slice_dispatch(name,r["evidence"],r["group"],sliced and r["group"]>1)
            bf12_dispatch(name,r["evidence"],r["group"],bf12 and r["group"]>1,bf12 and r["group"]>1)
            if bf12 and r["group"]>1 and r["order"]!=15:
                raise ValueError("BF16 lookup requires ordered reduction")
            if transpose and r["group"]>1 and r["order"]!=15:
                raise ValueError("Transposed verification requires ordered reduction")
            pipe_dispatch(name,r["evidence"],r["group"],pipe and r["group"]>1)
            if pipe and r["group"]>1 and r["order"]!=15:
                raise ValueError("Joined experts require ordered verification")
            paired_dispatch(name,r["evidence"],paired and r["group"]>1)
            if paired and r["group"]>1 and r["order"]!=15:
                raise ValueError("Paired verification requires ordered reduction")
            if grouped and (("llmcpu grouped KV F16C" in r["evidence"]) != (r["group"]>1) or
                    (r["group"]>1 and r["order"]!=15)):
                raise ValueError("Missing or unexpected grouped attention implementation")
            if r["order"] and f"llmcpu verification order {r['order']}" not in r["evidence"]:
                raise ValueError("Missing dispatch evidence")
            for field, changed in (("logits_sha256", "different_logit_rows"), ("top_sha256", "different_top_positions")):
                delta = r[changed]
                if (not re.fullmatch("[0-9a-f]{64}", r[field]) or (r[field] != runs[0][field]) != bool(delta)
                        or sorted(set(delta)) != delta or any(not prefix <= x < prefix+64 for x in delta)):
                    raise ValueError(f"Invalid differences in {path}")
            if not set(r["different_top_positions"]).issubset(r["different_logit_rows"]):
                raise ValueError("Changed top ID without a logit difference")
            if r["group"] > 1:
                order = {0: "ordinary", 15: "ordered"}.get(r["order"], f"mask {r['order']}")
                lines.append(f"| {name} | {prefix} | {r['group']} | {order} | {r['logits']:,} | "
                             f"{len(r['different_logit_rows'])} | {len(r['different_top_positions'])} |")
    if not any(folder.glob("*.json")):
        raise ValueError("No verification runs")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--prefixes", type=int, nargs="+", default=[32, 248, 509])
    p.add_argument("--widths", type=int, nargs="+", default=[4, 8, 32])
    p.add_argument("--masks", type=int, nargs="+", default=[0, 15])
    p.add_argument("--bf12", action="store_true", help="Check grouped BF16 lookup on Qwen4 against original weights")
    p.add_argument("--sliced", action="store_true", help="Check wide Q8_0 inputs on P-cores with --transpose --widths 3 through 8")
    p.add_argument("--twin", type=int, choices=[1,2], default=0, help="Check the two-row Q8_0 path with --transpose --widths 4")
    p.add_argument("--transpose", action="store_true", help="Check transposed Qwen4 activations at widths 2 through 8")
    p.add_argument("--pipe", action="store_true", help="Check joined Qwen4 experts for widths 2 through 8")
    p.add_argument("--paired", action="store_true", help="Verify offline paired Q8_0 panels against original Qwen4 weights")
    p.add_argument("--grouped-kv", action="store_true", help="Verify ordered groups against individual query heads")
    p.add_argument("--out", type=Path, default=local.ROOT / "local-runs" / time.strftime("verification-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    if args.report:
        args.report.write_text(report(args.out), encoding="utf-8")
    else:
        if args.bf12 and (args.models!=["qwen4"] or args.pipe or args.grouped_kv or args.paired or args.transpose):
            p.error("Use --bf12 with Qwen4 alone and no other layout flags")
        if args.pipe and (args.models != ["qwen4"] or max(args.widths)>8):
            p.error("Joined experts require Qwen4 and --widths between 2 and 8")
        if args.sliced and (not args.transpose or args.twin or min(args.widths)<3):
            p.error("Use --sliced with --transpose, 3-8 positions and no --twin")
        if args.twin and (not args.transpose or args.widths != [4]):
            p.error("Use --twin with --transpose and --widths 4")
        if args.transpose and (args.grouped_kv or args.paired or args.pipe or args.models != ["qwen4"]
                               or set(args.widths)-TRANSPOSE_BITS.keys()):
            p.error("Use --transpose with Qwen4 alone and --widths between 2 and 8")
        if args.grouped_kv or args.paired or args.pipe or args.transpose or args.bf12:
            args.masks = [15]
        if args.paired and args.models != ["qwen4"]:
            p.error("Paired Q8_0 panels require Qwen4 alone")
        if args.grouped_kv:
            if min(args.prefixes)+64 <= 256:
                p.error("Choose prefixes that reach the second KV page for grouped attention")
        for values, lo, hi in ((args.prefixes, 1, 960), (args.widths, 2, 64), (args.masks, 0, 15)):
            if len(set(values)) != len(values) or any(not lo <= n <= hi for n in values):
                p.error(f"Expected unique integers between {lo} and {hi}.")
        args.out.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            for prefix in args.prefixes:
                file = args.out / f"{model}-p{prefix:03d}.json"
                if file.exists():
                    raise FileExistsError(file)
                result = compare(model, prefix, args.widths, args.masks, args.grouped_kv, args.paired, args.pipe, args.transpose, args.twin, args.sliced, args.bf12)
                file.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
