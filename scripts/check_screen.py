"""Validate the vocabulary screen against original scores on identical hidden vectors."""
import argparse
import json
import os
import re
from pathlib import Path
import time

import bench_desktop as bench
from bench_projection import PASSAGES, prompt
import local
import prepare_screen


def coverage(lines, expected, sign=False):
    samples = []
    corrected = []
    for line in lines:
        if line.startswith("llmcpu sign check "):
            size, candidates, kept, outside = map(int, line.split()[3:])
            if not sign or outside or not 1 <= kept <= candidates <= size:
                raise ValueError(f"Unsafe residual sign result: {line}")
            corrected.append((size,candidates,kept))
        if line.startswith("llmcpu screen check "):
            size, kept, different, outside, lost, active = map(int, line.split()[3:])
            if (not 1 <= kept <= size or active not in (0, 1) or different or outside or lost or
                    (not active and kept != size)):
                raise ValueError(f"Unsafe screen result: {line}")
            if active:
                samples.append((size, kept))
    if not samples or len(samples) != expected or len({n for n, _ in samples}) != 1:
        raise ValueError(f"Expected {expected} active screen checks, found {len(samples)}.")
    stats = dict(steps=len(samples), vocabulary=samples[0][0], comparisons=sum(n for n, _ in samples),
                 kept=sum(k for _, k in samples), max_kept=max(k for _, k in samples))
    if sign:
        if [(n,k) for n,_,k in corrected] != samples:
            raise ValueError("A residual check is missing or refers to different scores.")
        stats.update(candidates=sum(c for _,c,_ in corrected), max_candidates=max(c for _,c,_ in corrected))
    return stats


def paired_coverage(records, draft_tokens, rollback=None, quad=False):
    shadow, real = records
    if not 1 <= draft_tokens <= local.SUFFIX_LIMIT:
        raise ValueError("Unsupported verification width")
    if rollback is None:
        rollback = draft_tokens
    if not 0 <= rollback <= draft_tokens:
        raise ValueError("Invalid rollback length")
    for r in records:
        kernel = "four-column" if quad else "paired"
        if (f"llmcpu {kernel} vocabulary screen AVX-VNNI" not in r["evidence"] or
                ("llmcpu four-column vocabulary screen AVX-VNNI" in r["evidence"])!=quad):
            raise ValueError(f"The {kernel} screen must run in both graphs")
        windows = [int(line.split()[-1]) for line in r["evidence"] if line.startswith("llmcpu rollback window ")]
        if windows != [rollback]:
            raise ValueError(f"Expected rollback window {rollback}, recorded {windows}")
    columns = [int(line.split()[-1]) for line in shadow["evidence"] if line.startswith("llmcpu screen group ")]
    groups = [tuple(map(int,line.split()[3:])) for line in shadow["evidence"]
              if line.startswith("llmcpu screen verify ")]
    if (not columns or (quad and max(columns)<4) or not all(2 <= n <= draft_tokens+1 for n in columns) or
            len(groups) != len(columns) or
            any(line.startswith(("llmcpu screen group ","llmcpu screen verify ")) for line in real["evidence"])):
        raise ValueError("Invalid shadow verification group")
    if quad and max(columns)>32:
        if any("llmcpu vocabulary cache block 16" not in r["evidence"] for r in records):
            raise ValueError("Missing vocabulary cache block on a long verification group")
    expected = drafted = accepted = 0
    for c in shadow["cases"]:
        if not 0 <= c["accepted"] <= c["drafted"] or c["accepted"] >= c["outputs"]:
            raise ValueError("Invalid acceptance count")
        expected += c["outputs"] + c["drafted"] - c["accepted"]
        drafted += c["drafted"]
        accepted += c["accepted"]
    # A restored checkpoint is re-evaluated on the accepted guesses and
    # the corrective token. It adds columns but no new proposals. Relate
    # every graph to both the sampler and the independent request totals.
    replay = 0
    for width, (n, hits, repeated, restore) in zip(columns,groups):
        if (width != n+1 or not 0 <= hits <= n or repeated != int(replay > 0) or
                restore != int(n > rollback and hits < n)):
            raise ValueError("Inconsistent verification dimensions or rollback")
        if repeated:
            if n != replay or hits != n:
                raise ValueError("Incorrect checkpoint replay")
            expected += replay
            replay = 0
        else:
            drafted -= n
            accepted -= hits
            if restore:
                replay = hits+1
    if drafted or accepted or replay:
        raise ValueError("The paired check must cover every proposed token")
    return expected


def run(name, args):
    model = local.resolve_model(name)
    path = prepare_screen.verify(model, full=True, bits=args.bits, subspace=args.subspace, mixed=args.mixed, fit=args.fit, axis=args.shared_axis, lattice=args.lattice)
    extra = prepare_screen.verify_sign(model,path,full=True).stat().st_size if args.sign else 0
    variant = "fit" if args.fit else "mixed" if args.mixed else "subspace" if args.subspace else args.bits
    if args.sign:
        variant = "sign-mixed" if args.mixed else "sign"
    if args.bits == 2:
        variant = ("lattice" if args.lattice else "axis" if args.shared_axis else "affine")+("-sign" if args.sign else "")
    threads, mask = local.cpu_options(model, None, None)
    records = []
    options = dict(mask=mask, bench=True, extra=["-lv", "4"])
    if args.splice or args.neural:
        head = "dspark" if name=="inkling2" else "mtp"
        options.update(draft=head if args.neural else "splice", draft_tokens=args.draft_tokens, draft_recent=args.recent)
    control = None
    for mode in (("direct", "shadow", "screen") if args.recent else ("shadow", "screen")):
        kwargs = (dict(mask=mask,bench=True) if mode=="direct" else
                  dict(options,screen_vocab=variant,screen_quad=args.quad,
                       screen_balance="prefetch" if args.prefetch else args.balance,check_screen=mode=="shadow"))
        with local.running(model, "cpu", threads, 4096, **kwargs) as client:
            cases = []
            for size in args.inputs:
                if size=="passage":
                    # A real one-letter edit. Prime the first few words
                    # with a prefix from the source to test long spans
                    # independently of chat formatting and reasoning.
                    from bench_rewrite import wide_tasks
                    _,raw,_=next(wide_tasks())
                    text=raw+"\n\nRevised report:\n"+raw.split("\n\n",1)[1][:65]
                    ids=client.json("/tokenize",dict(content=text,add_special=True))["tokens"]
                else:
                    text, ids = prompt(client, size)
                t = local.measure(client, text, args.outputs, expected=len(ids))
                cases.append(dict(case=size, inputs=len(ids), outputs=args.outputs,
                                  input_sha256=bench.digest(ids), output_sha256=bench.digest(t["tokens"])))
                if mode!="direct" and (args.splice or args.neural):
                    cases[-1].update(drafted=t["timings"].get("draft_n",0),
                                     accepted=t["timings"].get("draft_n_accepted",0))
                print(f"{name} {mode} {size} {cases[-1]['output_sha256'][:12]}", flush=True)
        bench.evidence("cpu", client.evidence)
        if mode=="direct":
            control = dict(cases=cases,evidence=client.evidence)
            continue
        if "llmcpu bounded greedy AVX-VNNI" not in client.evidence:
            raise ValueError("The requested vocabulary screen did not run")
        if mode == "screen" and (cases != records[0]["cases"] or
                                 any(s.startswith(("llmcpu screen check ","llmcpu sign check ")) for s in client.evidence)):
            raise ValueError("Screened and reference outputs differ or a shadow check leaked into decoding.")
        records.append(dict(mode=mode, cases=cases, evidence=client.evidence))
    rollback = local.draft_replay(model,args.draft_tokens,os.environ) if args.splice else None
    if args.neural:
        rollback = args.draft_tokens
    expected = (paired_coverage(records,args.draft_tokens,rollback,args.quad) if args.splice or args.neural
                else len(args.inputs)*args.outputs)
    stats = coverage(records[0]["evidence"],expected,args.sign)
    print(f"{name} {stats['steps']} steps, retained {stats['kept']/stats['comparisons']:.4%}, "
          f"all {stats['comparisons']:,} bounds and {stats['kept']:,} exact scores passed", flush=True)
    dual = args.subspace or path.parent == prepare_screen.location(model, 3, True)
    return dict(name=name, model=model.name, bits=args.bits, dual=dual, subspace=args.subspace, mixed=args.mixed, fit=args.fit,
                axis=args.shared_axis, lattice=args.lattice, sign=args.sign, sign_bytes=extra, bytes=path.stat().st_size+extra, threads=threads, mask=mask,
                records=records, summary=stats, recent=args.recent, direct=control, splice=args.draft_tokens if args.splice else None,
                neural=args.draft_tokens if args.neural else None, rollback=rollback, balance=args.balance, prefetch=args.prefetch, quad=args.quad)


def recent_coverage(result):
    recent = result.get("recent",False)
    control = result.get("direct")
    if recent:
        if not result.get("neural") or not control:
            raise ValueError("Recent screening requires a neural draft and a direct reference")
        direct = control["evidence"]
        bench.evidence("cpu",direct)
        if any(s.startswith(("llmcpu bounded greedy","llmcpu vocabulary screen","llmcpu recent ",
                             "llmcpu neural target greedy","llmcpu masked reference")) for s in direct):
            raise ValueError("Expected an unscreened direct control")
        expected = [{k:c[k] for k in ("case","inputs","outputs","input_sha256","output_sha256")}
                    for c in result["records"][0]["cases"]]
        if (not expected or expected != control["cases"]
                or any(not re.fullmatch("[0-9a-f]{64}",c[k]) for c in expected for k in ("input_sha256","output_sha256"))):
            raise ValueError("Screened speculative answers differ from direct target")
    elif control is not None:
        raise ValueError("Unexpected direct reference")
    for r in result["records"]:
        lines = r["evidence"]
        for marker, needed in (("llmcpu recent screened target AVX2", recent),
                               ("llmcpu masked reference candidates", recent and r["mode"]=="shadow"),
                               ("llmcpu recent target logits AVX2", recent)):
            if (marker in lines)!=needed:
                raise ValueError(f"Missing or unexpected screened history in {r['mode']}: {marker}")
        if recent:
            head = "llmcpu DSpark recent AVX2 " if result["name"]=="inkling2" else "llmcpu recent MTP AVX2 "
            if not any(s.startswith(head) for s in lines):
                raise ValueError("Missing recent draft projection")


def validate(result):
    name = result["name"]
    a, b = result["records"]
    if (result["model"] != local.MODELS[name] or (a["mode"], b["mode"]) != ("shadow", "screen") or
            not a["cases"] or a["cases"] != b["cases"]):
        raise ValueError("Different inputs or outputs in the real and shadow paths.")
    recent_coverage(result)
    for r in (a, b):
        bits = result.get("bits", 4)
        if bits not in (2, 3, 4):
            raise ValueError("Unknown vocabulary screen")
        split = result.get("subspace", False)
        if ("llmcpu neural target greedy AVX2" in r["evidence"]) != bool(result.get("neural")):
            raise ValueError("Incorrect target sampler dispatch")
        balanced = "llmcpu balanced vocabulary AVX2" in r["evidence"]
        if balanced != result.get("balance",False) or (balanced and not split):
            raise ValueError("Incorrect vocabulary work partition")
        sparse = "llmcpu sparse Q8_0 AVX-VNNI" in r["evidence"]
        if sparse != result.get("prefetch",False) or (sparse and (name!="qwen4" or not balanced)):
            raise ValueError("Incorrect sparse vocabulary dispatch")
        mixed = result.get("mixed",False)
        fit = result.get("fit",False)
        axis = result.get("axis",False)
        if axis and bits!=2:
            raise ValueError("Rank-one correction requires two-bit estimates")
        if bits==2 and not fit:
            raise ValueError("Missing two-bit fit")
        if fit and (not split or mixed):
            raise ValueError("A fitted screen needs uniform codes and calibrated directions")
        if mixed and not split:
            raise ValueError("The mixed screen requires calibrated directions")
        sign = result.get("sign",False)
        if sign and (not (fit or mixed) or not 0 < result.get("sign_bytes",0) < result["bytes"]):
            raise ValueError("The residual requires a matching estimate and positive file size.")
        if result.get("lattice") and not axis:
            raise ValueError("Missing shared component for the octet lattice")
        base = "cpu-lattice" if result.get("lattice") else "cpu-axis" if axis else "cpu-affine"
        bench.evidence(base+("-sign" if sign else "") if bits==2 else
                       "cpu-sign-mixed" if sign and mixed else "cpu-sign" if sign else "cpu-fit" if fit else "cpu-mixed" if mixed else "cpu-subspace" if split else
                       "cpu-screen3" if bits == 3 else "cpu-screen", r["evidence"])
        dual = result.get("dual", False)
        if split and not dual:
            raise ValueError("The subspace bound requires dual estimates")
        if (dual and bits == 4) or (("llmcpu dual vocabulary bounds L2 L3" in r["evidence"]) != dual):
            raise ValueError("Vocabulary bound dispatch did not match the prepared file.")
        if "llmcpu bounded greedy AVX-VNNI" not in r["evidence"]:
            raise ValueError("Missing screen dispatch evidence.")
    expected = sum(c["outputs"] for c in a["cases"])
    neural = result.get("neural")
    if neural is not None and (result.get("splice") or not 1 <= neural <= 7 or result["rollback"] != neural):
        raise ValueError("Invalid neural target proposal window")
    if result.get("quad") and not (result.get("splice") or neural):
        raise ValueError("Four-column verification needs proposals")
    if result.get("splice") is not None or neural is not None:
        if bits != 3 or mixed:
            raise ValueError("Paired verification requires uniform three-bit inputs")
        expected = paired_coverage(result["records"], neural or result["splice"], result["rollback"],result.get("quad",False))
    stats = coverage(a["evidence"], expected,result.get("sign",False))
    if stats != result["summary"] or any(s.startswith(("llmcpu screen check ","llmcpu sign check ")) for s in b["evidence"]):
        raise ValueError("Inconsistent shadow comparison.")
    return stats


def report(folder):
    data_sets = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("*.json"))]
    if not data_sets:
        raise ValueError("No screen evidence")
    mixed = any(data.get("mixed") for data in data_sets)
    lines = ["# Bounded greedy vocabulary search", "",
             "A compact matrix estimates every token score. Each row carries the length of the "
             "error between the stored row and its estimate, plus a rounding allowance. For the "
             "actual quantized activation, that length times the activation norm bounds the score error. "
             "The dual version also bounds the score with the L3 norm of the residual and the L3/2 norm "
             "of the activation. The subspace version adds a bound from eight fixed directions, "
             "the actual projection coefficients and the remaining activation. "
             "The screen uses the smallest available upper bound for each token. "
             "Each worker scores a promising eligible row with the original weights to establish a "
             "lower bound. Only rows that could reach that bound need another full dot product.", "",
             "The shadow graph computes the original and screened scores on the same input. "
             "For each step it checks all bounds, bit patterns for the retained scores and inclusion "
             "of the highest scoring tokens both before and after excluding end and suppressed tokens. "
             "A second run uses only the screened graph. Its generated token IDs must match the shadow "
             "run on every prompt. Screened scores are unsuitable for probability or grammar requests.", ""]
    if any(data.get("quad") for data in data_sets):
        lines += ["The four-column kernel unpacks each tile once for four successive target inputs. "
                  "Shorter groups can still use two columns or one. The precise scores and bounds remain separate.", ""]
    if any("llmcpu vocabulary cache block 16" in d["records"][0]["evidence"] for d in data_sets):
        lines += ["For groups wider than 32, the four-position routine also reuses up to 256 KiB "
                  "of code bytes across 16 input columns. The shadow run checks each position, including "
                  "an incomplete last tile, against its own original scores.", ""]
    if any(data.get("balance") for data in data_sets):
        lines += ["The balanced implementation checks eight bounds at once and compacts the surviving "
                  "IDs in ascending order. It divides exact score work by the number of candidates. "
                  "The full shadow head still compares the same vocabulary.", ""]
    if any(data.get("prefetch") for data in data_sets):
        lines += ["The prefetch loop gathers sorted Q8_0 rows. It prepares a single input correction "
                  "per worker and looks two surviving rows ahead. The shadow compares every retained "
                  "score with the original matrix on the same input.", ""]
    if any(data.get("recent") for data in data_sets):
        lines += ["Recent uses only target rows with actual scores when it builds the next draft list. "
                  "After checking every row against the full head, the shadow masks the same rejected rows "
                  "for the draft history. Draft and acceptance counts must match the screened run. "
                  "Each answer must also match a third run without drafting or screening.", ""]
    if any(data.get("neural") and not data.get("recent") for data in data_sets):
        lines += ["With MTP or DSpark only the main model uses bounded scores. The draft keeps its full "
                  "head and the sampler sees its original candidates. Each request checks the actual "
                  "recurrent rollback window. Drafted and accepted counts must agree in both modes.", ""]
    if any(data.get("splice") or data.get("neural") for data in data_sets):
        lines += ["Paired proposals use one weight unpack for two verification inputs. Both columns keep "
                  "their original independent scales, sums and bounds. The counts include discarded guesses "
                  "and any checkpoint replays, matched to the sampler’s per-group acceptance counts. "
                  "Each anchor and proposal has its own complete reference scores. The shadow and screened "
                  "runs must agree on output IDs and proposal acceptance counts.", ""]
    if any(data.get("bits")==2 for data in data_sets):
        lines += ["In the two-bit estimate each 32-value group uses eight bytes of codes and two bytes "
                  "for a step whose low nibble carries a shared offset. The bounds refer to the final "
                  "stored half and codes, including the approximation from that offset.", ""]
    if any(data.get("lattice") for data in data_sets):
        lines += ["Each group of eight weights shares a parity bit. One sign choice and three low bits "
                  "of the scale encode four parities. The decoder reconstructs the selected integer "
                  "correction with one AVX2 permutation. The radii cover the stored approximation.", ""]
    if any(data.get("axis") for data in data_sets):
        lines += ["Axis stores a shared FP32 vector and one FP16 coefficient per vocabulary row. "
                  "Each worker projects the original quantized input once. The estimate includes "
                  "a rank-one correction. Bounds allow for both terms separately.", ""]
    if any(data.get("fit") and data.get("bits")==3 for data in data_sets):
        lines += ["Fit minimizes a weighted squared error plus 15 times its squared projection onto "
                  "the eight calibrated directions. The encoder alternates integer coordinate updates "
                  "and eight-dimensional linear solves. The decoder uses the same 14-byte blocks and "
                  "checked bounds as the uniform subspace estimate.", ""]
    if any(data.get("sign") for data in data_sets):
        lines += ["The sign pass reads the residual signs only for rows that survive the first bound. "
                  "For each row it checks the corrected estimate against the complete score, including "
                  "rows discarded by the second bound. The extra storage column includes both files.", ""]
    if mixed:
        lines += ["The 3/2-bit estimate assigns three bits to the eight highest-weighted positions in "
                  "each 32-value block and two bits to each remaining position. The shared permutation "
                  "and scale are used only for estimates. All bounds and final candidate scores refer to "
                  "the original GGUF and activation order. The codes and half-precision scale use 11 bytes "
                  "per block, down from 14 bytes for a uniform three-bit estimate.", ""]
    lines += [
             "| Model | Bits | Bound | Extra MiB | Steps | Scores checked | Exact rows | Mean retained | Worst step |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for data in data_sets:
        stats = validate(data)
        bound = "Lattice" if data.get("lattice") else "Axis" if data.get("axis") else "Affine" if data.get("bits")==2 else "Fitted" if data.get("fit") else "Subspace" if data.get("subspace") else "Dual" if data.get("dual") else "L2"
        if data.get("balance"):
            bound += " + prefetch" if data.get("prefetch") else " + balanced"
        if data.get("neural"):
            bound += f" + neural {data['neural']}"
        if data.get("splice"):
            bound += f" + splice {data['splice']}"
        if data.get("sign"):
            bound += " + sign"
        bits = "3/2" if data.get("mixed") else data.get("bits",4)
        lines.append(f"| {data['name']} | {bits} | {bound} | {data['bytes']/2**20:.1f} | {stats['steps']} | "
                     f"{stats['comparisons']:,} | {stats['kept']:,} | "
                     f"{stats['kept']/stats['comparisons']:.3%} | {stats['max_kept']/stats['vocabulary']:.3%} |")
    residuals = [data for data in data_sets if data.get("sign")]
    if residuals:
        lines += ["","| Model | Estimate | Sign MiB | Rows rechecked | Before | After | Worst before | Worst after |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for data in residuals:
            s = data["summary"]
            method = "Lattice" if data.get("lattice") else "Axis" if data.get("axis") else "Affine" if data.get("bits")==2 else "Mixed" if data["mixed"] else "Fitted"
            lines.append(f"| {data['name']} | {method} | {data['sign_bytes']/2**20:.1f} | {s['candidates']:,} | "
                         f"{s['candidates']/s['comparisons']:.3%} | {s['kept']/s['comparisons']:.3%} | "
                         f"{s['max_candidates']/s['vocabulary']:.3%} | {s['max_kept']/s['vocabulary']:.3%} |")
    lines += ["", "The fraction retained counts full rows after the estimate. The CPU still reads "
              "the complete compact matrix, radii and a few seed rows. See the separate latency "
              "measurements for the cost of this work. These tests cover the recorded prompts, "
              "weights and arithmetic. They do not establish equivalence for other samplers or models."]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["qwen4", "inkling2", "qwen38"])
    p.add_argument("--quad",action="store_true",help="Check four-column verification on a uniform three-bit screen")
    p.add_argument("--prefetch", action="store_true", help="Test balanced Q8_0 vocabulary prefetch on Qwen4")
    p.add_argument("--balance", action="store_true", help="Check AVX2 compaction and balanced rescoring")
    p.add_argument("--recent",action="store_true",help="Check recent candidates against an unscreened CPU control")
    draft=p.add_mutually_exclusive_group()
    draft.add_argument("--neural",action="store_true",help="Check target scoring with MTP or DSpark")
    draft.add_argument("--splice", action="store_true", help="Check paired target scores on edit proposals")
    p.add_argument("--draft-tokens", type=int, default=7)
    p.add_argument("--lattice",action="store_true",help="Check octet parities in fitted two-bit estimates")
    p.add_argument("--shared-axis",action="store_true",help="Check the shared rank-one component")
    p.add_argument("--sign",action="store_true",help="Verify a second pass with residual sign estimates")
    p.add_argument("--subspace", action="store_true", help="Test the calibrated three-bit screen")
    variants = p.add_mutually_exclusive_group()
    variants.add_argument("--fit", action="store_true", help="Test fitted two- or three-bit estimates")
    variants.add_argument("--mixed", action="store_true", help="Test the calibrated mixed 3/2-bit screen")
    p.add_argument("--bits", type=int, choices=[2,3,4], default=4)
    p.add_argument("--inputs", nargs="+", default=["32", "512", "copy", "series", *PASSAGES])
    p.add_argument("--outputs", type=int, default=64)
    p.add_argument("--out", type=Path, default=local.ROOT / "local-runs" / time.strftime("screen-%Y%m%d-%H%M%S"))
    p.add_argument("--report", type=Path)
    args = p.parse_args()
    args.subspace |= args.mixed or args.fit
    args.balance |= args.prefetch
    args.shared_axis |= args.lattice
    if args.report:
        args.report.write_text(report(args.out), encoding="utf-8")
    else:
        if args.recent and not args.neural:
            p.error("Use --recent with --neural")
        if args.quad and (not (args.splice or args.neural) or args.draft_tokens<3):
            p.error("Use --quad with --splice or --neural and at least three draft tokens")
        if args.balance and not args.subspace:
            p.error("Use --balance with --subspace, --fit or --mixed")
        if args.splice or args.neural:
            largest = 7 if args.neural else local.SUFFIX_LIMIT
            if args.bits != 3 or args.mixed or not 1 <= args.draft_tokens <= largest:
                p.error(f"Use uniform --bits 3 and 1–{largest} proposal tokens")
            os.environ["LLMCPU_SCREEN_BATCH"] = str(args.draft_tokens+1)
        if args.sign and not (args.fit or args.mixed):
            p.error("Use --sign with --fit or --mixed")
        if args.shared_axis and not (args.bits==2 and args.fit):
            p.error("Use --shared-axis with --bits 2 --fit")
        if args.bits==2 and not args.fit:
            p.error("Use --bits 2 with --fit")
        if args.subspace and args.bits==4:
            p.error("Use --bits 3 with --subspace or --mixed, or --bits 2 or 3 with --fit")
        if (not 1 <= args.outputs <= 2048 or any(t not in ("copy", "edit", "series", "passage", *PASSAGES) and
                (not t.isdecimal() or not 1 <= int(t) <= 2048) for t in args.inputs)):
            p.error("Choose valid 1–2048 input and output sizes.")
        args.out.mkdir(parents=True, exist_ok=True)
        for model in args.models:
            file = args.out / f"{model}.json"
            if file.exists():
                raise FileExistsError(file)
            result = run(model, args)
            validate(result)
            file.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
