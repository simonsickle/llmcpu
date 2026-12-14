"""Check naturally stopped, held-out rewrites with and without target-verified proposals."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import statistics
import time

from bench_answers import normalized
from bench_desktop import (LOOKUP_MIN, PROPOSALS, QUESTION, SCREENS, SPANS, TARGET_SCANS, delivered,
                           evidence, layout, operator_description, operator_evidence, pause_mode, validate_proposals)
from local import LOOKUP_DRAFTS, MODELS, ROOT, SUFFIX_MIN, SUFFIX_TOKENS, chat, cpu_options, default_proposals, resolve_model, running


LONG_LIMITS = (63,127,255,511)
QUAD_ENGINES = {f"cpu-{kind}-quad-{limit}" for kind in ("splice","extrapolate") for limit in LONG_LIMITS}
LONG_ENGINES = [f"cpu-{kind}-{limit}" for kind in LOOKUP_DRAFTS if kind != "schema" for limit in LONG_LIMITS] + sorted(QUAD_ENGINES)


def check_engine(engine, lines, model=None, operators=None):
    evidence(engine,lines,model)
    operator_evidence(engine,model,operators,lines)
    blocked="llmcpu vocabulary cache block 16" in lines
    if engine in QUAD_ENGINES:
        evidence("cpu-splice-quad",lines)
        if not blocked or "llmcpu balanced vocabulary AVX2" not in lines:
            raise ValueError("Missing cache-blocked verification or balanced rescoring")
    elif blocked or (engine not in SCREENS and "llmcpu bounded greedy AVX-VNNI" in lines):
        raise ValueError("Unexpected vocabulary screen")


def span_options(model, engine):
    """Use the same neural limits and target layout as fixed-length generation."""
    if engine not in SPANS:
        return {}
    recent, budget, cap = PROPOSALS[engine]
    upper, palette, dense = layout(engine,model)
    return dict(draft_tokens=cap or default_proposals(model,"hybrid"), draft_span=SPANS[engine],
                draft_recent=recent, draft_budget=budget, draft_adaptive=pause_mode(engine),
                draft_lookup_min=LOOKUP_MIN.get(engine), draft_block=engine.startswith("cpu-block"),
                draft_trim=engine.startswith("cpu-trim"), draft_scan=engine in TARGET_SCANS,
                screen_vocab=SCREENS.get(engine,False), lossless_floats=upper,
                palette_experts=palette, dense_layout=dense)


def long_tasks():
    # The same source permits two matched measurements. The second edit
    # is deliberately far enough into the text to interrupt a long match.
    source = """North basin survey, revision A
The access road was open at sunrise. The crew found the survey marker beside the west gate and recorded its position in the field book. The spare measuring tape stayed in the truck.
At the first crossing the staff gauge read 32 cm. Two fallen branches were resting on the rail. We took a photograph from the upstream side and marked the path on the paper map.
The second station was dry. A small amount of water remained in the overflow channel, but the sample bottle could not be filled to the line. The crew left a flag at the highest water mark.
On the bend below the old mill, the bank was firm and the current was slow. The first sample had a trace of fine material near the cap. We rinsed the bottle and collected a replacement from the middle of the channel.
The east footbridge was closed for repairs. To reach the next gauge we followed the marked detour through the orchard and crossed at the new bridge. The detour added fourteen minutes to the walk.
The bed at the final station was mostly sand with a narrow strip of coarse gravel along the south edge. The crew measured the width of the strip at three points and entered the results on the last page of the field book.
At the equipment shed we rinsed the sampling pole, checked the seals and put the bottles in a cooler. The spare labels were placed in a dry bag beside the first aid kit.
Before leaving we returned the gate key, signed the register and put the copies of the field sheets into the blue folder. The next visit is scheduled for Thursday."""
    for case, edit in (("revision", ""), ("late", ' Also replace "coarse gravel" with "smooth pebbles".')):
        prompt = ('Change "revision A" to "revision B" in the following report.' + edit +
                  ' Return only the complete revised report. Preserve all other text, punctuation and line breaks.\n\n' + source)
        expected = source.replace("revision A","revision B")
        if edit:
            expected = expected.replace("coarse gravel","smooth pebbles")
        yield case,prompt,expected


def wide_tasks():
    # More than one verification page remains after the initial anchor.
    # No reference output or computed continuation goes to a drafter.
    _, _, survey = next(long_tasks())
    survey = survey.replace("revision B", "revision A")
    appendix = """Notes from the return visit
Rain overnight had softened the path between the orchard and the towpath. We walked the first section and carried the cases down by hand. The marks on the bridge rail were still easy to read.
The west gate was open when we arrived. A mason was working on the stone wall below the gate. We left a card with the office number and arranged to collect the spare key in the afternoon.
At the crossing we compared the staff reading with the measurement taken on the first visit. One of the two fallen branches had been removed. We took another photograph from the same spot and numbered both prints in pencil.
The water at the bend was clear enough to see the shallow ridge in the bed. We set the pole on the north side of the ridge and repeated the measurement from the previous week. A flock of geese passed upstream during the second reading.
At the dry station we collected the flag and noted the position of the old water line. The paper label was damp but still legible. No sample was taken. The empty bottle went back into the padded case.
In the afternoon we checked the field book against the sample labels. Two of the photographs showed the same bank from different angles. We kept both and drew a small arrow on the map to mark the direction of each view.
The office received the cooler at four. The duty clerk signed for the bottles and gave us a copy of the receipt. The crew returned all borrowed equipment, including the extra case and the two folding rulers.
The next survey will begin at the footbridge. Bring the shorter pole and the spare labels. The station by the mill should be visited before noon, when the sun is still above the trees on the far bank."""
    source = survey + "\n\n" + appendix
    yield ("return-visit", 'Change "revision A" to "revision B" in this survey. Return only the complete '
           'report, including the notes. Keep every other word and line break unchanged.\n\n' + source,
           source.replace("revision A", "revision B"))

    def ports(start, end):
        return "\n".join(f"Port_{i:03d},{4096+4*i}" for i in range(start,end+1))

    yield ("port-map", "Continue the CSV port map for ports 9 through 88 inclusive. Increase the register "
           "address by four per row. Return only the 80 new lines with no header. Keep the leading zeros.\n\n"
           + ports(1,8), ports(9,88))


def capture_widths(trials, lines, warm):
    """Attribute executed checks to requests, even across rejected/replayed drafts."""
    ends = []
    total = warm
    for t in trials:
        t["verified_batches"] = []
        total += t["timings"]["predicted_n"]
        ends.append(total)
    sent = index = 0
    for line in lines:
        if line.startswith("llmcpu delivered "):
            sent += 1
        if not line.startswith("llmcpu verified batch ") or sent < warm:
            continue
        while index < len(ends) and sent >= ends[index]:
            index += 1
        match = re.fullmatch(r"llmcpu verified batch ([1-9]\d*)",line)
        if index >= len(ends) or not match or not 2 <= int(match[1]) <= 512:
            raise ValueError("Invalid target batch trace")
        trials[index]["verified_batches"].append(int(match[1]))
    if sent != total:
        raise ValueError("Incomplete target batch trace")


def sequence_tasks():
    def rows(prompt, row, numbers):
        source="\n".join(row(i) for i in range(1,9))
        return prompt+"\n\n"+source,"\n".join(row(i) for i in numbers)

    yield ("labels", *rows(
        "Continue this CSV port map for ports 9 through 40 inclusive. Increment the register address by 4. "
        "Return only the new lines without a header. Preserve the zero padding.",
        lambda i:f"Port_{i:03d},{4096+4*i}", range(9,41)))
    yield ("squares", *rows(
        "Continue the comma-separated table of n and n squared for n from 9 to 30 inclusive. "
        "Return only the new lines without a header.",
        lambda i:f"{i},{i*i}", range(9,31)))
    yield ("exception", *rows(
        "Continue these numbered station labels from 9 to 30 inclusive but omit station 17 entirely. "
        "Each station opens 3 minutes later than the previous number and closes after 2 minutes. "
        "Omitting 17 does not change the timing of the others. Return only the new lines.",
        lambda i:f"Station {i} opens at minute {3*i+2} and closes at minute {3*i+4}.",
        [i for i in range(9,31) if i!=17]))


def tasks(long_spans=False,sequences=False,wide=False):
    if sum((long_spans,sequences,wide)) > 1:
        raise ValueError("Use a single task set")
    if wide:
        yield from wide_tasks()
        return
    if sequences:
        yield from sequence_tasks()
        return
    if long_spans:
        yield from long_tasks()
        return
    code = '''def summarize(records):
    total = 0
    count = 0
    groups = {}
    for entry in records:
        if not entry.get("active"):
            continue
        key = entry.get("region", "unknown")
        amount = entry.get("quantity", 0) * entry["price"]
        if entry.get("refunded"):
            amount = -amount
        groups[key] = groups.get(key, 0) + amount
        total += amount
        count += 1
    return {"total": total, "count": count, "groups": groups}


def describe(records):
    labels = []
    for entry in records:
        name = entry.get("name", "anonymous")
        code = entry.get("region", "unknown")
        labels.append(f"{code}: {name}")
    return labels
'''
    yield ("rename", "Replace the identifier entry with record everywhere in this Python code. "
           "Return just the complete rewritten code. Make no other changes.\n\n" + code,
           code.replace("entry", "record"))
    notes = "\n".join([
        "On Monday the lake crew recorded 81 cm at the east dock. The log was stored in locker 15.",
        "On Tuesday the lake crew recorded 76 cm at the east dock. The log was stored in locker 28.",
        "Wednesday was foggy. The lake crew used the west pier instead and measured 73 cm.",
        "On Thursday the lake crew returned to the east dock. A storm the night before left a broken sign.",
        "The lake crew asked the city to replace the sign and to clear the path to the west pier.",
        "On Friday the lake crew recorded 74 cm at the east dock. The log was stored in locker 9.",
        "At the end of the week the lake crew compared every reading with the original paper log.",
    ])
    yield ("replace", 'Replace every occurrence of "lake crew" with "field team" in the following notes. '
           "Preserve all other text and line breaks. Return just the revised notes.\n\n" + notes,
           notes.replace("lake crew", "field team"))
    code = "\n".join(f'def read_{field}(payload):\n    return payload.get("{field}", None)\n'
                     for field in ("city", "zone", "ticket", "room", "office", "desk", "branch", "floor"))
    yield ("patch", 'Change the default value for "room" to "lobby" and the default value for "floor" '
           "to 1. Keep all other code unchanged. Return just the complete Python code.\n\n" + code,
           code.replace('"room", None', '"room", "lobby"').replace('"floor", None', '"floor", 1'))

    def row(i):
        return f"Station {i} opens at minute {3*i+2} and closes at minute {3*i+4}."
    yield ("schedule", "Continue the schedule with stations 8 through 17 inclusive. "
           "Start 3 minutes after the previous station opens and close 2 minutes after opening. "
           "Return only the ten new lines in exactly the same format.\n\n" +
           "\n".join(row(i) for i in range(1, 8)), "\n".join(row(i) for i in range(8, 18)))


def check_lines(result, expected):
    """Require the full line sequence, allowing one outer Markdown fence."""
    return result["finish"] == "stop" and unfenced(result["text"]).splitlines() == expected.strip().splitlines()


def unfenced(text):
    text = text.strip()
    fenced = re.fullmatch(r"\x60{3}(?:python|py|text|csv)?\s*\n(.*?)\n\x60{3}", text, re.DOTALL | re.I)
    return fenced[1].strip() if fenced else text


def check(case, result, expected):
    """Never run model-generated code. Compare its syntax tree with the reference."""
    if case in ("replace", "schedule", "revision", "late", "labels", "squares", "exception", "return-visit", "port-map"):
        return check_lines(result, expected)
    if result["finish"] != "stop":
        return False
    text = unfenced(result["text"])
    try:
        return ast.dump(ast.parse(text)) == ast.dump(ast.parse(expected))
    except (SyntaxError, ValueError, RecursionError):
        return False


def run(name, variant, args):
    answer_only = getattr(args, "answer_only", False)
    sequences = getattr(args, "sequences", False)
    wide = getattr(args, "wide", False)
    if answer_only and name != "inkling2":
        raise ValueError("Visible answer continuation requires Inkling 2.")
    model = resolve_model(name)
    backend, _, draft = variant.partition("-")
    if variant in LONG_ENGINES:
        draft, _, _ = draft.partition("-")
    if draft == "hybrid-extend" or variant in SPANS:
        draft = "hybrid"
    if draft == "auto":
        draft = "dspark" if name == "inkling2" else "mtp"
    options = span_options(model,variant)
    count = int(variant.rsplit("-",1)[1]) if variant in LONG_ENGINES else default_proposals(model, draft)
    threads, mask = (8, None) if backend == "cuda" else cpu_options(model, None, None)
    data = []
    quad=variant in QUAD_ENGINES
    settings = options or dict(draft_tokens=count, screen_vocab="fit" if quad else False)
    with running(model, backend, threads, args.ctx, mask=mask, draft=draft or None, bench=True,
                 screen_quad=quad, screen_balance=quad, screen_batch=count+1 if quad else None,
                 record_ids=(wide or sequences) and backend=="cpu", draft_min=SUFFIX_MIN,
                 tuned_ops=getattr(args,"tuned_ops",False) and backend=="cpu",
                 draft_extend=variant=="cpu-hybrid-extend", extra=["-lv", "4"], **settings) as c:
        warm = chat(c, [dict(role="user", content=QUESTION)], 512, display=False, cache=False)
        if warm["finish"] != "stop" or normalized(warm["text"]) != "paris":
            raise ValueError("Warm-up failed")
        for rep in range(args.trials):
            for case, prompt, expected in tasks(args.long_spans,sequences,wide):
                result = chat(c, [dict(role="user", content=prompt)], args.steps, display=False,
                              cache=False, answer_only=answer_only, record_limit=True)
                if result["timings"].get("cache_n", 0):
                    raise RuntimeError("Unexpected prompt reuse")
                passed = check(case, result, expected)
                data.append(dict(case=case, trial=rep+1, passed=passed,
                                 prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), **result))
                print(f"{name} {variant} {case} first {result['ttft_s']:.3f}s "
                      f"end {result['wall_s']:.3f}s {'pass' if passed else 'FAIL'}", flush=True)
    if wide and backend=="cpu":
        capture_widths(data,c.evidence,warm["timings"]["predicted_n"])
    if (wide or sequences) and backend=="cpu":
        c.evidence=delivered(dict(trials=data),c.evidence,warm["timings"]["predicted_n"])
    check_engine(variant,c.evidence,model.name,c.operators)
    return dict(model=model.name, variant=variant, ctx=args.ctx, steps=args.steps, long_spans=args.long_spans,
                answer_only=answer_only, sequences=sequences, wide=wide, threads=threads,
                mask=mask, batch=c.batch, weights=c.weights, evidence=c.evidence,
                draft_tokens=settings["draft_tokens"] if draft else None, draft_min=SUFFIX_MIN if draft else None,
                draft_span=SPANS.get(variant), span_options=options, operators=c.operators,
                trials=data)


def report(folder, models, engines, long_spans=False, answer_only=False,sequences=False,wide=False):
    if answer_only and list(models) != ["inkling2"]:
        raise ValueError("Visible answer continuation requires Inkling 2.")
    description = ("These tasks use one survey report. Both change a revision letter in the title. "
                   "The late edit also substitutes two words in the sixth paragraph. A long proposal "
                   "that includes the old words can cost more to reject and replay. The number after "
                   "an engine name sets the maximum number of proposed tokens. " if long_spans else
                   "The client asks for a variable rename, a phrase replacement in field notes, two changed "
                   "default values in Python and ten new schedule entries. ")
    if sequences:
        description = ("The tasks extend a port map with padded row numbers, a table of squares and a schedule "
                       "that deliberately skips one station. Each row must match, including the stopping point. "
                       "Only the prompts are sent to the model. The reference outputs stay in the checker. "
                       "The extrapolate drafter tests four rows for constant first or second differences. "
                       "The target model checks every suggested token. ")
    if wide:
        description = ("The survey needs a one-letter edit. The port map needs 80 new rows from eight examples. "
                       "The largest executed verification batch includes its sampled anchor. An engine suffix "
                       "sets a limit on proposals. A large limit does not guarantee that a group of that size ran. ")
    if answer_only:
        description += ("In every run Inkling starts in a visible answer block containing one space. "
                        "This can change the answer and the amount of computation the model does. ")
    lines = ["# Time to complete a sequence" if sequences else "# Time to complete a rewrite", "",
             description + "All engines use full uncached chat prompts after a short warm-up. "
             "Answers stop naturally up to the same token cap. The checker compares Python syntax trees "
             "without executing the output. For prose it checks every line. A single outer Markdown fence "
             "is allowed. The latency columns show medians, including unsuccessful attempts. "
             "Matches count identical visible text and stop reason against the corresponding CPU trial. "
             "Hidden tokens are excluded from that comparison and included in time to completion. " +
             ("For each CPU proposal method the complete delivered token IDs, including hidden tokens, "
              "must also match direct CPU decoding. " if sequences or wide else "") +
             "A response with no visible text at the output cap fails and leaves the visible median blank.", "",
             "| Model | Task | Engine | Passed | Matches | Prompt tokens | Output tokens | First s | Visible s | End s | Tokens/s | Accepted / offered |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if SPANS.keys() & set(engines):
        lines[2:2]=["Hybrid-span can use up to 511 copy, edit or sequence guesses. The fallback head "
                    "gets three Qwen or four Inkling guesses by default. Block raises the cap to seven "
                    "and long trim to fifteen. Pack uses reversible layouts and fitted vocabulary screening.", ""]
    if QUAD_ENGINES.intersection(engines):
        lines[2:2]=["Quad uses fitted three-bit vocabulary estimates and exact rescoring. The AVX-VNNI "
                    "kernel consumes four positions at once. Groups above 32 positions reuse a strip "
                    "of weights across up to 16 inputs. The counters must show both operations at runtime.", ""]
    if wide:
        lines[-2] += " Largest batch |"
        lines[-1] += "---:|"
    pauses=[]
    settings=[]
    for name in models:
        runs = {}
        for engine in engines:
            r = json.loads((folder / f"{name}-{engine}.json").read_text(encoding="utf-8"))
            check_engine(engine,r["evidence"],r["model"],r.get("operators"))
            options=span_options(Path(MODELS[name]),engine)
            # Before named packed configurations the only span settings
            # were the two default caps, with or without a recent list.
            legacy=engine in ("cpu-hybrid-span","cpu-hybrid-span-recent") and "span_options" not in r
            if (r["model"] != MODELS[name] or r["variant"] != engine or
                    r.get("long_spans",False) != long_spans or r.get("answer_only",False) != answer_only or
                    r.get("sequences",False) != sequences or r.get("wide",False) != wide or
                    r.get("draft_span") != SPANS.get(engine) or
                    (not legacy and r.get("span_options",{}) != options) or
                    (engine in SPANS and r["draft_tokens"] != options["draft_tokens"]) or
                    (engine in LONG_ENGINES and r["draft_tokens"] != int(engine.rsplit("-",1)[1]))):
                raise ValueError("Wrong model, engine, task set or draft limit")
            if {t["case"] for t in r["trials"]} != {c for c,_,_ in tasks(long_spans,sequences,wide)}:
                raise ValueError("Incomplete or mixed rewrite cases")
            if sequences and engine.startswith("cpu-extrapolate"):
                probes=[line for line in r["evidence"] if line.startswith("llmcpu finite differences AVX2 ")]
                if not probes or any(not re.fullmatch(r"llmcpu finite differences AVX2 [12] [1-9]\d*",p) or
                                     not 2<=int(p.split()[-1])<=128 for p in probes):
                    raise ValueError("Missing numerical proposal evidence")
            runs[engine] = r
        description=operator_description([dict(engine=e,operators=r.get("operators")) for e,r in runs.items()])
        if description:
            settings += [f"**{name}** "+description[0],""]
        for case, prompt, expected in tasks(long_spans,sequences,wide):
            control = [t for t in runs.get("cpu",{}).get("trials",[]) if t["case"] == case]
            baseline = None
            for engine, record in runs.items():
                trials = [t for t in record["trials"] if t["case"] == case]
                if not trials or [t["trial"] for t in trials] != list(range(1, len(trials)+1)):
                    raise ValueError("Missing rewrite trial")
                first = trials[0]["timings"]["prompt_n"]
                spec = (first, len(trials), record["ctx"], record["steps"])
                if baseline is not None and spec != baseline:
                    raise ValueError("Different prompt sizes, settings or trial counts")
                baseline = spec
                for t in trials:
                    times = t["timings"]
                    if (t["passed"] != check(case, t, expected) or times.get("cache_n", 0) or
                            t["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest() or
                            times["prompt_n"] != first or times["predicted_n"] <= 0 or
                            not 0 < t["ttft_s"] <= t["wall_s"] or
                            (t["visible_s"] is None and (t["text"].strip() or t["finish"] != "length"
                                or times["predicted_n"] != record["steps"])) or
                            (t["visible_s"] is not None and (not t["text"].strip() or
                                not t["ttft_s"] <= t["visible_s"] <= t["wall_s"])) or
                            not 0 <= times.get("draft_n_accepted", 0) <= times.get("draft_n", 0)):
                        raise ValueError("Invalid rewrite evidence")
                if wide and engine.startswith("cpu"):
                    limit = record["draft_tokens"] or 0
                    if engine in SPANS or engine.startswith("cpu-hybrid"):
                        limit = SPANS.get(engine, SUFFIX_TOKENS)
                    for t in trials:
                        runsizes=t["verified_batches"]
                        if (not isinstance(runsizes,list) or any(type(n) is not int or
                            not 2<=n<=1+limit for n in runsizes) or
                            (t["timings"].get("draft_n",0)>0 and not runsizes)):
                            raise ValueError("Missing or out-of-range target verification batches")
                if (sequences or wide) and engine.startswith("cpu"):
                    if not control or any(not re.fullmatch("[0-9a-f]{64}",v.get("output_sha256","")) or
                                          v["output_sha256"]!=base.get("output_sha256") or
                                          v["finish"]!=base["finish"] or v["text"]!=base["text"]
                                          for v,base in zip(trials,control,strict=True)):
                        raise ValueError("Sequence proposal changed a CPU answer")
                if any("output_chunks" in t or "chunk_gap_max_ms" in t for t in trials):
                    for t in trials:
                        chunks=t.get("output_chunks")
                        delay=t.get("chunk_gap_max_ms")
                        if (type(chunks) is not int or chunks<1 or "chunk_gap_max_ms" not in t or
                                (delay is not None if chunks==1 else delay is None or
                                 not 0<=delay<=1000*(t["wall_s"]-t["ttft_s"])+1e-6)):
                            raise ValueError("Invalid streaming pause")
                    longest=[t["chunk_gap_max_ms"] for t in trials]
                    gap="—" if None in longest else f"{statistics.median(longest):.1f}"
                    chunks=statistics.median(t["output_chunks"] for t in trials)
                    pauses.append(f"| {name} | {case} | {engine} | {chunks:g} | {gap} |")
                passed = sum(t["passed"] for t in trials)
                same = "—"
                if engine != "cpu" and control:
                    count = sum(a["text"] == b["text"] and a["finish"] == b["finish"]
                                for a,b in zip(trials,control,strict=True))
                    same = f"{count}/{len(trials)}"
                outputs = statistics.median(t["timings"]["predicted_n"] for t in trials)
                seconds = " | ".join("—" if any(t[key] is None for t in trials) else
                                     f"{statistics.median(t[key] for t in trials):.3f}"
                                     for key in ("ttft_s", "visible_s", "wall_s"))
                rates = [t["timings"]["predicted_per_second"] for t in trials if t["timings"]["predicted_n"] > 1]
                rate = f"{statistics.median(rates):.2f}" if rates else "—"
                accepted = sum(t["timings"].get("draft_n_accepted", 0) for t in trials)
                total = sum(t["timings"].get("draft_n", 0) for t in trials)
                ratio = f"{accepted}/{total}" if total else "—"
                lines.append(f"| {name} | {case} | {engine} | {passed}/{len(trials)} | {same} | {first} | "
                             f"{outputs:g} | {seconds} | {rate} | {ratio} |")
                if wide:
                    largest=max((n for t in trials for n in t.get("verified_batches",[])),default=0)
                    lines[-1]+=f" {largest or '—'} |"
    if settings:
        lines[2:2]=settings
    if pauses:
        lines += ["", "## Pauses during streaming", "",
                  "A chat event can contain more than one token. These medians include nonempty reasoning "
                  "and answer chunks. The longest pause in each request excludes the initial wait for "
                  "the first chunk and the final acknowledgement. A single chunk has no interval.", "",
                  "| Model | Task | Engine | Output chunks | Longest pause ms |","|---|---|---|---:|---:|",*pauses]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=list(MODELS))
    parser.add_argument("--engines", nargs="+", default=["cpu", "cpu-suffix", "cpu-edit", "cuda"],
                        choices=["stock", "cpu", "cpu-suffix", "cpu-edit", "cpu-splice", "cpu-consensus", "cpu-extrapolate", "cpu-hybrid-extend", "cpu-auto", "cpu-hybrid", "cuda", "cuda-auto", *LONG_ENGINES, *SPANS])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sequences", action="store_true", help="Check linear and quadratic tables with a held-out exception")
    group.add_argument("--wide", action="store_true", help="Check a two-page copy and an 80-line continuation")
    group.add_argument("--long-spans", action="store_true", help="Compare a long copy with a late second edit")
    parser.add_argument("--answer-only", action="store_true", help="Use Inkling's visible answer continuation")
    parser.add_argument("--tuned-ops", action="store_true", help="Apply the same measured kernels to all CPU variants")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("rewrite-%Y%m%d-%H%M%S"))
    parser.add_argument("--report", type=Path, help="Validate a completed --out folder and render Markdown only")
    args = parser.parse_args()
    validate_proposals(parser,args)
    if args.answer_only and args.models != ["inkling2"]:
        parser.error("--answer-only requires a separate Inkling 2 comparison.")
    if args.report:
        args.report.write_text(report(args.out, args.models, args.engines, args.long_spans, args.answer_only, args.sequences, args.wide), encoding="utf-8")
        return
    if not 0 < args.steps <= args.ctx-768 or args.trials < 1:
        parser.error("Use a positive trial count and leave at least 768 tokens for prompts.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        for engine in args.engines:
            path = args.out / f"{name}-{engine}.json"
            if path.exists():
                raise FileExistsError(path)
            record = run(name, engine, args)
            path.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
