"""Time actual chat answers through natural stopping, including simple quality checks."""
import argparse
import json
from pathlib import Path
import re
import time

from bench_desktop import LOOKUP_MIN, pause_mode, QUESTION, QUAD_SCREENS, SCREENS, SPLICE_SCREENS, PROPOSALS, SPANS, TARGET_SCANS, evidence, operator_evidence, layout, validate_proposals
from local import ROOT, chat, cpu_options, default_proposals, resolve_model, running


def examples(extended=False):
    yield "city", QUESTION, "Paris"
    yield "multiply", "What is 14 times 7? Reply with the number only.", "98"
    yield "arithmetic", "Calculate (37 * 23) - 19. Reply with the integer only.", "832"
    yield "sort", ("The numbers are 36, 15, 14, 92, 21. Reply with them sorted from small to large, "
                   "using commas."), "14,15,21,36,92"
    yield "code", ("What is the value of this expression in Python? Reply with the JSON list only.\n"
                   "[k*k for k in range(9) if k % 3 == 1]"), "[1,16,49]"
    records = "\n".join(f"Ticket {i} belongs to group {(17*i+31) % 97} and has label {13*i+7}."
                        for i in range(101, 171))
    yield "lookup", records + "\nReply with just the label number of ticket 137.", "1788"
    # The expected list is never in the prompt in this order.
    values = [(i * 29 + 17) % 101 for i in range(35)]
    yield "long_sort", ("Sort the following numbers from smallest to largest and return only a JSON list "
                        f"of integers.\n{json.dumps(values)}"), json.dumps(sorted(values))
    if not extended:
        return
    # Paired, short answers let us catch changes away from the English
    # token range, arithmetic, code execution by inspection and copying.
    yield "es", "¿Cuál es la capital de Perú? Responde solo con el nombre de la ciudad.", "Lima"
    yield "zh", "小雨有五支蓝笔和三支红笔。她送给朋友两支蓝笔。现在她有几支笔？只回答阿拉伯数字。", "6"
    yield "ja", "次の文から駅名だけを抜き出してください。乗客は京都駅で電車を降りました。「駅」を含めて答えてください。", "京都駅"
    yield "utf8", ("Return only the tag associated with ID 17, keeping the original accents and case.\n"
                   "12 = 東京\n17 = Küçükçekmece\n19 = São Luís\n24 = Montréal"), "Küçükçekmece"
    yield "json", ("Report just the value at items[1].owner.id, with zero-based indices.\n"
                   '{"items":[{"owner":{"id":37}},{"id":28,"owner":{"id":65}},{"owner":{"id":72}}]}'), "65"
    yield "trace", ("What does this Python code print? Return just the number.\n"
                    "x = 2\nfor i in range(1, 5):\n    x = x * 2 + i\nprint(x)"), "58"
    yield "set", ("How many distinct letters occur in both 'assembly' and 'memory'? "
                  "Ignore the apostrophes. Return only an integer."), "3"
    yield "order", ("Mina ran faster than Rui. Sol ran slower than Rui. "
                    "Jae finished before Mina. Who placed second? Give just the name."), "Mina"
    yield "timeline", ("A train departs at 23:47 and takes 98 minutes. Give the arrival time using 24-hour "
                       "HH:MM format only."), "01:25"
    yield "missing", ("Given only the excerpt, return the code for the Oslo office. If it is not listed, "
                      "return UNKNOWN. Reply with only the code or UNKNOWN.\nA17 Bergen\nB18 Tromsø\n"
                      "C19 Trondheim\nD20 Bodø"), "UNKNOWN"
    yield "join", ("Lookup the route ID for the depot whose code is L3. Reply with the ID only.\n"
                   "Depots: L6=Hyde, L3=Essex, L9=West.\nRoutes: Hyde=R31, West=R39, Essex=R60."), "R60"
    yield "hex", "Convert the hexadecimal integer 0x2AF to decimal. Output only the decimal digits.", "687"


def normalized(text):
    return re.sub(r"\s", "", text).casefold().rstrip(".")


def test(model_name, engine, ctx, steps, answer_only, structured, extended=False, tuned_ops=False):
    model = resolve_model(model_name)
    backend, _, draft = engine.partition("-")
    upper, palette, dense = layout(engine,model)
    if engine in SCREENS or draft in ("fast", "exact"):
        draft = ""
    if engine in SPLICE_SCREENS:
        draft = "splice"
    if draft == "hybrid-adaptive":
        draft = "hybrid"
    draft = TARGET_SCANS.get(engine,draft)
    recent, budget, cap = PROPOSALS.get(engine,(False,False,None))
    if engine in SPANS:
        draft = "hybrid"
    elif engine in PROPOSALS or draft == "auto":
        draft = "dspark" if model_name == "inkling2" else "mtp"
    block = engine.startswith("cpu-block")
    adaptive = pause_mode(engine)
    count = cap or default_proposals(model, draft)
    threads, mask = (8, None) if backend == "cuda" else cpu_options(model, None, None)
    with running(model, backend, threads, ctx, mask=mask, bench=True, extra=["-lv", "4"],
                 draft=draft or None, draft_tokens=count, draft_recent=recent, draft_budget=budget,
                 draft_span=SPANS.get(engine), draft_lookup_min=LOOKUP_MIN.get(engine),
                 draft_block=block, draft_trim=engine.startswith("cpu-trim"), draft_scan=engine in TARGET_SCANS,
                 fast_prefill=engine in ("cpu-fast", "cpu-fast-screen"),
                 screen_vocab=SCREENS.get(engine,False),screen_quad=engine in QUAD_SCREENS,
                 lossless_floats=upper, palette_experts=palette, dense_layout=dense,
                 tuned_ops=tuned_ops and backend=="cpu", draft_adaptive=adaptive) as c:
        trials = []
        for key, question, expected in examples(extended):
            schema = None
            if structured:
                if key not in ("code", "long_sort"):
                    continue
                # Constrain syntax only. Neither the length nor the answer is supplied.
                schema = dict(type="array", items=dict(type="integer"))
            start = time.perf_counter()
            try:
                result = chat(c, [dict(role="user", content=question)], steps,
                              cache=False, display=False, answer_only=answer_only, schema=schema, record_limit=True)
                if result["visible_s"] is None:
                    # Preserve the first hidden token and the full cost of reaching the limit.
                    result.update(stream_finish=result["finish"], finish="no_answer", text="")
                if result["timings"].get("cache_n", 0):
                    raise ValueError("Unexpected prompt reuse")
            except RuntimeError as exc:
                if not str(exc).startswith("No visible answer"):
                    raise
                result = dict(text="", finish="no_answer", wall_s=time.perf_counter()-start)
            elapsed = time.perf_counter() - c.started
            ok = result["finish"] == "stop" and normalized(result["text"]) == normalized(expected)
            trials.append(dict(case=key, expected=expected, passed=ok, elapsed_s=elapsed, **result))
            mode = "structured" if structured else "answer-only" if answer_only else "standard"
            print(f"{model_name} {engine} {mode} {key} "
                  f"{'pass' if ok else 'FAIL'} {result['wall_s']:.3f}s", flush=True)
    evidence(engine, c.evidence, model)
    operator_evidence(engine, model.name, c.operators, c.evidence)
    return dict(model=model.name, engine=engine, operators=c.operators, weights=c.weights, answer_only=answer_only, structured=structured,
                extended=extended, draft=draft or None, draft_tokens=count if draft else None,
                draft_budget=budget, draft_block=block, draft_trim=engine.startswith("cpu-trim"), draft_adaptive=adaptive, draft_span=SPANS.get(engine),
                draft_lookup_min=LOOKUP_MIN.get(engine),
                projection=c.projection, draft_scan=engine in TARGET_SCANS,
                steps=steps, ctx=ctx, threads=threads, mask=mask, batch=c.batch,
                checkpoints_disabled=c.checkpoints_disabled, setup_s=c.setup,
                trials=trials, evidence=c.evidence)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["inkling2", "qwen4", "qwen38"])
    p.add_argument("--engines", nargs="+", default=["stock", "cpu", "cuda"],
                   choices=["stock", "cpu", "cuda", "cpu-auto", "cpu-edit", "cpu-splice", "cpu-hybrid",
                            "cpu-exact", "cpu-hybrid-adaptive", "cpu-fast", "cpu-scan", *SCREENS, *PROPOSALS])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--answer-only", action="store_true", help="Use Inkling's visible answer continuation")
    mode.add_argument("--structured", action="store_true", help="Run the two JSON tasks with an integer array grammar")
    p.add_argument("--tuned-ops", action="store_true", help="Use the extra CPU kernels from local.py")
    p.add_argument("--extended", action="store_true", help="Include multilingual, reasoning and extraction checks")
    p.add_argument("--out", type=Path, default=ROOT / "local-runs" / time.strftime("answers-%Y%m%d-%H%M%S"))
    p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--steps", type=int, default=1024)
    args = p.parse_args()
    validate_proposals(p, args)
    if args.structured and args.extended:
        p.error("The structured suite covers only the two integer-array questions.")
    if args.structured and SCREENS.keys() & set(args.engines):
        p.error("A schema requires complete vocabulary scores.")
    if args.answer_only and any(model != "inkling2" for model in args.models):
        p.error("The answer-only template is specific to Inkling.")
    if args.steps < 1 or args.steps + 1540 > args.ctx:
        p.error("Leave room in the context for the ticket list.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        for engine in args.engines:
            suffix = "-extended" if args.extended else ""
            suffix += "-structured" if args.structured else "-answer-only" if args.answer_only else ""
            path = args.out / f"{name}-{engine}{suffix}.json"
            if path.exists():
                raise FileExistsError(path)
            result = test(name, engine, args.ctx, args.steps, args.answer_only, args.structured, args.extended, args.tuned_ops)
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
