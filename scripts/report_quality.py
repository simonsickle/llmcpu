"""Grade paired natural responses, including failed and truncated requests."""
import argparse
import json
from pathlib import Path
from statistics import median

from bench_answers import examples, normalized
from bench_desktop import PROPOSALS, evidence, operator_description, operator_evidence
from report_desktop import validate_draft
from local import MODELS
from report_scenarios import correct_value


def validate(run, model, engine, answer_only=False):
    if (run["engine"] != engine or run["model"] != MODELS[model] or not run["extended"]
            or run["answer_only"] != answer_only or (answer_only and model != "inkling2")
            or run["structured"] or run["setup_s"] <= 0):
        raise ValueError(f"Wrong run for {model} {engine}")
    evidence(engine, run["evidence"], run["model"])
    operator_evidence(engine, run["model"], run.get("operators"), run["evidence"])
    if engine in PROPOSALS:
        validate_draft(run, f"{model} {engine}")
    expected = {key: answer for key, _, answer in examples(True)}
    if [t["case"] for t in run["trials"]] != list(expected):
        raise ValueError("Incomplete or reordered question set")
    last = run["setup_s"]
    for t in run["trials"]:
        answer = expected[t["case"]]
        ok = t["finish"] == "stop" and normalized(t["text"]) == normalized(answer)
        if t["expected"] != answer or ok != t["passed"] or t["wall_s"] <= 0 or t["elapsed_s"] < last + t["wall_s"] - 1e-6:
            raise ValueError(f"Invalid answer or clock for {t['case']}")
        if t["finish"] != "no_answer":
            tm = t["timings"]
            if (not 0 < t["ttft_s"] <= t["visible_s"] <= t["wall_s"] or tm.get("cache_n", 0) or
                    tm["prompt_n"] < 1 or tm["predicted_n"] < 1 or
                    not 0 <= tm.get("draft_n_accepted", 0) <= tm.get("draft_n", 0)):
                raise ValueError(f"Invalid request timing or reuse for {t['case']}")
        elif t["text"]:
            raise ValueError("Unexpected text for a missing answer")
        elif "timings" in t:
            tm=t["timings"]
            if (t.get("stream_finish") != "length" or tm.get("predicted_n") != run["steps"] or
                    tm.get("cache_n",0) or tm["prompt_n"]<1 or t.get("visible_s") is not None or
                    not 0 < t["ttft_s"] <= t["wall_s"]):
                raise ValueError(f"Invalid hidden response for {t['case']}")
        last = t["elapsed_s"]
    return run["trials"]


def answer_report(folder, engines):
    """Compare template effects separately within each engine."""
    model = "inkling2"
    lines = ["# When does Inkling show the answer?", "",
             "Each process answers the same 19 questions once. The normal chat template allows hidden reasoning. "
             "Answer-only starts a visible answer in the template. It changes the input and can change correctness. "
             "The question text, context, token limit and backend stay fixed within each comparison. "
             "Temperature is zero and prompt reuse is off.", "",
             "First is the first streamed content or reasoning. Visible is the first non-whitespace answer text. "
             "The table shows medians across available events. Blank responses have no visible time. "
             "End includes all attempts. Total includes process startup. A failed or unfinished answer still costs time. "
             "The paired ratio uses the sum of elapsed request times on the questions both templates got right.", "",
             "| Engine | Template | Strict | Value | Visible replies | First ms | Visible ms | End s | Total s | Both correct | Normal / answer-only |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    shared = {}
    records = []
    for engine in engines:
        pair=[]
        settings=None
        for answer_only in (False,True):
            variant = "answer-only" if answer_only else "normal"
            suffix = "-answer-only" if answer_only else ""
            path = folder / f"{model}-{engine}-extended{suffix}.json"
            run = json.loads(path.read_text(encoding="utf-8"))
            trials = validate(run,model,engine,answer_only)
            records.append(run)
            limits = tuple(run.get(k) for k in ("ctx","steps","threads","mask","weights","batch","draft","draft_tokens","operators"))
            if settings is None:
                settings = limits
            if settings!=limits or shared.setdefault("limits",limits[:2])!=limits[:2]:
                raise ValueError(f"Unequal settings for {engine}")
            for t in trials:
                if "timings" in t:
                    key = (variant,t["case"])
                    n = t["timings"]["prompt_n"]
                    if n != shared.setdefault(key,n):
                        raise ValueError(f"Prompt length changed for {key}")
            ok = [correct_value(t["case"],t,t["expected"]) for t in trials]
            pair.append((trials,ok))
            def latency(field):
                values = [t[field]*1000 for t in trials if t.get(field) is not None]
                return f"{median(values):.1f}" if values else "—"
            n_visible=sum(t.get("visible_s") is not None for t in trials)
            paired = ratio = "—"
            if answer_only:
                first,passed = pair[0]
                both = [(a["wall_s"],b["wall_s"]) for a,b,p,q in zip(first,trials,passed,ok,strict=True) if p and q]
                paired = str(len(both))
                if both:
                    ratio=f"{sum(a for a,b in both)/sum(b for a,b in both):.2f}×"
                for a,b,p,q in zip(first,trials,passed,ok,strict=True):
                    def show(t,passed):
                        visible=t.get("visible_s")
                        shown="—" if visible is None else f"{visible:.3f}"
                        return f"{'pass' if passed else 'fail'} | {shown} | {t['wall_s']:.3f}"
                    details.append(f"| {engine} | {a['case']} | {show(a,p)} | {show(b,q)} |")
            lines.append(f"| {engine} | {variant} | {sum(t['passed'] for t in trials)} | {sum(ok)} | "
                         f"{n_visible} | {latency('ttft_s')} | {latency('visible_s')} | "
                         f"{median(t['wall_s'] for t in trials):.3f} | {trials[-1]['elapsed_s']:.2f} | {paired} | {ratio} |")
    lines += ["", *operator_description(records), "Strict checks normalized text. Value also accepts a correct final JSON array inside a Markdown block "
              "on the two array questions. This is a small, fixed regression set.", "",
              "| Engine | Question | Normal value | Visible s | End s | Answer-only value | Visible s | End s |",
              "|---|---|---|---:|---:|---|---:|---:|", *details, "",
              "See the [questions](../../scripts/bench_answers.py) and [recorded replies](quality/).", ""]
    return "\n".join(lines)


def report(folder, models, engines):
    lines = ["# Paired answer checks", "",
             "Each run starts one process and asks 19 unrelated questions in the same order. "
             "All requests use the chat template, zero temperature and no prompt reuse. "
             "Total includes setup, invisible reasoning, incorrect answers and timeouts at the token limit. "
             "The median includes all 19 request times. Each question runs once per engine.", "",
             "The strict score ignores whitespace, case and trailing periods. Value also accepts the "
             "correct final integer array in a Markdown block for the two JSON tasks. "
             "Same text compares exact visible replies and stop reasons against direct CPU. "
             "The paired speed ratio uses only questions for which both engines returned the correct value. "
             "These are small regression checks, not a general intelligence benchmark.", "",
             "| Model | Engine | Strict | Value | Same text | Setup s | Median s | Total s | Paired correct | CPU time / engine time |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    details = []
    notes = []
    for model in models:
        records = []
        baseline = None
        settings = None
        for engine in engines:
            run = json.loads((folder / f"{model}-{engine}-extended.json").read_text(encoding="utf-8"))
            ts = validate(run, model, engine)
            records.append(run)
            if baseline is None:
                baseline = ts
                settings = (run["ctx"], run["steps"])
            if settings != (run["ctx"], run["steps"]):
                raise ValueError(f"Mismatched limits for {model}")

            def value(t):
                return correct_value(t["case"], t, t["expected"])

            comparisons = list(zip(baseline, ts))
            for a, b in comparisons:
                if ("timings" in a and "timings" in b and
                        a["timings"]["prompt_n"] != b["timings"]["prompt_n"]):
                    raise ValueError(f"Different prompts for {model} {engine} {a['case']}")
            same = sum((a["text"], a["finish"]) == (b["text"], b["finish"]) for a, b in comparisons)
            pairs = [(a["wall_s"], b["wall_s"]) for a, b in comparisons if value(a) and value(b)]
            ratio = "—" if not pairs else f"{sum(x for x, _ in pairs)/sum(y for _, y in pairs):.2f}×"
            lines.append(f"| {model} | {engine} | {sum(t['passed'] for t in ts)} | {sum(map(value, ts))} | "
                         f"{same} | {run['setup_s']:.2f} | {median(t['wall_s'] for t in ts):.2f} | "
                         f"{ts[-1]['elapsed_s']:.2f} | {len(pairs)} | {ratio} |")
            missed = [t["case"] for t in ts if not value(t)]
            changed = [a["case"] for a, b in comparisons if value(a) != value(b)]
            if missed or changed:
                details.append(f"| {model} | {engine} | {', '.join(missed) or '—'} | {', '.join(changed) or '—'} |")
        settings = operator_description(records)
        if settings:
            notes.extend(["", f"### {model}", "", *settings])
    lines += notes
    if details:
        lines.extend(["", "| Model | Engine | Incorrect or unfinished | Correctness changed from CPU |",
                      "|---|---|---|---|", *details])
    lines += ["", "The [question generator](../../scripts/bench_answers.py) includes arithmetic, data extraction, "
              "reasoning about Python, sorting, Spanish, Chinese, Japanese and accented names. "
              "See the [individual replies](quality/) for the expected text and timings.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--engines", nargs="+", default=["cpu", "cpu-auto", "cpu-hybrid", "cuda"])
    parser.add_argument("--compare-answer-only",action="store_true",
                        help="Pair normal and answer-only Inkling replies within each engine")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.engines[0] != "cpu":
        parser.error("Use cpu as the reference engine.")
    if args.compare_answer_only and args.models != ["inkling2"]:
        parser.error("Choose --models inkling2 to compare answer-only replies.")
    result = (answer_report(args.folder,args.engines) if args.compare_answer_only else
              report(args.folder, args.models, args.engines))
    args.out.write_text(result, encoding="utf-8")
