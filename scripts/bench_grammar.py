"""Compare grammar-selected CPU vocabulary rows with the complete output projection."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import time

from bench_answers import examples, normalized
from bench_desktop import QUESTION, delivered, evidence
from local import MODELS, ROOT, chat, cpu_options, resolve_model, running


def tasks():
    # Neither the length nor the correct answer is in the schema.
    for name, prompt, expected in examples():
        if name in ("code", "long_sort"):
            yield name, prompt, dict(type="array", items=dict(type="integer")), json.loads(expected)
    schema = dict(type="object", properties=dict(city=dict(type="string"), count=dict(type="integer")),
                  required=["city", "count"], additionalProperties=False)
    yield ("object", "Extract the city and count as JSON with keys city and count. "
           "There were 19 blue crates in Zürich. Return JSON only.", schema, {"city":"Zürich","count":19})
    def fields(shape):
        return dict(type="object",properties={k:dict(type=v) for k,v in shape.items()},
                    required=list(shape),additionalProperties=False)
    yield ("readings",
           "Convert this station report to JSON. Use the field names stationIdentifier, "
           "highTemperatureCelsius, lowTemperatureCelsius, precipitationMillimeters and observationCount. "
           "Station D19 recorded 43 observations, with a high of 17 C and a low of 9 C. Rain totaled 6 mm.",
           fields(dict(stationIdentifier="string",highTemperatureCelsius="integer",lowTemperatureCelsius="integer",
                       precipitationMillimeters="integer",observationCount="integer")),
           dict(stationIdentifier="D19",highTemperatureCelsius=17,lowTemperatureCelsius=9,
                precipitationMillimeters=6,observationCount=43))
    yield ("order",
           "Extract both order lines in sequence as a JSON array of objects with fields productCode, "
           "quantityOrdered and priceInCents. First line: 18 units of R3 at 425 cents each. "
           "Second line: 9 units of K8 at 750 cents each.",
           dict(type="array",items=fields(dict(productCode="string",quantityOrdered="integer",priceInCents="integer"))),
           [dict(productCode="R3",quantityOrdered=18,priceInCents=425),
            dict(productCode="K8",quantityOrdered=9,priceInCents=750)])
    # Exercise cleanup in the same process after a constrained response.
    yield "plain", QUESTION, None, "Paris"


def grade(reply, schema, expected):
    if reply["finish"] != "stop":
        return False
    if schema is None:
        return normalized(reply["text"]) == normalized(expected)
    try:
        value = json.loads(reply["text"])
    except (ValueError, RecursionError):
        return False
    return json.dumps(value, sort_keys=True) == json.dumps(expected, sort_keys=True)


def digest(prompt, schema):
    return hashlib.sha256(json.dumps([prompt,schema],sort_keys=True).encode()).hexdigest()


def schema_rows(lines, engine):
    widths = []
    for line in lines:
        if not line.startswith("llmcpu schema rows "):
            continue
        m = re.fullmatch(r"llmcpu schema rows (timed|verified) (\d+) ([01])", line)
        if (not m or not 2 <= int(m[2]) <= 16 or
                engine != {"timed":"schema-rows", "verified":"schema-check"}[m[1]]):
            raise ValueError("Invalid schema row dispatch")
        widths.append((int(m[2]),int(m[3])))
    if not widths and engine in ("schema-rows","schema-check"):
        raise ValueError("No multi-position schema projection")
    return widths


def legal_scans(lines,engine):
    counts = []
    for line in lines:
        if not line.startswith("llmcpu legal scan "):
            continue
        match = re.fullmatch(r"llmcpu legal scan (check|timed) (\d+) ([01])", line)
        if (not match or match[1] != ("check" if engine=="scan-check" else "timed")
                or not int(match[3]) <= int(match[2]) <= 287):
            raise ValueError("Invalid grammar score scan")
        counts.append((int(match[2]),int(match[3])))
    if engine in ("scan","rows-scan","scan-check"):
        if not any(picked for _,picked in counts):
            raise ValueError("No successful grammar score scan")
    elif counts:
        raise ValueError("Unexpected grammar score scan")
    return counts


def trace(lines, engine):
    evidence("cuda" if engine == "cuda" else "cpu",lines)
    legal_scans(lines,engine)
    grouped = schema_rows(lines,engine)
    engine = {"schema-rows":"rows","schema-check":"check","rows-scan":"rows"}.get(engine,engine)
    counts = {"mask": [], "verified": [], "rows": []}
    for line in lines:
        if not line.startswith("llmcpu grammar "):
            continue
        match = re.fullmatch(r"llmcpu grammar (mask|verified|rows) (\d+) (\d+)",line)
        if not match:
            raise ValueError("Unrecognized grammar dispatch")
        n,m = int(match[2]),int(match[3])
        if n < 65536 or not 0 <= m <= n//8 or (match[1]!="mask" and m==0):
            raise ValueError("Invalid grammar row count")
        counts[match[1]].append((n,m))
    active = {k for k,v in counts.items() if v}
    expected = {"check":{"mask","verified"},"rows":{"rows"}}.get(engine,set())
    if active != expected or any(len({n for n,_ in v}) > 1 for v in counts.values()):
        raise ValueError(f"Expected {expected} for {engine}, saw {active}")
    if sum(n-full for n,full in grouped)>len(counts["verified"] or counts["rows"]):
        raise ValueError("Missing legal projections from a schema batch")
    if engine=="check":
        masks = iter(counts["mask"])
        if any(pair not in masks for pair in counts["verified"]):
            raise ValueError("A score check has no corresponding full-vocabulary mask")
    return counts


def identity(reply):
    return (reply["text"],reply["finish"],reply["timings"]["prompt_n"],reply["timings"]["predicted_n"])


def run(name, args):
    model = resolve_model(name)
    threads, mask = cpu_options(model,None,None)
    cases = [t for t in tasks() if t[0] in args.cases]
    records = {}
    timed = ["cpu","rows"] + (["schema"] if args.schema_draft else [])
    checks = ["check"]
    record_ids = args.schema_draft or args.grammar_scan
    if args.grammar_scan:
        timed.extend(["scan","rows-scan"])
        checks.append("scan-check")
    if args.schema_rows:
        timed.append("schema-rows")
        checks.append("schema-check")
    engines = timed + checks + (["cuda"] if args.cuda else [])
    warm_tokens = {}
    with contextlib.ExitStack() as stack:
        clients = {}
        for engine in engines:
            cuda = engine=="cuda"
            mode = {"check":"check","rows":True,"schema-check":"check","schema-rows":True,
                    "rows-scan":True}.get(engine,False)
            scan = {"scan-check":"check","scan":True,"rows-scan":True}.get(engine,False)
            c = stack.enter_context(running(model,"cuda" if cuda else "cpu",8 if cuda else threads,
                                             args.ctx,mask=None if cuda else mask,bench=True,extra=["-lv","4"],
                                             grouped=not cuda,grammar_rows=mode,grammar_scan=scan,
                                             draft="schema" if engine.startswith("schema") else None, draft_tokens=15,
                                             record_ids=record_ids and not cuda))
            clients[engine] = c
            records[engine] = dict(weights=c.weights,batch=c.batch,trials=[])
            warm = chat(c,[dict(role="user",content=QUESTION)],512,cache=False,display=False)
            warm_tokens[engine]=warm["timings"]["predicted_n"]
            if not grade(warm,None,"Paris"):
                raise ValueError("Warm-up failed")
        for key,prompt,schema,expected in cases:
            # Alternate order for the stock projection and its selected rows.
            # The full checking pass is separate from the timed comparison.
            for i in range(args.rounds):
                order = ["cpu","rows"] if not i%2 else ["rows","cpu"]
                if record_ids:
                    from bench_layouts import order as rotate
                    order = rotate(timed,i)
                if args.cuda:
                    order.append("cuda")
                if i == 0:
                    order.extend(checks)
                for engine in order:
                    r = chat(clients[engine],[dict(role="user",content=prompt)],args.steps,
                             schema=schema,cache=False,display=False,answer_only=args.answer_only,record_limit=True)
                    r.update(case=key,round=i+1,passed=grade(r,schema,expected),
                             input_sha256=digest(prompt,schema))
                    records[engine]["trials"].append(r)
                    print(f"{name} {engine} {key} {i+1} first {r['ttft_s']:.3f}s "
                          f"end {r['wall_s']:.3f}s {r['finish']} {'pass' if r['passed'] else 'FAIL'}",flush=True)
    for kind,c in clients.items():
        records[kind]["evidence"] = (delivered(records[kind], c.evidence, warm_tokens[kind])
                                     if record_ids and kind!="cuda" else c.evidence)
    return dict(model=name,gguf=model.name,ctx=args.ctx,steps=args.steps,rounds=args.rounds,schema_draft=args.schema_draft,
                schema_rows=args.schema_rows,grammar_scan=args.grammar_scan,
                answer_only=args.answer_only,threads=threads,mask=mask,cases=[t[0] for t in cases],records=records)


def validate(data):
    records = data["records"]
    if (data["gguf"] != MODELS[data["model"]] or data["rounds"]<1 or
            (data["answer_only"] and data["model"]!="inkling2") or
            ("schema" in records)!=data.get("schema_draft",False) or
            set(records)&{"schema-rows","schema-check"} != (
                {"schema-rows","schema-check"} if data.get("schema_rows") else set()) or
            (data.get("schema_rows") and not data.get("schema_draft")) or
            set(records)&{"scan","rows-scan","scan-check"} != (
                {"scan","rows-scan","scan-check"} if data.get("grammar_scan") else set()) or
            set(records)-{"cpu","check","rows","schema","schema-rows","schema-check","cuda",
                          "scan","rows-scan","scan-check"} or
            not {"cpu","check","rows"} <= set(records)):
        raise ValueError("Missing grammar control or incorrect model")
    reference = records["cpu"]
    tasks_by_name = {name:(prompt,schema,answer) for name,prompt,schema,answer in tasks()}
    cases = data["cases"]
    if len(set(cases))!=len(cases) or set(cases)-tasks_by_name.keys() or not set(cases)-{"plain"}:
        raise ValueError("Expected distinct tasks with a grammar")
    expected = {(name,i+1):t for name in cases for i,t in enumerate(
                    [r for r in reference["trials"] if r["case"]==name])}
    for kind,d in records.items():
        trace(d["evidence"],kind)
        if kind!="cuda" and (d["weights"]!=reference["weights"] or d["batch"]!=reference["batch"]):
            raise ValueError("CPU settings changed")
        if kind.startswith("schema"):
            widths=[int(line.split()[-1]) for line in d["evidence"] if line.startswith("llmcpu schema draft ")]
            if not widths or min(widths)<1 or max(widths)>15 or "llmcpu verification order 15" not in d["evidence"]:
                raise ValueError("No evidence of target-verified grammar proposals")
        if kind in ("scan","scan-check","rows-scan"):
            if len(legal_scans(d["evidence"],kind))>sum(t["timings"]["predicted_n"] for t in d["trials"]):
                raise ValueError("More scans than generated tokens")
        n = 1 if kind in ("check","schema-check","scan-check") else data["rounds"]
        if [(r["case"],r["round"]) for r in d["trials"]] != [(c,i+1) for c in cases for i in range(n)]:
            raise ValueError("Missing or duplicated grammar trials")
        for t in d["trials"]:
            prompt,schema,answer = tasks_by_name[t["case"]]
            tm = t["timings"]
            if (not 0 < t["ttft_s"] <= t["wall_s"] or tm.get("cache_n",0) or
                    (t["visible_s"] is None and (t["text"].strip() or t["finish"]!="length" or
                        tm["predicted_n"]!=data["steps"])) or
                    (t["visible_s"] is not None and (not t["text"].strip() or
                        not t["ttft_s"] <= t["visible_s"] <= t["wall_s"])) or
                    t["passed"] != grade(t,schema,answer) or tm["prompt_n"] < 1 or
                    not 1 <= tm["predicted_n"] <= data["steps"] or t["input_sha256"]!=digest(prompt,schema)):
                raise ValueError("Invalid grammar trial")
            control = expected[t["case"],t["round"]]
            if kind!="cuda" and (data.get("schema_draft") or data.get("grammar_scan")) and (
                    not re.fullmatch("[0-9a-f]{64}",t.get("output_sha256","")) or
                    t["output_sha256"]!=control.get("output_sha256")):
                raise ValueError("The delivered CPU token IDs changed")
            if kind!="cuda" and identity(t)!=identity(control):
                raise ValueError(f"Grammar output changed on {data['model']} {t['case']} {kind}")


def render(files):
    lines = ["# Computing only legal vocabulary rows", "",
             "For constrained greedy generation the CPU checks possible first characters, then applies "
             "the model's full grammar to the remaining token pieces. An ordinary matrix product "
             "handles unrestricted positions. The checker independently filters the complete vocabulary "
             "and compares every retained dot product bit for bit with the full matrix. The timed runs "
             "exclude this extra check. The plain question follows the structured requests in the same process.", "",
             "All requests start after warm-up with prompt reuse disabled. The timed CPU engines rotate order. "
             "Times include failed answers. Pass compares parsed JSON values or the normalized city name. "
             "Each selected CPU response matched the direct CPU text, finish reason and token counts. "
             "TTFT counts the first model output, including hidden tokens. Visible measures the first "
             "nonblank text. Rates come from the inference server.", ""]
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        validate(data)
        records = data["records"]
        checks = trace(records["check"]["evidence"],"check")
        pairs = checks["verified"]
        total = sum(n for n,_ in pairs)
        kept = sum(k for _,k in pairs)
        template = " Starts in Inkling's visible answer block." if data["answer_only"] else ""
        if "schema" in records:
            proposed = records["schema"]["trials"]
            attempts = sum(v["timings"].get("draft_n",0) for v in proposed)
            accepted = sum(v["timings"].get("draft_n_accepted",0) for v in proposed)
            template += (" The schema drafter predicts runs of literal characters from a private copy "
                         "of the active grammar. The target checks each proposed token with the full vocabulary. "
                         f"It accepted {accepted:,} of {attempts:,} proposals. The delivered token ID hashes "
                         "matched direct CPU decoding on every request, including reasoning and end tokens.")
        if "scan-check" in records:
            scans = legal_scans(records["scan-check"]["evidence"],"scan-check")
            count = sum(ok for _,ok in scans)
            template += (f" The AVX2 scan proved a legal winner on {count:,} of {len(scans):,} shadow steps. "
                         "Each such ID matched the final stock sampler choice, including grammar rejections. "
                         "The remaining steps used the original chain. All measured CPU output IDs matched.")
        if "schema-rows" in records:
            grouped = schema_rows(records["schema-check"]["evidence"],"schema-check")
            legal = trace(records["schema-check"]["evidence"],"schema-check")["verified"]
            template += (f" The combined check verified {len(grouped):,} speculative batches containing "
                         f"{sum(n for n,_ in grouped):,} positions. It kept the full vocabulary for "
                         f"{sum(full for _,full in grouped):,} unrestricted final positions. "
                         f"Across direct steps and batches it checked {sum(k for _,k in legal):,} "
                         "selected scores against the full projection.")
        lines.extend([f"## {data['model']}","",f"Checked {len(checks['mask']):,} complete grammar masks "
                      f"and {kept:,} legal scores across {len(pairs):,} selected steps. "
                      f"Those steps used {kept/total:.2%} of {total:,} rows.{template}","",
                      "| Task | Engine | Pass | Tokens in → out | TTFT ms | Visible ms | Tokens/s | End s | Paired savings |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for key in data["cases"]:
            for engine in ("cpu","rows","scan","rows-scan","schema","schema-rows","cuda"):
                if engine not in records:
                    continue
                values = [r for r in records[engine]["trials"] if r["case"]==key]
                if engine=="cpu":
                    baseline = values
                times = [v["timings"] for v in values]
                savings = "—" if engine in ("cpu","cuda") else f"{median(1-r['wall_s']/b['wall_s'] for r,b in zip(values,baseline,strict=True)):.2%}"
                visible = ("—" if any(r["visible_s"] is None for r in values)
                           else f"{median(r['visible_s'] for r in values)*1000:.1f}")
                t = median(m["predicted_n"] for m in times)
                rate = median(m["predicted_per_second"] for m in times)
                lines.append(f"| {key} | {engine} | {sum(r['passed'] for r in values)}/{len(values)} | "
                             f"{times[0]['prompt_n']} → {t:g} | {median(r['ttft_s'] for r in values)*1000:.1f} | "
                             f"{visible} | {rate:.2f} | "
                             f"{median(r['wall_s'] for r in values):.3f} | {savings} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models",nargs="+",choices=list(MODELS))
    keys = [name for name,*_ in tasks()]
    parser.add_argument("--cases",nargs="+",choices=keys,default=keys)
    parser.add_argument("--cuda",action="store_true")
    parser.add_argument("--schema-draft",action="store_true",help="Check delivered CPU token IDs with target-verified literal drafts")
    parser.add_argument("--grammar-scan",action="store_true",help="Check exact legal winners on a short score list")
    parser.add_argument("--schema-rows",action="store_true",help="Also check legal rows at each verified draft position")
    parser.add_argument("--answer-only",action="store_true")
    parser.add_argument("--rounds",type=int,default=4)
    parser.add_argument("--steps",type=int,default=1024)
    parser.add_argument("--ctx",type=int,default=4096)
    parser.add_argument("--out",type=Path,default=ROOT/"local-runs"/time.strftime("grammar-%Y%m%d-%H%M%S"))
    parser.add_argument("--report",type=Path)
    args = parser.parse_args()
    if args.schema_rows:
        args.schema_draft = True
    if args.report:
        args.report.write_text(render([args.out/(m+".json") for m in args.models]),encoding="utf-8")
        return
    if (args.rounds<1 or not 0 < args.steps <= args.ctx-512 or len(set(args.cases))!=len(args.cases)
            or not set(args.cases)-{"plain"} or args.answer_only and args.models!=["inkling2"]):
        parser.error("Require positive rounds, space for prompts and a structured case. Only Inkling supports --answer-only.")
    args.out.mkdir(parents=True,exist_ok=True)
    for name in args.models:
        path = args.out/(name+".json")
        if path.exists():
            raise FileExistsError(path)
        result = run(name,args)
        validate(result)
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
