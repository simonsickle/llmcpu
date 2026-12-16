"""Rebuild Qwen2.5 command results from launches, per-slot scores and nanosecond clocks."""
from fractions import Fraction
import gzip
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"serve.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import cases
import native
import serve as r
from build import BASE,PARENT,digest,need

SOURCE = "d7c4622e54ac7cf00b8f532de60a0d158c57691c5173f7923c6b36adcac151fa"
PATCH = "1a10805d82363a2e66e9ece58e366f63464a6a3482088cba1ff09a93ba6a7760"
CHECKS = ("check","avx2","vl")
TIMED = {"time":"check","a2time":"avx2","vltime":"vl"}
CASES = (*CHECKS,*TIMED)
QUEUES = ("balanced","mixed")
SLOTS = {"solo":1,"two":2,"plain":4,"tuned":4}
ARMS = tuple(SLOTS)
ORDER = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
PAIRS = tuple(combinations(ARMS,2))
ISA = dict(check="AVX-512 VNNI",avx2="AVX2",vl="AVX-VNNI")
LABEL = ISA|dict(vl="256-bit VNNI")
METRICS = {"whole_ms":(-1,"Process exit"),"first_ms":(1,"First answer"),"last_ms":(-2,"Final answer")}
CONTROL = dict(check={},avx2=dict(LLMCPU_AVX512="0",LLMCPU_VNNI="0"),vl=dict(LLMCPU_AVX512="256"))
REFERENCE = {key:cases.reference(key) for key in QUEUES}

# Reuse the server study's reader, its independent clock calculations and
# the original append-only writer. Its driver still sees its own helpers.
PREVIOUS = Path("results/desktop/avx512/q4-decode/four-inputs/serve")
four = build.pinned(PREVIOUS/"four.py","291f83aa03e9780408c427a8ae3980e01414587b8e7cf3cf1b8d02855223cc7e")
probe = build.pinned(PREVIOUS/"native.py","5fc170f0ece206f6614c095e9823aba811a40cab0b757787ce0b5e2ffb8124cf")
with patch.dict(sys.modules,{"four":four,"native":probe,"build":build.quad}):
    prior = build.pinned(PREVIOUS/"collect.py","1ee60db76a77dd8cb7cd5568ef86b14405f454c66e5f8f8260fc73fd43bba10a")
archive = prior.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"client"
archive.CASES = CASES
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","serve.py","test_serve.py",
                 "cases.py","test_cases.py","patch.py","native.py")


def selection():
    """Replay each four-request server comparison before considering the CLI."""
    raw = {}
    records = (prior.HERE/"captures.json").read_bytes()
    pins = (prior.HERE/"launch.sha256").read_bytes()
    need(digest(records)=="c6bc38f04415d6e175e5da71184c4acf53f45759927ac28dcd9b2bc8231082c2" and
         digest(pins)=="bc50f9152936dab35df3732c8b23c14a2b150542809004e0d01df9b9300af327" and
         prior.SOURCE==PARENT,"Changed four-input references")
    for key in CASES:
        for ext in ("json","log"):
            filename = prior.name(key,ext)
            raw[filename] = gzip.decompress((prior.HERE/"raw"/(filename+".gz")).read_bytes())
    captures = prior.replay(raw,pins)
    need(captures==json.loads(records)["captures"],"Different four-request results")
    result = {}
    for trial,key in TIMED.items():
        sample = captures[trial]
        need(sample["evidence"]["eligible"],"Unqualified four-slot server path")
        for field,limit in (("wall_ms",1.03),("body_ms",1.05)):
            ratio = sample["summary"]["metrics"][field]["comparisons"]["plain/tuned"]
            need(len(ratio["ratios"])==8 and ratio["wins"]>=6 and ratio["paired"]>=limit and
                 min(ratio[k] for k in ("left_first","right_first","overall"))>1,
                 "Four-request server criteria")
        result[key] = dict(report=digest(raw[prior.name(trial,"json")]),
                           selected="split" if key=="check" else "group")
    return result


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected parent or source")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and len(before)==3 and before==build.BEFORE and after.keys()==before.keys() and
         parent|after==code and all(parent[k]==before[k]!=after[k] for k in before),"Expected only client edits")
    drivers = {r.DRIVER:digest(Path(r.__file__).read_bytes()),r.CASE_DRIVER:digest(Path(cases.__file__).read_bytes())}
    need(files==code|drivers|{r.BINARY:files[r.BINARY]},"Changed deployment")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Different client patch")
    need(meta["native.log"]==native.expected(),"Changed native checks")
    build.check_build(meta["build.json"],files,SOURCE,PATCH)
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source.resolve(),SOURCE,PATCH)==meta["build.json"],"Changed CPU build")
    if history:
        prior.narrow.four.verify_history(BASE,parent,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,server=files[r.BINARY],drivers=drivers,
                manifest=digest(pins),patch=PATCH,native=digest(meta["native.log"]),
                build=digest(meta["build.json"]),selection=selection())


def name(key,ext):
    return f"multi249-{key}.{ext}"


def graph_scores(e):
    """Reconstruct output ownership at prompt boundaries, including reused slots."""
    rows = e["rows"]
    slots = SLOTS[e["arm"]]
    pending = [[i for i,row in enumerate(rows) if row["slot"]==s] for s in range(slots)]
    tokens = [[] for _ in rows]
    scores = [[] for _ in rows]
    active = {}
    graphs = []
    for line in e["trace"]:
        if line.startswith("llmcpu slots view "):
            graphs.append([])
        need(graphs,"No graph for output")
        graphs[-1].append(line)
    widths = [0]*4
    for graph in graphs:
        mode,n,slot,start,pp,width,prompt = map(int,graph[0].split()[3:])
        need(mode==(0 if slots==1 else 2) and 1<=width<=slots and 0<=slot<=slots-width and
             pp in (0,1) and prompt==pp*n and (width==1 if pp else n==width),"Graph shape or owner")
        if pp:
            need(pending[slot] and slot not in active and start==0,"Unexpected prompt")
            active[slot] = pending[slot].pop(0)
            need(n==len(rows[active[slot]]["ids"]),"Prompt length")
        else:
            widths[width-1] += 1
        offset = 1+int(width>1)
        need(len(graph)==offset+2*width,"Incomplete graph")
        if width>1:
            need(graph[1]==f"llmcpu slots order {width} 3","Missing slot order")
        for j in range(width):
            score = re.fullmatch(r"llmcpu slots scores ([0-3]) (\d+) ([01]) 151936 ([0-9a-f]{64})",
                                 graph[offset+j])
            token = re.fullmatch(r"llmcpu delivered (\d+)",graph[offset+width+j])
            owner = slot+j
            need(score and token and int(score[1])==owner and owner in active,"Unassigned prediction")
            idx = active[owner]
            pos = len(rows[idx]["ids"])-1+len(tokens[idx])
            need(int(score[2])==pos<256 and int(score[3])==pp and pp==int(not tokens[idx]) and
                 (pp or j or start==pos),"Wrong score position")
            tokens[idx].append(int(token[1]))
            scores[idx].append(score[4])
            if len(tokens[idx])==len(rows[idx]["tokens"]):
                del active[owner]
    need(not active and not any(pending) and tokens==[row["tokens"] for row in rows],"Changed or missing reply")
    need(sum(widths)+len(rows)==len(graphs) and
         sum(i*n for i,n in enumerate(widths,1))+len(rows)==sum(map(len,tokens)),"Inconsistent graph count")
    return scores,len(graphs),widths


def command(e,key,case,arm,pair):
    need((e["pair"],e["case"],e["arm"],e["exit"],e["env"])==(pair,case,arm,0,CONTROL[key]),"Command or CPU order")
    cmd = (f"scripts/batch_prompts.py qwen2.5-1.5b --slots {SLOTS[arm]} --ctx 256 "
           "--weights mapped --threads 3 --mask 0x15 --steps 64").split()
    optimized = arm in ("two","tuned")
    need(e["argv"]==cmd+(["--tuned-ops"] if optimized else []),"Changed queue settings")
    if arm=="tuned" and case=="mixed" and e["stderr"]=="qwen2.5-1.5b Grouped Q4_K was not observed.\n":
        return False
    label = "Two-input" if arm=="two" else "Grouped"
    status = f"qwen2.5-1.5b {label} Q4_K ran on {ISA[key]}.\n" if optimized else ""
    need(e["stderr"]==status,"Missing or changed CLI report")
    return optimized


def history(gold,observations):
    # Compare to the fixed-work run separately. A natural stop can
    # truncate the answer and change its whole-stream hashes.
    differences = {}
    for ref,(row,scores) in zip(gold,observations,strict=True):
        comparisons = {"input IDs":cases.ids_hash(row["ids"])==ref["input_sha256"],
                       "output IDs":cases.ids_hash(row["tokens"])==ref["output_sha256"],
                       "text":digest(row["answer"]["response"].encode())==ref["text_sha256"],
                       "stop":row["answer"]["stop"]==ref["stop"],
                       "scores":scores==ref["scores_sha256"]}
        changed = [k for k,ok in comparisons.items() if not ok]
        if changed:
            differences[ref["case"]] = changed
    return differences


def operators(e,key,observed,widths):
    arm = e["arm"]
    controls = e["launch"]["controls"]
    expected = dict(solo=(None,None,None),two=("split","1",None),
                    plain=(None,None,None),tuned=("split","1","1"))
    need(tuple(controls.get("LLMCPU_Q4_"+k) for k in ("TWO","RAW_BATCH","FOUR"))==expected[arm],
         "Unexpected combination of operators")
    grouped = bool(sum(widths[1:]))
    need(e["kernels"].count("llmcpu independent rows 3")==int(grouped),"Grouped generation trace")
    events = [k for k in e["kernels"] if k.startswith(("llmcpu Q4_K two ","llmcpu Q4_K four ",
                                                        "llmcpu Q4_K raw rows "))]
    # Additional markers can come from prompt projections. Require every
    # kernel exercised by the generation widths and disallow unrelated ones.
    allowed = {}
    if arm in ("two","tuned"):
        if key=="check":
            allowed["llmcpu Q4_K two split AVX-512 VNNI"] = widths[1]
            if arm=="tuned":
                allowed["llmcpu Q4_K four split AVX-512 VNNI"] = widths[3]
        else:
            allowed["llmcpu Q4_K raw rows "+ISA[key]] = grouped
    required = {k for k,v in allowed.items() if v}
    need(len(events)==len(set(events)) and required<=set(events)<=allowed.keys() and
         (grouped and bool(events))==observed,"Unexpected kernel or status")
    return len(events)


def diagnostic(doc):
    runs = doc["launches"]
    key = doc["phase"]
    need(len(runs)==8 and set(doc["summary"])==set(QUEUES),"Missing diagnostic launch")
    result = {}
    for q,case in enumerate(QUEUES):
        ref = REFERENCE[case]
        serial = runs[4*q]["rows"]
        prompts = sum(x["prompt_n"] for x in ref)
        outputs = sum(len(x["tokens"]) for x in serial)
        stats = dict(requests=len(ref),prompts=prompts,outputs=outputs,fp32=outputs*151936,
                     eos=sum(x["answer"]["stop"]=="eos" for x in serial),markers={},widths={},calls={})
        for i,arm in enumerate(ARMS):
            e = runs[4*q+i]
            observed = command(e,key,case,arm,0)
            scores,calls,widths = graph_scores(e)
            if arm=="two":
                need(widths[1]>0,"Missing paired steps")
            if case=="balanced" and SLOTS[arm]==4:
                need(widths[3]>=48,"Missing four-input steps")
            stats["calls"][arm],stats["widths"][arm] = calls,widths
            stats["markers"][arm] = operators(e,key,observed,widths)
            need(e["metrics"]==dict(prompt_tokens_total=prompts,prompt_tokens_cached_total=0,
                 tokens_predicted_total=outputs,n_decode_total=calls,spec_decode_num_draft_tokens_total=0),
                 "Different server work")
            lines = []
            trajectory = []
            for j,(row,old,trace) in enumerate(zip(e["rows"],ref,scores,strict=True),1):
                a = row["answer"]
                tokens = row["tokens"]
                stop = "eos" if tokens[-1] in (151643,151645) else "limit"
                expected = dict(id=old["case"],response=a["response"],stop=stop,
                                prompt_tokens=old["prompt_n"],generated_tokens=len(tokens))
                need(row["line"]==j and a==expected and len(row["ids"])==old["prompt_n"] and
                     1<=len(tokens)==len(trace)<=old["cap"] and (stop=="eos" or len(tokens)==old["cap"]) and
                     not any(t in (151643,151645) for t in tokens[:-1]),"Output order, length or stop")
                lines.append(json.dumps(expected,allow_nan=False)+"\n")
                trajectory.append((row["ids"],tokens,trace))
            need(e["stdout"]=="".join(lines),"Different response bytes")
            if arm=="solo":
                first = trajectory,e["stdout"]
                result[case] = dict(stdout=digest(e["stdout"].encode()),trajectory=digest(r.encode(trajectory)),
                                    historical_changes=history(ref,zip(e["rows"],scores,strict=True)))
            need(first==(trajectory,e["stdout"]),"Concurrent answer, ID or pre-sampling score mismatch")
        need(stats==doc["summary"][case],"Inconsistent summary "+case)
    return result


def qualify(groups):
    """Keep integer nanoseconds through the opt-in tests, including exact ties."""
    def ratios(case,arm):
        return [Fraction(row[arm],row["tuned"]) for row in groups[case]]
    rows = groups["balanced"]
    values = ratios("balanced","plain")
    def first(a,b):
        part = [v for v,row in zip(values,rows,strict=True) if list(row).index(a)<list(row).index(b)]
        need(len(part)==4,"Unequal order counts")
        return median(part)
    checks = dict(tuning=median(values)>=Fraction(103,100),wins=sum(v>1 for v in values)>=5,
                  overall=sum(row["plain"] for row in rows)>sum(row["tuned"] for row in rows),
                  plain_first=first("plain","tuned")>1,tuned_first=first("tuned","plain")>1,
                  solo=median(ratios("balanced","solo"))>=1,two=median(ratios("balanced","two"))>=1,
                  mixed=median(ratios("mixed","plain"))>=Fraction(97,100))
    return dict(checks=checks,eligible=all(checks.values()))


def clocks(doc,proof):
    """Check all process clocks in actual launch order before pairing by round."""
    runs = doc["launches"]
    need(len(runs)==64 and set(doc["summary"])==set(QUEUES),"Expected 64 launches")
    pending = iter(runs)
    previous = 0
    groups = {case:[] for case in QUEUES}
    whole = {case:[] for case in QUEUES}
    observed = {case:dict(two=0,tuned=0) for case in QUEUES}
    for pair,order in enumerate(ORDER,1):
        for case in (QUEUES if pair%2 else QUEUES[::-1]):
            times = {}
            durations = {}
            for letter in order:
                arm = ARMS["ABCD".index(letter)]
                e = next(pending)
                if command(e,TIMED[doc["phase"]],case,arm,pair):
                    observed[case][arm] += 1
                need(digest(e["stdout"].encode())==proof[case]["stdout"],"Timed responses differ")
                t = e["clock_ns"]
                need(len(t)==len(REFERENCE[case])+2 and all(type(x) is int for x in t) and
                     previous<t[0]<t[1] and t[-2]<t[-1] and all(x<=y for x,y in zip(t,t[1:])),
                     "Missing, reordered or overlapping clocks")
                previous = t[-1]
                times[arm] = {field:(t[j]-t[0])/1e6 for field,(j,_) in METRICS.items()}
                durations[arm] = t[-1]-t[0]
            groups[case].append(times)
            whole[case].append(durations)
    for case,series in groups.items():
        calculated = dict(observed=observed[case])
        for field in METRICS:
            rounds = [{a:times[field] for a,times in group.items()} for group in series]
            medians = {a:median(row[a] for row in rounds) for a in ARMS}
            comparisons = {a+"/"+b:prior.paired(rounds,a,b) for a,b in PAIRS}
            calculated[field] = dict(medians=medians,comparisons=comparisons)
        need(calculated==doc["summary"][case],"Mismatched clocks or ratios "+case)
    return qualify(whole)


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown file")
    records = {}
    for key in keys:
        refs = []
        if key in TIMED:
            need(all(k in records for k in CHECKS),"Three diagnostics required")
            refs = [raw[name(k,"json")] for k in CHECKS]
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Changed phase or transcript")
        item = records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                                   summary=doc["summary"])
        if key in TIMED:
            item["evidence"] = clocks(doc,records[TIMED[key]]["evidence"])
        else:
            item["evidence"] = diagnostic(doc)
    return records


def report(records):
    lines = ["# Qwen2.5 1.5B with one, two or four CPU slots","",
             "[Method and examples](README.md) · [Measurements](captures.json) · [Workloads](cases.py) · "
             "[Build](build.json) · [Native checks](native.log)","",
             "A runs one slot, B runs two tuned slots, C runs four ordinary slots and D runs four tuned slots. "
             "Each uses the same mapped weights, three workers and 256 positions per slot."]
    timers = [key for key in TIMED if key in records]
    if timers:
        lines += ["","## Complete command","",
                  "Times are medians in milliseconds from launching Python until process exit. They include server "
                  "startup, prompt processing, ordered output and shutdown. Throughput divides generated tokens, "
                  "including end tokens, by D’s median duration in seconds.","",
                  "The ratios divide times within each round before taking a median across eight rounds. "
                  "Values above one favor D. B/D compares tuned two-slot and four-slot commands. "
                  "C/D isolates tuning at four slots.","",
                  "| CPU path | Queue | A ms | B ms | C ms | D ms | D tokens/s | A/D | B/D | C/D | D wins vs C |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key in timers:
            cpu = TIMED[key]
            for case in QUEUES:
                data = records[key]["summary"][case]["whole_ms"]
                a,b,c,d = (data["medians"][arm] for arm in ARMS)
                rate = 1000*records[cpu]["summary"][case]["outputs"]/d
                ad,bd,cd = (data["comparisons"][k+"/tuned"] for k in ARMS[:-1])
                lines.append(f"| [{LABEL[cpu]}](raw/{name(key,'json')}.gz) | {case} | {a:,.2f} | {b:,.2f} | "
                             f"{c:,.2f} | {d:,.2f} | {rate:.2f} | {ad['paired']:.4f}× | {bd['paired']:.4f}× | "
                             f"{cd['paired']:.4f}× | {cd['wins']}/8 |")
        lines += ["","### Four-slot recommendation","",
                  "The [rule](README.md#recommendation-rule) uses both queues and exact nanosecond ratios. "
                  "It tests the time to complete a queue on this machine. Check the first-answer times "
                  "below for interactive use.","",
                  "| CPU path | Meets rule | Missed conditions |","| --- | --- | --- |"]
        conditions = dict(tuning="balanced C/D ≥ 1.03",wins="at least five wins vs C",overall="pooled C/D > 1",
                          plain_first="C/D > 1 with C first",tuned_first="C/D > 1 with D first",
                          solo="balanced A/D ≥ 1",two="balanced B/D ≥ 1",mixed="mixed C/D ≥ 0.97")
        for key in timers:
            rule = records[key]["evidence"]
            failed = [conditions[k] for k,v in rule["checks"].items() if not v]
            decision = "Yes" if rule["eligible"] else "No"
            lines.append(f"| {LABEL[TIMED[key]]} | {decision} | {', '.join(failed) or '—'} |")
    lines += ["","## Agreement with one slot","",
              "Within each CPU setting, B, C and D matched A on prompt IDs, generated IDs, text, stop reasons "
              "and every pre-sampling vocabulary score digest. Each FP32 count covers one setting. "
              "The last three columns count generation calls with both inputs in B or all four inputs in C and D. "
              "They exclude the initial prompts.","",
              "| CPU path | Log | Queue | Requests | Input tokens | Outputs | EOS | FP32 scores | B width 2 | C width 4 | D width 4 |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    differences = []
    for key in CHECKS:
        if key not in records:
            continue
        for case in QUEUES:
            s = records[key]["summary"][case]
            counts = s["widths"]
            lines.append(f"| [{LABEL[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{case} | {s['requests']} | {s['prompts']} | {s['outputs']} | {s['eos']} | "
                         f"{s['fp32']:,} | {counts['two'][1]} | {counts['plain'][3]} | {counts['tuned'][3]} |")
            changed = records[key]["evidence"][case]["historical_changes"]
            for task,fields in changed.items():
                differences.append(f"| {LABEL[key]} | {case} | `{task}` | {', '.join(fields)} |")
    lines += ["","The balanced reference comes from the [fixed-length server run]"
              "(../../../avx512/q4-decode/four-inputs/serve/summary.md). The mixed reference uses "
              "[the earlier command](../two/summary.md). The current commands allow natural stops in both queues."]
    if differences:
        lines += ["","### Differences from earlier runs","",
                  "The one-slot control differs from the earlier reference on these requests. "
                  "A change in a generated token can affect all later scores.","",
                  "| CPU path | Queue | Request | Changed fields |","| --- | --- | --- | --- |",*differences]
    else:
        lines += ["","The one-slot controls also matched the earlier IDs, text, stops and score digests."]
    for key in timers:
        lines += ["",f"## {LABEL[TIMED[key]]} timing details","",
                  f"[Original runs](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "Each timed command returned the matching serial output bytes. First and final answers "
                  "are complete JSON lines in input order. Ratios compare the two tuned commands (B/D) "
                  "and the two four-slot commands (C/D). Order columns split C/D into four rounds each. "
                  "Overall divides the sums of C and D durations.","",
                  "| Queue | Interval | A ms | B ms | C ms | D ms | B/D | C/D | D wins vs C | C first | D first | Overall |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for case in QUEUES:
            metrics = records[key]["summary"][case]
            for field in ("first_ms","last_ms","whole_ms"):
                a,b,c,d = (metrics[field]["medians"][arm] for arm in ARMS)
                bd = metrics[field]["comparisons"]["two/tuned"]
                s = metrics[field]["comparisons"]["plain/tuned"]
                lines.append(f"| {case} | {METRICS[field][1]} | {a:,.2f} | {b:,.2f} | {c:,.2f} | {d:,.2f} | "
                             f"{bd['paired']:.4f}× | {s['paired']:.4f}× | {s['wins']}/8 | "
                             f"{s['left_first']:.4f}× | {s['right_first']:.4f}× | {s['overall']:.4f}× |")
        lines += ["","| Process exit C/D | "+" | ".join(f"{i} {v}" for i,v in enumerate(ORDER,1))+" |",
                  "| --- |"+" ---: |"*8]
        for case in QUEUES:
            ratios = records[key]["summary"][case]["whole_ms"]["comparisons"]["plain/tuned"]["ratios"]
            lines.append(f"| {case} | "+" | ".join(f"{v:.4f}×" for v in ratios)+" |")
        observed = [records[key]["summary"][k]["observed"]["tuned"] for k in QUEUES]
        lines += ["",f"D reported grouped Q4_K use in {observed[0]}/8 balanced and {observed[1]}/8 mixed "
                  "commands. B reported it in all runs. The status covers an entire command. "
                  "Only the diagnostic traces count individual grouped calls."]
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    prior.main(argv,folder)


if __name__=="__main__":
    main()
