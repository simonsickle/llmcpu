"""Replay four mapped Qwen requests and check all three paired CPU comparisons."""
from contextlib import chdir
import gzip
import json
from pathlib import Path
import re
from statistics import median
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"four.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import four as r
import native
from build import BASE,PARENT,digest,need

SOURCE = "3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"
PATCH = "2b1c414a5cce846024d2e6b984b046fe9fa744775540b337a4314744fb82ffe9"
CHECKS = ("check","avx2","vl")
TIMED = {"time":"check","a2time":"avx2","vltime":"vl"}
CASES = (*CHECKS,*TIMED)
ARMS = ("plain","tuned")
LABELS = dict(check="AVX-512 VNNI",avx2="AVX2",vl="256-bit VNNI")
MARKERS = dict(check="llmcpu Q4_K four split AVX-512 VNNI",
               avx2="llmcpu Q4_K raw rows AVX2",vl="llmcpu Q4_K raw rows AVX-VNNI")
TASKS = {"cache":49,"brief":174,"count":46,"plan":38}
ORDER = ("AB","BA","BA","AB")*2
ROTATION = (0,1,2,3,2,3,0,1)
METRICS = dict(wall_ms="All complete",first_ms="All first tokens",body_ms="Latest first to latest last",
               cache_ms="Cache",brief_ms="Newsletter",count_ms="Count",plan_ms="Plan")

# Share the append-only writer, patch replay and client clock calculations.
with patch.dict(sys.modules,{"pairs":r}):
    narrow = build.pinned("results/desktop/avx2/q4-shared/two/collect.py",
                          "531089aca31cfb7d063cc6b03b47fd8a86049c22c74aa434c6f9d7ce16b7472e")
archive = narrow.archive
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"kernel"
archive.CASES = CASES
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","four.py","test_four.py",
                 "patch.py","native.py","check.cpp")
elapsed,paired = narrow.elapsed,narrow.paired


def selection(history=False):
    """Re-evaluate the four-input screen and both two-request 256-bit selections."""
    probe = build.screen
    files = {k:(probe.HERE/k).read_bytes() for k in (*probe.TOOLS,*probe.RAW,"receipt.json","summary.md")}
    sums = (probe.HERE/"SHA256SUMS").read_bytes()
    need(digest(sums)=="0d874176960e8d8780a8cc33dfb40cd302196d361275b40ff541a64aa0bc89bf" and
         sums==probe.ledger(dict(sorted(files.items()))),"Screening files")
    with chdir(build.ROOT):
        need(probe.validate(files,history)==files["summary.md"],"Screening report changed")
    rows = probe.stats(files["timings.tsv"],probe.scores(files["check.log"]))
    passed = [k for k,v in rows.items() if probe.two.aggregate(v)[-1]]
    need(passed==["split"],"Unexpected four-input selection")
    result = dict(check=dict(receipt=digest(files["receipt.json"]),timings=digest(files["timings.tsv"]),
                             selected=passed[0]))
    index = (narrow.HERE/"captures.json").read_bytes()
    need(digest(index)=="a27624853deef76358ad2fefe6c19d82d732946acff98b961829135872ab5311",
         "Changed two-request archive")
    for key,trial in (("avx2","time"),("vl","vltime")):
        entry = json.loads(index)["captures"][trial]
        filename = narrow.name(trial,"json")
        raw = gzip.decompress((narrow.HERE/"raw"/(filename+".gz")).read_bytes())
        need(digest(raw)==entry["originals"][filename],"Changed two-request timings")
        doc = json.loads(raw)
        need(doc["phase"]==trial and doc["summary"]==entry["summary"] and
             narrow.independent(doc)==entry["evidence"],"Two-request evidence")
        narrow.verify_times(doc)
        metrics = doc["summary"]["metrics"]
        wall,body = (metrics[f]["comparisons"]["plain/group"] for f in ("wall_ms","body_ms"))
        need(wall["paired"]>=1.03 and wall["wins"]>=6 and
             min(wall[k] for k in ("overall","left_first","right_first"))>1 and
             body["paired"]>=1.05 and body["wins"]>=6,"Prior two-request selection rule")
        result[key] = dict(report=digest(raw),selected="group")
    return result


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected parent or source")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and len(before)==6 and before==build.BEFORE and after.keys()==before.keys() and
         parent|after==code and all(parent[k]==before[k]!=after[k] for k in before),"Expected six edits")
    need(files==code|{r.BINARY:files[r.BINARY],r.DRIVER:digest(Path(r.__file__).read_bytes())},
         "Changed deployment")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Different source patch")
    need(meta["native.log"]==native.expected(),"Missing native checks")
    build.check_build(meta["build.json"],files,SOURCE,PATCH)
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source.resolve(),SOURCE,PATCH)==meta["build.json"],"Changed native build")
    if history:
        narrow.four.verify_history(BASE,parent,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,server=files[r.BINARY],
                driver=files[r.DRIVER],manifest=digest(pins),patch=PATCH,
                native=digest(meta["native.log"]),build=digest(meta["build.json"]),selection=selection(history))


def name(key,ext):
    return f"quad233-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown report")
    records = {}
    for key in keys:
        refs = []
        if key in TIMED:
            need(all(k in records for k in CHECKS),"Three diagnostics required")
            refs = [raw[name(k,"json")] for k in CHECKS]
        doc = r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Different phase or transcript")
        evidence = independent(doc)
        if key in TIMED:
            need(evidence["answers"]==records[TIMED[key]]["evidence"]["answers"],"Changed timed outputs")
            evidence["eligible"] = verify_times(doc)
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"],evidence=evidence)
    return records


def scores(row,trace):
    """Resolve each output by slot, prompt boundary and position, including serial slot reuse."""
    slots = 1 if row["arm"]=="solo" else 4
    pending = [[x for x in row["replies"] if x["slot"]==s] for s in range(slots)]
    active = {}
    by_task = {k:[] for k in TASKS}
    widths = [0]*4
    views = []
    for line in trace:
        if line.startswith("llmcpu slots view "):
            views.append([])
        need(views,"Missing target graph")
        views[-1].append(line)
    need(len(views)==row["calls"],"Graph counts")
    for group in views:
        mode,n,slot,start,pp,width,prompt = map(int,group[0].split()[3:])
        need(mode==(0 if slots==1 else 2) and pp in (0,1) and 1<=width<=slots and
             0<=slot<=slots-width and prompt==pp*n,"Graph owner or shape")
        if pp:
            need(start==0 and width==1 and slot not in active and pending[slot],"Unexpected prompt")
            active[slot] = pending[slot].pop(0)
            need(n==len(active[slot]["ids"]),"Prompt length")
        else:
            need(n==width,"Decode width")
            widths[width-1] += 1
        offset = 1+int(width>1)
        need(len(group)==offset+2*width,"Incomplete scores or IDs")
        if width>1:
            need(group[1]==f"llmcpu slots order {width} 3","Independent slots")
        for i in range(width):
            owner = slot+i
            need(owner in active,"Unknown response")
            reply = active[owner]
            values = by_task[reply["name"]]
            j = len(values)
            pos = len(reply["ids"])-1+j
            hit = re.fullmatch(r"llmcpu slots scores ([0-3]) (\d+) ([01]) 151936 ([0-9a-f]{64})",group[offset+i])
            need(hit and tuple(map(int,hit.groups()[:3]))==(owner,pos,pp) and pp==int(j==0)
                 and (pp or i or start==pos),"Wrong score position")
            need(group[offset+width+i]==f"llmcpu delivered {reply['tokens'][j]}","Wrong delivered token")
            values.append(hit[4])
            if len(values)==64:
                del active[owner]
    need(not active and not any(pending) and all(len(v)==64 for v in by_task.values()),"Missing decisions")
    need(sum(widths)+4==len(views) and sum(i*n for i,n in enumerate(widths,1))==252 and
         widths[-1]>=row["n4_min"],"Impossible decode histogram")
    return by_task,widths


def independent(doc):
    """Check the work, slot rotation, counters, score coverage and dispatch from raw fields."""
    timed = doc["phase"] in TIMED
    arms = ARMS if timed else ("solo",*ARMS)
    runs,rows = doc["launches"],doc["rows"]
    need(len(rows)==(18 if timed else 3) and set(runs)==set(arms),"Expected launch and request counts")
    counts = {a:[] for a in arms}
    calls = dict.fromkeys(arms,0)
    widths,answers = {},{}
    gold = None
    for i,row in enumerate(rows):
        pair,place = divmod(i,2) if timed else (0,i)
        arm = ARMS["AB".index(ORDER[pair-1][place])] if pair else arms[place]
        need((row["pair"],row["place"],row["arm"])==(pair,place,arm),"Unexpected order")
        counters = row["metrics"]
        waves = len(counts[arm])+1
        delta = counters["n_decode_total"]-calls[arm]
        calls[arm] += delta
        # Four separate prompt calls leave 252 decisions. Each non-full
        # decode contributes at most three, a full decode at most one more.
        minimum = max(0,252-3*(delta-4))
        need(counters["tokens_predicted_total"]==256*waves and counters["prompt_tokens_total"]==307*waves
             and counters["prompt_tokens_cached_total"]==counters["spec_decode_num_draft_tokens_total"]==0
             and row["calls"]==delta and row["n4_min"]==minimum and
             (delta==256 if arm=="solo" else 48<=minimum<=63),"Unexpected model work")
        counts[arm].append(minimum)
        shift = ROTATION[pair-1] if pair else 0
        names = tuple(TASKS)
        for j,(key,item) in enumerate(zip(names[shift:]+names[:shift],row["replies"],strict=True)):
            need((item["name"],item["slot"])==(key,0 if arm=="solo" else j) and
                 item["ids"]==r.PROMPTS[key] and len(item["ids"])==item["prompt_n"]==TASKS[key] and
                 item["cache_n"]==0 and len(item["tokens"])==item["predicted_n"]==64 and
                 item["stop"]=="limit","Changed work")
            result = [item[k] for k in ("ids","tokens","text","stop")]
            need(answers.setdefault(key,result)==result,"Different input IDs, output IDs or text")
        trace = runs[arm]["trace"]
        if timed:
            need(not trace,"Per-token diagnostics during timing")
        else:
            actual,widths[arm] = scores(row,trace)
            if gold is None:
                gold = actual
            need(gold==actual,"Different FP32 target scores")
    cpu = TIMED.get(doc["phase"],doc["phase"])
    required = {"check":(None,None),"avx2":("0","0"),"vl":("256",None)}[cpu]
    markers = {}
    for arm in arms:
        env = runs[arm]["controls"]
        want = "1" if arm=="tuned" else None
        need((env.get("LLMCPU_AVX512"),env.get("LLMCPU_VNNI"))==required and
             env.get("LLMCPU_Q4_RAW_BATCH")==env.get("LLMCPU_Q4_FOUR")==want,"Wrong CPU controls")
        events = [k for k in runs[arm]["kernels"] if k.startswith(("llmcpu Q4_K raw rows ",
                                                                  "llmcpu Q4_K four ","llmcpu Q4_K two "))]
        need(events==([MARKERS[cpu]] if want else []),"Wrong grouped kernel")
        markers[arm] = len(events)
    s = doc["summary"]
    n = 9 if timed else 1
    need(tuple(s[k] for k in ("requests","prompts","outputs","fp32"))==
         (4*n,307*n,256*n,0 if timed else 256*151936),"Incorrect totals")
    need(s["markers"]==markers and s["counts"]==counts and s["widths"]==widths,
         "Different dispatch or graph counts")
    return dict(answers=digest(r.encode(answers)),scores=digest(r.encode(gold)) if gold else None)


def eligible(metrics):
    """Only a gate for a separate CLI study. Always report valid measurements."""
    for field,threshold in (("wall_ms",1.03),("body_ms",1.05)):
        d = metrics[field]["comparisons"]["plain/tuned"]
        if d["paired"]<threshold or d["wins"]<6 or min(d[k] for k in ("left_first","right_first","overall"))<=1:
            return False
    return True


def verify_times(doc):
    rows = doc["rows"][2:]
    need(len(rows)==16,"Eight measured pairs required")
    groups = []
    end = 0
    for i,seq in enumerate(ORDER):
        group = rows[2*i:2*i+2]
        need([x["arm"] for x in group]==[ARMS["AB".index(k)] for k in seq],"Unbalanced rounds")
        for row in group:
            need(row["origin_ns"]>end,"Overlapping rounds")
            end = max(item["clocks"]["end_ns"] for item in row["replies"])
        groups.append({x["arm"]:elapsed(x) for x in group})
    stats = doc["summary"]["metrics"]
    need(set(stats)==set(METRICS),"Wrong interval set")
    for field in METRICS:
        rounds = [{arm:d[field] for arm,d in e.items()} for e in groups]
        medians = {arm:median(d[arm] for d in rounds) for arm in ARMS}
        comparisons = {"plain/tuned":paired(rounds,*ARMS)}
        need(stats[field]==dict(medians=medians,comparisons=comparisons),"Mismatched pair statistics "+field)
    return eligible(stats)


def report(records):
    lines = ["# Four simultaneous Qwen2.5 1.5B requests","",
             "[Method and criteria](README.md) · [Comparisons](captures.json) · [Native checks](native.log) · "
             "[Build](build.json)",""]
    if any(k in records for k in TIMED):
        lines += ["Each CPU path compares the same four active slots with plain kernels (A) and tuned kernels "
                  "(B). Rates divide 256 generated tokens by the median time from simultaneous release through "
                  "the last stream closing. The speed ratios are medians of eight paired A/B durations. "
                  "Values above one favor B. Eligibility applies only to a separate command-line trial.","",
                  "| CPU path | A tokens/s | B tokens/s | All complete | Generation | Eligible |",
                  "| --- | ---: | ---: | ---: | ---: | --- |"]
        for key,base in TIMED.items():
            if key not in records:
                continue
            stats = records[key]["summary"]["metrics"]
            a,b = (256000/stats["wall_ms"]["medians"][k] for k in ARMS)
            total,body = (stats[f]["comparisons"]["plain/tuned"]["paired"] for f in ("wall_ms","body_ms"))
            decision = "Yes" if records[key]["evidence"]["eligible"] else "No"
            lines.append(f"| {LABELS[base]} | {a:.2f} | {b:.2f} | {total:.4f}× | {body:.4f}× | {decision} |")
        lines.append("")
    lines += ["## Score checks","",
              "Within each CPU path, both concurrent settings matched the serial prompt IDs, output IDs, "
              "text, stop reasons and all FP32 vocabulary score digests. Each setting processed 307 prompt "
              "tokens and generated 256 tokens across four requests.","",
              "Calls include four prompts. The four width columns count decode calls after those prompts. "
              "The minimum for width four comes from total calls alone. A marker shows first use of the "
              "selected kernel somewhere in a run. It cannot count matrix products.","",
              "| CPU path | Log | Setting | Calls | Width 1 | Width 2 | Width 3 | Width 4 | Min 4 | FP32 scores | Marker |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key in CHECKS:
        if key not in records:
            continue
        s = records[key]["summary"]
        for arm in ("solo",*ARMS):
            widths = s["widths"][arm]
            minimum, = s["counts"][arm]
            histogram = " | ".join(map(str,widths))
            lines.append(f"| [{LABELS[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{arm} | {sum(widths)+4} | {histogram} | {minimum} | {s['fp32']:,} | {s['markers'][arm]} |")
    if all(k in records for k in CHECKS):
        ref = records["check"]["evidence"]
        lines += ["","The serial traces also allow a comparison across CPU settings. Each concurrent run "
                  "must match its own serial reference. Cross-setting agreement is optional.","",
                  "| Serial control | IDs, text and stops vs AVX-512 | All score digests vs AVX-512 |",
                  "| --- | --- | --- |"]
        for key in ("avx2","vl"):
            e = records[key]["evidence"]
            matches = ["Match" if ref[k]==e[k] else "Differ" for k in ("answers","scores")]
            lines.append(f"| {LABELS[key]} | {matches[0]} | {matches[1]} |")
    for key,base in TIMED.items():
        if key not in records:
            continue
        s = records[key]["summary"]
        metrics = s["metrics"]
        lines += ["",f"## {LABELS[base]} with three workers","",
                  f"[Raw timings](raw/{name(key,'json')}.gz) · [Log](raw/{name(key,'log')}.gz)","",
                  "Both settings reproduced this CPU path’s answers in every round. The table excludes warm-up. "
                  "The minimum number of four-input calls is a lower bound for each round.","",
                  "| Setting | Combined tokens/s | Minimum four-input calls by round |",
                  "| --- | ---: | --- |"]
        for a in ARMS:
            counts = ", ".join(map(str,s["counts"][a][1:]))
            rate = 256000/metrics["wall_ms"]["medians"][a]
            lines.append(f"| {a} | {rate:.2f} | {counts} |")
        lines += ["","A and B are median durations. AB and BA split paired ratios by order. Overall divides "
                  "the sum of A times by the sum of B times. Generation starts when all four clients have "
                  "seen a token and ends when the last token arrives.","",
                  "| Interval | A ms | B ms | Paired | B wins | AB | BA | Overall |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for field,label in METRICS.items():
            d = metrics[field]["comparisons"]["plain/tuned"]
            m = metrics[field]["medians"]
            lines.append(f"| {label} | {m['plain']:,.2f} | {m['tuned']:,.2f} | "
                         f"{d['paired']:.4f}× | {d['wins']}/8 | {d['left_first']:.4f}× | "
                         f"{d['right_first']:.4f}× | {d['overall']:.4f}× |")
        lines += ["","### Duration ratios by round","",
                  "| Interval | "+" | ".join(f"{i} {k}" for i,k in enumerate(ORDER,1))+" |",
                  "| --- |"+" ---: |"*8]
        for field in ("wall_ms","body_ms"):
            ratios = metrics[field]["comparisons"]["plain/tuned"]["ratios"]
            lines.append(f"| {METRICS[field]} | "+" | ".join(f"{v:.4f}×" for v in ratios)+" |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report


def main(argv=None,folder=HERE):
    narrow.main(argv,folder)


if __name__=="__main__":
    main()
