"""Check Qwen3's adaptive proposal limits, every committed score and the paired timings."""
import ast
from decimal import Decimal
from fractions import Fraction
import gzip
from html import escape
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"draft.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import draft as r
import native
from draft import digest,need

BASE = "072541b57395f39893b74ea3e9e9c7e4b1235144b30648e121fed87805d4e085"
PARENT = "3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"
SOURCE = "3bb186685948b4251ad826cf5505d430a1f444ac0704e3c9c57f08f1a2c06118"
PATCH = "fb5ead7e4cf925452b7bc38229e7018df7bb025c930601982e24ef92cd186bd5"
CHANGES = {"src/desktop/simple_kv.cmake","src/desktop/simple_kv.hpp","tests/simple_kv.inc"}
CAPS = dict(direct=0,one=1,quad=3,adaptive=3)
ARMS = tuple(CAPS)
LETTERS = dict(zip(ARMS,"ABCD",strict=True))
PAIRS = tuple(combinations(ARMS,2))
TASKS = ("advice","python","records","translation")
ORDER = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
ADAPT = "llmcpu simple adapt "
BATCH = "llmcpu verified batch "
WIDTH = 151936
LABELS = {"check":"AVX-512 VNNI","avx2":"AVX2"}
need(digest(r.encode(r.QUESTIONS))=="aa875a8efb1747bd5dd5ecfc61a40a996d18668f76c6754f4309c08685aeb0b2",
     "Different chat prompts")


def reference():
    """Reuse the frozen fixed-width analysis and its append-only archive writer."""
    root = build.ROOT/"results/desktop/draft-model/two/widths"
    checksums = (root/"SHA256SUMS").read_bytes()
    need(digest(checksums)=="05e13e783fef3ada19bf8da33829c75b2c2f012e3157e1e5290913c605942d1f",
         "Changed reference study")
    pins = {k:h for h,k in (s.split("  ") for s in checksums.decode().splitlines())}

    def module(name):
        code = (root/name).read_bytes()
        need(digest(code)==pins[name],"Changed "+name)
        item = ModuleType("previous_"+Path(name).stem)
        item.__file__ = str(root/name)
        exec(compile(code,item.__file__,"exec"),item.__dict__)
        return item

    # The two studies have different prompt sets, controllers and launch pins.
    with patch.dict(sys.modules):
        sys.modules["history"] = module("history.py")
        need(digest((root/"trace.py").read_bytes())==pins["trace.py"],"Changed trace helper")
        sys.modules["draft"] = module("draft.py")
        return module("collect.py")


fixed = reference()
archive,prior,CASES,METRICS = fixed.archive,fixed.prior,fixed.CASES,fixed.METRICS
durations,windows,progress,paired,screen = fixed.durations,fixed.windows,fixed.progress,fixed.paired,fixed.screen
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"adaptive"
archive.__doc__ = __doc__
archive.TOOLS = ("README.md","collect.py","test_collect.py","draft.py","test_draft.py","trace.py",
                 "test_trace.py","patch.py","build.py","native.py","check.cpp")
archive.INPUTS.update(parent="parent.sha256",before="before.sha256",after="after.sha256",
                      patch="release.patch.gz",native="native.log",build="build.json")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT
         and digest(meta["source.sha256"])==SOURCE,"Unexpected revision")
    pins = meta["launch.sha256"]
    server = r.identity(pins)["server_sha256"]
    drivers = {"driver/"+k:digest(Path(r.__file__).with_name(k).read_bytes())
               for k in ("draft.py","trace.py")}
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and set(before)==CHANGES==set(after)
         and all(parent[k]==before[k]!=after[k] for k in CHANGES) and parent|after==code,
         "Expected three edits to the original four-input build")
    need(r.table(pins)==code|drivers|{r.BINARY:server},"Changed controller or server")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Changed adaptive policy patch")
    need(meta["native.log"]==native.expected(),"Changed native checks")
    build.validate(meta["build.json"],pins)
    conversion = meta["conversion.json"]
    need(digest(conversion)==prior.CONVERSION,"Different proposal conversion")
    proposal,model = json.loads(conversion),r.config(pins,"check")["draft"]
    need((model["sha256"],model["bytes"])==(proposal["draft_sha256"],proposal["draft_bytes"]),
         "Different proposal weights")
    if source:
        root = source.resolve(strict=True)
        r.snapshot(root,pins)
        need(build.receipt(root,pins)==meta["build.json"],"Changed native build")
    if history:
        raw = sp.check_output(["git","archive",BASE,"--","src","scripts","tests","examples",
                               "Makefile","llmcpu.ps1"],cwd=build.ROOT)
        with tarfile.open(fileobj=BytesIO(raw)) as tree:
            files = {p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(files==parent,"Different base product")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,patch=PATCH,server=server,manifest=digest(pins),
                drivers=drivers,build=digest(meta["build.json"]),native=digest(meta["native.log"]),
                conversion=prior.CONVERSION)


def name(key,ext):
    return f"adapt281-{key}.{ext}"


def adaptive_width(verdicts,available):
    """Recompute the decision from the raw previous checks in this response only."""
    # Work backwards from the most recent accepted runs. Ignore unexamined
    # guesses beyond the first mismatch. A partial run ends with one miss.
    recent = []
    for width,kept,_,_ in reversed(verdicts):
        if kept<width:
            recent.append(0)
        recent.extend([1]*kept)
        if len(recent)>=16:
            break
    hits,n = sum(recent[:16]),min(len(recent),16)
    p = Fraction(hits+1,n+2)
    # Evaluate both expected token counts, independent of the native
    # squared integer threshold. The longer pass costs 1.5 short checks.
    short = 1+p
    long = (short+p**2+p**3)/Fraction(3,2)
    return hits,n,3 if available>=3 and long>short else 1


def decision_rows(run,counts,timed):
    """Reconstruct the complete event sequence from first principles.

    Only the model's verdict, timers and score digests are opaque. Derive
    every event position, the overlap of consecutive windows after a miss,
    and which score rows correspond to tokens delivered to the client.
    """
    EARLY,EOG = fixed.EARLY,fixed.EOG
    windows = []
    scores = []
    actual = []
    for i,event in enumerate(run["trace"]):
        if event.startswith("llmcpu window "):
            found = re.fullmatch(r"llmcpu window ([123]) ([0123]) 1\.000000 ([1-9]\d*) ([1-9]\d*)",event)
            need(found and int(found[2])<=int(found[1]),"Invalid window verdict")
            # The early-stop marker, if present, precedes the cache update.
            early = i>=2 and run["trace"][i-2].startswith(EARLY)
            windows.append((*map(int,found.groups()),early))
            event = "verdict"
        if event.startswith("llmcpu slots scores "):
            found = re.fullmatch(r"(llmcpu slots scores 0 \d+ [01] 151936) ([0-9a-f]{64})",event)
            need(found and not timed,"Bad target score or measured score logging")
            scores.append(found[2])
            event = found[1]
        actual.append(event)

    expected = []
    decisions,committed = {},{}
    used = at = 0
    for row,stats in zip(run["rows"],counts,strict=True):
        task = row["name"]
        ids,tokens = row["ids"],row["tokens"]
        maximum = 96 if task in TASKS else 16
        n = len(tokens)
        need(row["cap"]==maximum and 2<=n<=maximum and
             row["predicted_n"]==n and row["prompt_n"]==len(ids) and row["cache_n"]==0 and
             row["ignore_eos"] is False and not any(t in EOG for t in tokens[:-1]) and
             (row["stop"]=="eos" if tokens[-1] in EOG else row["stop"]=="limit" and n==maximum),
             "Request budget, prompt, stop or delivery changed")
        if task in ("warm","reset"):
            need(tokens==[19,151645] and row["text"]=="4","Arithmetic answer")
        sent = views = bonuses = 0
        proposals,kept,verdicts = [],[],[]
        while sent<n:
            pp = int(sent==0)
            # A window reserves a slot for a possible bonus. It can shrink
            # against the requested budget but cannot anticipate EOG.
            width = 0 if pp else min(CAPS[run["arm"]],maximum-sent-1)
            if width and run["arm"]=="adaptive":
                hits,seen,width = adaptive_width(verdicts,width)
                expected.append(f"{ADAPT}{hits} {seen} {width}")
            pos = len(ids)-1+sent
            if not timed:
                rows = len(ids) if pp else width+1
                expected.append(f"llmcpu slots view 0 {rows} 0 {0 if pp else pos} {pp} {width+1} {pp*len(ids)}")
            views += 1
            if width:
                expected.append(BATCH+str(width+1))
            if not timed:
                for j in range(width+1):
                    expected.append(f"llmcpu slots scores 0 {pos+j} {pp} {WIDTH}")
            emit = 1
            if width:
                need(used<len(windows),"Missing verdict")
                size,hit,_,_,early = windows[used]
                need(size==width,"Changed verification width")
                proposals.append(windows[used])
                used += 1
                emit = min(hit+1,n-sent)
                terminal = sent+emit==n and tokens[-1] in EOG
                if hit+1>emit:
                    need(terminal and emit==hit==width,"Missing token outside a terminal bonus")
                    bonuses += 1
                if early:
                    need(terminal and emit==hit+1<width,"Wrong early stop")
                    expected.append(f"{EARLY}{emit} {width}")
                expected.extend([f"llmcpu simple reused {min(width,hit+1)} {int(width==hit)}","verdict"])
                verdicts.append([width,hit,emit,early])
            expected.extend(f"llmcpu delivered {t}" for t in tokens[sent:sent+emit])
            if not timed:
                kept.extend(scores[at:at+emit])
                at += width+1
            sent += emit
        offered,accepted = (sum(v[k] for v in proposals) for k in (0,1))
        need((row["draft_n"],row["draft_n_accepted"])==(offered,accepted) and
             n==views+accepted-bonuses,"Draft counts or target calls")
        calculated = dict(views=views,offered=offered,accepted=accepted,
                          decisions=verdicts,bonuses=bonuses,score_rows=0 if timed else views+offered,
                          discarded=0 if timed else offered-accepted+bonuses,
                          matched_eog=sum(v[4] for v in proposals),four=sum(v[0]==3 for v in proposals),
                          draft_us=sum(v[2] for v in proposals),verify_us=sum(v[3] for v in proposals))
        r.same(stats,calculated,"Mismatch in target work or proposal cost")
        decisions[task] = verdicts
        if not timed:
            need(len(kept)==n,"Committed score ledger")
            committed[task] = kept
    need(used==len(windows) and at==len(scores) and expected==actual,"Trace events missing or reordered")
    need(decisions["warm"]==decisions["reset"] and committed.get("warm")==committed.get("reset"),
         "Stale score or proposal on repeat")
    return decisions,committed


def independent(doc):
    timed = doc["phase"]=="time"
    wide = doc["phase"]!="avx2"
    order = ORDER if timed else ("ABCD",)
    runs,summary = doc["launches"],doc["summary"]
    need(len(runs)==len(summary["launches"])==4*len(order),"Wrong launch count")
    prompts = sum(len(row["ids"]) for row in runs[0]["rows"])
    n = sum(len(row["tokens"]) for row in runs[0]["rows"])
    need(tuple(summary[k] for k in ("requests","prompts","outputs","evaluated","fp32"))==
         (6,prompts,n,n-4,0 if timed else n*WIDTH),"Unexpected work")
    answers = scores = None
    decisions = {}
    end = 0
    for i,(run,stats) in enumerate(zip(runs,summary["launches"],strict=True)):
        j,place = divmod(i,4)
        arm = ARMS["ABCD".index(order[j][place])]
        cap = CAPS[arm]
        need(run["cap"]==cap and all((item["round"],item["place"],item["arm"])==(j+int(timed),place,arm)
             for item in (run,stats)),"Arm or launch order")
        opts = run["controls"]
        need((opts.get("LLMCPU_AVX512"),opts.get("LLMCPU_VNNI"))==((None,None) if wide else ("0","0"))
             and opts.get("LLMCPU_Q4_GEMV4")=="1" and opts.get("LLMCPU_Q4_TWO")==("split" if cap else None)
             and opts.get("LLMCPU_Q4_FOUR")==("1" if cap==3 else None)
             and opts.get("LLMCPU_SIMPLE_ADAPT")==("1" if arm=="adaptive" else None)
             and opts.get("LLMCPU_SIMPLE_PAIR") is None,"CPU controls")
        # The server always runs a two-position rollback probe at startup.
        two = bool(cap)
        for prefix,event,enabled in (("llmcpu Q4_K two ","llmcpu Q4_K two split AVX-512 VNNI",wide and two),
                                     ("llmcpu Q4_K dense x4 ","llmcpu Q4_K dense x4 AVX-512 VNNI",wide),
                                     ("llmcpu Q4_K four ","llmcpu Q4_K four split AVX-512 VNNI",wide and cap==3)):
            need([s for s in run["kernels"] if s.startswith(prefix)]==([event] if enabled else []),
                 "Unexpected CPU marker")
        shift = j%4
        sequence = ("warm",*TASKS[shift:],*TASKS[:shift],"reset")
        need(tuple(x["name"] for x in run["rows"])==sequence,"Invalid task rotation")
        actual = {}
        for row in run["rows"]:
            actual[row["name"]] = [row[k] for k in ("prompt","ids","tokens","text","stop")]
            if timed:
                need(row["clock"]["start_ns"]>end,"Overlapping clocks")
                end = row["clock"]["end_ns"]
            else:
                need(row["clock"] is None,"Unexpected diagnostic clock")
        need(actual["warm"]==actual["reset"],"Stale response")
        verdicts,hashes = decision_rows(run,stats["counts"],timed)
        if i==0:
            answers,scores = actual,hashes
        need(actual==answers and hashes==scores,"Answer or committed scores changed")
        if cap:
            need(decisions.setdefault(arm,verdicts)==verdicts,"Different verdicts across rounds")
            if arm=="adaptive":
                widths = {v[0] for task in TASKS for v in verdicts[task]}
                need(widths=={1,3},"Both adaptive widths must run on measured chats")
            if arm=="quad":
                need(all(c["four"]>0 for c in stats["counts"][1:-1]),"Missing four-input checks")
        measurements = durations(run["rows"],stats["counts"]) if timed else None
        r.same(stats["metrics"],measurements,"Request times differ")
    return dict(answers=digest(r.encode(answers)),decisions=digest(r.encode(decisions)),
                scores=None if timed else digest(r.encode(scores)),
                replies=None if timed else {t:dict(text=answers[t][3],tokens=len(answers[t][2]),stop=answers[t][4])
                                             for t in TASKS})


def yield_counts(runs):
    """Group full three-proposal passes by the number of tokens actually delivered."""
    counts_by_arm = {k:{} for k in ("quad","adaptive")}
    for run in runs:
        if run["arm"] not in counts_by_arm:
            continue
        result = counts_by_arm[run["arm"]]
        shift = (run["round"]-1)%4
        for task,counts in zip((*TASKS[shift:],*TASKS[:shift]),run["counts"][1:-1],strict=True):
            sizes = [n for width,_,n,_ in counts["decisions"] if width==3]
            bins = [sizes.count(k) for k in range(1,5)]
            need(sum(bins)==len(sizes)==counts["four"] and result.setdefault(task,bins)==bins,
                 "Inconsistent delivery count")
    for result in counts_by_arm.values():
        result["total"] = [sum(row) for row in zip(*(result[t] for t in TASKS),strict=True)]
    return counts_by_arm


def comparisons(doc):
    runs = doc["summary"]["launches"]
    need(len(runs)==32,"Expected 32 launches")
    rounds = []
    for i,word in enumerate(ORDER):
        group = runs[i*4:i*4+4]
        need("".join(LETTERS[x["arm"]] for x in group)==word,"Changed timing order")
        rounds.append({x["arm"]:windows(x) for x in group})
    tasks = {}
    for task in ("total",*TASKS):
        metrics = {}
        for field in METRICS:
            samples = [{arm:work[task][field] for arm,work in group.items()} for group in rounds]
            metrics[field] = dict(medians={a:median(x[a] for x in samples) for a in ARMS},
                                  comparisons={a+"/"+b:paired(samples,a,b) for a,b in PAIRS})
        tasks[task] = dict(metrics=metrics,
                           progress={arm:progress([group[arm][task] for group in rounds]) for arm in ARMS})
    gates = {}
    for a,b in PAIRS:
        key = a+"/"+b
        body,wall = (tasks["total"]["metrics"][k]["comparisons"][key] for k in ("decode_ns","wall_ns"))
        task_values = [tasks[t]["metrics"]["decode_ns"]["comparisons"][key]["paired"] for t in TASKS]
        gates[key] = screen(body,wall,task_values)
    result = dict(order=ORDER,tasks=tasks,screen=gates,deliveries=yield_counts(runs),
                  qualifies=all(gates[a+"/adaptive"]["passed"] for a in ARMS[:-1]))
    return json.loads(json.dumps(result,allow_nan=False,default=float))


def timing_lines(stats):
    tasks = stats["tasks"]
    total = tasks["total"]
    direct = total["progress"]["direct"]
    lines = ["## Eight AVX-512 VNNI rounds","",
             "[Original timings](raw/adapt281-time.json.gz) · [Log](raw/adapt281-time.log.gz)","",
             f"Each setting delivered {direct['outputs']} tokens over the four measured chats per round. "
             f"Generation covers {direct['continuations']} tokens after the first predictions. "
             "Complete time includes prompt processing through stream closure. These clocks exclude server "
             "startup, tokenization, warm-up and reset. Each column uses medians of within-round sums.","",
             "| Setting | First tokens, ms | First to last, ms | Complete, ms | Generation tokens/s |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm in ARMS:
        t = [total["metrics"][k]["medians"][arm]/1e6 for k in METRICS]
        rate = 1000/total["progress"][arm]["decode_ms_per_token"]
        lines.append(f"| {LETTERS[arm]} | {t[0]:,.2f} | {t[1]:,.2f} | {t[2]:,.2f} | {rate:.2f} |")
    lines.extend(["","### Paired comparisons","",
                  "Ratios divide the left time by the right time in each round before taking the median. "
                  "Above one favors the right setting. Wins, order splits, the ratio of summed times and "
                  "the lowest individual chat ratio all refer to generation.","",
                  "| Pair | First token | Complete | Generation | Wins | Left first | Right first | "
                  "Overall | Lowest chat |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])

    def compare(task,metric,a,b):
        return tasks[task]["metrics"][metric]["comparisons"][a+"/"+b]

    for a,b in PAIRS:
        first,body,wall = [compare("total",metric,a,b) for metric in METRICS]
        floor = min(compare(t,"decode_ns",a,b)["paired"] for t in TASKS)
        lines.append(f"| {LETTERS[a]}/{LETTERS[b]} | {first['paired']:.4f}× | {wall['paired']:.4f}× | "
                     f"{body['paired']:.4f}× | {body['wins']}/8 | {body['left_first']:.4f}× | "
                     f"{body['right_first']:.4f}× | {body['overall']:.4f}× | {floor:.4f}× |")
    criteria = dict(body="Median generation > 1.03×",wins="At least six wins",
                    left_first="Median > 1× when D runs later",right_first="Median > 1× when D runs earlier",
                    overall="Ratio of sums > 1.01×",task_floor="Every chat ≥ 0.95×",
                    complete="Complete request ≥ 1×")
    lines.extend(["","### Decision for adaptive proposals","",
                  "D must pass every condition against each alternative. All checks use unrounded ratios. "
                  "The first six conditions refer to the time between first and last tokens.","",
                  "| Condition | A/D | B/D | C/D |","| --- | --- | --- | --- |"])
    for key,name in criteria.items():
        outcomes = ["Pass" if stats["screen"][a+"/adaptive"]["checks"][key] else "Miss" for a in ARMS[:-1]]
        lines.append(f"| {name} | "+" | ".join(outcomes)+" |")
    lines.extend(["","### Individual chats","",
                  "Each time is the median of eight launches. Generation rates omit the first token. "
                  "A matched end token counts as delivered. Ratios compare the same request within a round.","",
                  "| Chat | Tokens | Setting | First token, ms | Generation, ms | Complete, ms | Generation tokens/s |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: |"])
    for task in TASKS:
        for arm in ARMS:
            p = tasks[task]["progress"][arm]
            t = [tasks[task]["metrics"][k]["medians"][arm]/1e6 for k in METRICS]
            lines.append(f"| {task} | {p['outputs']} | {LETTERS[arm]} | {t[0]:,.2f} | {t[1]:,.2f} | "
                         f"{t[2]:,.2f} | {1000/p['decode_ms_per_token']:.2f} |")
    lines.extend(["","| Chat | Pair | First token | Generation | Generation wins | Complete |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for task in TASKS:
        for a,b in PAIRS:
            first,body,wall = [compare(task,k,a,b) for k in METRICS]
            lines.append(f"| {task} | {LETTERS[a]}/{LETTERS[b]} | {first['paired']:.4f}× | "
                         f"{body['paired']:.4f}× | {body['wins']}/8 | {wall['paired']:.4f}× |")
    lines.extend(["","### Cost per confirmed token","",
                  "Each window checks one to three guesses. The width columns count passes by guesses "
                  "offered. A matched end token can stop a pass early or leave the target’s bonus unused. "
                  "Window cost adds the proposal and verification timers before dividing by tokens delivered "
                  "in those passes. The initial prediction and any final direct step are outside this cost.","",
                  "| Chat | Arm | Accepted / offered | 1 guess | 2 guesses | 3 guesses | "
                  "Tokens/window | Draft ms/window | Verify ms/window | Window ms/token |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for task in (*TASKS,"total"):
        for arm in ARMS[1:]:
            p = tasks[task]["progress"][arm]
            lines.append(f"| {task} | {LETTERS[arm]} | {p['accepted']} / {p['offered']} | "
                         f"{p['w1']} | {p['w2']} | {p['w3']} | {p['tokens_per_window']:.3f} | "
                         f"{p['draft_ms_per_window']:.3f} | {p['verify_ms_per_window']:.3f} | "
                         f"{p['window_ms_per_token']:.3f} |")
    lines.extend(["","### Tokens delivered by a three-guess pass","",
                  "Each row counts only the passes that checked three guesses at once. "
                  "One delivery can follow a first-guess miss or an early stop. Four deliveries "
                  "require three matched guesses and a bonus. Fewer three-guess passes can "
                  "mean that D spent less time on guesses the target would reject.","",
                  "| Chat | Setting | 1 token | 2 tokens | 3 tokens | 4 tokens |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for task in (*TASKS,"total"):
        for arm,bins in stats["deliveries"].items():
            counts = bins[task]
            need(sum(counts)==tasks[task]["progress"][arm]["w3"],"Missing three-guess outcomes")
            lines.append(f"| {task} | {LETTERS[arm]} | "+" | ".join(map(str,counts))+" |")
    return lines


def structure(key,text):
    """Describe a few observable properties. Never run generated code."""
    if key=="advice":
        endings = len(re.findall(r"[.!?]+(?=\s|$)",text))
        return f"{len(text.split())} words, {endings} punctuation endings"
    if key=="python":
        try:
            body = ast.parse(text).body
        except (SyntaxError,ValueError,RecursionError):
            return "The complete reply did not parse as Python"
        if len(body)!=1 or not isinstance(body[0],ast.FunctionDef) or body[0].name!="clamp":
            return "Parsed, without a single top-level clamp function"
        args = body[0].args
        params = [p.arg for p in args.posonlyargs+args.args]
        names = {t.func.id for t in ast.walk(body[0]) if isinstance(t,ast.Call) and isinstance(t.func,ast.Name)}
        matched = (params==["value","low","high"] and not (args.kwonlyargs or args.vararg or args.kwarg)
                   and {"min","max"}<=names)
        return "Parsed clamp with requested arguments and calls to min and max" if matched else "Parsed clamp with different arguments or calls"
    if key=="records":
        expected = dict(WEST=71,EAST=68,NORTH=72,SOUTH=70,LOBBY=64,ROOF=43,TOWER=51,BRIDGE=60)
        def fields(pairs):
            if len(dict(pairs))!=len(pairs):
                raise ValueError("Duplicate key")
            return dict(pairs)
        try:
            match = json.loads(text,object_pairs_hook=fields,parse_float=Decimal)==expected
        except (ValueError,ArithmeticError,RecursionError):
            match = False
        return "Exact JSON readings" if match else "Missing or different JSON readings"
    need(key=="translation","Unexpected task")
    numbers = re.findall(r"\d+(?::\d+)?",text)
    return ("Both times and platform retained" if sorted(numbers)==["08:30","08:45","6"]
            else "Missing, repeated or extra numeric groups")


def replies(lines,items):
    lines.extend(["","| Chat | Output IDs | Stop | Observation |","| --- | ---: | --- | --- |"])
    for task in TASKS:
        row = items[task]
        lines.append(f"| {task} | {row['tokens']} | {row['stop']} | {structure(task,row['text'])} |")
    for task in TASKS:
        lines.extend(["","**"+task.capitalize()+"**","","<pre>"+escape(items[task]["text"])+"</pre>"])


def report(records):
    lines = ["# Choosing the Qwen3 draft length during each answer","",
             "[Method](README.md) · [Statistics](captures.json) · [Server](build.json) · "
             "[Native checks](native.log) · [Previous fixed limits](../summary.md)","",
             "Qwen3 4B generates directly in A. The 0.6B model proposes up to one token in B, "
             "up to three in C and either one or three in D. D starts each answer with one guess "
             "and estimates the next length from the last 16 observed results. C and D both "
             "enable the four-input AVX-512 kernel. All four settings use the same model files "
             "for the target and allow natural stops.",""]
    if "time" in records:
        stats = records["time"]["timings"]
        verdict = "met" if stats["qualifies"] else "missed"
        gen,wall = (stats["tasks"]["total"]["metrics"][k]["comparisons"] for k in ("decode_ns","wall_ns"))
        lines.extend([f"**D {verdict} the decision rule.** Ratios above one favor D. "
                      "Across the four new chats, the following paired ratios compare each "
                      "baseline with D. Completion includes prompt processing.","",
                      "| Baseline | Generation | D wins | Complete | D wins |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for control in ARMS[:-1]:
            k = control+"/adaptive"
            lines.append(f"| {LETTERS[control]} | {gen[k]['paired']:.4f}× | {gen[k]['wins']}/8 | "
                         f"{wall[k]['paired']:.4f}× | {wall[k]['wins']}/8 |")
        lines.append("")
    lines.extend(["## Target verification","",
                  "Within each CPU path, all settings matched direct generation on the prompts, "
                  "delivered token IDs, text, stop reasons and every committed vocabulary digest. "
                  "The replay also checked every adaptive decision against earlier verdicts in that "
                  "request. Counts below include both arithmetic controls. The columns for one, two "
                  "and three guesses count actual verification passes. Near the output limit C can "
                  "check two guesses. Unused rows include rejected branches and unused bonuses.","",
                  "| CPU | Log | Setting | Tokens | Target calls | Accepted / offered | 1 guess | "
                  "2 guesses | 3 guesses | Early stops | Unused bonuses | Unused rows | FP32 scores |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    checks = [k for k in LABELS if k in records]
    for key in checks:
        s = records[key]["summary"]
        for run in s["launches"]:
            views,hits,n,early,bonus,waste = [sum(c[v] for c in run["counts"])
                for v in ("views","accepted","offered","matched_eog","bonuses","discarded")]
            frac = f"{hits} / {n}" if n else "—"
            sizes = [d[0] for c in run["counts"] for d in c["decisions"]]
            lines.append(f"| [{LABELS[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{LETTERS[run['arm']]} | {s['outputs']} | {views} | {frac} | "
                         f"{sizes.count(1)} | {sizes.count(2)} | {sizes.count(3)} | "
                         f"{early} | {bonus} | {waste} | {s['fp32']:,} |")
    if len(checks)==2:
        a,b = (records[k]["evidence"] for k in checks)
        answers,scores,decisions = ("matched" if a[k]==b[k] else "differed"
                                    for k in ("answers","scores","decisions"))
        lines.extend(["",f"Across CPU modes, answers {answers}, score digests {scores} and proposal "
                      f"decisions {decisions}. Only within-mode equality was required."])
    if "time" in records:
        lines.extend(["",*timing_lines(stats)])
    lines.extend(["","## Responses and format checks","",
                  "The observations describe direct answers and play no part in the speed decision. "
                  "Words are whitespace-separated. Endings count runs of periods, question marks "
                  "and exclamation marks before whitespace or the end of the response. We parse "
                  "the entire Python reply without running it, compare the JSON object with all "
                  "eight readings and reject duplicate keys. For the translation we compare the "
                  "three numeric groups in any order. These checks cannot establish factual "
                  "accuracy, function behavior or translation quality. A limit stop can truncate a reply."])
    if len(checks)==2 and a["replies"]==b["replies"]:
        lines.extend(["","Both CPU paths returned the same responses."])
        replies(lines,a["replies"])
    else:
        for k in checks:
            lines.extend(["","### "+LABELS[k]])
            replies(lines,records[k]["evidence"]["replies"])
    return ("\n".join(lines)+"\n").encode()


# Reuse the exact raw-JSON and transcript replay. Bind the current
# controller and compare timed answers and adaptive decisions to the
# automatic diagnostic before accepting timing samples.
prior.r = r
prior.name = archive.name = name
prior.independent,prior.comparisons = independent,comparisons
replay = prior.replay
archive.manifest,archive.report = manifest,report


def main(argv=None,folder=HERE):
    prior.main(argv,folder)


if __name__=="__main__":
    main()
