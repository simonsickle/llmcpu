"""Replay Qwen3 checks and measure one or three guesses per target pass."""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
if not (HERE/"draft.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import draft as r
from draft import digest,need

SEALED = Path("results/desktop/avx512/q4-decode/four-inputs/serve")
ROOT = next(p for p in HERE.parents if (p/SEALED/"SHA256SUMS").is_file())
PRIOR = ROOT/SEALED
CHATS = ROOT/"results/desktop/draft-model/two/paired/chat"
SEALED_SUMS = "0b95ac2601492859fde1fadf500173fde09a5b8e8db687ec6392373849915801"
CHAT_SUMS = "85cfe41bb4962acf1d9e7d96bf3e4b8cab9277893712e86092237489b7226bad"
BASE = "003be38295959b81ff3d75b563e26d190c6a0f41083093b98f20ef5ed75fe23c"
SOURCE = "3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"
TASKS = ("advice","python","records","translation")
CAPS = dict(direct=0,one=1,three=3,quad=3)
ARMS = tuple(CAPS)
LETTERS = dict(zip(ARMS,"ABCD",strict=True))
PAIRS = tuple(combinations(ARMS,2))
ORDER = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
EARLY = "llmcpu simple matched EOG "
BATCH = "llmcpu verified batch "
WIDTH = 151936
EOG = (151643,151645)
need(digest(r.encode(r.QUESTIONS))=="4854b23e50e8e83c1ff4c89cd077028db8263ada6d7543adf7fd56a7a11468a4",
     "Different chat prompts")
LABELS = {"check":"AVX-512 VNNI","avx2":"AVX2"}

# Reuse the original one-token archive writer. It replays earlier phases
# before every append and requires both diagnostic hashes for timing.
prior = ModuleType("one_proposal")
prior.__file__ = str(CHATS.parent.parent/"collect.py")
body = Path(prior.__file__).read_bytes()
need(digest(body)=="1fe2a75ded475acf9065ab104dd2baa3529e28d8116f4bc5836bc497a9c8a550",
     "Changed one-proposal collector")
exec(compile(body,prior.__file__,"exec"),prior.__dict__)
archive,CASES,METRICS,paired = prior.archive,prior.CASES,prior.METRICS,prior.paired
archive.HERE,archive.__doc__ = HERE,__doc__
archive.TOOLS += ("history.py","test_history.py","startup.py","startup.log")


def manifest(meta,_link,source=None,history=False):
    need(digest((HERE/"startup.log").read_bytes())=="9d0ca59dd62ebf1505a492457183e541eaae3bd3178db5f1174731fff9c55b83",
         "Changed startup dispatch control")
    def locked(folder,expected):
        sums = (folder/"SHA256SUMS").read_bytes()
        need(digest(sums)==expected,"Changed archive "+folder.name)
        files = r.table(sums)
        def read(name):
            data = (folder/name).read_bytes()
            need(digest(data)==files[name],"Changed archived evidence "+name)
            return data
        return files,read

    sealed,read = locked(PRIOR,SEALED_SUMS)
    chats,chat = locked(CHATS,CHAT_SUMS)
    need(meta["base.txt"]==read("base.txt")==(BASE+"\n").encode() and
         meta["source.sha256"]==read("source.sha256") and
         meta["conversion.json"]==chat("conversion.json"),"Changed base, sources or draft conversion")
    files = r.table(meta["source.sha256"])
    info = json.loads(read("build.json"))
    need(len(files)==360 and digest(meta["source.sha256"])==SOURCE==info["source"],
         "Different product or build")
    expected = files|{r.BINARY:info["server"]}
    need(r.table(read("launch.sha256"))==expected|{"driver/four.py":digest(read("four.py"))},
         "Different native server")
    pins = meta["launch.sha256"]
    r.identity(pins)
    tools = {"driver/"+k:digest(Path(r.__file__).with_name(k).read_bytes())
             for k in ("draft.py","trace.py","history.py")}
    need(r.table(pins)==expected|tools,"Changed chat controllers or server")
    model = r.config(pins,"check")["draft"]
    converted = json.loads(meta["conversion.json"])
    need((model["sha256"],model["bytes"])==(converted["draft_sha256"],converted["draft_bytes"]),
         "Different draft weights")
    if source:
        r.snapshot(source.resolve(strict=True),pins)
    if history:
        # Each parent owns its historical release, checks and Git replay.
        for path,index,verify in ((PRIOR,sealed,read),(CHATS,chats,chat)):
            for k in index:
                verify(k)
            sp.run([sys.executable,"-BS",path/"collect.py","--complete","--history"],
                   cwd=ROOT,stdout=sp.PIPE,check=True)
    return dict(base=BASE,source=SOURCE,server=info["server"],manifest=digest(pins),drivers=tools,
                sealed=SEALED_SUMS,build=sealed["build.json"],native=digest(read("native.log")),
                chats=CHAT_SUMS,conversion=chats["conversion.json"])


def name(key,ext):
    return f"width271-{key}.{ext}"


def decision_rows(run,counts,timed):
    """Reconstruct the complete event sequence from first principles.

    Only the model's verdict, timers and score digests are opaque. Derive
    every event position, the overlap of consecutive windows after a miss,
    and which score rows correspond to tokens delivered to the client.
    """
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


def durations(rows,counts):
    """Recompute measured intervals from stream timestamps, retaining natural end tokens."""
    times = {}
    for row,c in zip(rows[1:-1],counts[1:-1],strict=True):
        clock = row["clock"]
        start,arrivals,end = (clock[k] for k in ("start_ns","arrivals_ns","end_ns"))
        n = len(row["tokens"])
        need(all(type(t) is int for t in (start,*arrivals,end)) and len(arrivals)==n and
             arrivals==sorted(arrivals) and 0<start<arrivals[0]<arrivals[-1]<end,"Delivery times")
        times[row["name"]] = dict(wall_ns=end-start,ttft_ns=arrivals[0]-start,
            decode_ns=arrivals[-1]-arrivals[0],outputs=n,continuations=n-1,
            **{k:c[k] for k in ("views","accepted","offered","matched_eog","four","bonuses","draft_us","verify_us")})
    need(set(times)==set(TASKS),"Missing measured task")
    times["total"] = {k:sum(times[t][k] for t in TASKS) for k in times[TASKS[0]]}
    return times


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
             and opts.get("LLMCPU_Q4_FOUR")==("1" if arm=="quad" else None)
             and opts.get("LLMCPU_SIMPLE_PAIR") is None,"CPU controls")
        # The server always runs a two-position rollback probe at startup.
        two = bool(cap)
        for prefix,event,enabled in (("llmcpu Q4_K two ","llmcpu Q4_K two split AVX-512 VNNI",wide and two),
                                     ("llmcpu Q4_K dense x4 ","llmcpu Q4_K dense x4 AVX-512 VNNI",wide),
                                     ("llmcpu Q4_K four ","llmcpu Q4_K four split AVX-512 VNNI",wide and arm=="quad")):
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
            key = str(cap)
            need(decisions.setdefault(key,verdicts)==verdicts,"Draft decisions differ at the same cap")
            if cap==3:
                need(all(c["four"]>0 for c in stats["counts"][1:-1]),"Missing full-width checks")
        measurements = durations(run["rows"],stats["counts"]) if timed else None
        r.same(stats["metrics"],measurements,"Request times differ")
    return dict(answers=digest(r.encode(answers)),decisions=digest(r.encode(decisions)),
                scores=None if timed else digest(r.encode(scores)),
                history=None if timed else r.history.compare(doc))


def screen(body,whole,tasks):
    """Apply the same decision rule to all pairings using exact time ratios."""
    need(len(tasks)==4,"Expected four workload medians")
    checks=dict(body=body["paired"]>Fraction(103,100),wins=body["wins"]>=6,
                left_first=body["left_first"]>1,right_first=body["right_first"]>1,
                overall=body["overall"]>Fraction(101,100),task_floor=min(tasks)>=Fraction(95,100),
                complete=whole["paired"]>=1)
    return dict(checks=checks,passed=all(checks.values()))


def windows(run):
    """Recover the number of windows of each actual width, including budget tails."""
    result = {}
    metrics = run["metrics"]
    shift = (run["round"]-1)%4
    for t,c in zip((*TASKS[shift:],*TASKS[:shift]),run["counts"][1:-1],strict=True):
        widths = [x[0] for x in c["decisions"]]
        result[t] = dict(w1=widths.count(1),w2=widths.count(2),w3=widths.count(3))
    result["total"] = {k:sum(row[k] for row in result.values()) for k in ("w1","w2","w3")}
    return {key:values|metrics[key] for key,values in result.items()}


def progress(rounds):
    """A draft window can deliver guesses plus a bonus, or stop early."""
    def work(row):
        return tuple(row[k] for k in ("outputs","continuations","offered","accepted","views",
                                     "bonuses","matched_eog","w1","w2","w3"))

    n,later,offered,accepted,views,bonuses,early,w1,w2,w3 = work(rounds[0])
    checks = w1+w2+w3
    delivered = checks+accepted-bonuses
    need(all(work(row)==work(rounds[0]) and row["four"]==w3 for row in rounds) and
         min(w1,w2,w3,early)>=0 and offered==w1+2*w2+3*w3 and
         0<=bonuses<=accepted<=offered and early+bonuses<=n-later and
         views==n-accepted+bonuses and 0<=delivered<=later<n,"Unequal or impossible work")

    def per(key,count):
        return median(row[key] for row in rounds)/count

    info = dict(outputs=n,continuations=later,target_calls=views,offered=offered,accepted=accepted,
                checks=checks,w1=w1,w2=w2,w3=w3,matched_eog=early,bonuses=bonuses,
                decode_ms_per_token=per("decode_ns",later)/1e6,wall_ms_per_token=per("wall_ns",n)/1e6)
    if offered:
        need(later-delivered<=n-later,"Too many final direct steps")
        info.update(confirmed=delivered,singletons=later-delivered,acceptance=accepted/offered,
                    tokens_per_window=delivered/checks,draft_ms_per_window=per("draft_us",checks)/1000,
                    verify_ms_per_window=per("verify_us",checks)/1000,
                    window_ms_per_token=median(row["draft_us"]+row["verify_us"] for row in rounds)/delivered/1000)
    return info


def yield_counts(runs):
    """Group full three-proposal passes by the number of tokens actually delivered."""
    result = {}
    for run in runs:
        if run["arm"] not in ("three","quad"):
            continue
        shift = (run["round"]-1)%4
        for task,counts in zip((*TASKS[shift:],*TASKS[:shift]),run["counts"][1:-1],strict=True):
            sizes = [n for width,_,n,_ in counts["decisions"] if width==3]
            bins = [sizes.count(k) for k in range(1,5)]
            need(0<sum(bins)==len(sizes)==counts["four"] and result.setdefault(task,bins)==bins,
                 "Inconsistent delivery count")
    result["total"] = [sum(row) for row in zip(*(result[t] for t in TASKS),strict=True)]
    return result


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
                  qualifies=all(gates[a+"/quad"]["passed"] for a in ARMS[:-1]))
    return json.loads(json.dumps(result,allow_nan=False,default=float))


def timing_lines(stats):
    tasks = stats["tasks"]
    total = tasks["total"]
    direct = total["progress"]["direct"]
    lines = ["## Eight AVX-512 VNNI rounds","",
             "[Original timings](raw/width271-time.json.gz) · [Log](raw/width271-time.log.gz)","",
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
    lines.extend(["","### Decision for three proposals with the four-input kernel","",
                  "D must pass every condition against each alternative. All checks use unrounded ratios. "
                  "The first six conditions refer to the time between first and last tokens.","",
                  "| Condition | A/D | B/D | C/D |","| --- | --- | --- | --- |"])
    for key,name in criteria.items():
        outcomes = ["Pass" if stats["screen"][a+"/quad"]["checks"][key] else "Miss" for a in ARMS[:-1]]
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
    lines.extend(["","### How often did three guesses help?","",
                  "The counts below cover full three-guess windows in one round. C and D delivered the "
                  "same tokens on every pass. One delivery can follow a first-guess miss or an early stop. "
                  "Four deliveries require three accepted guesses and a bonus. A larger yield alone "
                  "does not guarantee a faster answer.","",
                  "| Chat | 1 token | 2 tokens | 3 tokens | 4 tokens |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for task in (*TASKS,"total"):
        lines.append(f"| {task} | "+" | ".join(map(str,stats["deliveries"][task]))+" |")
    return lines


def report(records):
    lines = ["# Checking one or three Qwen3 proposals at a time","",
             "[Method and rule](README.md) · [Measurements](captures.json) · "
             "[Server](../../../avx512/q4-decode/four-inputs/serve/build.json) · "
             "[Earlier chats](../paired/chat/summary.md)","",
             "A generates directly with Qwen3 4B. B lets Qwen3 0.6B propose one token. "
             "C raises the limit to three proposals. D also enables the four-input AVX-512 kernel. "
             "B, C and D all request the two-input kernel for single proposals. All settings allow "
             "natural stops and request four-row decoding.",""]
    if "time" in records:
        stats = records["time"]["timings"]
        verdict = "met" if stats["qualifies"] else "missed"
        gen,wall = (stats["tasks"]["total"]["metrics"][k]["comparisons"] for k in ("decode_ns","wall_ns"))
        lines.extend([f"**D {verdict} the decision rule.** Ratios above one favor D. "
                      f"Relative to one proposal, the median paired ratio was {gen['one/quad']['paired']:.4f}× "
                      f"for generation and {wall['one/quad']['paired']:.4f}× for completion. "
                      f"At the same three-proposal limit, the four-input kernel alone yielded "
                      f"{gen['three/quad']['paired']:.4f}× for generation. Relative to direct decoding, "
                      f"D achieved {gen['direct/quad']['paired']:.4f}× for generation and "
                      f"{wall['direct/quad']['paired']:.4f}× for completion.",""])
    lines.extend(["## Target verification","",
                  "Each setting matched direct generation on prompt IDs, output IDs, text, stop reasons "
                  "and committed score digests within each CPU path. C and D matched each proposal decision. "
                  "A and B reproduced the corresponding earlier chats, including the vocabulary scores. "
                  "The table includes the arithmetic warm-up and repeat. Four-input checks count target "
                  "passes with three guesses, even on AVX2. Only D on AVX-512 requests the specialized "
                  "kernel for these checks. Early stops count matching end "
                  "tokens before the final proposal. Unused bonuses count those suppressed after a final "
                  "end-token match. Unused rows also include discarded branches.","",
                  "| CPU | Log | Arm | Tokens | Target calls | Accepted / offered | Four-input checks | "
                  "Early stops | Unused bonuses | Unused rows | FP32 scores |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    checks = [k for k in LABELS if k in records]
    for key in checks:
        s = records[key]["summary"]
        for run in s["launches"]:
            views,hits,n,four,early,bonus,waste = [sum(c[v] for c in run["counts"])
                for v in ("views","accepted","offered","four","matched_eog","bonuses","discarded")]
            frac = f"{hits} / {n}" if n else "—"
            lines.append(f"| [{LABELS[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{LETTERS[run['arm']]} | {s['outputs']} | {views} | {frac} | {four} | {early} | "
                         f"{bonus} | {waste} | {s['fp32']:,} |")
    if len(checks)==2:
        a,b = (records[k]["evidence"] for k in checks)
        answers,scores,decisions = ("matched" if a[k]==b[k] else "differed"
                                    for k in ("answers","scores","decisions"))
        lines.extend(["",f"Across CPU modes, answers {answers}, score digests {scores} and proposal "
                      f"decisions {decisions}. Only within-mode equality was required."])
    if "time" in records:
        lines.extend(["",*timing_lines(stats)])
    lines.extend(["","## Responses and format checks"])
    if len(checks)==2 and a["history"]["quality"]==b["history"]["quality"]:
        lines.extend(["","The two CPU paths returned the same responses.","",*r.history.quality.report(a["history"]["quality"])])
    else:
        for k in checks:
            lines.extend(["","### "+LABELS[k],"",*r.history.quality.report(records[k]["evidence"]["history"]["quality"])])
    return ("\n".join(lines)+"\n").encode()


# The pinned replay compares raw JSON and console bytes and requires timed
# answers and proposal decisions to match the automatic diagnostic.
prior.name = archive.name = name
prior.independent,prior.comparisons = independent,comparisons
replay = prior.replay
archive.manifest,archive.report = manifest,report


def main(argv=None,folder=HERE):
    args = sys.argv[1:] if argv is None else argv
    archive.main(["--link" if a=="--base" else a for a in args],folder)


if __name__=="__main__":
    main()
