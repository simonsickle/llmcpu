"""Replay naturally stopping Qwen3 chats against the original paired-draft server."""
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
import quality
from draft import digest,need

SEALED = Path("results/desktop/draft-model/two/paired")
ROOT = next(p for p in HERE.parents if (p/SEALED/"SHA256SUMS").is_file())
PRIOR = ROOT/SEALED
SEALED_SUMS = "a6ad7119fc48d32af77ebf6543767f1b9e9d96567fae115734ff5a028188c19a"
BASE = "003be38295959b81ff3d75b563e26d190c6a0f41083093b98f20ef5ed75fe23c"
SOURCE = "fd77c7dccb9566c55faeac4214e45723a7c40c31dc3d672995f9c715df7f7eaf"
TASKS = ("advice","python","records","translation")
ARMS = ("x4","eager","paired")
LETTERS = dict(zip(ARMS,"ABC",strict=True))
PAIRS = tuple(combinations(ARMS,2))
ORDER = ("ABC","BCA","CAB","CBA","ACB","BAC")*2
PAIR = "llmcpu simple paired"
BATCH = "llmcpu verified batch 2"
WIDTH = 151936
EOG = (151643,151645)
need(digest(r.encode(r.QUESTIONS))=="4854b23e50e8e83c1ff4c89cd077028db8263ada6d7543adf7fd56a7a11468a4",
     "Different chat prompts")
LABELS = {"check":"AVX-512 VNNI","avx2":"AVX2"}

# Reuse the original one-token archive writer. It replays earlier phases
# before every append and requires both diagnostic hashes for timing.
prior = ModuleType("one_proposal")
prior.__file__ = str(PRIOR.parent/"collect.py")
body = Path(prior.__file__).read_bytes()
need(digest(body)=="1fe2a75ded475acf9065ab104dd2baa3529e28d8116f4bc5836bc497a9c8a550",
     "Changed one-proposal collector")
exec(compile(body,prior.__file__,"exec"),prior.__dict__)
archive,CASES,METRICS = prior.archive,prior.CASES,prior.METRICS
archive.HERE,archive.__doc__ = HERE,__doc__
archive.TOOLS += ("quality.py","test_quality.py")


def manifest(meta,_link,source=None,history=False):
    sums = (PRIOR/"SHA256SUMS").read_bytes()
    need(digest(sums)==SEALED_SUMS,"Different paired-draft archive")
    sealed = r.table(sums)

    def read(name):
        data = (PRIOR/name).read_bytes()
        need(digest(data)==sealed[name],"Changed paired-draft evidence "+name)
        return data

    need(meta["base.txt"]==read("base.txt")==(BASE+"\n").encode() and
         meta["source.sha256"]==read("source.sha256") and
         meta["conversion.json"]==read("conversion.json"),"Changed base, sources or draft conversion")
    files = r.table(meta["source.sha256"])
    info = json.loads(read("build.json"))
    need(len(files)==361 and digest(meta["source.sha256"])==SOURCE==info["source"],
         "Different product or build")
    old = r.table(read("launch.sha256"))
    expected = files|{r.BINARY:info["server"]}
    drivers = ("draft.py","trace.py")
    need(old==expected|{"driver/"+k:digest(read(k)) for k in drivers},"Different native server")
    pins = meta["launch.sha256"]
    r.identity(pins)
    tools = {"driver/"+k:digest(Path(r.__file__).with_name(k).read_bytes()) for k in drivers}
    need(r.table(pins)==expected|tools,"Changed chat controllers or server")
    model = r.config(pins,"check")["draft"]
    converted = json.loads(meta["conversion.json"])
    need((model["sha256"],model["bytes"])==(converted["draft_sha256"],converted["draft_bytes"]),
         "Different draft weights")
    if source:
        r.snapshot(source.resolve(strict=True),pins)
    if history:
        # The parent verifier owns its launch drivers, native checks and patch.
        for k in sealed:
            read(k)
        sp.run([sys.executable,"-BS",PRIOR/"collect.py","--complete","--history"],
               cwd=ROOT,stdout=sp.PIPE,check=True)
    return dict(base=BASE,source=SOURCE,server=info["server"],manifest=digest(pins),drivers=tools,
                sealed=SEALED_SUMS,build=sealed["build.json"],native=digest(read("native.log")),
                conversion=sealed["conversion.json"])


def name(key,ext):
    return f"follow260-{key}.{ext}"


def decision_rows(run,counts,timed):
    """Reconstruct the complete event sequence from first principles.

    Only the model's verdict, timers and score digests are opaque. Derive
    every event position, the overlap of consecutive windows after a miss,
    and which score rows correspond to tokens delivered to the client.
    """
    windows = []
    scores = []
    actual = []
    for event in run["trace"]:
        if event.startswith("llmcpu window "):
            found = re.fullmatch(r"llmcpu window 1 ([01]) 1\.000000 ([1-9]\d*) ([1-9]\d*)",event)
            need(found,"Invalid one-token verdict")
            windows.append(tuple(map(int,found.groups())))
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
        sent = views = bonuses = paired = 0
        proposals,kept = [],[]
        while sent<n:
            pp = int(sent==0)
            # The server knows the budget at launch, not the future EOG.
            # The anchor needs at least two available output positions
            # to solicit a proposal, even when only one token will arrive.
            width = int(run["arm"]!="x4" and 0<sent<maximum-1)
            if width and run["arm"]=="paired" and proposals and proposals[-1][0]:
                expected.append(PAIR)
                paired += 1
            pos = len(ids)-1+sent
            if not timed:
                rows = len(ids) if pp else width+1
                expected.append(f"llmcpu slots view 0 {rows} 0 {0 if pp else pos} {pp} {width+1} {pp*len(ids)}")
            views += 1
            if width:
                expected.append(BATCH)
            if not timed:
                for j in range(width+1):
                    expected.append(f"llmcpu slots scores 0 {pos+j} {pp} {WIDTH}")
            emit = 1
            if width:
                need(used<len(windows),"Missing verdict")
                hit = windows[used][0]
                proposals.append(windows[used])
                expected.extend([f"llmcpu simple reused 1 {hit}","verdict"])
                used += 1
                if hit and sent+1==n:
                    need(tokens[sent] in EOG,"Undelivered bonus without an end token")
                    bonuses += 1
                elif hit:
                    emit += 1
            expected.extend(f"llmcpu delivered {t}" for t in tokens[sent:sent+emit])
            if not timed:
                kept.extend(scores[at:at+emit])
                at += width+1
            sent += emit
        verdicts = [v[0] for v in proposals]
        offered,accepted = len(verdicts),sum(verdicts)
        need((row["draft_n"],row["draft_n_accepted"])==(offered,accepted) and
             n==views+accepted-bonuses,"Draft counts or target calls")
        calculated = dict(views=views,offered=offered,accepted=accepted,paired=paired,
                          decisions=verdicts,bonuses=bonuses,score_rows=0 if timed else views+offered,
                          discarded=0 if timed else offered-accepted+bonuses,
                          draft_us=sum(v[1] for v in proposals),verify_us=sum(v[2] for v in proposals))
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
            **{k:c[k] for k in ("views","accepted","offered","paired","bonuses","draft_us","verify_us")})
    need(set(times)==set(TASKS),"Missing measured task")
    times["total"] = {k:sum(times[t][k] for t in TASKS) for k in times[TASKS[0]]}
    return times


def independent(doc):
    timed = doc["phase"]=="time"
    wide = doc["phase"]!="avx2"
    order = ORDER if timed else ("ABC",)
    runs,summary = doc["launches"],doc["summary"]
    need(len(runs)==len(summary["launches"])==3*len(order),"Wrong launch count")
    prompts = sum(len(row["ids"]) for row in runs[0]["rows"])
    n = sum(len(row["tokens"]) for row in runs[0]["rows"])
    need(tuple(summary[k] for k in ("requests","prompts","outputs","evaluated","fp32"))==
         (6,prompts,n,n-4,0 if timed else n*WIDTH),"Unexpected work")
    answers = decisions = scores = None
    measured_pairs = []
    end = 0
    for i,(run,stats) in enumerate(zip(runs,summary["launches"],strict=True)):
        j,place = divmod(i,3)
        arm = ARMS["ABC".index(order[j][place])]
        cap = int(arm!="x4")
        need(run["cap"]==cap and all((item["round"],item["place"],item["arm"])==(j+int(timed),place,arm)
             for item in (run,stats)),"Arm or launch order")
        opts = run["controls"]
        need((opts.get("LLMCPU_AVX512"),opts.get("LLMCPU_VNNI"))==((None,None) if wide else ("0","0"))
             and opts.get("LLMCPU_Q4_GEMV4")=="1" and opts.get("LLMCPU_Q4_TWO")==("split" if cap else None)
             and opts.get("LLMCPU_SIMPLE_PAIR")==("1" if arm=="paired" else None),"CPU controls")
        for prefix,event,enabled in (("llmcpu Q4_K two ","llmcpu Q4_K two split AVX-512 VNNI",wide and cap),
                                     ("llmcpu Q4_K dense x4 ","llmcpu Q4_K dense x4 AVX-512 VNNI",wide),
                                     ("llmcpu simple pair","llmcpu simple pair enabled",arm=="paired")):
            need([s for s in run["kernels"] if s.startswith(prefix)]==([event] if enabled else []),
                 "Unexpected paired or CPU marker")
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
            if decisions is None:
                decisions = verdicts
            need(verdicts==decisions,"Immediate and paired proposal decisions differ")
        if arm=="paired":
            measured_pairs.append(sum(c["paired"] for c in stats["counts"][1:-1]))
        measurements = durations(run["rows"],stats["counts"]) if timed else None
        r.same(stats["metrics"],measurements,"Request times differ")
    return dict(answers=digest(r.encode(answers)),decisions=digest(r.encode(decisions)),
                scores=None if timed else digest(r.encode(scores)),measured_pairs=measured_pairs,
                quality=None if timed else quality.inspect(runs[0]["rows"]))


def paired(samples,left,right):
    """Preserve integer nanoseconds through every threshold comparison."""
    xs,ys = ([row[k] for row in samples] for k in (left,right))
    need(len(xs)==12 and all(type(x) is int and x>0 for x in (*xs,*ys)),"Invalid duration")
    ratios = [Fraction(x,y) for x,y in zip(xs,ys,strict=True)]

    def before(a,b):
        part = [v for sample,v in zip(samples,ratios,strict=True) if list(sample).index(a)<list(sample).index(b)]
        need(len(part)==6,"Unbalanced order")
        return median(part)

    return dict(ratios=ratios,paired=median(ratios),wins=sum(v>1 for v in ratios),
                left_first=before(left,right),right_first=before(right,left),overall=Fraction(sum(xs),sum(ys)))


def screen(body,whole,direct,tasks,paired_counts):
    need(len(tasks)==4 and len(paired_counts)==12,"Missing task or pairing counts")
    return dict(used=all(v>0 for v in paired_counts),body=body["paired"]>Fraction(103,100),
                wins=body["wins"]>=9,left_first=body["left_first"]>1,right_first=body["right_first"]>1,
                overall=body["overall"]>Fraction(101,100),task_floor=min(tasks)>=Fraction(97,100),
                complete=whole["paired"]>=1,direct=direct["paired"]>=Fraction(98,100))


def progress(rounds):
    """Only delivered tokens are credited. An end-token match can leave a bonus unused."""
    def work(row):
        return tuple(row[k] for k in ("outputs","continuations","offered","accepted","views","paired","bonuses"))

    n,later,offered,accepted,views,pairs,bonuses = work(rounds[0])
    delivered = offered+accepted-bonuses
    need(all(work(row)==work(rounds[0]) for row in rounds) and
         0<=bonuses<=accepted<=offered and 0<=pairs<=accepted-bonuses and
         views==n-accepted+bonuses and 0<=delivered<=later<n,"Unequal or impossible work")

    def per(key,count):
        return median(row[key] for row in rounds)/count

    info = dict(outputs=n,continuations=later,target_calls=views,offered=offered,accepted=accepted,
                paired=pairs,bonuses=bonuses,decode_ms_per_token=per("decode_ns",later)/1e6,
                wall_ms_per_token=per("wall_ns",n)/1e6)
    if offered:
        need(later-delivered<=n-later,"Too many final steps")
        info.update(confirmed=delivered,singletons=later-delivered,acceptance=accepted/offered,
                    tokens_per_window=delivered/offered,draft_ms_per_window=per("draft_us",offered)/1000,
                    verify_ms_per_window=per("verify_us",offered)/1000,
                    window_ms_per_token=median(row["draft_us"]+row["verify_us"] for row in rounds)/delivered/1000)
    return info


def comparisons(doc):
    runs = doc["summary"]["launches"]
    need(len(runs)==36,"Expected 36 launches")
    rounds = []
    for i,word in enumerate(ORDER):
        group = runs[i*3:i*3+3]
        need("".join(LETTERS[x["arm"]] for x in group)==word,"Changed timing order")
        rounds.append({x["arm"]:x["metrics"] for x in group})
    tasks = {}
    for task in ("total",*TASKS):
        metrics = {}
        for field in METRICS:
            samples = [{arm:work[task][field] for arm,work in group.items()} for group in rounds]
            metrics[field] = dict(medians={a:median(x[a] for x in samples) for a in ARMS},
                                  comparisons={a+"/"+b:paired(samples,a,b) for a,b in PAIRS})
        tasks[task] = dict(metrics=metrics,
                           progress={arm:progress([group[arm][task] for group in rounds]) for arm in ARMS})
    body,wall = (tasks["total"]["metrics"][k]["comparisons"] for k in ("decode_ns","wall_ns"))
    ratios = [tasks[t]["metrics"]["decode_ns"]["comparisons"]["eager/paired"]["paired"] for t in TASKS]
    checks = screen(body["eager/paired"],wall["eager/paired"],wall["x4/paired"],ratios,
                    [row["paired"]["total"]["paired"] for row in rounds])
    result = dict(order=ORDER,tasks=tasks,checks=checks,qualifies=all(checks.values()))
    return json.loads(json.dumps(result,allow_nan=False,default=float))


def timing_lines(stats):
    tasks = stats["tasks"]
    total = tasks["total"]
    direct = total["progress"]["x4"]
    lines = ["## Twelve AVX-512 VNNI rounds","",
             "[Original timings](raw/follow260-time.json.gz) · [Log](raw/follow260-time.log.gz)","",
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
                     f"{body['paired']:.4f}× | {body['wins']}/12 | {body['left_first']:.4f}× | "
                     f"{body['right_first']:.4f}× | {body['overall']:.4f}× | {floor:.4f}× |")
    criteria = dict(used="Pairing in every C round",body="B/C generation > 1.03×",wins="At least 9 wins",
                    left_first="B/C > 1× with B first",right_first="B/C > 1× with C first",
                    overall="Summed B/C > 1.01×",task_floor="Every chat B/C ≥ 0.97×",
                    complete="B/C complete ≥ 1×",direct="A/C complete ≥ 0.98×")
    lines.extend(["","### Follow-up decision","",
                  "The primary comparison is B/C. The separate A/C condition permits up to a small loss "
                  "against direct generation. Decisions use unrounded ratios.","",
                  "| Condition | Result |","| --- | --- |"])
    for k,title in criteria.items():
        lines.append(f"| {title} | "+("Pass" if stats["checks"][k] else "Miss")+" |")
    lines.extend(["","### Individual chats","",
                  "The three cost columns give median milliseconds per generated token after the first. "
                  "Outputs count all delivered tokens, including any end token.","",
                  "| Chat | Outputs | A | B | C | B/C generation | B/C complete | A/C generation | A/C complete |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for task in TASKS:
        p = tasks[task]["progress"]
        cells = [f"{p[a]['decode_ms_per_token']:.3f}" for a in ARMS]
        cells.extend(f"{compare(task,metric,a,'paired')['paired']:.4f}×"
                     for a in ("eager","x4") for metric in ("decode_ns","wall_ns"))
        lines.append(f"| {task} | {p['x4']['outputs']} | "+" | ".join(cells)+" |")
    lines.extend(["","### Cost per confirmed token","",
                  "Each window delivers the target choice and, on a match, possibly a bonus token. "
                  "An unused bonus after an end token earns no credit. Window cost adds draft and "
                  "verification time before dividing by deliveries. It excludes the first prediction "
                  "and any final direct step. Moving a cache update can shift time between timers.","",
                  "| Chat | Arm | Accepted / offered | Unused bonuses | Paired updates | "
                  "Tokens/window | Draft ms/window | Verify ms/window | Window ms/token |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for task in (*TASKS,"total"):
        for arm in ARMS[1:]:
            p = tasks[task]["progress"][arm]
            lines.append(f"| {task} | {LETTERS[arm]} | {p['accepted']} / {p['offered']} | {p['bonuses']} | "
                         f"{p['paired']} | {p['tokens_per_window']:.3f} | {p['draft_ms_per_window']:.3f} | "
                         f"{p['verify_ms_per_window']:.3f} | {p['window_ms_per_token']:.3f} |")
    return lines


def report(records):
    lines = ["# Combining draft inputs on four new Qwen3 chats","",
             "[Method and rule](README.md) · [Measurements](captures.json) · [Server](../build.json) · "
             "[Previous trial](../summary.md)","",
             "A generates directly with Qwen3 4B. B adds a Qwen3 0.6B draft with immediate cache updates. "
             "C combines eligible updates with the next prediction. All three allow natural stops.",""]
    if "time" in records:
        stats = records["time"]["timings"]
        verdict = "met" if stats["qualifies"] else "missed"
        gen,wall = (stats["tasks"]["total"]["metrics"][k]["comparisons"] for k in ("decode_ns","wall_ns"))
        ratio = gen["eager/paired"]
        lines.extend([f"**C {verdict} the follow-up rule.** Relative to B, the median paired speedup "
                      f"was {ratio['paired']:.4f}× for generation and {wall['eager/paired']['paired']:.4f}× "
                      f"for completion. C won {ratio['wins']} of 12 generation pairs. Relative to direct "
                      f"generation, the complete-request ratio was {wall['x4/paired']['paired']:.4f}×.",""])
    lines.extend(["## Target verification","",
                  "Within each CPU path every setting matched the direct prompt IDs, output IDs, text, "
                  "stop reasons and committed score digests. B and C also matched each proposal decision. "
                  "This table includes the arithmetic warm-up and repeat. Unused rows cover rejected guesses "
                  "and undelivered bonuses. The FP32 column counts scores checked per setting.","",
                  "| CPU | Log | Arm | Tokens | Target calls | Accepted / offered | "
                  "Paired updates | Unused rows | FP32 scores |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    checks = [k for k in LABELS if k in records]
    for key in checks:
        s = records[key]["summary"]
        for run in s["launches"]:
            views,hits,n,pairs,waste = [sum(c[v] for c in run["counts"])
                                         for v in ("views","accepted","offered","paired","discarded")]
            frac = f"{hits} / {n}" if n else "—"
            lines.append(f"| [{LABELS[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{LETTERS[run['arm']]} | {s['outputs']} | {views} | {frac} | {pairs} | {waste} | "
                         f"{s['fp32']:,} |")
    if len(checks)==2:
        a,b = (records[k]["evidence"] for k in checks)
        answers,scores,decisions = ("matched" if a[k]==b[k] else "differed"
                                    for k in ("answers","scores","decisions"))
        lines.extend(["",f"Across CPU modes, answers {answers}, score digests {scores} and proposal "
                      f"decisions {decisions}. Only within-mode equality was required."])
    if "time" in records:
        lines.extend(["",*timing_lines(stats)])
    lines.extend(["","## Responses and format checks"])
    if len(checks)==2 and a["quality"]==b["quality"]:
        lines.extend(["","The two CPU paths returned the same responses.","",*quality.report(a["quality"])])
    else:
        for k in checks:
            lines.extend(["","### "+LABELS[k],"",*quality.report(records[k]["evidence"]["quality"])])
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
