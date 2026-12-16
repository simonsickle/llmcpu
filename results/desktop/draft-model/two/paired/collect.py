"""Verify the paired draft build and compare fixed-work Qwen3 clocks and target scores."""
from fractions import Fraction
import gzip
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from statistics import median
import subprocess as sp
import sys
import tarfile
from types import ModuleType

HERE=Path(__file__).resolve().parent
if not (HERE/"draft.py").is_file():
    sys.path[:0]=[str(HERE.parent/k) for k in ("proof","native")]
import build
import draft as r
import native
from draft import digest,need

BASE="003be38295959b81ff3d75b563e26d190c6a0f41083093b98f20ef5ed75fe23c"
PARENT="f5c7f3a56db8be5b430eef55f6fabcee6600cffdf34238fef3ab2b3fa52135f9"
SOURCE="fd77c7dccb9566c55faeac4214e45723a7c40c31dc3d672995f9c715df7f7eaf"
PATCH="1d5c4e29967efd60001957ab978ed4b448e9429a483ab74f56ed0ae1b4b37d29"
CHANGED={"src/desktop/CMakeLists.txt","src/desktop/simple_kv.hpp","src/desktop/simple_kv.cmake","tests/simple_kv.inc"}
NEW="src/desktop/simple_pair.cmake"
ARMS=("x4","eager","paired")
ORDER=("ABC","BCA","CAB","CBA","ACB","BAC")
LETTERS=dict(zip(ARMS,"ABC",strict=True))
PAIRS=tuple(combinations(ARMS,2))
PAIR="llmcpu simple paired"
BATCH="llmcpu verified batch 2"

# Reuse the previous one-proposal audit for mapping verdicts to committed
# target rows, timer boundaries, per-token denominators and append-only I/O.
prior=ModuleType("one_proposal")
prior.__file__=str(build.ROOT/"results/desktop/draft-model/two/collect.py")
body=Path(prior.__file__).read_bytes()
need(digest(body)=="1fe2a75ded475acf9065ab104dd2baa3529e28d8116f4bc5836bc497a9c8a550",
     "Changed one-proposal audit")
exec(compile(body,prior.__file__,"exec"),prior.__dict__)
CASES,TASKS,METRICS=prior.CASES,prior.TASKS,prior.METRICS
archive=prior.archive
archive.HERE=HERE if (HERE/"patch.py").is_file() else HERE.parent/"pair"
archive.__doc__=__doc__
archive.TOOLS+=("patch.py","build.py","native.py","check.cpp")
archive.INPUTS.update(parent="parent.sha256",before="before.sha256",after="after.sha256",
                      patch="release.patch.gz",native="native.log",build="build.json")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected revision")
    pins=meta["launch.sha256"]
    server=r.identity(pins)["server_sha256"]
    drivers={f"driver/{k}.py":digest(Path(r.__file__).with_name(k+".py").read_bytes())
             for k in ("draft","trace")}
    parent,code,before,after=(r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and NEW not in parent and set(before)==CHANGED and set(after)==CHANGED|{NEW}
         and all(parent[k]==before[k]!=after[k] for k in CHANGED) and parent|after==code,
         "Expected four edits and a new paired draft file")
    need(r.table(pins)==code|drivers|{r.BINARY:server},"Changed controller or server")
    delta=gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Changed server patch")
    need(meta["native.log"]==native.expected(),"Changed native evidence")
    build.validate(meta["build.json"],pins)
    conversion=meta["conversion.json"]
    need(digest(conversion)==prior.CONVERSION,"Different proposal conversion")
    proposal=json.loads(conversion)
    model=r.config(pins,"check")["draft"]
    need((model["sha256"],model["bytes"])==(proposal["draft_sha256"],proposal["draft_bytes"]),
         "Different proposal weights")
    if source:
        r.snapshot(source.resolve(strict=True),pins)
        need(build.receipt(source.resolve(),pins)==meta["build.json"],"Changed native build")
    if history:
        raw=sp.check_output(["git","archive",BASE,"--","src","scripts","tests","examples",
                             "Makefile","llmcpu.ps1"],cwd=build.ROOT)
        with tarfile.open(fileobj=BytesIO(raw)) as tree:
            files={p.name:digest(tree.extractfile(p).read()) for p in tree if p.isfile()}
        need(files==parent,"Different base product")
        archive.replay_patch(BASE,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,patch=PATCH,server=server,manifest=digest(pins),
                drivers=drivers,build=digest(meta["build.json"]),native=digest(meta["native.log"]),
                conversion=prior.CONVERSION)


def name(key,ext):
    return f"pair242-{key}.{ext}"


def paired_calls(run,counts,verdicts):
    """A match can be deferred only into a later proposal in the same request."""
    expected=[]
    enabled=run["arm"]=="paired"
    total=0
    for task,count in zip(prior.LENGTHS,counts,strict=True):
        decisions=verdicts[task]
        pairs=0
        for i in range(len(decisions)):
            if enabled and i and decisions[i-1]:
                expected.append(PAIR)
                pairs+=1
            expected.append(BATCH)
        need(count["paired"]==pairs,"Wrong paired pass count")
        if task in TASKS:
            total+=pairs
    need([s for s in run["trace"] if s in (PAIR,BATCH)]==expected,"Missing or misplaced paired pass")
    return total


def independent(doc):
    timed=doc["phase"]=="time"
    wide=doc["phase"]!="avx2"
    order=ORDER if timed else ("ABC",)
    runs=doc["launches"]
    summary=doc["summary"]
    need(len(runs)==len(summary["launches"])==3*len(order),"Changed launch count")
    answers=decisions=scores=None
    prompts=sum(len(x["ids"]) for x in runs[0]["rows"])
    need(tuple(summary[k] for k in ("requests","prompts","outputs","evaluated","fp32"))==
         (5,prompts,156,144,0 if timed else prior.WIDTH*156),"Unexpected work")
    totals=[]
    for i,(run,stats) in enumerate(zip(runs,summary["launches"],strict=True)):
        j,place=divmod(i,3)
        arm=ARMS["ABC".index(order[j][place])]
        cap=int(arm!="x4")
        need(run["cap"]==cap and all((x["round"],x["place"],x["arm"])==(j+int(timed),place,arm)
             for x in (run,stats)),"Wrong arm or launch order")
        opts=run["controls"]
        need((opts.get("LLMCPU_AVX512"),opts.get("LLMCPU_VNNI"))==((None,None) if wide else ("0","0"))
             and opts.get("LLMCPU_Q4_GEMV4")=="1" and opts.get("LLMCPU_Q4_TWO")==("split" if cap else None)
             and opts.get("LLMCPU_SIMPLE_PAIR")==("1" if arm=="paired" else None),"CPU controls")
        for prefix,event,enabled in (("llmcpu Q4_K two ","llmcpu Q4_K two split AVX-512 VNNI",wide and cap),
                                     ("llmcpu Q4_K dense x4 ","llmcpu Q4_K dense x4 AVX-512 VNNI",wide),
                                     ("llmcpu simple pair","llmcpu simple pair enabled",arm=="paired")):
            need([s for s in run["kernels"] if s.startswith(prefix)]==([event] if enabled else []),
                 "Kernel or paired draft mismatch")
        actual={}
        for (task,length),row in zip(prior.LENGTHS.items(),run["rows"],strict=True):
            need(row["name"]==task and len(row["tokens"])==row["predicted_n"]==length and
                 len(row["ids"])==row["prompt_n"] and not row["cache_n"] and row["ignore_eos"] is True,
                 "Changed workload")
            actual[task]=[row[k] for k in ("prompt","ids","tokens","text","stop")]
        need(actual["warm"]==actual["reset"],"Stale state")
        verdicts,hashes=prior.decision_rows(run,stats["counts"],timed)
        if i==0:
            answers,scores=actual,hashes
        need(actual==answers and hashes==scores,"Answer or committed score mismatch")
        if cap:
            if decisions is None:
                decisions=verdicts
            need(verdicts==decisions,"Different draft decisions")
        total=paired_calls(run,stats["counts"],verdicts)
        if arm=="paired":
            totals.append(total)
        times=None
        if timed:
            times=prior.durations(run["rows"],stats["counts"])
            for task,count in zip(TASKS,stats["counts"][1:-1],strict=True):
                times[task]["paired"]=count["paired"]
            times["total"]["paired"]=total
        r.same(stats["metrics"],times,"Timing intervals")
    return dict(answers=digest(r.encode(answers)),decisions=digest(r.encode(decisions)),
                scores=None if timed else digest(r.encode(scores)),measured_pairs=totals)


def paired(samples,left,right):
    # Keep exact nanosecond fractions through all threshold decisions.
    xs,ys=([row[k] for row in samples] for k in (left,right))
    need(len(xs)==6 and all(type(v) is int and v>0 for v in (*xs,*ys)),"Invalid duration")
    ratios=[Fraction(x,y) for x,y in zip(xs,ys,strict=True)]
    def before(a,b):
        part=[v for row,v in zip(samples,ratios,strict=True) if list(row).index(a)<list(row).index(b)]
        need(len(part)==3,"Unbalanced comparison")
        return median(part)
    return dict(ratios=ratios,paired=median(ratios),wins=sum(t>1 for t in ratios),
                left_first=before(left,right),right_first=before(right,left),overall=Fraction(sum(xs),sum(ys)))


def screen(total,wall,tasks):
    need(len(tasks)==3,"Expected three workload medians")
    checks=dict(body=total["paired"]>Fraction(103,100),wins=total["wins"]>=5,
                left_first=total["left_first"]>1,right_first=total["right_first"]>1,
                overall=total["overall"]>1,task_floor=min(tasks)>=Fraction(98,100),
                wall=wall["paired"]>=1)
    return dict(checks=checks,passed=all(checks.values()))


def progress(rounds):
    info=prior.progress(rounds)
    pairs=rounds[0]["paired"]
    need(all(x["paired"]==pairs for x in rounds) and 0<=pairs<=info["accepted"],"Changed paired work")
    return dict(info,paired=pairs,fills=info["accepted"]-pairs)


def comparisons(doc):
    runs=doc["summary"]["launches"]
    need(len(runs)==18,"Expected 18 launches")
    rounds=[]
    for i,word in enumerate(ORDER):
        group=runs[i*3:i*3+3]
        need("".join(LETTERS[x["arm"]] for x in group)==word,"Timing order")
        rounds.append({x["arm"]:x["metrics"] for x in group})
    tasks={}
    for task in ("total",*TASKS):
        metrics={}
        for field in METRICS:
            rows=[{arm:work[task][field] for arm,work in sample.items()} for sample in rounds]
            metrics[field]=dict(medians={arm:median(x[arm] for x in rows) for arm in ARMS},
                                comparisons={a+"/"+b:paired(rows,a,b) for a,b in PAIRS})
        tasks[task]=dict(metrics=metrics,
                         progress={arm:progress([sample[arm][task] for sample in rounds]) for arm in ARMS})
    gates={}
    for a,b in PAIRS:
        key=a+"/"+b
        body,wall=(tasks["total"]["metrics"][k]["comparisons"][key] for k in ("decode_ns","wall_ns"))
        task_values=[tasks[t]["metrics"]["decode_ns"]["comparisons"][key]["paired"] for t in TASKS]
        gates[key]=screen(body,wall,task_values)
    exercised=all(sample["paired"]["total"]["paired"]>0 for sample in rounds)
    result=dict(order=ORDER,tasks=tasks,screen=gates,exercised=exercised,
                qualifies=exercised and all(gates[k]["passed"] for k in ("x4/paired","eager/paired")))
    return json.loads(json.dumps(result,allow_nan=False,default=float))


def report(records):
    lines=["# Combining two draft inputs for Qwen3 4B","",
           "[Method and decision rule](README.md) · [All comparisons](captures.json) · "
           "[Server build](build.json) · "
           "[Draft conversion](conversion.json)","",
           "All three settings request the four-row path on AVX-512. A generates directly. B adds the 0.6B draft and split "
           "two-input products. C uses the same settings as B and combines a pending draft cache update "
           "with the next proposal.",""]
    def comparison(task,metric,a,b):
        return stats["tasks"][task]["metrics"][metric]["comparisons"][a+"/"+b]
    if "time" in records:
        stats=records["time"]["timings"]
        passed="met" if stats["qualifies"] else "did not meet"
        paired=sum(n>0 for n in records["time"]["evidence"]["measured_pairs"])
        def headline(a):
            return comparison("total","decode_ns",a,"paired")["paired"]
        lines.extend([f"**C {passed} the full decision rule.** Pairing ran in {paired} of 6 measured rounds. "
                      f"Across the three requests the paired first-to-last ratio for C was "
                      f"{headline('x4'):.4f}× against direct generation and {headline('eager'):.4f}× "
                      f"against an immediate draft update. Ratios above one favor C.",""])
    lines.extend(["## Target verification","",
                  "Within each CPU mode, every setting reproduced the direct prompt IDs, delivered IDs, text, "
                  "stops and every committed score digest. The two draft settings also made the same decisions. "
                  "Counts include the warm-up and reset, so each row covers 156 committed tokens. "
                  "Unused target rows are excluded from the FP32 comparison.","",
                  "| CPU | Log | Setting | Target calls | Accepted / offered | Paired updates | Unused rows | FP32 scores checked |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for key,label in (("check","AVX-512 VNNI"),("avx2","AVX2")):
        if key not in records:
            continue
        summary=records[key]["summary"]
        for run in summary["launches"]:
            fields=("views","accepted","offered","paired","discarded")
            views,kept,proposed,merged,waste=[sum(c[k] for c in run["counts"]) for k in fields]
            frac=f"{kept} / {proposed}" if proposed else "—"
            lines.append(f"| [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{LETTERS[run['arm']]} | {views} | {frac} | {merged} | {waste} | {summary['fp32']:,} |")
    if "check" in records and "avx2" in records:
        ref,other=(records[k]["evidence"] for k in CASES[:2])
        matches=["matched" if ref[k]==other[k] else "differed" for k in ("answers","scores","decisions")]
        lines.extend(["",f"Across CPU modes, answers {matches[0]}, score digests {matches[1]} "
                      f"and proposal decisions {matches[2]}. Only within-mode equality was required."])
    if "time" in records:
        lines.extend(["","## Six AVX-512 VNNI rounds","",
                      "[Original timings](raw/pair242-time.json.gz) · [Log](raw/pair242-time.log.gz)","",
                      "Each round used one process at a time. The numbers below exclude startup, warm-up "
                      "and reset. Each setting delivered the same 144 tokens across three requests. "
                      "First-token, first-to-last and complete times are medians of the three summed "
                      "intervals in each round. Complete time includes prompt processing and stream closure.","",
                      "| Setting | First tokens, ms | First to last, ms | Complete, ms | "
                      "Decode ms/token | Complete ms/token | Decode tokens/s |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        total=stats["tasks"]["total"]
        for arm in ARMS:
            times=[total["metrics"][k]["medians"][arm]/1e6 for k in METRICS]
            p=total["progress"][arm]
            lines.append(f"| {LETTERS[arm]} | {times[0]:,.2f} | {times[1]:,.2f} | {times[2]:,.2f} | "
                         f"{p['decode_ms_per_token']:.3f} | {p['wall_ms_per_token']:.3f} | "
                         f"{1000/p['decode_ms_per_token']:.2f} |")
        lines.extend(["","First-to-last rates use the 141 tokens following the first tokens. Complete rates "
                      "use all 144. Timing retained token IDs and proposal decisions and omitted score logging.","",
                      "### Paired comparisons","",
                      "Each cell compares times within a round before taking a median. Left/right gives "
                      "the ratio of durations. Wins count strict improvements for the right setting. "
                      "The order columns split six rounds into groups of three. Overall divides summed "
                      "durations. The screen combines all criteria in the method. Pairing must also run in every C round.","",
                      "| Left/right | First token | Complete | First to last | Wins | Left first | "
                      "Right first | Overall | Lowest task | Screen |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        for a,b in PAIRS:
            first,body,wall=(comparison("total",metric,a,b) for metric in METRICS)
            floor=min(comparison(t,"decode_ns",a,b)["paired"] for t in TASKS)
            verdict="Pass" if stats["screen"][a+"/"+b]["passed"] else "Miss"
            lines.append(f"| {LETTERS[a]}/{LETTERS[b]} | {first['paired']:.4f}× | {wall['paired']:.4f}× | "
                         f"{body['paired']:.4f}× | {body['wins']}/6 | {body['left_first']:.4f}× | "
                         f"{body['right_first']:.4f}× | {body['overall']:.4f}× | {floor:.4f}× | {verdict} |")
        lines.extend(["","Wins, order, overall and the lowest task ratio use first-to-last durations.","",
                      "### Draft cache updates","",
                      "Each accepted proposal leaves one cache update. B runs it immediately. C handles it "
                      "in the next draft pass if one remains in the request. Counts below cover a single "
                      "round and were identical across all six. No warm-up or reset is counted.","",
                      "| Task | B separate | C separate | C paired |",
                      "| --- | ---: | ---: | ---: |"])
        for task in (*TASKS,"total"):
            work=stats["tasks"][task]["progress"]
            b,c=work["eager"],work["paired"]
            lines.append(f"| {task} | {b['fills']} | {c['fills']} | {c['paired']} |")
        lines.extend(["","### Cost per confirmed token","",
                      "Each one-token proposal confirms one output after a rejection or two after acceptance. "
                      "The window cost sums draft and verification timers before dividing by confirmed outputs. "
                      "These internal measurements exclude initial prompt processing and any final unpaired "
                      "step. The client’s first-to-last measurement includes that step. Column medians may "
                      "come from different rounds.","",
                      "| Task | Setting | Accepted / offered | Tokens/window | Draft ms/window | "
                      "Verify ms/window | Window ms/token | Unpaired | Decode ms/token |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for task in (*TASKS,"total"):
            for arm in ("eager","paired"):
                x=stats["tasks"][task]["progress"][arm]
                lines.append(f"| {task} | {LETTERS[arm]} | {x['accepted']} / {x['offered']} | "
                             f"{x['tokens_per_window']:.3f} | {x['draft_ms_per_window']:.3f} | "
                             f"{x['verify_ms_per_window']:.3f} | {x['window_ms_per_token']:.3f} | "
                             f"{x['singletons']} | {x['decode_ms_per_token']:.3f} |")
        lines.extend(["","### Individual requests","",
                      "Each prompt requested 48 tokens. Decode costs use 47 continuation tokens. "
                      "A/C includes the draft. B/C isolates the paired update.","",
                      "| Task | A ms/token | B ms/token | C ms/token | "
                      "A/C decode | A/C complete | B/C decode | B/C complete |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for t in TASKS:
            cells=[f"{stats['tasks'][t]['progress'][arm]['decode_ms_per_token']:.3f}" for arm in ARMS]
            cells.extend(f"{comparison(t,f,a,'paired')['paired']:.4f}×"
                         for a in ("x4","eager") for f in ("decode_ns","wall_ns"))
            lines.append(f"| {t} | "+" | ".join(cells)+" |")
    return ("\n".join(lines)+"\n").encode()


# Keep the original prerequisite and transcript replay. Use the paired
# experiment's launch checks and balanced six-round comparisons.
prior.name,prior.independent,prior.comparisons=name,independent,comparisons
archive.name,archive.manifest,archive.report=name,manifest,report
replay=prior.replay


def main(argv=None,folder=HERE):
    prior.main(argv,folder)


if __name__=="__main__":
    main()
