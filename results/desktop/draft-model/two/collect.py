"""Replay one-proposal Qwen3 runs on the published four-stream Q4_K build."""
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import median
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
if not (HERE/"draft.py").is_file():
    sys.path.insert(0,str(HERE.parent/"proof"))
import draft as r
from draft import digest,need

SEALED=Path("results/desktop/avx512/q4-decode/two/streams/serve")
ROOT=next(p for p in HERE.parents if (p/SEALED/"SHA256SUMS").is_file())
PRIOR=ROOT/SEALED
BASE="8a31e4cb612b7b87166ee7ab3408e2c45b014d38f815d220742e0fad3d1b338a"
SEALED_SUMS="2ed54d856379a9e648d3abb80a0d6877bc7cd2e4304fd94af9df64687b32b8fc"
CONVERSION="ab86c1a5a6f8cff4e1b4412799b39a29a689ab92a06230dc481745eeaabc97d1"
CASES=("check","avx2","time")
ARMS=("plain","x4","draft","split")
PAIRS=tuple(combinations(ARMS,2))
ORDER=("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
LENGTHS=dict(warm=6,prose=48,code=48,copy=48,reset=6)
TASKS=("prose","code","copy")
WIDTH=151936

# Use the existing append-only writer, including byte comparisons
# against local originals and replay of old reports before any append.
archive=ModuleType("cap_archive")
archive.__file__=str(ROOT/"results/desktop/batching/prefix-blocks/dense/partial/collect.py")
body=Path(archive.__file__).read_bytes()
need(digest(body)=="6f3b3fb15239b1e72d380ee24b48049ed9c7d110421c4441fe8b044279a3ee5d",
     "Archive helper changed")
with patch.dict(sys.modules,{"partial":r}):
    exec(compile(body,archive.__file__,"exec"),archive.__dict__)
archive.__doc__=__doc__
archive.HERE=HERE
archive.CASES=CASES
archive.TOOLS=("README.md","collect.py","test_collect.py","draft.py","test_draft.py","trace.py","test_trace.py")
archive.INPUTS=dict(pins="launch.sha256",code="source.sha256",link="base.txt",conversion="conversion.json")


def manifest(meta,_link,source=None,history=False):
    sums=(PRIOR/"SHA256SUMS").read_bytes()
    need(digest(sums)==SEALED_SUMS,"Changed Q4_K archive")
    sealed=r.table(sums)
    def read(name):
        data=(PRIOR/name).read_bytes()
        need(digest(data)==sealed[name],"Changed Q4_K input "+name)
        return data
    need(meta["base.txt"]==read("base.txt")==(BASE+"\n").encode() and
         meta["source.sha256"]==read("source.sha256"),"Different server source")
    files=r.table(meta["source.sha256"])
    info=json.loads(read("build.json"))
    need(len(files)==360 and info["source"]==digest(meta["source.sha256"]),"Different product")
    old=r.table(read("launch.sha256"))
    need(old==files|{r.BINARY:info["server"],"driver/pairs.py":digest(read("pairs.py"))},
         "Sealed launch and build differ")
    pins=meta["launch.sha256"]
    r.identity(pins)
    drivers={f"driver/{k}.py":digest(Path(r.__file__).with_name(k+".py").read_bytes())
             for k in ("draft","trace")}
    need(r.table(pins)==files|drivers|{r.BINARY:info["server"]},"Changed controller or server")
    conversion=meta["conversion.json"]
    need(digest(conversion)==CONVERSION,"Different proposal conversion")
    proposal=json.loads(conversion)
    model=r.config(pins,"check")["draft"]
    need((model["sha256"],model["bytes"])==(proposal["draft_sha256"],proposal["draft_bytes"]),
         "Different proposal weights")
    if source:
        r.snapshot(source.resolve(strict=True),pins)
    if history:
        # The earlier experiment owns the original build, kernel screen,
        # patch generator and Git history replay. There is no new patch.
        for k in sealed:
            if not k.startswith("raw/"):
                read(k)
        sp.run([sys.executable,"-BS",PRIOR/"collect.py","--preflight","--history"],
               cwd=ROOT,stdout=sp.PIPE,check=True)
    return dict(base=BASE,source=info["source"],server=info["server"],manifest=digest(pins),
                drivers=drivers,build=sealed["build.json"],native=digest(read("native.log")),
                sealed=SEALED_SUMS,conversion=CONVERSION)


def name(key,ext):
    return f"cap231-{key}.{ext}"


def replay(raw,pins):
    keys=[k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},
         "Incomplete or unexpected run")
    records={}
    for key in keys:
        refs=[]
        if key=="time":
            need(all(k in records for k in CASES[:2]),"Both score checks required before timing")
            refs=[raw[name(k,"json")] for k in CASES[:2]]
        doc=r.validate(raw[name(key,"json")],pins,*refs)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Phase or transcript mismatch")
        evidence=independent(doc)
        record=dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                    summary=doc["summary"],evidence=evidence)
        if key=="time":
            for field in ("answers","decisions"):
                need(evidence[field]==records["check"]["evidence"][field],"Changed timed "+field)
            record["timings"]=comparisons(doc)
        records[key]=record
    return records


def decision_rows(launch,counts,timed):
    """Rebuild committed positions from proposal verdicts before comparing score hashes."""
    logs=launch["trace"]
    offered=[]
    delivered=[]
    scores=[]
    for event in logs:
        if event.startswith("llmcpu window "):
            hit=re.fullmatch(r"llmcpu window 1 ([01]) 1\.000000 ([1-9]\d*) ([1-9]\d*)",event)
            need(hit,"Bad one-proposal window")
            offered.append(tuple(map(int,hit.groups())))
        elif event.startswith("llmcpu slots scores "):
            hit=re.fullmatch(r"llmcpu slots scores 0 (\d+) ([01]) 151936 ([0-9a-f]{64})",event)
            need(hit and not timed,"Bad target row or scored timing")
            scores.append((int(hit[1]),int(hit[2]),hit[3]))
        elif event.startswith("llmcpu delivered "):
            delivered.append(event)
    need(delivered==[f"llmcpu delivered {t}" for row in launch["rows"] for t in row["tokens"]],
         "Delivery order")
    need([s for s in logs if s.startswith("llmcpu simple reused ")]==
         [f"llmcpu simple reused 1 {kept}" for kept,_,_ in offered],"Draft cache decisions")
    need([s for s in logs if s.startswith("llmcpu verified batch ")]==
         ["llmcpu verified batch 2"]*len(offered),"Target verification widths")

    used=at=0
    decisions,committed={},{}
    for row,stats in zip(launch["rows"],counts,strict=True):
        task=row["name"]
        limit=LENGTHS[task]
        first=len(row["ids"])-1
        positions=[(first,1,True)]
        verdicts=[]
        sent=1
        while sent<limit:
            pair=launch["cap"] and sent+1<limit
            keep=0
            if pair:
                need(used<len(offered),"Missing proposal")
                keep=offered[used][0]
                verdicts.append(offered[used])
                used+=1
            positions.append((first+sent,0,True))
            if pair:
                positions.append((first+sent+1,0,bool(keep)))
            sent+=1+keep
        kept=[v[0] for v in verdicts]
        n,k=len(kept),sum(kept)
        need((row["draft_n"],row["draft_n_accepted"])==(n,k) and
             (stats["offered"],stats["accepted"],stats["decisions"])==(n,k,kept) and
             stats["draft_us"]==sum(v[1] for v in verdicts) and stats["verify_us"]==sum(v[2] for v in verdicts),
             "Window counts, costs or decisions")
        need(stats["views"]==(0 if timed else limit-k),"Target calls")
        decisions[task]=kept
        if not timed:
            need(stats["score_rows"]==len(positions)==limit+n-k and stats["discarded"]==n-k,
                 "Target row counts")
            chunk=scores[at:at+len(positions)]
            need([s[:2] for s in chunk]==[(p,pp) for p,pp,_ in positions],"Wrong target score positions")
            committed[task]=[item[2] for item,(_,_,use) in zip(chunk,positions,strict=True) if use]
            need(len(committed[task])==limit,"Committed score count")
            at+=len(chunk)
    need(used==len(offered) and at==len(scores),"Surplus trace records")
    return decisions,committed


def durations(rows,counts):
    """Recompute all intervals from token arrivals, including each unpaired last token."""
    times={}
    for row,c in zip(rows[1:-1],counts[1:-1],strict=True):
        task=row["name"]
        clock=row["clock"]
        start,arrivals,end=(clock[k] for k in ("start_ns","arrivals_ns","end_ns"))
        need(len(arrivals)==48 and arrivals==sorted(arrivals) and
             start<arrivals[0]<arrivals[-1]<end,"Delivery times")
        times[task]=dict(wall_ns=end-start,ttft_ns=arrivals[0]-start,decode_ns=arrivals[-1]-arrivals[0],
                         outputs=48,continuations=47,offered=c["offered"],accepted=c["accepted"],
                         views=48-c["accepted"],draft_us=c["draft_us"],verify_us=c["verify_us"])
    need(tuple(times)==TASKS,"Expected three full requests")
    times["total"]={k:sum(times[t][k] for t in TASKS) for k in times["code"]}
    return times


def independent(doc):
    timed=doc["phase"]=="time"
    wide=doc["phase"]!="avx2"
    order=ORDER if timed else ("ABCD",)
    runs=doc["launches"]
    summary=doc["summary"]
    need(len(runs)==len(summary["launches"])==4*len(order),"Changed launch count")
    answers=decisions=scores=None
    prompts=sum(len(x["ids"]) for x in runs[0]["rows"])
    need(tuple(summary[k] for k in ("requests","prompts","outputs","evaluated","fp32"))==
         (5,prompts,156,144,0 if timed else WIDTH*156),"Unexpected work")
    for i,(run,stats) in enumerate(zip(runs,summary["launches"],strict=True)):
        j,place=divmod(i,4)
        arm=ARMS["ABCD".index(order[j][place])]
        cap=int(arm in ("draft","split"))
        need(run["cap"]==cap and all((x["round"],x["place"],x["arm"])==(j+int(timed),place,arm)
             for x in (run,stats)),"Wrong arm or launch order")
        opts=run["controls"]
        need((opts.get("LLMCPU_AVX512"),opts.get("LLMCPU_VNNI"))==((None,None) if wide else ("0","0"))
             and opts.get("LLMCPU_Q4_GEMV4")==("1" if arm!="plain" else None)
             and opts.get("LLMCPU_Q4_TWO")==("split" if arm=="split" else None),"CPU controls")
        for prefix,event,enabled in (("llmcpu Q4_K two ","llmcpu Q4_K two split AVX-512 VNNI",arm=="split"),
                                     ("llmcpu Q4_K dense x4 ","llmcpu Q4_K dense x4 AVX-512 VNNI",arm!="plain")):
            need([s for s in run["kernels"] if s.startswith(prefix)]==([event] if wide and enabled else []),
                 "Kernel mismatch")
        actual={}
        for (task,length),row in zip(LENGTHS.items(),run["rows"],strict=True):
            need(row["name"]==task and len(row["tokens"])==row["predicted_n"]==length and
                 len(row["ids"])==row["prompt_n"] and not row["cache_n"] and row["ignore_eos"] is True,
                 "Changed workload")
            actual[task]=[row[k] for k in ("prompt","ids","tokens","text","stop")]
        need(actual["warm"]==actual["reset"],"Stale state")
        verdicts,hashes=decision_rows(run,stats["counts"],timed)
        if i==0:
            answers,scores=actual,hashes
        need(actual==answers and hashes==scores,"Answer or committed score mismatch")
        if cap:
            if decisions is None:
                decisions=verdicts
            need(verdicts==decisions,"Different draft decisions")
        r.same(stats["metrics"],durations(run["rows"],stats["counts"]) if timed else None,"Timing intervals")
    return dict(answers=digest(r.encode(answers)),decisions=digest(r.encode(decisions)),
                scores=None if timed else digest(r.encode(scores)))


METRICS={"ttft_ns":"First token","decode_ns":"First to last","wall_ns":"Full request"}
LETTERS=dict(zip(ARMS,"ABCD",strict=True))


def paired(samples,left,right):
    # Keep exact nanosecond fractions through all threshold decisions.
    xs,ys=([row[k] for row in samples] for k in (left,right))
    need(len(xs)==8 and all(type(v) is int and v>0 for v in (*xs,*ys)),"Invalid duration")
    ratios=[Fraction(x,y) for x,y in zip(xs,ys,strict=True)]
    def before(a,b):
        part=[v for row,v in zip(samples,ratios,strict=True) if list(row).index(a)<list(row).index(b)]
        need(len(part)==4,"Unbalanced comparison")
        return median(part)
    return dict(ratios=ratios,paired=median(ratios),wins=sum(t>1 for t in ratios),
                left_first=before(left,right),right_first=before(right,left),overall=Fraction(sum(xs),sum(ys)))


def screen(total,wall,tasks):
    need(len(tasks)==3,"Expected three workload medians")
    checks=dict(body=total["paired"]>Fraction(103,100),wins=total["wins"]>=6,
                left_first=total["left_first"]>1,right_first=total["right_first"]>1,
                overall=total["overall"]>1,task_floor=min(tasks)>=Fraction(98,100),
                wall=wall["paired"]>=1)
    return dict(checks=checks,passed=all(checks.values()))


def progress(rounds):
    # A proposal window commits one decision on rejection and two on
    # acceptance. An isolated last token has no draft or verifier timer.
    def work(row):
        return tuple(row[k] for k in ("outputs","continuations","offered","accepted","views"))
    n,later,offered,accepted,views=work(rounds[0])
    need(all(work(row)==work(rounds[0]) for row in rounds) and views==n-accepted and
         0<=accepted<=offered and offered+accepted<=later,"Unequal confirmed work")
    def per(key,count):
        return median(row[key] for row in rounds)/count
    info=dict(outputs=n,continuations=later,target_calls=views,offered=offered,accepted=accepted,
              decode_ms_per_token=per("decode_ns",later)/1e6,wall_ms_per_token=per("wall_ns",n)/1e6)
    if offered:
        confirmed=offered+accepted
        need(later-confirmed<=n-later,"Too many unpaired outputs")
        info.update(confirmed=confirmed,singletons=later-confirmed,acceptance=accepted/offered,
                    tokens_per_window=confirmed/offered,draft_ms_per_window=per("draft_us",offered)/1000,
                    verify_ms_per_window=per("verify_us",offered)/1000,
                    window_ms_per_token=median(row["draft_us"]+row["verify_us"] for row in rounds)/confirmed/1000)
    return info


def comparisons(doc):
    runs=doc["summary"]["launches"]
    need(len(runs)==32,"Expected 32 launches")
    rounds=[]
    for i,word in enumerate(ORDER):
        group=runs[i*4:i*4+4]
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
    result=dict(order=ORDER,tasks=tasks,screen=gates,
                qualifies=all(gates[k]["passed"] for k in ("plain/split","x4/split")))
    return json.loads(json.dumps(result,allow_nan=False,default=float))


def report(records):
    lines=["# Qwen3 4B with one draft token","",
           "[Method and decision rule](README.md) · [All comparisons](captures.json) · "
           "[Server build](../../avx512/q4-decode/two/streams/serve/build.json) · "
           "[Draft conversion](conversion.json)","",
           "A generates directly. B adds four-row singleton products. C keeps B and adds a Qwen3 0.6B "
           "draft. D also uses the split two-input product when the target verifies a proposal.",""]
    def comparison(task,metric,a,b):
        return stats["tasks"][task]["metrics"][metric]["comparisons"][a+"/"+b]
    if "time" in records:
        stats=records["time"]["timings"]
        passed="met" if stats["qualifies"] else "did not meet"
        change="met" if stats["screen"]["draft/split"]["passed"] else "missed"
        def headline(a):
            return comparison("total","decode_ns",a,"split")["paired"]
        lines.extend([f"**D {passed} the timing rule against both direct settings.** "
                      f"Across the three requests, the median paired first-to-last ratio for D was "
                      f"{headline('plain'):.4f}× against A and {headline('x4'):.4f}× against B. "
                      f"Changing only the two-input kernel from C to D gave {headline('draft'):.4f}×. "
                      f"This incremental change {change} the same rule. Ratios above one favor D.",""])
    lines.extend(["## Target verification","",
                  "Within each CPU mode, every setting reproduced the direct prompt IDs, delivered IDs, text, "
                  "stops and every committed score digest. The two draft settings also made the same decisions. "
                  "Counts include the warm-up and reset, so each row covers 156 committed tokens. "
                  "Unused target rows are excluded from the FP32 comparison.","",
                  "| CPU | Log | Setting | Target calls | Accepted / offered | Unused rows | FP32 scores checked |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for key,label in (("check","AVX-512 VNNI"),("avx2","AVX2")):
        if key not in records:
            continue
        summary=records[key]["summary"]
        for run in summary["launches"]:
            views,kept,proposed,waste=[sum(c[field] for c in run["counts"])
                                      for field in ("views","accepted","offered","discarded")]
            frac=f"{kept} / {proposed}" if proposed else "—"
            lines.append(f"| [{label}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                         f"{LETTERS[run['arm']]} | {views} | {frac} | {waste} | {summary['fp32']:,} |")
    if "check" in records and "avx2" in records:
        ref,other=(records[k]["evidence"] for k in CASES[:2])
        matches=["matched" if ref[k]==other[k] else "differed" for k in ("answers","scores","decisions")]
        lines.extend(["",f"Across CPU modes, answers {matches[0]}, score digests {matches[1]} "
                      f"and proposal decisions {matches[2]}. Only within-mode equality was required."])
    if "time" in records:
        lines.extend(["","## Eight AVX-512 VNNI rounds","",
                      "[Original timings](raw/cap231-time.json.gz) · [Log](raw/cap231-time.log.gz)","",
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
                      "The order columns split eight rounds into groups of four. Overall divides summed "
                      "durations. The screen combines all criteria in the method.","",
                      "| Left/right | First token | Complete | First to last | Wins | Left first | "
                      "Right first | Overall | Lowest task | Screen |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        for a,b in PAIRS:
            first,body,wall=(comparison("total",metric,a,b) for metric in METRICS)
            floor=min(comparison(t,"decode_ns",a,b)["paired"] for t in TASKS)
            verdict="Pass" if stats["screen"][a+"/"+b]["passed"] else "Miss"
            lines.append(f"| {LETTERS[a]}/{LETTERS[b]} | {first['paired']:.4f}× | {wall['paired']:.4f}× | "
                         f"{body['paired']:.4f}× | {body['wins']}/8 | {body['left_first']:.4f}× | "
                         f"{body['right_first']:.4f}× | {body['overall']:.4f}× | {floor:.4f}× | {verdict} |")
        lines.extend(["","Wins, order, overall and the lowest task ratio use first-to-last durations.","",
                      "### Cost per confirmed token","",
                      "Each one-token proposal confirms one output after a rejection or two after acceptance. "
                      "The window cost sums draft and verification timers before dividing by confirmed outputs. "
                      "These internal measurements exclude initial prompt processing and any final unpaired "
                      "step. The client’s first-to-last measurement includes that step. Column medians may "
                      "come from different rounds.","",
                      "| Task | Setting | Accepted / offered | Tokens/window | Draft ms/window | "
                      "Verify ms/window | Window ms/token | Unpaired | Decode ms/token |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for task in (*TASKS,"total"):
            for arm in ("draft","split"):
                x=stats["tasks"][task]["progress"][arm]
                lines.append(f"| {task} | {LETTERS[arm]} | {x['accepted']} / {x['offered']} | "
                             f"{x['tokens_per_window']:.3f} | {x['draft_ms_per_window']:.3f} | "
                             f"{x['verify_ms_per_window']:.3f} | {x['window_ms_per_token']:.3f} | "
                             f"{x['singletons']} | {x['decode_ms_per_token']:.3f} |")
        lines.extend(["","### Individual requests","",
                      "Each prompt requested 48 tokens. Decode costs use 47 continuation tokens. "
                      "B/D includes the draft. C/D isolates the split kernel.","",
                      "| Task | A ms/token | B ms/token | C ms/token | D ms/token | "
                      "B/D decode | B/D complete | C/D decode | C/D complete |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for t in TASKS:
            cells=[f"{stats['tasks'][t]['progress'][arm]['decode_ms_per_token']:.3f}" for arm in ARMS]
            cells.extend(f"{comparison(t,f,a,'split')['paired']:.4f}×"
                         for a in ("x4","draft") for f in ("decode_ns","wall_ns"))
            lines.append(f"| {t} | "+" | ".join(cells)+" |")
    return ("\n".join(lines)+"\n").encode()


_generate=archive.generate


def generate(folder,meta,build,packed):
    # The writer must archive the same controllers that validated the runs.
    for path,expected in build["drivers"].items():
        need(digest((folder/Path(path).name).read_bytes())==expected,"Different archived controller")
    return _generate(folder,meta,build,packed)


archive.name,archive.manifest,archive.replay,archive.report=name,manifest,replay,report
archive.generate=generate


def main(argv=None,folder=HERE):
    args=sys.argv[1:] if argv is None else argv
    archive.main(["--link" if a=="--base" else a for a in args],folder)


if __name__=="__main__":
    main()
