"""Check the early-stop patch, build, transcripts and target decisions offline."""
import gzip
import re
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not (HERE/"stop.py").is_file():
    sys.path[:0] = [str(HERE.parent/k) for k in ("proof","native")]
import build
import native
import stop as r
from stop import digest,need

BASE = "1ddb456db916d974c12ae93783ea0c2cc2cc310086f0374ecc276fd2140f2cf1"
PARENT = "485b78e0047725628c8c731c91906d74f04e7dae48bb619c9543b4069918ae05"
SOURCE = "88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
PATCH = "5324a2e8a4619a31d67f392f14c234289e04ff2bb6d04d6f85b43178dec07afc"
CHANGED = {"src/desktop/simple_kv.hpp","src/desktop/simple_kv.cmake","tests/simple_kv.inc"}
CASES = ("check","avx2")

ARMS = dict(direct=0,draft1=1,draft2=2,draft4=4)
TASKS = ("warm","city","cache","brief","sentence","reset")
EARLY = "llmcpu simple matched EOG "
WINDOW = "llmcpu window "


def load(name,expected):
    path = build.ROOT/"results/desktop"/name
    body = path.read_bytes()
    need(digest(body)==expected,"Changed helper "+name)
    mod = ModuleType(path.stem)
    mod.__file__ = str(path)
    exec(compile(body,str(path),"exec"),mod.__dict__)
    return mod


# Reuse the independent target-graph checker, archive writer and patch replay.
graphs = load("grammar-qwen/forecast/serve/schema_protocol.py",
              "cb5e6c5289106350d3d33a515c17d4a471177cc4f94e5f3b6e6150b1000743b8")
with patch.dict(sys.modules,{"gemv":r}):
    prior = load("avx512/q4-decode/four/collect.py",
                 "da9a33b79c80801eae8a8349107ac40185376c4e6059ef126fb4dc52c6c0822d")
archive = prior.archive
archive.CASES = CASES
archive.HERE = HERE if (HERE/"patch.py").is_file() else HERE.parent/"fix"
archive.TOOLS = ("README.md","build.py","collect.py","test_collect.py","patch.py","native.py",
                 "early.cpp","stop.py","test_stop.py")


def manifest(meta,_link,source=None,history=False):
    need(meta["base.txt"]==(BASE+"\n").encode() and digest(meta["parent.sha256"])==PARENT and
         digest(meta["source.sha256"])==SOURCE,"Unexpected source revision")
    pins = meta["launch.sha256"]
    r.identity(pins)
    files = r.table(pins)
    parent,code,before,after = (r.table(meta[k+".sha256"]) for k in ("parent","source","before","after"))
    need(len(parent)==360 and set(before)==set(after)==CHANGED and parent|after==code and
         all(parent[k]==before[k]!=after[k] for k in CHANGED),"Expected three changes")
    need(files==code|{r.BINARY:files[r.BINARY],r.DRIVER:digest(Path(r.__file__).read_bytes())},
         "Different deployment")
    delta = gzip.decompress(meta["release.patch.gz"])
    need(digest(delta)==PATCH,"Different patch")
    need(meta["native.log"]==native.expected(),"Different native checks")
    build.validate(meta["build.json"],pins)
    if source:
        r.snapshot(source.resolve(),pins)
        need(build.receipt(source.resolve(),pins)==meta["build.json"],"Changed native build")
    if history:
        prior.verify_history(BASE,parent,before,after,delta)
    return dict(base=BASE,parent=PARENT,source=SOURCE,patch=PATCH,server=files[r.BINARY],
                driver=files[r.DRIVER],launch=digest(pins),build=digest(meta["build.json"]),
                native=digest(meta["native.log"]))


def name(key,ext):
    return f"stop210-{key}.{ext}"


def replay(raw,pins):
    keys = [k for k in CASES if name(k,"json") in raw]
    need(keys and set(raw)=={name(k,e) for k in keys for e in ("json","log")},"Missing or unknown capture")
    records = {}
    for key in keys:
        doc = r.validate(raw[name(key,"json")],pins)
        need(doc["phase"]==key and r.console(doc)==raw[name(key,"log")],"Changed phase or transcript")
        records[key] = dict(originals={name(key,e):digest(raw[name(key,e)]) for e in ("json","log")},
                            summary=doc["summary"],evidence=independent(doc))
    return records


def requests(lines):
    """Split at the first prompt graph of each uncached request."""
    groups = []
    for line in lines:
        if line.startswith(graphs.VIEW) and line.split()[6:8]==["0","1"]:
            groups.append([])
        need(groups,"No initial prompt")
        groups[-1].append(line)
    need(len(groups)==len(TASKS),"Wrong request boundaries")
    return groups


def verification(lines,batches,row,cap):
    """Reconcile the sampler counts with actual deliveries and draft cache coverage."""
    marks = [s for s in lines if s.startswith(EARLY)]
    windows = [s for s in lines if s.startswith(WINDOW)]
    need(len(marks)<=1 and len(windows)==len(batches),"Wrong sampler event count")
    events = [s for s in lines if s.startswith((graphs.BATCH,EARLY,"llmcpu simple reused ",WINDOW))]
    expected,decisions = [],[]
    for (offset,(columns,count)),window in zip(batches.items(),windows,strict=True):
        verdict = re.fullmatch(r"llmcpu window ([1-9]\d*) (\d+) 1\.000000 [1-9]\d* [1-9]\d*",window)
        need(verdict,"Malformed sampler verdict")
        width,kept = map(int,verdict.groups())
        got = count+1
        terminal = offset+got==len(row["tokens"]) and row["stop"]=="eos"
        early = terminal and bool(marks)
        need(0<=kept<=width==min(cap,16-offset-1) and width+1==columns,"Incorrect target batch")
        need(got==kept+1 or terminal and got==kept==width,"Unexpected output count")
        expected.append(f"llmcpu verified batch {columns}")
        if early:
            need(got==kept+1<width and row["tokens"][-1] in (151643,151645),"Invalid early stop")
            expected.append(f"{EARLY}{got} {width}")
        expected.extend([f"llmcpu simple reused {min(kept+1,width)} {int(kept==width)}",window])
        decisions.append([width,kept,got,early])
    need(events==expected,"Mismatched target and sampler events")
    need(sum(v[0] for v in decisions)==row["draft_n"] and
         sum(v[1] for v in decisions)==row["draft_n_accepted"],"Proposal totals")
    return decisions


def independent(doc):
    """Count all target rows but compare only the score vectors that produced delivered IDs."""
    runs = doc["launches"]
    need([(e["arm"],e["cap"]) for e in runs]==list(ARMS.items()),"Launch order")
    ref = runs[0]["rows"]
    s = doc["summary"]
    output = sum(len(row["tokens"]) for row in ref)
    totals = (len(TASKS),sum(len(row["ids"]) for row in ref),output,
              sum(row["stop"]=="eos" for row in ref),output*graphs.VOCAB)
    need(tuple(s[k] for k in ("requests","prompts","outputs","eos","fp32"))==totals,"Target work")
    baseline,events = {},{}
    for run in runs:
        arm = run["arm"]
        decisions = []
        trace = run["trace"]
        for task,row,lines in zip(TASKS,run["rows"],requests(trace),strict=True):
            need(row["name"]==task and row["cache_n"]==0 and row["prompt_n"]==len(row["ids"]) and
                 row["predicted_n"]==len(row["tokens"]),"Different work")
            scores,batches = graphs.decisions(lines,len(row["ids"]),row["tokens"])
            answer = [row[k] for k in ("prompt","ids","tokens","text","stop")]+[scores]
            need(baseline.setdefault(task,answer)==answer,"Changed tokens, text, stop or scores")
            decisions.append(verification(lines,batches,row,run["cap"]))
        all_steps = [step for steps in decisions for step in steps]
        score_rows = sum(s.startswith(graphs.SCORE) for s in trace)
        expected = dict(views=sum(s.startswith(graphs.VIEW) for s in trace),
                        offered=sum(x[0] for x in all_steps),accepted=sum(x[1] for x in all_steps),
                        matched_eog=sum(x[3] for x in all_steps),score_rows=score_rows,
                        discarded=score_rows-output,bonuses=sum(w==k==n for w,k,n,_ in all_steps),
                        decisions=decisions)
        need(r.encode(s["arms"][arm])==r.encode(expected),"Incorrect verification statistics")
        need(bool(expected["matched_eog"])==(run["cap"]>1),"Expected nonfinal end tokens")
        need(run["cap"]!=1 or expected["bonuses"]>0,"Missing final-position control")
        need(decisions[0]==decisions[-1],"Reset changed the sampler verdicts")
        events[arm] = [dict(task=t,position=k+1,width=w)
                       for t,steps in zip(TASKS,decisions,strict=True) for w,k,n,early in steps if early]
    need(baseline["warm"]==baseline["reset"],"Reset differs from warm-up")
    return dict(answers=digest(r.encode({k:v[:-1] for k,v in baseline.items()})),
                scores=digest(r.encode({k:v[-1] for k,v in baseline.items()})),events=events)


def report(records):
    lines = ["# Ending a Qwen3 response inside a draft","",
             "[Method](README.md) · [Build](build.json) · [Native checks](native.log) · [Decisions](captures.json)","",
             "The 4B target generated each response directly and with up to one, two or four proposals from "
             "the 0.6B draft. Within each CPU path, all four settings agreed on input IDs, returned IDs, "
             "text, stop reasons and full vocabulary score digests at every delivered position. The last "
             "request repeated the arithmetic warm-up, including its scores. This is a correctness check.","",
             "Counts below cover one setting. Each delivered token, including a natural end token, contributes "
             "151,936 FP32 scores.","",
             "| CPU path | Log | Requests | Prompt IDs | Output IDs | Natural stops | FP32 values compared |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    labels = {"check":"Automatic","avx2":"AVX2"}
    for key,item in records.items():
        s = item["summary"]
        lines.append(f"| [{labels[key]}](raw/{name(key,'json')}.gz) | [Log](raw/{name(key,'log')}.gz) | "
                     f"{s['requests']} | {s['prompts']:,} | {s['outputs']} | {s['eos']} | {s['fp32']:,} |")
    lines += ["","## Target verification","",
              "Accepted counts proposals kept before the target decision. A matching end token before "
              "the last proposal is itself that decision. If the final proposal ends the response, "
              "the extra target token can be omitted. Unused score rows include uncommitted positions "
              "after a rejection or stop. Only rows producing delivered tokens enter the comparison.","",
              "| CPU path | Setting | Target graphs | Proposed | Accepted | Early matches | Omitted bonuses | Score rows | Unused rows |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key,item in records.items():
        for arm in ARMS:
            a = item["summary"]["arms"][arm]
            lines.append(f"| {labels[key]} | {arm} | {a['views']} | {a['offered']} | {a['accepted']} | "
                         f"{a['matched_eog']} | {a['bonuses']} | {a['score_rows']} | {a['discarded']} |")
    lines += ["","## Matched end tokens before the last proposal","",
              "Positions start at one within the current draft. The table lists each event in request order.","",
              "| CPU path | Setting | Request | End position | Proposals in batch |",
              "| --- | --- | --- | ---: | ---: |"]
    for key,item in records.items():
        for arm in ARMS:
            for e in item["evidence"]["events"][arm]:
                lines.append(f"| {labels[key]} | {arm} | {e['task']} | {e['position']} | {e['width']} |")
    return ("\n".join(lines)+"\n").encode()


archive.name,archive.manifest,archive.replay,archive.report = name,manifest,replay,report

if __name__=="__main__":
    archive.main(folder=HERE)
