"""Model-free replay of eight-slot captures using the original full-row trace parser."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"results/desktop/batching/eight/protocol.py").is_file())
PILOT=ROOT/"results/desktop/batching/eight"
sys.path.insert(0,str(PILOT))
import protocol as previous

require=previous.require
SLOTS={"solo":1,"exact":4,"pool8":8}
MODELS=previous.MODELS
SETS={
    "queue":dict(zip(previous.TASKS[:16],(8+i for i in previous.SHIFTS[:16]),strict=True)),
    "widths":dict(zip(previous.TASKS,(8+i for i in previous.SHIFTS),strict=True)),
}
EXTRA=(
    ("two","Reply with one word. What color is a clear daytime sky?",32),
    ("seasons","Give a paragraph about how each season differs.",15),
    ("result","What is 14 times 7? Reply with the number only.",32),
    ("spanish","Explica cómo cultivar tomates, paso por paso.",10),
    ("flag","In one word, is Paris in France?",32),
    ("poem","Write a five stanza poem about crossing a bridge.",14),
    ("say","Return only the word BLUE.",32),
    ("ideas","Suggest ten activities for a rainy day.",9),
)
SETS["natural"]=dict(city=32,count=11,word=32,plan=13,math=32,names=8,bool=32,days=7,
                     **{key:cap for key,_,cap in EXTRA})
ORDERS=(
    ("solo","exact","pool8"),("exact","pool8","solo"),("pool8","solo","exact"),
    ("pool8","exact","solo"),("exact","solo","pool8"),("solo","pool8","exact"),
)
CLI_INPUT=[
    {"id":"first","prompt":"What is the capital of France? Only the city.","steps":24},
    {"id":"２","prompt":"List ten planets or dwarf planets.","steps":8},
    {"prompt":"Give the number only. What is 2 + 2?","steps":16},
    {"id":-5,"prompt":"Dime el nombre de un color.","steps":12},
    {"id":0,"prompt":"List the months in order.","steps":11},
    {"id":"A","prompt":"Describe the difference between a list and tuple."},
    {"id":"B","prompt":"Name five birds.","steps":8},
    {"id":"C","prompt":"Write a story in 5 parts.","steps":9},
    {"prompt":"Spell the word Python backwards.","steps":6},
    {"id":"D","prompt":"Repeat this line.\nThe rain stopped.","steps":9},
    {"id":"last","prompt":"What is the capital of France? Only the city.","steps":24},
]
BASE_FILES={
    "tests/slot_replay.py":"3e4d167b9eef161c880b845c0b54e33dc70bbe849110d21806e1278529cc1c8a",
    "tests/slot_natural.py":"0139fd6489ad79d035915e86029d1ea124a6b4ce87eaa851bc955096e813dcf0",
    "src/desktop/slot_proof.hpp":"2f3f614c6654f654610b810a6b072dedac80e4a56a17371bfd0ff834d001017b",
    "scripts/batch_prompts.py":"976a9cae3297b8f6e5403855a7e617928a6df7615352e3ba05e8a2215d93ac56",
    "scripts/local.py":"2b359ef2ad2bae58c8e018e202c261527ff70c8be5d27710cb8ea10013d007ea",
    "src/desktop/slot_context.inc":"3678d1e7dbd6f4959568fc90206d58acb181642a4012f29ccb748cb47241a946",
    "src/desktop/slot_order.inc":"414796791e92d20ec466462d23fcb03f42eaa7bbbc6e69c4b73a30c68aeb1372",
    "src/desktop/slots.cmake":"b180e126dbd6371a8a8ae5deeb748a6b1121b575715f56ad3f22d68d9d838656",
    "src/desktop/slots.hpp":"47ab28cc3aafccb331857df71bcb76abaa3869bd16a185d9556ff421581c2b40",
}
PILOT_FILES={
    "protocol.py":"6dd25660ae93423741156295d1bcf3306f7fb6a604f7ad46324065085df4812a",
    "replay.py":"9b4c9bb80948defd942d4346f5bc78ffbff227cd988101ce5d98a31ecec10b28",
}
FILES=tuple(BASE_FILES)+(
    "scripts/bench_answers.py","scripts/bench_desktop.py","scripts/weight_cache.py",
    "scripts/check_desktop_avx2.py","src/desktop/slot_server.inc",
)


def digest(data):
    return sha256(data).hexdigest()


def sha(x):
    return type(x) is str and bool(re.fullmatch("[0-9a-f]{64}",x))


def token_hash(ids):
    return digest(json.dumps(ids,separators=(",",":")).encode())


def source_files(repo):
    hashes={key:digest((repo/key).read_bytes()) for key in FILES}
    require(all(hashes[k]==h for k,h in BASE_FILES.items()),"Pinned HTTP helpers changed")
    require({k:digest((PILOT/k).read_bytes()) for k in PILOT_FILES}==PILOT_FILES,"Pilot helper drift")
    return hashes


def payload():
    return "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in CLI_INPUT).encode()


def cli(data):
    require(data["input_sha256"]==digest(payload()),"CLI inputs")
    require([r["arm"] for r in data["commands"]]==list(SLOTS),"Missing CLI arm")
    golden=None
    for run in data["commands"]:
        rows=run["responses"]
        require(len(rows)==len(CLI_INPUT) and run["slots"]==SLOTS[run["arm"]],"CLI request count")
        require(run["output_sha256"]==digest("".join(json.dumps(r,allow_nan=False)+"\n" for r in rows).encode()),
                "CLI output bytes")
        if golden is None:
            golden=run["output_sha256"]
        require(run["output_sha256"]==golden,"CLI bytes differ")
        for i,(sent,got) in enumerate(zip(CLI_INPUT,rows,strict=True),1):
            cap=sent.get("steps",12)
            require(set(got)=={"id","prompt_tokens","generated_tokens","response","stop"} and
                    type(got["id"]) in (int,str) and got["id"]==sent.get("id",i),"CLI ordering")
            require(type(got["generated_tokens"]) is int and 1<=got["generated_tokens"]<=cap and
                    type(got["prompt_tokens"]) is int and 1<=got["prompt_tokens"]<=254-cap and
                    type(got["response"]) is str and got["stop"] in ("limit","eos","word") and
                    (got["stop"]!="limit" or got["generated_tokens"]==cap),"CLI content or budget")
        require(dict(rows[0],id=None)==dict(rows[-1],id=None),"Repeated CLI input")
    return dict(launches=3,requests=len(rows),tokens=sum(r["generated_tokens"] for r in rows),
                eos=sum(r["stop"]=="eos" for r in rows),output_sha256=golden)


def trimmed(r):
    return {key:r[key] for key in ("case","slot","output_n","prompt_n")}


def lineage(run,arm,vocab,scenario):
    slots=SLOTS[arm]
    rows=run["rows"]
    warm,reset=run["warm"],run["reset"]
    seq=[i%slots for i in range(8)]
    require([r["slot"] for r in warm]==seq and [r["slot"] for r in reset]==seq[::-1],"Probe order")
    require(all(r["case"]=="probe" and r["output_n"]==4 for r in warm+reset),"Probes")
    turns=warm+rows+reset
    trace=run["trace"]
    require(all(s.startswith("llmcpu slots ") for s in trace),"Non-score trace")
    parsed=[trimmed(r) for r in turns]
    event=previous.parse_scores(trace,parsed,arm,vocab)
    for original,seen in zip(turns,parsed,strict=True):
        require(seen["scores_sha256"]==original["scores_sha256"],"Score reconstruction")
    hist={str(k):v for k,v in event["widths"].items()}
    require(sum(event["widths"].values())==run["calls"] and event["probe_views"]==64,
            "Graph counts")
    require(hist.get("1",0)>=len(rows) and sum(int(k)*v for k,v in hist.items())==run["output_ids"],
            "Projection coverage")
    require(run["widths"]==hist and run["active_refills"]==event["active_refills"],"Report disagrees with trace")
    require(("8" in hist)==run["eight_graph"],"Eight-row dispatch marker")
    if arm!="solo" and scenario!="widths":
        require(event["active_refills"]>0,"No live replacement in score trace")
    if arm=="pool8" and scenario=="widths":
        require(all(str(w) in hist for w in (5,6,7,8)),"Incomplete width sweep")
    if arm=="pool8" and scenario=="queue":
        require(run["eight_graph"],"No eight-row score proof")


def check_time(run,slots):
    rows=run["rows"]
    finished={}
    overlap=0
    for r in rows:
        a,b,c,d=(r[k] for k in ("start","first","last","end"))
        require(all(type(x) is float and math.isfinite(x) for x in (a,b,c,d)) and
                0<=a<b<=c<=d and a>=finished.get(r["slot"],0),"Clock or slot reuse")
        if r["slot"] in finished:
            overlap+=any(p["slot"]!=r["slot"] and p["first"]<a<b<p["last"] for p in rows)
        finished[r["slot"]]=d
    require(run["wall_s"]==max(finished.values()) and run["refills"]==overlap,"Makespan or refills")
    require((slots>1)==(overlap>0),"No live HTTP replacement")


def fingerprint(r,scores=False):
    keys=("prompt_n","input_sha256","output_n","output_sha256","stop","text_sha256")
    result=tuple(r.get(k) for k in keys)
    return result+(tuple(r["scores_sha256"]),) if scores else result


def validate_run(doc,arm,run,j,reference):
    scores=doc["kind"]=="scores"
    scenario=doc["scenario"]
    expected=SETS[scenario]
    slots=SLOTS[arm]
    vocab=MODELS[doc["model"]][0]
    require(run["slots"]==slots and run["policy"]==(arm if slots>1 else None),"Policy mismatch")
    labels=run["kernels"]
    require(labels and labels==sorted(set(labels)),"Dispatch tags")
    if doc["avx2"]:
        require(any("AVX2" in s for s in labels) and not any("VNNI" in s or "AVX-512" in s for s in labels),
                "AVX2 control")
    else:
        require(any("AVX-512 VNNI" in s for s in labels),"Missing AVX-512 dispatch")
    require(run["ordered"]==(slots>1) and type(run["eight_graph"]) is bool and
            (not run["eight_graph"] or slots==8),"Ordered markers")
    rows=run["rows"]
    require(len(rows)==len(expected) and {r["case"] for r in rows}==set(expected),"Queue coverage")
    require(len({r["input_sha256"] for r in rows})==len(rows),"Duplicated prompt")
    keys=previous.rotation(list(expected),j)
    require(run["submitted"]==keys,"Input rotation")
    starts={}
    for row in rows:
        starts.setdefault(row["slot"],row["case"])
        cap=expected[row["case"]]
        require(row["prompt_n"]+cap+2<=256,"Request budget")
        if scenario=="natural":
            require(row["cap"]==cap and row["stop"] in ("limit","eos","word") and
                    1<=row["output_n"]<=cap and (row["stop"]!="limit" or row["output_n"]==cap)
                    and sha(row["text_sha256"]),"Natural termination")
        else:
            require(row["output_n"]==cap and row["stop"]=="limit","Fixed length")
    require(starts==dict(enumerate(keys[:slots])),"Initial clients")
    if scenario=="natural":
        require(any(r["stop"]=="eos" and r["output_n"]<r["cap"] for r in rows),"No natural EOS")
    total=sum(r["output_n"] for r in rows)
    require(run["output_ids"]==total and run["prompt_ids"]==sum(r["prompt_n"] for r in rows),"Counters")
    calls=run["calls"]
    require(type(calls) is int and len(rows)<=calls<=total<=len(rows)+slots*(calls-len(rows)) and
            (calls==total)==(slots==1),"No actual grouping")
    turns=run["warm"]+rows+run["reset"]
    for r in turns:
        require(type(r["slot"]) is int and 0<=r["slot"]<slots and type(r["prompt_n"]) is int and
                type(r["output_n"]) is int and 0<r["prompt_n"]<=254-r["output_n"],"Row dimensions")
        require(sha(r["input_sha256"]) and sha(r["output_sha256"]) and len(r["tokens"])==r["output_n"] and
                all(type(t) is int and 0<=t<vocab for t in r["tokens"]) and
                token_hash(r["tokens"])==r["output_sha256"],"Delivery or ID digest")
        if scores:
            require(not set(r)&{"start","first","last","end"},"Clock leaked into scores")
        else:
            require("scores_sha256" not in r,"Scores leaked into timing")
        key=r["case"]
        if key not in reference:
            require(arm=="solo","Reference ordering")
            reference[key]=fingerprint(r,scores)
        require(fingerprint(r,scores)==reference[key],"Changed delivery or logits at "+key)
    ids=[t for r in turns for t in r["tokens"]]
    require((ids==run["delivered"] if slots==1 else Counter(ids)==Counter(run["delivered"])),
            "Internal token trace")
    seq=[i%slots for i in range(8)]
    require([r["slot"] for r in run["warm"]]==seq and [r["slot"] for r in run["reset"]]==seq[::-1] and
            all(r["case"]=="probe" and r["output_n"]==4 for r in run["warm"]+run["reset"]),"Probe shape")
    if scores:
        require("wall_s" not in run,"Clocks in score proof")
        lineage(run,arm,vocab,scenario)
    else:
        require("trace" not in run and "widths" not in run,"Trace leakage")
        check_time(run,slots)


def distribution(values):
    xs=sorted(values)
    return dict(median=median(xs),p95=xs[math.ceil(.95*len(xs))-1])


def summary(doc):
    if doc["kind"]=="cli":
        return cli(doc)
    groups=doc["rounds"]
    rows=groups[0]["solo"]["rows"]
    n=sum(r["output_n"] for r in rows)
    if doc["kind"]=="scores":
        return dict(ids_per_arm=n,fp32_per_arm=n*MODELS[doc["model"]][0],
                    natural_eos=sum(r["stop"]=="eos" for r in rows),
                    widths=sorted(int(k) for k in groups[0]["pool8"]["widths"]),
                    calls={a:groups[0][a]["calls"] for a in SLOTS},
                    active_refills={a:groups[0][a]["active_refills"] for a in SLOTS})
    out={}
    for arm in SLOTS:
        runs=[g[arm] for g in groups]
        responses=[r for run in runs for r in run["rows"]]
        entry=dict(ids_s=median(n/r["wall_s"] for r in runs),wall_s=median(r["wall_s"] for r in runs),
                   calls=median(r["calls"] for r in runs),refills=median(r["refills"] for r in runs),
                   eight_marker_runs=sum(r["eight_graph"] for r in runs),
                   ttft_s=distribution([r["first"]-r["start"] for r in responses]),
                   latency_s=distribution([r["end"]-r["start"] for r in responses]),
                   completed_s=distribution([r["end"] for r in responses]))
        for ref in ("solo","exact"):
            if ref==arm:
                continue
            ratios=[g[ref]["wall_s"]/g[arm]["wall_s"] for g in groups]
            entry["vs_"+ref]=dict(median=median(ratios),wins=sum(x>1 for x in ratios),ratios=ratios)
        out[arm]=entry
    return out


def validate(doc,proof=None):
    require(doc["format"]=="eight60-1" and doc["model"] in MODELS and doc["weights"]=="repack" and
            doc["gguf_sha256"]==MODELS[doc["model"]][1] and sha(doc["server_sha256"]),"Model binding")
    require(doc["cpus"]==[0,2,4] and doc["mask"]=="0x15" and doc["ctx"]==256 and
            type(doc["avx2"]) is bool,"Worker settings")
    require(set(doc["source"])==set(FILES) and all(sha(h) for h in doc["source"].values()) and
            all(doc["source"][k]==v for k,v in BASE_FILES.items()),"Source binding")
    kind=doc["kind"]
    require(kind in ("scores","time","cli"),"Mode")
    if kind=="cli":
        require(doc["scenario"]=="cli" and not doc["avx2"],"CLI settings")
    else:
        groups=doc["rounds"]
        require(doc["scenario"] in SETS and (len(groups)==1 if kind=="scores" else
                doc["scenario"]=="queue" and len(groups) in (3,6)),"Schedule")
        ref={}
        for j,g in enumerate(groups):
            require(tuple(g)==ORDERS[j],"Launch order")
            for arm,run in g.items():
                validate_run(doc,arm,run,j,ref)
        if kind=="time":
            require(proof is not None and digest(proof)==doc["proof_sha256"],"Incompatible proof")
            p=json.loads(proof)
            require(p["kind"]=="scores" and p["scenario"]=="queue","Fixed queue reference required")
            validate(p)
            for key in ("source","cpus","mask","server_sha256","gguf_sha256","model","weights","avx2","ctx"):
                require(doc[key]==p[key],"Changed "+key)
            r=p["rounds"][0]["solo"]
            require(ref=={row["case"]:fingerprint(row) for row in r["warm"]+r["rows"]+r["reset"]},
                    "Proof and timings used different IDs")
    require(doc["summary"]==summary(doc),"Summary mismatch")
    return doc["summary"]
