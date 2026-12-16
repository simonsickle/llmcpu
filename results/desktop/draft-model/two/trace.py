"""Raw completion requests and offline replay for one-proposal Qwen3 verification."""
from copy import deepcopy
from hashlib import sha256
from math import isfinite
from pathlib import Path
import re
import time
from types import ModuleType

HERE=Path(__file__).resolve().parent
HELPER=Path("results/desktop/draft-model/early-stop/stop.py")
STOP=next(p/HELPER for p in HERE.parents if (p/HELPER).is_file())
body=STOP.read_bytes()
if sha256(body).hexdigest()!="5f6eb7cc6f03a8357dd52dde84e5e8dd3b2169c718b7d38f71a6fe5671f09013":
    raise ValueError("Changed early-stop helper")
s=ModuleType("draft_stop")
s.__file__=str(STOP)
exec(compile(body,str(STOP),"exec"),s.__dict__)
g=s.g
encode,digest,need,same,ledger,table=g.encode,g.digest,g.need,g.same,g.ledger,g.table
WIDTH,CPUS,TAGS,COMMON=s.WIDTH,s.CPUS,s.TAGS,s.COMMON
POOL,READY,ORDER=s.POOL,s.READY,s.ORDER
ARMS=dict(plain=0,x4=0,draft=1,split=1)
TWO="llmcpu Q4_K two split AVX-512 VNNI"

# Raw prompts from scripts/bench_draft_model.py and scripts/bench_desktop.py
# in the sealed source. Pin the Qwen3 target tokenizer output independently.
WARM="Give one example of a city in France.\n\nAn example is"
QUESTIONS=dict(
    warm=WARM,
    prose=("Write a practical guide to investigating intermittent slow queries in a database. "
           "Explain each step and include concrete examples.\n\nA practical guide"),
    code='def merge_sorted(left, right):\n    """Merge two sorted iterables without modifying either."""\n    ',
    copy=("Repeat this passage exactly.\n\nThe migration guide recommends that developers upgrade the database "
          "before deploying the new version of the service. Start by backing up the production database. "
          "Next, apply the migration script and confirm that the new tables exist. Finally, restart the service "
          "and check the logs.\n\nThe migration guide recommends that"),
    reset=WARM)
STEPS=dict(warm=6,prose=48,code=48,copy=48,reset=6)
IDS=dict(
    warm=[35127,825,3110,315,264,3283,304,9625,382,2082,3110,374],
    prose=[7985,264,14976,8474,311,23890,74468,6301,19556,304,264,4625,13,81917,1817,3019,
           323,2924,14175,10295,382,32,14976,8474],
    code=[750,10880,41277,17671,11,1290,982,262,4210,52096,1378,10615,5367,4788,2041,46041,2987,14442,257],
    copy=[38718,419,21085,6896,382,785,11906,8474,39812,429,13402,13910,279,4625,1573,60317,279,501,
          2319,315,279,2473,13,5145,553,24668,705,279,5670,4625,13,9295,11,3796,279,11906,5316,323,
          7683,429,279,501,12632,3000,13,17375,11,17024,279,2473,323,1779,279,18422,382,785,11906,
          8474,39812,429])
IDS["reset"]=IDS["warm"]


def contract(m,arm):
    launch=s.contract(m,"draft1" if ARMS[arm] else "direct")
    env=launch["controls"]
    if arm!="plain":
        env["LLMCPU_Q4_GEMV4"]="1"
    if arm=="split":
        env["LLMCPU_Q4_TWO"]="split"
    if m["timed"]:
        del env["LLMCPU_TEST_SLOT_LOGITS"]
    return launch


def check_clock(c,n):
    need(type(c) is dict and set(c)=={"start_ns","arrivals_ns","end_ns","prompt_ms","predicted_ms"},
         "Missing request clock")
    start,times,end=c["start_ns"],c["arrivals_ns"],c["end_ns"]
    need(type(times) is list and len(times)==n and all(type(t) is int for t in (start,*times,end))
         and 0<start<times[0]<times[-1]<end and times==sorted(times),"Client token timestamps")
    prompt,decode=c["prompt_ms"],c["predicted_ms"]
    need(all(type(t) in (int,float) and 0<t<1e12 and isfinite(t) for t in (prompt,decode))
         and prompt<=(times[0]-start)/1e6+2 and prompt+decode<=(end-start)/1e6+2,
         "Server durations exceed the client request")


def answer(row,name,timed):
    need(type(row) is dict and set(row)=={"name","prompt","ids","tokens","text","text_sha256","stop",
         "prompt_n","cache_n","cap","ignore_eos","predicted_n","draft_n","draft_n_accepted","clock"},
         "Response fields")
    n=STEPS[name]
    same([row["name"],row["prompt"],row["ids"]],[name,QUESTIONS[name],IDS[name]],"Raw prompt or order")
    same([row[k] for k in ("prompt_n","cache_n","cap","ignore_eos","predicted_n","stop")],
         [len(IDS[name]),0,n,True,n,"limit"],"Uncached prompt, output length or stop")
    tokens,text=row["tokens"],row["text"]
    need(type(tokens) is list and len(tokens)==n and all(type(t) is int and 0<=t<WIDTH for t in tokens),
         "Output token IDs")
    need(type(text) is str and text.strip() and digest(text.encode())==row["text_sha256"],"Output text or digest")
    if timed:
        check_clock(row["clock"],n)
    else:
        need(row["clock"] is None,"Unexpected diagnostic timing")
    return {k:v for k,v in row.items() if k not in ("name","draft_n","draft_n_accepted","clock")}


def request(local,client,name,timed):
    prompt=QUESTIONS[name]
    ids=client.json("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"]
    same(ids,IDS[name],"Unexpected tokenizer output")
    data=dict(id_slot=0,prompt=ids,n_predict=STEPS[name],seed=1,temperature=0,cache_prompt=False,
              ignore_eos=True,return_tokens=True)
    tokens,fragments,arrivals,final=[],[],[],None
    # local.events stamps each SSE line with perf_counter before parsing it.
    # The interval includes waiting for completion but excludes tokenization.
    if timed:
        start=time.perf_counter_ns()
    for when,part in local.events(client,"/completion",data):
        need(final is None and part["index"]==0 and part["id_slot"] in (-1,0) and
             type(part["tokens"]) is list and len(part["tokens"])<=1,"Stream association or grouping")
        if timed and part["tokens"]:
            arrivals.append(round(when*1e9))
        tokens.extend(part["tokens"])
        fragments.append(part["content"])
        if part["stop"]:
            final=part
    if timed:
        end=time.perf_counter_ns()
    need(final and final["id_slot"]==0 and not final["truncated"],"Incomplete response")
    settings,t=final["generation_settings"],final["timings"]
    need(settings["temperature"]==0 and settings["seed"]==1 and not settings["backend_sampling"],"Wrong sampler")
    clock=dict(start_ns=start,arrivals_ns=arrivals,end_ns=end,prompt_ms=t["prompt_ms"],
               predicted_ms=t["predicted_ms"]) if timed else None
    text="".join(fragments)
    row=dict(name=name,prompt=prompt,ids=ids,tokens=tokens,text=text,text_sha256=digest(text.encode()),
             stop=final["stop_type"],prompt_n=t["prompt_n"],cache_n=t.get("cache_n",0),
             cap=settings["n_predict"],ignore_eos=settings["ignore_eos"],predicted_n=t["predicted_n"],
             draft_n=t.get("draft_n",0),draft_n_accepted=t.get("draft_n_accepted",0),clock=clock)
    answer(row,name,timed)
    return row


def dispatch(m,e):
    markers=e["kernels"]
    blocked=(*TAGS,"llmcpu profile","llmcpu MTP ","llmcpu DSpark ","llmcpu suffix ","llmcpu splice ",
             "llmcpu bounded greedy ","llmcpu schema ","llmcpu Q4_K GEMV ","llmcpu independent ",
             "llmcpu prefix ","llmcpu adaptive ")
    need(type(markers) is list and all(type(k) is str and k.isascii() and k.isprintable() and
         k.startswith("llmcpu ") and not k.startswith(blocked) and not k.endswith("rollback, no probe")
         for k in markers) and markers==sorted(markers),"Unexpected dispatch")
    wide=not m["avx2"]
    if not wide:
        need(not any("AVX-512" in k or "VNNI" in k for k in markers),"Wide fallback dispatch")
    isa="AVX-512 VNNI" if wide else "AVX2"
    expected=["llmcpu greedy AVX2",f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2","llmcpu Q4_K raw GEMV "+isa]
    if e["cap"]:
        expected.extend([POOL,READY,ORDER])
    if wide and e["arm"]!="plain":
        expected.append(g.MARKER)
    if wide and e["arm"]=="draft":
        need("llmcpu Q4_K rows AVX-512 VNNI" in markers,"Missing baseline multi-input product")
    if wide and e["arm"]=="split":
        expected.append(TWO)
    selected=("llmcpu greedy ","llmcpu Q4_K tiled ","llmcpu Q4_K raw GEMV ","llmcpu Q4_K dense ",
              "llmcpu Q4_K two ","llmcpu persistent draft","llmcpu simple ","llmcpu verification order")
    same([k for k in markers if k.startswith(selected)],sorted(expected),"CPU kernels or draft startup")


def replay(row,events,cap,timed):
    """Rebuild one prompt, speculative windows, then any final singleton."""
    def take(expected):
        actual=next(events,None)
        need(actual==expected,f"{row['name']} expected {expected}, got {actual}")

    n,tokens=len(row["ids"]),row["tokens"]
    counts=dict(views=0,offered=0,accepted=0,score_rows=0,discarded=0,decisions=[],draft_us=0,verify_us=0)
    committed=[]
    sent=0
    while sent<len(tokens):
        pp=int(sent==0)
        # The prefill returns one target ID. A draft needs a second
        # available output position for the target's continuation.
        width=cap if 0<sent<len(tokens)-1 else 0
        pos=n-1+sent
        count=n if pp else width+1
        if not timed:
            take(f"llmcpu slots view 0 {count} 0 {0 if pp else pos} {pp} {width+1} {n*pp}")
            counts["views"]+=1
        if width:
            take("llmcpu verified batch 2")
        scores=[]
        if not timed:
            for j in range(width+1):
                match=re.fullmatch(f"llmcpu slots scores 0 {pos+j} {pp} {WIDTH} ([0-9a-f]{{64}})",next(events,""))
                need(match,"Target score position, vocabulary or digest")
                scores.append(match[1])
        kept=0
        if width:
            reuse=next(events,"")
            v=re.fullmatch(r"llmcpu window 1 ([01]) 1\.000000 ([1-9][0-9]*) ([1-9][0-9]*)",next(events,""))
            need(v,"Sampler verdict or speculative interval")
            kept=int(v[1])
            same(reuse,f"llmcpu simple reused 1 {kept}","Draft KV coverage")
            counts["offered"]+=1
            counts["accepted"]+=kept
            counts["decisions"].append(kept)
            counts["draft_us"]+=int(v[2])
            counts["verify_us"]+=int(v[3])
        for token in tokens[sent:sent+1+kept]:
            take(f"llmcpu delivered {token}")
        if not timed:
            # On a mismatch, the second score vector belongs to the
            # discarded branch and cannot certify a delivered token.
            counts["score_rows"]+=len(scores)
            counts["discarded"]+=width-kept
            committed.extend(scores[:1+kept])
        sent+=1+kept
    same([row["draft_n"],row["draft_n_accepted"]],[counts["offered"],counts["accepted"]],"Server draft totals")
    if timed:
        c=row["clock"]
        need((counts["draft_us"]+counts["verify_us"])*1000<=c["end_ns"]-c["start_ns"]+2_000_000,
             "Speculative intervals exceed client request")
    else:
        need(len(committed)==len(tokens),"Unverified delivery")
    return committed,counts


def verify_launch(m,e,arm,answers):
    need(type(e) is dict and set(e)=={"round","place","arm","cap","flags","controls","affinity","slot",
         "exit_status","kernels","trace","rows"} and type(e["exit_status"]) is int and e["exit_status"] in (0,-15)
         and type(e["rows"]) is list and len(e["rows"])==len(QUESTIONS),"Launch fields or exit")
    cap,timed=ARMS[arm],m["timed"]
    slot=dict(id=0,n_ctx=2048,is_processing=False,speculative=bool(cap))
    if cap:
        slot["llmcpu_simple_kv"]=True
    same([e["arm"],e["cap"],e["affinity"],e["slot"]],[arm,cap,CPUS,slot],"Slot or CPU affinity")
    same({k:e[k] for k in ("flags","controls")},contract(m,arm),"Launcher evidence")
    dispatch(m,e)
    lines=e["trace"]
    need(type(lines) is list and all(type(k) is str for k in lines),"Trace fields")
    events=iter(lines)
    replies,decisions,counts={},{},[]
    for row,name in zip(e["rows"],QUESTIONS,strict=True):
        output=answer(row,name,timed)
        committed,c=replay(row,events,cap,timed)
        counts.append(c)
        record=dict(answer=output,scores=committed)
        if name=="reset":
            same(record,replies["warm"],"Reset output or scores")
            same(c["decisions"],decisions["warm"],"Reset proposal decisions")
        else:
            replies[name]=record
            decisions[name]=c["decisions"]
    need(next(events,None) is None,"Extra trace records")

    # Each ISA starts from its own score-checked plain launch. The timed
    # launches must replay those IDs and the checked draft verdicts.
    if not timed and arm=="plain" and not answers:
        answers.update(deepcopy(replies))
    for name,record in replies.items():
        need(name in answers,"Missing plain reference")
        expected=answers[name]
        same(record["answer"],expected["answer"],"IDs or text changed on "+name)
        if not timed:
            same(record["scores"],expected["scores"],"Target score drift on "+name)
    if cap:
        if not timed and arm=="draft" and "draft" not in answers:
            answers["draft"]=deepcopy(decisions)
        same(decisions,answers.get("draft"),"Draft decisions changed")
    return counts
