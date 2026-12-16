"""Verify greedy Qwen3 chat deliveries for direct, one- and three-proposal launches."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re
from types import ModuleType

# Use the same chat template, HTTP stream, answer checks and clocks at every
# proposal limit. The prior helper also pins its own dependencies.
HERE=Path(__file__).resolve().parent
HELPER=Path("results/desktop/draft-model/two/paired/chat/trace.py")
SOURCE=next(p/HELPER for p in HERE.parents if (p/HELPER).is_file())
body=SOURCE.read_bytes()
if sha256(body).hexdigest()!="e91b40456818a7e3adb29b506c61d85c40e2b79a4299a39d388599e532bf20a6":
    raise ValueError("Changed chat protocol")
chat=ModuleType("chat_trace")
chat.__file__=str(SOURCE)
exec(compile(body,str(SOURCE),"exec"),chat.__dict__)
g,s=chat.g,chat.s
encode,digest,need,same,ledger,table=g.encode,g.digest,g.need,g.same,g.ledger,g.table
WIDTH,CPUS,COMMON,EOG,EARLY,TAGS=s.WIDTH,s.CPUS,s.COMMON,s.EOG,s.EARLY,s.TAGS
POOL,READY,ORDER,TWO=chat.POOL,chat.READY,chat.ORDER,chat.TWO
WARM,WARM_IDS,QUESTIONS,TASKS,STEPS=chat.WARM,chat.WARM_IDS,chat.QUESTIONS,chat.TASKS,chat.STEPS
request,answer,prompt=chat.request,chat.answer,chat.prompt
ARMS=dict(direct=0,one=1,three=3,quad=3)
FOUR="llmcpu Q4_K four split AVX-512 VNNI"
ROWS="llmcpu Q4_K rows AVX-512 VNNI"


def order(round_id):
    need(type(round_id) is int and 0<=round_id<=8,"Unknown round")
    return chat.order(round_id)


def contract(m,arm):
    cap=ARMS[arm]
    launch=chat.contract(m,"eager" if cap else "x4")
    if cap:
        flags=launch["flags"]
        flags[flags.index("--spec-draft-n-max")+1]=str(cap)
    if arm=="quad":
        launch["controls"]["LLMCPU_Q4_FOUR"]="1"
    return launch


def dispatch(m,e):
    """Startup alone runs the two-input kernel when enabled. Count actual windows in replay."""
    markers=e["kernels"]
    blocked=(*TAGS,"llmcpu profile","llmcpu MTP ","llmcpu DSpark ","llmcpu suffix ","llmcpu splice ",
             "llmcpu bounded greedy ","llmcpu schema ","llmcpu Q4_K GEMV ","llmcpu independent ",
             "llmcpu prefix ","llmcpu adaptive ","llmcpu Q4_K raw rows ")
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
    if wide:
        expected.append(g.MARKER)
        if e["cap"]:
            expected.append(TWO)
        if e["arm"]=="quad":
            expected.append(FOUR)
        if e["arm"]=="three":
            need(markers.count(ROWS)==1,"Missing ordinary multi-input kernel")
    selected=("llmcpu greedy ","llmcpu Q4_K tiled ","llmcpu Q4_K raw GEMV ","llmcpu Q4_K dense ",
              "llmcpu Q4_K two ","llmcpu Q4_K four ","llmcpu persistent draft","llmcpu simple ",
              "llmcpu verification order")
    same([k for k in markers if k.startswith(selected)],sorted(expected),"CPU kernels or draft startup")


def replay(row,events,cap,timed):
    """Rebuild each target pass, including shortened windows and early stops."""
    def take(expected):
        actual=next(events,None)
        need(actual==expected,f"{row['name']} expected {expected}, got {actual}")

    n,tokens=len(row["ids"]),row["tokens"]
    counts=dict(views=0,offered=0,accepted=0,score_rows=0,discarded=0,decisions=[],
                draft_us=0,verify_us=0,bonuses=0,matched_eog=0,four=0)
    committed=[]
    sent=0
    while sent<len(tokens):
        pp=int(sent==0)
        # One position must remain available for the target's bonus.
        # Only the declared limit can narrow a pass before the stop.
        width=0 if pp else min(cap,row["cap"]-sent-1)
        pos=n-1+sent
        count=n if pp else width+1
        counts["views"]+=1
        if not timed:
            take(f"llmcpu slots view 0 {count} 0 {0 if pp else pos} {pp} {width+1} {n*pp}")
        if width:
            take(f"llmcpu verified batch {width+1}")
            counts["four"]+=int(width==3)
        scores=[]
        if not timed:
            for j in range(width+1):
                match=re.fullmatch(f"llmcpu slots scores 0 {pos+j} {pp} {WIDTH} ([0-9a-f]{{64}})",next(events,""))
                need(match,"Target score position, vocabulary or digest")
                scores.append(match[1])
        delivered=1
        if width:
            reuse=next(events,"")
            marker=reuse if reuse.startswith(EARLY) else None
            if marker:
                reuse=next(events,"")
            verdict=re.fullmatch(rf"llmcpu window {width} ([0-9]) 1\.000000 ([1-9][0-9]*) ([1-9][0-9]*)",
                                 next(events,""))
            need(verdict and int(verdict[1])<=width,"Sampler verdict or speculative interval")
            kept=int(verdict[1])
            same(reuse,f"llmcpu simple reused {min(kept+1,width)} {int(kept==width)}","Draft KV coverage")
            delivered=min(kept+1,len(tokens)-sent)
            terminal=sent+delivered==len(tokens) and tokens[-1] in EOG
            # A matched EOG on the last proposal withholds the bonus.
            # Earlier matches count as target decisions and have no bonus.
            if delivered<kept+1:
                need(terminal and delivered==kept==width,"Missing delivery without a terminal bonus")
                counts["bonuses"]+=1
            if marker:
                need(terminal and delivered==kept+1<width and marker==f"{EARLY}{delivered} {width}",
                     "Wrong matched EOG position or width")
                counts["matched_eog"]+=1
            counts["offered"]+=width
            counts["accepted"]+=kept
            counts["decisions"].append([width,kept,delivered,bool(marker)])
            counts["draft_us"]+=int(verdict[2])
            counts["verify_us"]+=int(verdict[3])
        for token in tokens[sent:sent+delivered]:
            take(f"llmcpu delivered {token}")
        if not timed:
            committed.extend(scores[:delivered])
            counts["score_rows"]+=len(scores)
            counts["discarded"]+=len(scores)-delivered
        sent+=delivered
    same([row["draft_n"],row["draft_n_accepted"]],[counts["offered"],counts["accepted"]],"Server draft totals")
    need(counts["views"]==len(tokens)-counts["accepted"]+counts["bonuses"],"Target call count")
    if timed:
        c=row["clock"]
        need((counts["draft_us"]+counts["verify_us"])*1000<=c["end_ns"]-c["start_ns"]+2_000_000,
             "Speculative intervals exceed request")
    else:
        need(len(committed)==len(tokens) and counts["score_rows"]==counts["views"]+counts["offered"],
             "Unverified delivery or missing target rows")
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
    lines=e["trace"]
    need(type(lines) is list and all(type(k) is str for k in lines),"Trace fields")
    dispatch(m,e)
    events=iter(lines)
    replies,decisions,counts={},{},[]
    for row,name in zip(e["rows"],order(e["round"]),strict=True):
        output=answer(row,name,timed)
        committed,c=replay(row,events,cap,timed)
        need(cap<3 or c["four"]>0,"No full four-position check for "+name)
        counts.append(c)
        record=dict(answer=output,scores=committed)
        if name=="reset":
            same(record,replies["warm"],"Reset output or scores")
            same(c["decisions"],decisions["warm"],"Reset proposal decisions")
        else:
            replies[name]=record
            decisions[name]=c["decisions"]
    need(next(events,None) is None,"Extra trace records")

    if not timed and arm=="direct" and not answers:
        answers.update(deepcopy(replies))
    for name,record in replies.items():
        need(name in answers,"Missing direct reference")
        expected=answers[name]
        same(record["answer"],expected["answer"],"IDs or text changed on "+name)
        if not timed:
            same(record["scores"],expected["scores"],"Target score drift on "+name)
    if cap:
        # Only the plain three-proposal run establishes the reference
        # decisions for the four-input specialization.
        key="one" if cap==1 else "three"
        if not timed and arm==key and key not in answers:
            answers[key]=deepcopy(decisions)
        same(decisions,answers.get(key),"Draft decisions changed")
    return counts
