"""Replay target deliveries and one- or three-token choices from the last 16 observed verdicts."""
from collections import deque
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re
from types import ModuleType

# Keep the same protocol, sampling checks and startup controls as the
# earlier width study. This module owns an isolated copy of the chat helper.
HERE=Path(__file__).resolve().parent
HELPER=Path("results/desktop/draft-model/two/widths/trace.py")
SOURCE=next(p/HELPER for p in HERE.parents if (p/HELPER).is_file())
body=SOURCE.read_bytes()
if sha256(body).hexdigest()!="0173d45f6417f0ea5ea4883872dc0fbf9bc11a587b8c5cb4951d34f32e4b8710":
    raise ValueError("Changed width protocol")
base=ModuleType("width_trace")
base.__file__=str(SOURCE)
exec(compile(body,str(SOURCE),"exec"),base.__dict__)
g,s,chat=base.g,base.s,base.chat
encode,digest,need,same,ledger,table=g.encode,g.digest,g.need,g.same,g.ledger,g.table
WIDTH,CPUS,COMMON,EOG,EARLY=s.WIDTH,s.CPUS,s.COMMON,s.EOG,s.EARLY
POOL,READY,ORDER,TWO,FOUR=base.POOL,base.READY,base.ORDER,base.TWO,base.FOUR
WARM,WARM_IDS,TASKS,STEPS=chat.WARM,chat.WARM_IDS,chat.TASKS,chat.STEPS
request,answer,prompt,order=chat.request,chat.answer,chat.prompt,base.order
ADAPT="llmcpu simple adapt "
TAGS=(*base.TAGS,ADAPT)
ARMS=dict(direct=0,one=1,quad=3,adaptive=3)
QUESTIONS=chat.QUESTIONS=dict(
    warm=WARM,
    advice=("Give two reasons a metal spoon feels colder than a wooden spoon in the same room. "
            "Use everyday language in three short sentences."),
    python=("Write a Python function named clamp that accepts value, low and high. Return value "
            "restricted to the inclusive interval from low to high. Use min and max. Return code only "
            "with no Markdown."),
    records=("Convert the following readings to a single JSON object, mapping each sensor ID to its "
             "reading as a number. Use no Markdown.\n"
             "WEST 71\nEAST 68\nNORTH 72\nSOUTH 70\nLOBBY 64\nROOF 43\nTOWER 51\nBRIDGE 60"),
    translation=("Translate this notice into Spanish. Keep the times and platform number. Output only "
                 "the translation.\nThe train to Valencia leaves from platform 6 at 08:45. Please arrive "
                 "by 08:30 and bring your ticket. You can buy a coffee at the station."),
    reset=WARM)


def contract(m,arm):
    need(arm in ARMS,"Unknown setting")
    if arm!="adaptive":
        return base.contract(m,arm)
    launch=base.contract(m,"quad")
    launch["controls"]["LLMCPU_SIMPLE_ADAPT"]="1"
    return launch


def dispatch(m,e):
    # Both three-guess settings require the four-input kernel on AVX-512.
    # Each must actually verify four positions on the measured workload.
    base.dispatch(m,dict(e,arm="quad") if e["arm"]=="adaptive" else e)


def choice(history,available):
    """Compare 1+p² with 1.5, using uniform pseudocounts and integer products."""
    if available<1:
        return 0
    h,n=sum(history),len(history)
    return 3 if available>=3 and 2*(h+1)**2>(n+2)**2 else 1


def replay(row,events,cap,timed,adaptive=False):
    """Rebuild each target pass, including shortened windows and early stops."""
    def take(expected):
        actual=next(events,None)
        need(actual==expected,f"{row['name']} expected {expected}, got {actual}")

    n,tokens=len(row["ids"]),row["tokens"]
    counts=dict(views=0,offered=0,accepted=0,score_rows=0,discarded=0,decisions=[],
                draft_us=0,verify_us=0,bonuses=0,matched_eog=0,four=0)
    committed=[]
    history=deque(maxlen=16)
    sent=0
    while sent<len(tokens):
        pp=int(sent==0)
        # One position must remain available for the target's bonus.
        # The controller cannot see the eventual stopping point.
        width=0 if pp else min(cap,row["cap"]-sent-1)
        if adaptive and width:
            width=choice(history,width)
            take(f"{ADAPT}{sum(history)} {len(history)} {width}")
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
            if adaptive:
                # Only the prefix through the first miss was observed.
                history.extend([1]*kept)
                if kept<width:
                    history.append(0)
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
        committed,c=replay(row,events,cap,timed,arm=="adaptive")
        need(arm!="quad" or c["four"]>0,"No full four-position check for "+name)
        counts.append(c)
        record=dict(answer=output,scores=committed)
        if name=="reset":
            same(record,replies["warm"],"Reset output or scores")
            same(c["decisions"],decisions["warm"],"Reset proposal decisions")
        else:
            replies[name]=record
            decisions[name]=c["decisions"]
    need(next(events,None) is None,"Extra trace records")

    if arm=="adaptive":
        widths={d[0] for name in TASKS for d in decisions[name]}
        need(widths=={1,3},"Missing adaptive width on measured chats")
    if not timed and arm=="direct" and not answers:
        answers.update(deepcopy(replies))
    for name,record in replies.items():
        need(name in answers,"Missing direct reference")
        expected=answers[name]
        same(record["answer"],expected["answer"],"IDs or text changed on "+name)
        if not timed:
            same(record["scores"],expected["scores"],"Target score drift on "+name)
    if cap:
        if not timed and arm not in answers:
            answers[arm]=deepcopy(decisions)
        same(decisions,answers.get(arm),"Draft decisions changed")
    return counts
