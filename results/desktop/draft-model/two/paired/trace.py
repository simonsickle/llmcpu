"""Check Qwen3 one-proposal traces, including the exact location of deferred draft calls."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from types import ModuleType

# Both experiments use the same uncached inputs, stop policy, target score
# positions, client clocks and one-proposal verdicts. Keep one replay of these.
HERE=Path(__file__).resolve().parent
HELPER=Path("results/desktop/draft-model/two/trace.py")
SOURCE=next(p/HELPER for p in HERE.parents if (p/HELPER).is_file())
body=SOURCE.read_bytes()
if sha256(body).hexdigest()!="048cf4014e34f1ca3fc96f64da9a49aa0a2f14131a75e2310a1f2a0c4e48c1c5":
    raise ValueError("One-proposal helper changed")
base=ModuleType("one_proposal")
base.__file__=str(SOURCE)
exec(compile(body,str(SOURCE),"exec"),base.__dict__)
g,s=base.g,base.s
encode,digest,need,same,ledger,table=g.encode,g.digest,g.need,g.same,g.ledger,g.table
WIDTH,CPUS,COMMON=s.WIDTH,s.CPUS,s.COMMON
POOL,READY,ORDER,TWO=s.POOL,s.READY,s.ORDER,base.TWO
WARM,QUESTIONS,STEPS,IDS=base.WARM,base.QUESTIONS,base.STEPS,base.IDS
request=base.request
ARMS=dict(x4=0,eager=1,paired=1)
PAIRED="llmcpu simple paired"
ENABLED="llmcpu simple pair enabled"
TAGS=(*base.TAGS,PAIRED)


def contract(m,arm):
    launch=base.contract(m,"split" if ARMS[arm] else "x4")
    if arm=="paired":
        launch["controls"]["LLMCPU_SIMPLE_PAIR"]="1"
    return launch


def dispatch(m,e):
    markers=e["kernels"]
    need(type(markers) is list and all(type(line) is str and not line.startswith(PAIRED) for line in markers)
         and markers==sorted(markers),"Malformed dispatch or misplaced pair event")
    same(markers.count(ENABLED),int(e["arm"]=="paired"),"Draft pairing startup")
    # Both draft arms must use the same two-input CPU path. After checking
    # the additional marker, validate all the other dispatch messages.
    base.dispatch(m,dict(arm="split" if e["cap"] else "x4",cap=e["cap"],
                         kernels=[line for line in markers if line!=ENABLED]))


def pair_positions(lines):
    """Return the cumulative number of delivered IDs at each paired draft."""
    positions=[]
    delivered=0
    for i,line in enumerate(lines):
        if line==PAIRED:
            need(i>0 and lines[i-1].startswith("llmcpu delivered "),"Misplaced paired draft")
            positions.append(delivered)
        elif line.startswith("llmcpu delivered "):
            delivered+=1
    return positions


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
    events=(line for line in lines if line!=PAIRED)
    replies,decisions,counts={},{},[]
    expected_pairs=[]
    offset=0
    for row,name in zip(e["rows"],QUESTIONS,strict=True):
        output=base.answer(row,name,timed)
        committed,c=base.replay(row,events,cap,timed)
        # One ID comes from prefill. Following a full match the next draft
        # handles both the confirmed proposal and the bonus. A final match
        # has no following proposal, even if one direct target call remains.
        c["paired"]=0
        if arm=="paired":
            sent=1
            for kept in c["decisions"][:-1]:
                sent+=1+kept
                if kept:
                    expected_pairs.append(offset+sent)
                    c["paired"]+=1
        offset+=len(row["tokens"])
        counts.append(c)
        record=dict(answer=output,scores=committed)
        if name=="reset":
            same(record,replies["warm"],"Reset output or scores")
            same(c["decisions"],decisions["warm"],"Reset proposal decisions")
        else:
            replies[name]=record
            decisions[name]=c["decisions"]
    need(next(events,None) is None,"Extra trace records")
    same(pair_positions(lines),expected_pairs,"Paired draft positions")

    # Each ISA uses its own direct x4 scores. Timed launches must replay the
    # diagnostic answers and decisions without collecting any score hashes.
    if not timed and arm=="x4" and not answers:
        answers.update(deepcopy(replies))
    for name,record in replies.items():
        need(name in answers,"Missing direct reference")
        expected=answers[name]
        same(record["answer"],expected["answer"],"IDs or text changed on "+name)
        if not timed:
            same(record["scores"],expected["scores"],"Target score drift on "+name)
    if cap:
        if not timed and arm=="eager" and "draft" not in answers:
            answers["draft"]=deepcopy(decisions)
        same(decisions,answers.get("draft"),"Draft decisions changed")
    return counts
