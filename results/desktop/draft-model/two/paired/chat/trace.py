"""Reconstruct Qwen3 chat requests, one-token decisions and deferred cache updates."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import re
import time
from types import ModuleType

# Keep the exact launcher and dispatcher checks from the fixed-length trial.
HERE=Path(__file__).resolve().parent
HELPER=Path("results/desktop/draft-model/two/paired/trace.py")
SOURCE=next(p/HELPER for p in HERE.parents if (p/HELPER).is_file())
body=SOURCE.read_bytes()
if sha256(body).hexdigest()!="0131b0673212000b93e1ca04912ef00b0bdc21f7fed4c08ed123f46b65ef8735":
    raise ValueError("Paired draft helper changed")
base=ModuleType("paired_trace")
base.__file__=str(SOURCE)
exec(compile(body,str(SOURCE),"exec"),base.__dict__)
g,s=base.g,base.s
encode,digest,need,same,ledger,table=g.encode,g.digest,g.need,g.same,g.ledger,g.table
WIDTH,CPUS,COMMON,EOG=s.WIDTH,s.CPUS,s.COMMON,s.EOG
POOL,READY,ORDER,TWO=base.POOL,base.READY,base.ORDER,base.TWO
ARMS,PAIRED,ENABLED,TAGS=base.ARMS,base.PAIRED,base.ENABLED,base.TAGS
contract,dispatch,check_clock=base.contract,base.dispatch,base.base.check_clock
WARM=s.QUESTIONS["warm"]
TASKS=("advice","python","records","translation")
QUESTIONS=dict(
    warm=WARM,
    advice=("Why do bread recipes ask you to let the dough rest? Explain in three sentences for someone "
            "baking for the first time."),
    python=("Write a Python function called longest_word that takes a list of strings. Return the first "
            "longest string, or an empty string when the list is empty. Output code only."),
    records=("Convert these rows to one JSON object mapping each station code to its elevation in meters. "
             "Values must be numbers. Return the object without a Markdown fence.\n"
             "LARK 486\nALTO 1250\nBRIM 328\nPINE 961\nSAND 13\nLAKE 238"),
    translation=("Translate this memo to Spanish. Keep both times and the room number. Give only the translation.\n"
                 "The workshop begins at 09:30 in room 214. Please bring your notebook. We will take a short "
                 "break at 10:45 and then compare the sketches in pairs."),
    reset=WARM)
STEPS=dict(warm=16,**dict.fromkeys(TASKS,96),reset=16)
WARM_IDS=[151644,872,198,3838,374,220,17,5519,220,17,30,21806,448,825,1372,13,151645,198,151644,77091,198]


def order(round_id):
    need(type(round_id) is int and 0<=round_id<=12,"Unknown round")
    shift=(round_id-1)%len(TASKS) if round_id else 0
    return ("warm",*TASKS[shift:],*TASKS[:shift],"reset")


def prompt(name):
    return "<|im_start|>user\n"+QUESTIONS[name]+"<|im_end|>\n<|im_start|>assistant\n"


def inputs(name,ids):
    # The same model renders and tokenizes each turn independently. Check
    # the chat envelope before comparing all IDs against the direct run.
    need(type(ids) is list and 8<len(ids)<=512 and
         all(type(t) is int and 0<=t<WIDTH for t in ids) and
         ids[:3]==WARM_IDS[:3] and ids[-5:]==WARM_IDS[-5:] and
         not any(t in (*EOG,151644) for t in ids[3:-5]),"Invalid chat input IDs")
    if name in ("warm","reset"):
        same(ids,WARM_IDS,"Arithmetic prompt IDs")


def answer(row,name,timed):
    need(type(row) is dict and set(row)=={"name","prompt","ids","tokens","text","text_sha256","stop",
         "prompt_n","cache_n","cap","ignore_eos","predicted_n","draft_n","draft_n_accepted","clock"},
         "Response fields")
    same([row["name"],row["prompt"]],[name,prompt(name)],"Wrong rendered prompt or order")
    inputs(name,row["ids"])
    tokens,text=row["tokens"],row["text"]
    limit=STEPS[name]
    need(type(tokens) is list and 1<len(tokens)<=limit and
         all(type(t) is int and 0<=t<WIDTH for t in tokens) and not any(t in EOG for t in tokens[:-1]),
         "Output IDs or internal end token")
    eos=tokens[-1] in EOG
    same([row[k] for k in ("prompt_n","cache_n","cap","ignore_eos","predicted_n","stop")],
         [len(row["ids"]),0,limit,False,len(tokens),"eos" if eos else "limit"],"Prompt, length or stop")
    need(eos or len(tokens)==limit,"Early termination without EOG")
    need(type(text) is str and text.strip() and digest(text.encode())==row["text_sha256"],"Text or digest")
    if name in ("warm","reset"):
        same([tokens,text],[[19,151645],"4"],"Expected arithmetic answer and EOS")
    if timed:
        check_clock(row["clock"],len(tokens))
    else:
        need(row["clock"] is None,"Unexpected diagnostic timing")
    return {k:v for k,v in row.items() if k not in ("name","draft_n","draft_n_accepted","clock")}


def request(local,client,name,timed):
    chat=local.chat_template(client,local.user_turn([],QUESTIONS[name]),False)
    same(chat,dict(messages=[dict(role="user",content=QUESTIONS[name])],reasoning_effort="none"),"Chat request")
    rendered=client.json("/apply-template",chat)["prompt"]
    same(rendered,prompt(name),"Unexpected chat template")
    ids=client.json("/tokenize",dict(content=rendered,add_special=True,parse_special=True))["tokens"]
    inputs(name,ids)
    data=dict(id_slot=0,prompt=ids,n_predict=STEPS[name],seed=1,temperature=0,cache_prompt=False,
              ignore_eos=False,return_tokens=True)
    tokens,fragments,arrivals,final=[],[],[],None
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
    row=dict(name=name,prompt=rendered,ids=ids,tokens=tokens,text=text,text_sha256=digest(text.encode()),
             stop=final["stop_type"],prompt_n=t["prompt_n"],cache_n=t.get("cache_n",0),
             cap=settings["n_predict"],ignore_eos=settings["ignore_eos"],predicted_n=t["predicted_n"],
             draft_n=t.get("draft_n",0),draft_n_accepted=t.get("draft_n_accepted",0),clock=clock)
    answer(row,name,timed)
    return row


def replay(row,events,cap,timed,paired=False):
    """Match real deliveries against target rows and verify each draft-cache operation."""
    def take(expected):
        actual=next(events,None)
        need(actual==expected,f"{row['name']} expected {expected}, got {actual}")

    n,tokens=len(row["ids"]),row["tokens"]
    counts=dict(views=0,offered=0,accepted=0,score_rows=0,discarded=0,decisions=[],
                draft_us=0,verify_us=0,paired=0,bonuses=0)
    committed=[]
    sent=0
    while sent<len(tokens):
        pp=int(sent==0)
        # Natural stops are unknown to the scheduler. It sees the budget
        # still available, including room for the target's bonus token.
        width=cap if 0<sent<row["cap"]-1 else 0
        pos=n-1+sent
        count=n if pp else width+1
        if paired and width and counts["decisions"] and counts["decisions"][-1]:
            take(PAIRED)
            counts["paired"]+=1
        counts["views"]+=1
        if not timed:
            take(f"llmcpu slots view 0 {count} 0 {0 if pp else pos} {pp} {width+1} {n*pp}")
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
        delivered=tokens[sent:sent+1+kept]
        if len(delivered)<1+kept:
            need(kept==1 and delivered[-1] in EOG,"Missing bonus without terminal EOG")
            counts["bonuses"]+=1
        for token in delivered:
            take(f"llmcpu delivered {token}")
        if not timed:
            # Exclude both rejected branches and bonuses after a matched EOG.
            committed.extend(scores[:len(delivered)])
            counts["score_rows"]+=len(scores)
            counts["discarded"]+=len(scores)-len(delivered)
        sent+=len(delivered)
    same([row["draft_n"],row["draft_n_accepted"]],[counts["offered"],counts["accepted"]],"Server draft totals")
    need(counts["views"]==len(tokens)-counts["accepted"]+counts["bonuses"],"Target call count")
    if timed:
        c=row["clock"]
        need((counts["draft_us"]+counts["verify_us"])*1000<=c["end_ns"]-c["start_ns"]+2_000_000,
             "Speculative intervals exceed request")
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
    for row,name in zip(e["rows"],order(e["round"]),strict=True):
        output=answer(row,name,timed)
        committed,c=replay(row,events,cap,timed,arm=="paired")
        counts.append(c)
        record=dict(answer=output,scores=committed)
        if name=="reset":
            same(record,replies["warm"],"Reset output or scores")
            same(c["decisions"],decisions["warm"],"Reset proposal decisions")
        else:
            replies[name]=record
            decisions[name]=c["decisions"]
    need(next(events,None) is None,"Extra trace records")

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
