"""Verify natural Qwen3 stops, including matches before the last draft token."""
from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from types import ModuleType
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
HELPER=Path("results/desktop/avx512/q4-decode/four/gemv.py")
GE=next(p/HELPER for p in HERE.parents if (p/HELPER).is_file())
body=GE.read_bytes()
if sha256(body).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Changed Qwen chat helper")
g=ModuleType("stop_gemv")
g.__file__=str(GE)
exec(compile(body,str(GE),"exec"),g.__dict__)
encode,digest,need,same,ledger,table=g.encode,g.digest,g.need,g.same,g.ledger,g.table
BINARY,DRIVER=g.BINARY,"driver/stop.py"
PARENT="485b78e0047725628c8c731c91906d74f04e7dae48bb619c9543b4069918ae05"
SOURCE="88e44f2a6b820c3f0c30c40545b9dd9c862816d98a110af8da93a81efca1368b"
EDITS={"src/desktop/simple_kv.cmake","src/desktop/simple_kv.hpp","tests/simple_kv.inc"}
MODELS=dict(
    target=dict(model=g.MODELS["q3"],filename=g.FILES["q3"][0],bytes=g.FILES["q3"][1],sha256=g.FILES["q3"][2]),
    draft=dict(model="qwen3-0.6b",filename="Qwen3-0.6B-Q8_0.gguf",bytes=639446688,
               sha256="9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"))
QUESTIONS=dict(warm=g.QUESTIONS["warm"],city="What is the capital of France? Answer with just the city name.",
               cache=g.QUESTIONS["cache"],brief=g.QUESTIONS["brief"],
               sentence="What is the capital of France? Answer in one short sentence.",reset=g.QUESTIONS["warm"])
ARMS=dict(direct=0,draft1=1,draft2=2,draft4=4)
STEPS,WIDTH,CPUS=16,151936,[0,2,4]
EOG=(151643,151645)
EARLY="llmcpu simple matched EOG "
TAGS=("llmcpu slots ","llmcpu verified batch ",EARLY,"llmcpu simple reused ","llmcpu window ","llmcpu delivered ")
POOL="llmcpu persistent draft workers 3 3"
READY="llmcpu simple tokenizer verified"
ORDER="llmcpu verification order 15"
COMMON="--poll 0 --poll-batch 0 --no-log-timestamps --no-log-prefix".split()


def identity(pins):
    files=table(pins)
    need({DRIVER,BINARY}<=files.keys(),"Incomplete launch manifest")
    driver,server=files.pop(DRIVER),files.pop(BINARY)
    need(driver==digest(Path(__file__).read_bytes()) and len(files)==360 and digest(ledger(files))==SOURCE,
         "Driver or source digest")
    return dict(pins_sha256=digest(pins),server_sha256=server,driver_sha256=driver,source_sha256=SOURCE)


def snapshot(root,pins):
    ids=identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or shadowed server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            raw=(root/k).read_bytes()
            need(digest(raw)==h,"Changed file "+k)
            if k==BINARY:
                need(EARLY.encode() in raw and b"llmcpu profile %lld weights=" not in raw,"Expected release server")
    return ids


def prepare(root,folder,server):
    parent,source,after=(table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(parent))==PARENT and set(after)==EDITS and parent|after==source and
         all(parent[k]!=v for k,v in after.items()),"Expected early-stop patch")
    pins=ledger(source|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(pins,phase):
    need(phase in ("check","avx2"),"Phase")
    return dict(**identity(pins),**MODELS,width=WIDTH,avx2=phase=="avx2",weights="mapped",context=2048,
                ubatch=512,threads=3,mask="0x15",cpus=CPUS,steps=STEPS,questions_sha256=digest(encode(QUESTIONS)))


def contract(m,arm):
    cap=ARMS[arm]
    controls=g.contract(dict(avx2=m["avx2"],pairs=0),"plain")["controls"]
    del controls["LLMCPU_INDEPENDENT"]
    controls.update(LLMCPU_STABLE="15",LLMCPU_STARTUP_PROBE="1")
    flags=("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 2048 -t 3 -tb 3 "
           "--fit off --no-context-shift --reasoning off --no-cache-prompt --ubatch-size 512 --batch-size 2048 "
           "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15").split()
    if cap:
        controls.update(LLMCPU_SIMPLE_REQUIRED="1",LLMCPU_SIMPLE_KV="1",LLMCPU_DRAFT_POOL="1",LLMCPU_TRACE_DRAFT="1")
        flags+=COMMON+("--spec-type draft-simple --spec-draft-model DRAFT --spec-draft-device none --spec-draft-ngl 0 "
                       "--spec-draft-sampling greedy --no-spec-draft-backend-sampling "
                       f"--spec-draft-n-max {cap} --spec-draft-n-min 1 --spec-draft-p-min 0 "
                       "--spec-draft-threads 3 --spec-draft-threads-batch 3 --spec-draft-poll 0 "
                       "--spec-draft-poll-batch 0 --spec-draft-n-ubatch 512 "
                       "--spec-draft-cpu-mask 0x15 --spec-draft-cpu-mask-batch 0x15").split()
    flags+="--load-mode mmap --no-repack --no-warmup".split()
    if not cap:
        flags+=COMMON
    return dict(flags=flags,controls=controls)


def dispatch(m,e):
    cap,markers=e["cap"],e["kernels"]
    need(type(markers) is list and markers==sorted(markers) and
         all(type(s) is str and s.startswith("llmcpu ") and s.isascii() and s.isprintable() and
             not s.startswith((*TAGS,"llmcpu profile","llmcpu MTP ","llmcpu DSpark ","llmcpu suffix ",
                               "llmcpu splice ","llmcpu bounded greedy ","llmcpu schema ","llmcpu Q4_K GEMV "))
             and not s.endswith("rollback, no probe") for s in markers),"Unexpected dispatch")
    isa="AVX2" if m["avx2"] else "AVX-512 VNNI"
    need("llmcpu greedy AVX2" in markers and f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2" in markers,
         "Mapped prompt or greedy sampler")
    if m["avx2"]:
        need(not any("AVX-512" in s or "VNNI" in s for s in markers),"Unexpected wide dispatch")
    startup=[s for s in markers if s.startswith(("llmcpu persistent draft","llmcpu simple ","llmcpu verification order"))]
    same(startup,sorted([POOL,READY,ORDER]) if cap else [],"CPU pool, tokenizer or verification order")
    if cap:
        need(any(s.startswith("llmcpu Q8_0 ") for s in markers),"Missing separate Q8 draft")
    else:
        need("llmcpu Q4_K raw GEMV "+isa in markers,"Missing direct decoder")


def answer(row,name):
    need(set(row)=={"name","prompt","ids","tokens","text","text_sha256","stop","prompt_n","cache_n","cap",
                    "ignore_eos","predicted_n","draft_n","draft_n_accepted"},"Response fields")
    ids,tokens=row["ids"],row["tokens"]
    same([row["name"],row["prompt"]],[name,"<|im_start|>user\n"+QUESTIONS[name]+"<|im_end|>\n<|im_start|>assistant\n"],
         "Wrong prompt or order")
    need(all(type(seq) is list and seq and all(type(t) is int and 0<=t<WIDTH for t in seq)
             for seq in (ids,tokens)) and (128<=len(ids)<=512 if name=="brief" else 2<=len(ids)<128) and
         1<=len(tokens)<=STEPS and not any(t in EOG for t in tokens[:-1]),"Prompt IDs, output IDs or stop position")
    same([row["prompt_n"],row["cache_n"],row["cap"],row["ignore_eos"],row["predicted_n"]],
         [len(ids),0,STEPS,False,len(tokens)],"Uncached prompt or generation count")
    eos=tokens[-1] in EOG
    need(row["stop"]==("eos" if eos else "limit") and (eos or len(tokens)==STEPS),"Wrong natural stop")
    need(type(row["text"]) is str and row["text"].strip() and digest(row["text"].encode())==row["text_sha256"],
         "Answer text hash")
    if name in ("warm","reset"):
        same([tokens,row["text"]],[[19,151645],"4"],"Expected arithmetic answer and EOS")
    if name=="sentence":
        same([tokens,row["text"]],[[785,6722,315,9625,374,12095,13,151645],"The capital of France is Paris."],
             "Expected full sentence and EOS")
    return {k:v for k,v in row.items() if k not in ("name","draft_n","draft_n_accepted")}


def verify_launch(m,e,arm,answers):
    need(set(e)=={"arm","cap","flags","controls","affinity","slot","exit_status","kernels","trace","rows"} and
         type(e["exit_status"]) is int and e["exit_status"] in (0,-15),"Launch fields or server exit")
    cap=ARMS[arm]
    slot=dict(id=0,n_ctx=2048,is_processing=False,speculative=bool(cap))
    if cap:
        slot["llmcpu_simple_kv"]=True
    same([e["arm"],e["cap"],e["affinity"],e["slot"]],[arm,cap,CPUS,slot],"Draft settings or CPU affinity")
    same({k:e[k] for k in ("flags","controls")},contract(m,arm),"Launcher evidence")
    dispatch(m,e)
    lines=e["trace"]
    need(type(lines) is list and all(type(s) is str for s in lines),"Trace fields")
    events=iter(lines)
    def take(expected):
        actual=next(events,None)
        need(actual==expected,f"{arm} expected {expected}, got {actual}")

    counts=dict(views=0,offered=0,accepted=0,matched_eog=0,score_rows=0,discarded=0,bonuses=0,decisions=[])
    for row,name in zip(e["rows"],QUESTIONS,strict=True):
        output=answer(row,name)
        n,tokens=len(row["ids"]),row["tokens"]
        sent=offered=accepted=0
        committed,checks=[],[]
        while sent<len(tokens):
            # n_predict, not the eventually observed length, determines
            # how many positions fit in a speculative window.
            pp=int(sent==0)
            width=0 if pp else min(cap,STEPS-sent-1)
            pos=n-1+sent
            count=n if pp else width+1
            take(f"llmcpu slots view 0 {count} 0 {0 if pp else pos} {pp} {width+1} {n*pp}")
            counts["views"]+=1
            if width:
                take(f"llmcpu verified batch {width+1}")
            scores=[]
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
                verdict=re.fullmatch(rf"llmcpu window {width} ([0-9]+) 1\.000000 [1-9]\d* [1-9]\d*",next(events,""))
                need(verdict and int(verdict[1])<=width,"Invalid sampler verdict")
                kept=int(verdict[1])
                same(reuse,f"llmcpu simple reused {min(kept+1,width)} {int(kept==width)}","Draft KV coverage")
                # EOG on the last proposal leaves the verifier's bonus
                # unreported. Earlier matches stop before a bonus exists.
                delivered=min(kept+1,len(tokens)-sent)
                terminal=sent+delivered==len(tokens) and tokens[-1] in EOG
                if delivered<kept+1:
                    need(terminal and delivered==kept==width,"Missing delivery without a terminal bonus")
                    counts["bonuses"]+=1
                if marker:
                    need(terminal and delivered==kept+1<width and marker==f"{EARLY}{delivered} {width}",
                         "Wrong matched EOG position or width")
                    counts["matched_eog"]+=1
                offered+=width
                accepted+=kept
                checks.append([width,kept,delivered,bool(marker)])
            for token in tokens[sent:sent+delivered]:
                take(f"llmcpu delivered {token}")
            counts["score_rows"]+=len(scores)
            counts["discarded"]+=len(scores)-delivered
            committed.extend(scores[:delivered])
            sent+=delivered
        same([row["draft_n"],row["draft_n_accepted"]],[offered,accepted],"Server draft totals")
        counts["decisions"].append(checks)
        counts["offered"]+=offered
        counts["accepted"]+=accepted
        key="warm" if name=="reset" else name
        record=dict(answer=output,scores=committed)
        if arm=="direct" and name!="reset":
            answers[key]=record
        same(record,answers[key],"Target scores, IDs, text or stop changed on "+name)
    need(next(events,None) is None,"Extra trace records")
    same(counts["decisions"][0],counts["decisions"][-1],"Reset decisions changed")
    need(cap!=1 or counts["bonuses"]>0,"Missing final-position EOG control")
    need(cap<2 or counts["matched_eog"]>0,"Missing nonfinal EOG regression")
    return counts


def analyze(doc,pins):
    need(set(doc)=={"phase","config","launches","summary"} and type(doc["launches"]) is list,"Report shape")
    m=doc["config"]
    same(m,config(pins,doc["phase"]),"Configuration")
    arms,answers={},{}
    for arm,e in zip(ARMS,doc["launches"],strict=True):
        arms[arm]=verify_launch(m,e,arm,answers)
    rows=doc["launches"][0]["rows"]
    total=sum(len(r["tokens"]) for r in rows)
    return dict(requests=len(rows),prompts=sum(len(r["ids"]) for r in rows),outputs=total,
                eos=sum(r["stop"]=="eos" for r in rows),fp32=WIDTH*total,arms=arms)


def validate(raw,pins):
    doc=json.loads(raw)
    same(doc["summary"],analyze(doc,pins),"Changed summary")
    need(raw==encode(doc),"Noncanonical evidence")
    return doc


def line(e):
    n=sum(len(r["tokens"]) for r in e["rows"])
    matched=sum(s.startswith(EARLY) for s in e["trace"])
    return f"{e['arm']} delivered {n} matched EOG {matched}"


def console(doc):
    lines=[line(e) for e in doc["launches"]]
    lines.append(f"PASS {doc['phase']} {doc['summary']['fp32']} FP32 {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


def request(local,client,name):
    chat=local.chat_template(client,local.user_turn([],QUESTIONS[name]),False)
    same(chat,dict(messages=[dict(role="user",content=QUESTIONS[name])],reasoning_effort="none"),"Chat request")
    prompt=client.json("/apply-template",chat)["prompt"]
    ids=client.json("/tokenize",dict(content=prompt,add_special=True,parse_special=True))["tokens"]
    need(2<=len(ids)<=512,"Unexpected prompt size")
    data=dict(id_slot=0,prompt=ids,n_predict=STEPS,seed=1,temperature=0,cache_prompt=False,
              ignore_eos=False,return_tokens=True)
    tokens,fragments,final=[],[],None
    for _,part in local.events(client,"/completion",data):
        need(final is None and part["index"]==0 and part["id_slot"] in (-1,0) and len(part["tokens"])<=1,
             "Stream association or grouping")
        tokens.extend(part["tokens"])
        fragments.append(part["content"])
        if part["stop"]:
            final=part
    need(final and final["id_slot"]==0 and not final["truncated"],"Incomplete response")
    settings,t=final["generation_settings"],final["timings"]
    need(settings["temperature"]==0 and not settings["backend_sampling"],"Wrong sampler")
    text="".join(fragments)
    row=dict(name=name,prompt=prompt,ids=ids,tokens=tokens,text=text,text_sha256=digest(text.encode()),
             stop=final["stop_type"],prompt_n=t["prompt_n"],cache_n=t.get("cache_n",0),
             cap=settings["n_predict"],ignore_eos=settings["ignore_eos"],predicted_n=t["predicted_n"],
             draft_n=t.get("draft_n",0),draft_n_accepted=t.get("draft_n_accepted",0))
    answer(row,name)
    return row


def resolve(local):
    result={}
    for role,spec in MODELS.items():
        path=local.resolve_model(spec["model"])
        need(local.MODEL_FILES[spec["model"]]==spec["filename"]==path.name and
             path.stat().st_size==spec["bytes"],"Model identity "+role)
        result[role]=path
    need(not result["target"].samefile(result["draft"]),"Same model")
    return result


class DryStop(BaseException):
    pass


def launch(root,local,models,m,arm,dry=False):
    binary=root/BINARY
    target,draft=models["target"],models["draft"]
    cap=ARMS[arm]
    e=dict(arm=arm,cap=cap)
    popen=sp.Popen
    spawned=[]
    def start(cmd,*args,**kwargs):
        need(not spawned and cmd[:3]==[str(binary),"-m",str(target)],"Unexpected binary or target")
        flags=cmd[3:]
        idx=flags.index("--port")+1
        need(flags[idx].isdecimal() and 0<int(flags[idx])<65536,"Loopback port")
        flags[idx]="PORT"
        if cap:
            i=flags.index("--spec-draft-model")+1
            need(flags[i]==str(draft),"Draft path")
            flags[i]="DRAFT"
        controls={k:v for k,v in kwargs["env"].items() if k.startswith(("LLMCPU_","LLAMA_","GGML_"))
                  and k!="LLAMA_API_KEY"}
        same(dict(flags=flags,controls=controls),contract(m,arm),f"Launcher contract changed {flags} {controls}")
        if dry:
            raise DryStop
        e.update(flags=flags,controls=controls)
        proc=popen(cmd,*args,**kwargs)
        spawned.append(proc)
        return proc

    env=dict(LC_ALL="C.UTF-8",PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"),
             OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",LLMCPU_TEST_SLOT_LOGITS="1",
             LLMCPU_STABLE="15",LLMCPU_STARTUP_PROBE="1",LLMCPU_GREEDY="1")
    if m["avx2"]:
        env.update(LLMCPU_VNNI="0",LLMCPU_AVX512="0")
    options=dict(draft_model=draft,draft_tokens=cap) if cap else dict(extra=COMMON)
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(sp,"Popen",start), \
             local.running(target,"cpu",3,2048,weights="mapped",mask="0x15",batch_threads=3,batch_mask="0x15",
                           bench=True,one_shot=True,record_ids=True,ubatch_size=512,**options) as client:
            need(not dry and len(spawned)==1 and client.binary==binary and
                 os.path.samefile(binary,f"/proc/{client.pid}/exe") and client.checkpoints_disabled and
                 client.ubatch_size==512 and client.weights=="mapped","Wrong runtime")
            props=client.json("/props")
            need(props["total_slots"]==1 and target.samefile(props["model_path"]) and
                 props["default_generation_settings"]["n_ctx"]==2048,"Wrong model or pool")
            slot,=client.json("/slots")
            e["slot"]={k:v for k,v in slot.items() if k in ("id","n_ctx","is_processing","speculative")
                       or k.startswith("llmcpu_")}
            e["affinity"]=sorted(os.sched_getaffinity(client.pid))
            e["rows"]=[]
            for name in QUESTIONS:
                same(sorted(os.sched_getaffinity(client.pid)),CPUS,"Affinity drift")
                e["rows"].append(request(local,client,name))
    except DryStop:
        return
    lines=client.evidence
    need(not any("using device CUDA" in s or s.startswith("offloaded ") for s in lines),"Unexpected GPU")
    e.update(exit_status=spawned[0].returncode,trace=[s for s in lines if s.startswith(TAGS)],
             kernels=sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(TAGS)))
    return e


def preflight(root,pins):
    local=g.operators(root)
    models=resolve(local)
    for phase in ("check","avx2"):
        for arm in ARMS:
            launch(root,local,models,config(pins,phase),arm,dry=True)


def collect(root,pins,phase,out):
    fail=out.with_suffix(".rejected.json")
    need(out.suffix==".json" and out.parent.is_dir() and not any(os.path.lexists(x) for x in (out,fail)),
         "Expected fresh report paths")
    snapshot(root,pins)
    m=config(pins,phase)
    doc=dict(phase=phase,config=m,launches=[],summary={})
    local=g.operators(root)
    models=resolve(local)
    paths=[*models.values(),Path(__file__),GE,*(root/k for k in table(pins) if k!=DRIVER)]
    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]

    original=state()
    with ExitStack() as stack:
        for role,path in models.items():
            stream=stack.enter_context(path.open("rb"))
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            need(os.path.samestat(os.fstat(stream.fileno()),path.stat()) and
                 file_digest(stream,"sha256").hexdigest()==MODELS[role]["sha256"],"Wrong GGUF "+role)
        answers={}
        try:
            for arm in ARMS:
                need(state()==original,"Input changed before launch")
                e=launch(root,local,models,m,arm)
                doc["launches"].append(e)
                need(state()==original,"Input changed during launch")
                verify_launch(m,e,arm,answers)
                print(line(e),flush=True)
            snapshot(root,pins)
            doc["summary"]=analyze(doc,pins)
            raw=encode(doc)
            validate(raw,pins)
        except BaseException:
            with fail.open("xb") as f:
                f.write(encode(doc))
            raise
    with out.open("xb") as f:
        f.write(raw)
    print(console(doc).decode().splitlines()[-1],flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    modes=p.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight","check","audit"):
        cli=modes.add_parser(action)
        cli.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            cli.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            cli.add_argument("--server-sha",required=True)
        else:
            cli.add_argument("--out",type=Path,required=True)
        if action=="check":
            cli.add_argument("--avx2",action="store_true")
    args=p.parse_args()
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),args.pins.read_bytes())))
    else:
        root=args.source.resolve(strict=True)
        if args.action=="check":
            collect(root,args.pins.read_bytes(),"avx2" if args.avx2 else "check",args.out)
        else:
            pins=prepare(root,args.pins.parent,args.server_sha)
            if args.action=="prepare":
                with args.pins.open("xb") as f:
                    f.write(pins)
            else:
                need(args.pins.read_bytes()==pins,"Launch digest changed")
                preflight(root,pins)
            print("PASS",args.action,digest(pins))
