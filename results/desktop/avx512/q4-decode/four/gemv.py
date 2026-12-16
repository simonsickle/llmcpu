"""Mapped Q4_K single-token decoding on three CPU workers. Run live jobs on CPUs 0,2,4."""
from argparse import ArgumentParser
import fcntl
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

DRIVER = "driver/gemv.py"
BINARY = "build/linux/bin/llama-server"
CHANGES = {"src/desktop/"+k for k in ("dispatch.cpp","matrix.cpp","q4rows_512.hpp","q4rows_512.inc","rows.h")}
CHANGES.add("tests/q4raw.inc")
MODELS = {"q2":"qwen2.5-1.5b","q3":"qwen3-4b"}
FILES = {
    "q2":("qwen2.5-1.5b-instruct-q4_k_m.gguf",1117320736,
          "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "q3":("Qwen3-4B-Instruct-2507-Q4_K_M.gguf",2497281120,
          "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
}
CPUS = [0,2,4]
MARKER = "llmcpu Q4_K dense x4 AVX-512 VNNI"
TAGS = ("llmcpu slots ","llmcpu delivered ")
ARMS = ("plain","x4")
FIRST = ("plain","x4","x4","plain","plain","x4")
EXTRA = ("--slots","--metrics","--no-log-prefix","--no-log-timestamps")
CAPS = {"warm":16,"cache":48,"brief":64}
QUESTIONS = {
    "warm":"What is 2 plus 2? Answer with one number.",
    "cache":"What is a CPU cache? Use an everyday example to explain why it can speed up a program.",
    "brief":"""Write a short update for the library newsletter from the notes below. Explain which
services will be available each day and how a visitor can still borrow a book. Put the most
important dates first. Use complete sentences and keep the tone friendly.

Monday: The east entrance closes for repairs at 8 am. The branch opens at 10 am as usual.
Visitors can enter through the west door next to the bus shelter. That door has a ramp.
Tuesday: The work moves to the ground floor. Computers and printers will be unavailable.
The children's room and upstairs reading desks stay open. Staff can help visitors reserve a
computer at the central branch. Printed reservation slips will be available at the help desk.
Wednesday: The whole building closes so that the new floor can set. A mobile library will
park across the street in front of the community garden from 11 am to 4 pm. It will carry
reserved titles and a small collection of new books. Visitors should bring their library cards.
Thursday: Both doors, all reading rooms and the computer area are scheduled to reopen at 10 am.
The outdoor returns box stays open throughout the work. Loans due during the closure will be
extended automatically until Friday evening. The digital catalogue and online renewals will
continue to work all week.""",
}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encode(doc):
    return (json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False)+"\n").encode()


def same(a,b,message):
    need(encode(a)==encode(b),message)


def ledger(files):
    return "".join(h+"  "+k+"\n" for k,h in sorted(files.items())).encode()


def table(raw):
    files = {}
    for line in raw.decode().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  ([a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)*)",line)
        need(m and not {".",".."} & set(m[2].split("/")),"Manifest syntax")
        files[m[2]] = m[1]
    need(ledger(files)==raw,"Repeated or unordered entries")
    return files


def identity(pins):
    files = table(pins)
    need(files.get(DRIVER)==digest(Path(__file__).read_bytes()) and BINARY in files,"Wrong driver or missing binary")
    server,driver = files.pop(BINARY),files.pop(DRIVER)
    need(len(files) in (352,355) and set(files)>=CHANGES|{"scripts/local.py","scripts/weight_cache.py"} and
         all(k.split("/")[0] in ("src","tests","scripts","examples","Makefile","llmcpu.ps1") for k in files),
         "Wrong source inventory")
    return dict(server_sha256=server,driver_sha256=driver,pins_sha256=digest(pins),source_sha256=digest(ledger(files)))


def snapshot(root,pins):
    ids = identity(pins)
    need(not (root/"build/desktop/bin/llama-server").exists() and os.access(root/BINARY,os.X_OK),
         "Missing or ambiguous server")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(digest((root/k).read_bytes())==h,"Changed input "+k)
    return ids


def prepare(root,folder,server):
    parent,source,after = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    need(set(after)==CHANGES and set(parent)==set(source) and parent|after==source and
         all(parent[k]!=h for k,h in after.items()),"Expected six kernel and test changes")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(root,pins)
    return pins


def config(key,pins,phase):
    need(key in MODELS and phase in ("check","avx2","time"),"Unknown model or mode")
    name,size,h = FILES[key]
    return dict(**identity(pins),key=key,model=MODELS[key],filename=name,model_bytes=size,model_sha256=h,width=151936,
                context=2048,weights="mapped",threads=3,mask="0x15",cpus=CPUS,avx2=phase=="avx2",
                questions_sha256=digest(encode(QUESTIONS)),caps=CAPS,pairs=6 if phase=="time" else 0)


def schedule(m):
    if not m["pairs"]:
        return [(0,a) for a in ARMS]
    return [(i,a) for i,first in enumerate(FIRST,1) for a in (ARMS if first=="plain" else ARMS[::-1])]


def tasks(m,pair):
    if m["avx2"]:
        return ["warm","cache"]
    return ["warm","brief","cache"] if pair and pair%2==0 else ["warm","cache","brief"]


def switches(m,arm):
    env = {"LLMCPU_Q4_GEMV4":"1"} if arm=="x4" else {}
    if not m["pairs"]:
        env["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    return env


def contract(m,arm):
    controls = dict(LLMCPU_STOCK="0",LLMCPU_DEMAND="1",LLMCPU_TRACE="1",LLMCPU_GREEDY="1",
                    LLMCPU_BATCH_MIN="2",LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",LLMCPU_ROUTE_SLAB="0",
                    LLMCPU_INDEPENDENT="kv",**switches(m,arm))
    if not m["pairs"]:
        controls["LLMCPU_TEST_IDS"] = "1"
    flags = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 "
             "-c 2048 -t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
             "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15 "
             "--load-mode mmap --no-repack --no-warmup").split()+list(EXTRA)
    return dict(controls=controls,flags=flags)


def dispatch(m,arm,markers):
    need(all(isinstance(s,str) and s.startswith("llmcpu ") and s.isascii() and s.isprintable() and
             not s.startswith((*TAGS,"llmcpu Q4_K GEMV ","llmcpu prefix ","llmcpu indexed ")) for s in markers)
         and markers==sorted(set(markers)) and "llmcpu greedy AVX2" in markers,"Dispatch evidence")
    isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
    need("llmcpu Q4_K raw GEMV "+isa in markers,"Missing mapped Q4_K decoder")
    # These prompts have at least eight inputs, so b13171 can run the
    # tiled kernel. The separate rows entry is only needed for short groups.
    need([s for s in markers if s.startswith("llmcpu Q4_K tiled ")]==
         ["llmcpu Q4_K tiled "+isa+" 128x256 fma tail 2"],"Missing mapped Q4_K tiled prompt")
    if m["avx2"]:
        need(not any("AVX-512" in s or "VNNI" in s for s in markers),"Wide dispatch during AVX2 check")
    need([s for s in markers if "dense x4" in s]==([MARKER] if arm=="x4" and not m["avx2"] else []),
         "Wrong x4 dispatch")


def measurements(row):
    c = row["clock"]
    need(len(c)==len(row["tokens"])+2 and all(type(x) in (int,float) and math.isfinite(x) and x>0
         for x in [*c,row["prompt_ms"],row["predicted_ms"]]) and all(a<b for a,b in zip(c,c[1:])),
         "Incomplete or out-of-order timestamps")
    need(row["prompt_ms"]<=1000*(c[1]-c[0])+2 and row["prompt_ms"]+row["predicted_ms"]<=1000*(c[-1]-c[0])+2,
         "Inconsistent client and server times")
    return dict(first=c[1]-c[0],body=c[-2]-c[1],wall=c[-1]-c[0],decode=row["predicted_ms"]/1000)


def totals(rows):
    return dict(prompt_tokens_total=sum(len(r["ids"]) for r in rows),prompt_tokens_cached_total=0,
                tokens_predicted_total=sum(len(r["tokens"]) for r in rows),
                n_decode_total=sum(len(r["tokens"]) for r in rows),spec_decode_num_draft_tokens_total=0)


def trace(rows,width,lines):
    expected = []
    hashes = [s.split()[-1] for s in lines if s.startswith("llmcpu slots scores ")]
    need(len(hashes)==sum(len(r["tokens"]) for r in rows) and
         all(re.fullmatch("[0-9a-f]{64}",h) for h in hashes),"Missing score digests")
    for row in rows:
        n = len(row["ids"])
        for j,tok in enumerate(row["tokens"]):
            pos,first = n-1+j,int(j==0)
            h = hashes[len(expected)//3]
            expected.extend([f"llmcpu slots view 0 {1 if j else n} 0 {pos if j else 0} {first} 1 {0 if j else n}",
                             f"llmcpu slots scores 0 {pos} {first} {width} {h}",
                             f"llmcpu delivered {tok}"])
    same(lines,expected,"View, pre-sampling score position, token or EOS mismatch")


def checked_row(r,name,m,timed):
    clock_fields = {"clock","predicted_ms","prompt_ms"} if timed else set()
    need(set(r)=={"name","prompt","ids","tokens","text","text_sha256","stop","prompt_n","cache_n",
                  "cap","ignore_eos","predicted_n"}|clock_fields and r["name"]==name,"Request fields or order")
    text,ids,output = r["prompt"],r["ids"],r["tokens"]
    need(type(text) is str and text.count(QUESTIONS[name])==1 and text!=QUESTIONS[name],"Chat template")
    need(all(type(seq) is list and seq and all(type(t) is int and 0<=t<m["width"] for t in seq)
             for seq in (ids,output)),"Invalid token ID")
    need((128<=len(ids)<=512 if name=="brief" else 2<=len(ids)<128) and
         type(r["text"]) is str and r["text"].strip() and digest(r["text"].encode())==r["text_sha256"],
         "Prompt length or output text hash")
    warm = name=="warm"
    same([r[k] for k in ("prompt_n","cache_n","cap","ignore_eos","predicted_n","stop")],
         [len(ids),0,CAPS[name],not warm,len(output),"eos" if warm else "limit"],"Token counts or stop policy")
    need((len(output)<=CAPS[name] and r["text"].strip()=="4") if warm else len(output)==CAPS[name],
         "Warm-up answer or output length")
    if timed:
        measurements(r)
    return {k:v for k,v in r.items() if k not in clock_fields}


def verify_launch(m,e,pair,arm,answers):
    need(set(e)=={"pair","arm","flags","controls","affinity","slot","exit_status","kernels","trace",
                  "metrics","rows"} and type(e["exit_status"]) is int and e["exit_status"] in (0,-15),
         "Launch fields or server exit")
    same([e[k] for k in ("pair","arm","affinity","slot")],
         [pair,arm,CPUS,dict(id=0,n_ctx=2048,is_processing=False,speculative=False)],"Server order, CPUs or slot")
    same({k:e[k] for k in ("flags","controls")},contract(m,arm),"Server command or environment")
    dispatch(m,arm,e["kernels"])
    rows = e["rows"]
    need(type(rows) is list and len(rows)==len(tasks(m,pair)),"Different request count")
    for r,name in zip(rows,tasks(m,pair),strict=True):
        result = checked_row(r,name,m,bool(pair) and name!="warm")
        same(result,answers.setdefault(name,result),"Prompt, answer or stop differs on "+name)
    same(e["metrics"],totals(rows),"Server work or cache accounting")
    if pair:
        same(e["trace"],[],"Timed launch contained per-token trace")
    else:
        trace(rows,m["width"],e["trace"])


def record(a,b):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def order(arm):
        return median(r for r,k in zip(ratios,FIRST,strict=True) if k==arm)
    return dict(plain=median(a),x4=median(b),ratios=ratios,paired=median(ratios),
                wins=sum(y<x for x,y in zip(a,b)),plain_first=order("plain"),x4_first=order("x4"),
                overall=sum(a)/sum(b))


def summary(launches,timed):
    if not timed:
        a,b = launches
        same(b["trace"],a["trace"],"Per-position scores or deliveries differ")
        stats = a["metrics"]
        n = stats["tokens_predicted_total"]
        return dict(requests=len(a["rows"]),prompts=stats["prompt_tokens_total"],outputs=n,eos=1,fp32=151936*n,
                    markers={e["arm"]:e["kernels"].count(MARKER) for e in launches})
    data = {a:[] for a in ARMS}
    for e in launches:
        rows = {r["name"]:measurements(r) for r in e["rows"] if r["name"]!="warm"}
        rows["total"] = {k:rows["cache"][k]+rows["brief"][k] for k in rows["cache"]}
        data[e["arm"]].append(rows)
    return {name:{metric:record(*([r[name][metric] for r in data[a]] for a in ARMS))
                  for metric in rows["total"]} for name in ("cache","brief","total")}


def prerequisites(m,pins,proof,fallback):
    if not m["pairs"]:
        need(proof is fallback is None,"Unexpected prerequisites")
        return {},{}
    need(proof and fallback,"Both normal and AVX2 checks are required")
    answers,refs = {},{}
    for phase,body in (("check",proof),("avx2",fallback)):
        d = validate(body,pins)
        need(d["phase"]==phase and d["config"]["key"]==m["key"],"Wrong score proof")
        for row in d["launches"][0]["rows"]:
            ref = answers.setdefault(row["name"],row)
            same([row["prompt"],row["ids"]],[ref["prompt"],ref["ids"]],"Different request across ISAs")
        refs[phase] = digest(body)
    return answers,refs


def validate(raw,pins,proof=None,fallback=None):
    doc = json.loads(raw)
    need(raw==encode(doc) and set(doc)=={"config","phase","proofs","launches","summary"},"Noncanonical report")
    m = config(doc["config"]["key"],pins,doc["phase"])
    same(doc["config"],m,"Changed configuration")
    answers,refs = prerequisites(m,pins,proof,fallback)
    same(doc["proofs"],refs,"Different score proofs")
    runs = doc["launches"]
    need(type(runs) is list and len(runs)==len(schedule(m)),"Unexpected launch count")
    end = 0
    for e,(pair,arm) in zip(runs,schedule(m),strict=True):
        verify_launch(m,e,pair,arm,answers)
        if pair:
            for row in e["rows"][1:]:
                need(row["clock"][0]>end,"Overlapping timestamps")
                end = row["clock"][-1]
    same(doc["summary"],summary(runs,bool(m["pairs"])),"Different metrics")
    return doc


def line(e):
    counts = e["metrics"]
    parts = [str(e["pair"]),e["arm"],str(counts["prompt_tokens_total"]),"prompt",
             str(counts["tokens_predicted_total"]),"output","x4",str(e["kernels"].count(MARKER))]
    if e["pair"]:
        parts += [r["name"]+" %.6fs"%measurements(r)["body"] for r in e["rows"][1:]]
    return " ".join(parts)


def console(doc):
    lines = [line(e) for e in doc["launches"]]
    result = doc["summary"]
    value = (f"paired body {result['total']['body']['paired']:.6f}" if doc["phase"]=="time"
             else f"{result['fp32']} FP32")
    lines.append(f"PASS {doc['config']['model']} {doc['phase']} {value} {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


def counters(client):
    with client.request("/metrics") as resp:
        lines = resp.read().decode().splitlines()
    values = {s.split()[0].split(":")[1]:float(s.split()[1]) for s in lines if s.startswith("llamacpp:") and "{" not in s}
    need(all(values[k].is_integer() for k in totals([])),"Counter type")
    return {k:int(values[k]) for k in totals([])}


def request(local,client,name,timed):
    question = QUESTIONS[name]
    chat = local.chat_template(client,local.user_turn([],question),False)
    same(chat,dict(messages=[dict(role="user",content=question)],reasoning_effort="none"),"Chat arguments")
    text = client.json("/apply-template",chat)["prompt"]
    ids = client.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
    data = dict(prompt=ids,id_slot=0,temperature=0,cache_prompt=False,ignore_eos=name!="warm",
                seed=1,n_predict=CAPS[name],return_tokens=True)
    tokens,fragments,final = [],[],None
    clock = [perf_counter()]
    for now,part in local.events(client,"/completion",data):
        need(final is None and part["index"]==0 and part["id_slot"] in (-1,0),"Stream association")
        chunk = part["tokens"]
        need(len(chunk)<=1,"Coalesced token stream")
        if chunk:
            tokens.extend(chunk)
            clock.append(now)
        fragments.append(part["content"])
        if part["stop"]:
            final = part
    clock.append(perf_counter())
    need(final and final["id_slot"]==0 and not final["truncated"],"Incomplete completion")
    t,g = final["timings"],final["generation_settings"]
    need(g["temperature"]==0 and not g["backend_sampling"] and not t.get("draft_n",0),"Unexpected sampler or draft")
    answer = "".join(fragments)
    r = dict(name=name,prompt=text,ids=ids,text=answer,text_sha256=digest(answer.encode()),tokens=tokens,
             stop=final["stop_type"],prompt_n=t["prompt_n"],cache_n=t.get("cache_n",0),
             ignore_eos=g["ignore_eos"],cap=g["n_predict"],predicted_n=t["predicted_n"])
    if timed:
        r.update(clock=clock,predicted_ms=t["predicted_ms"],prompt_ms=t["prompt_ms"])
    return r


def operators(root):
    sys.path.insert(0,str(root/"scripts"))
    import local
    for key in ("local","cpu_cache","fetch_desktop","prefix_cache","prepare_dense","prepare_palette",
                "prepare_projection","prepare_screen","weight_cache"):
        need(Path(sys.modules[key].__file__).resolve()==root/"scripts"/(key+".py"),"Wrong launcher "+key)
    return local


def launch(root,local,model,m,pair,arm,dry=False):
    class DryStop(Exception):
        pass

    e = dict(pair=pair,arm=arm)
    popen = subprocess.Popen
    spawned = []
    binary = root/BINARY
    def start(cmd,*a,**kw):
        need(not spawned and cmd[:3]==[str(binary),"-m",str(model)],"Wrong binary or model")
        flags = cmd[3:]
        flags[flags.index("--port")+1] = "PORT"
        controls = {k:v for k,v in kw["env"].items() if k.startswith(("LLMCPU_","LLAMA_","GGML_"))
                    and k!="LLAMA_API_KEY"}
        same(dict(flags=flags,controls=controls),contract(m,arm),f"Launch changed {flags} {controls}")
        if dry:
            raise DryStop
        e.update(flags=flags,controls=controls)
        proc = popen(cmd,*a,**kw)
        spawned.append(proc)
        return proc

    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","LLAMA_","GGML_"))}
    env.update(switches(m,arm))
    try:
        with patch.dict(os.environ,env,clear=True),patch.object(subprocess,"Popen",start), \
             local.running(model,"cpu",3,2048,mask="0x15",weights="mapped",bench=True,one_shot=True,
                           record_ids=not pair,extra=EXTRA) as client:
            need(not dry and client.binary==binary and os.path.samefile(binary,f"/proc/{client.pid}/exe")
                 and client.weights=="mapped" and client.checkpoints_disabled,"Wrong executable or layout")
            props = client.json("/props")
            need(props["total_slots"]==1 and Path(props["model_path"]).resolve()==model and props["endpoint_metrics"],
                 "Loaded model, slot count or metrics")
            slot, = client.json("/slots")
            e["slot"] = {k:v for k,v in slot.items() if k.startswith("llmcpu_") or
                         k in ("id","n_ctx","speculative","is_processing")}
            e["affinity"] = sorted(os.sched_getaffinity(client.pid))
            same(counters(client),totals([]),"Server already used")
            e["rows"] = [request(local,client,k,bool(pair) and k!="warm") for k in tasks(m,pair)]
            e["metrics"] = counters(client)
            same(sorted(os.sched_getaffinity(client.pid)),CPUS,"CPU affinity drift")
    except DryStop:
        return
    lines = client.evidence
    need(not any("using device CUDA" in s for s in lines),"Unexpected GPU")
    e["exit_status"] = spawned[0].returncode
    e["trace"] = [s for s in lines if s.startswith(TAGS)]
    e["kernels"] = sorted(s for s in lines if s.startswith("llmcpu ") and not s.startswith(TAGS))
    return e


def preflight(root,pins):
    local = operators(root)
    for key in MODELS:
        for phase in ("check","avx2","time"):
            m = config(key,pins,phase)
            model = root/"models"/m["filename"]
            need(local.MODEL_FILES[m["model"]]==model.name,"GGUF name")
            for arm in ARMS:
                launch(root,local,model,m,int(phase=="time"),arm,dry=True)


def collect(root,pins,key,phase,proof,fallback,out):
    rejected = out.with_suffix(".rejected.json")
    need(out.parent.is_dir() and out!=rejected and
         not any(os.path.lexists(path) for path in (out,rejected)),"Use fresh report paths")
    snapshot(root,pins)
    m = config(key,pins,phase)
    answers,refs = prerequisites(m,pins,proof,fallback)
    doc = dict(config=m,phase=phase,proofs=refs,launches=[],summary={})
    local = operators(root)
    model = local.resolve_model(m["model"])
    need(model.name==m["filename"] and model.stat().st_size==m["model_bytes"],"Wrong GGUF")
    paths = [model,Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]
    def state():
        need(sys.platform=="linux" and sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_ctime_ns,s.st_mtime_ns) for s in map(Path.stat,paths)]
    original = state()
    with model.open("rb") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(file_digest(stream,"sha256").hexdigest()==m["model_sha256"],"Different GGUF")
        try:
            for pair,arm in schedule(m):
                need(original==state(),"Inputs changed before launch")
                record = launch(root,local,model,m,pair,arm)
                doc["launches"].append(record)
                need(original==state(),"Inputs changed during launch")
                verify_launch(m,record,pair,arm,answers)
                print(line(record),flush=True)
            doc["summary"] = summary(doc["launches"],bool(m["pairs"]))
            raw = encode(doc)
            validate(raw,pins,proof,fallback)
        except BaseException:
            with rejected.open("xb") as f:
                f.write(encode(doc))
            raise
    with out.open("xb") as f:
        f.write(raw)
    print(console(doc).decode().splitlines()[-1],flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    for verb in ("prepare","preflight","check","time","audit"):
        sub = commands.add_parser(verb)
        sub.add_argument("--pins",type=Path,required=True)
        if verb!="audit":
            sub.add_argument("--source",type=Path,required=True)
        if verb in ("prepare","preflight"):
            sub.add_argument("--server-sha",required=True)
            continue
        sub.add_argument("--out",type=Path,required=True)
        if verb!="audit":
            sub.add_argument("--model",choices=(*MODELS,*MODELS.values()),required=True)
        if verb=="check":
            sub.add_argument("--avx2",action="store_true")
        else:
            for opt in ("--proof","--fallback"):
                sub.add_argument(opt,type=Path,required=verb=="time")
    a = cli.parse_args()
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as f:
                f.write(pins)
        else:
            need(a.pins.read_bytes()==pins,"Different launch manifest")
            preflight(root,pins)
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof,fallback = (path.read_bytes() if (path:=getattr(a,k,None)) else None for k in ("proof","fallback"))
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof,fallback)))
        return
    key = next(k for k,v in MODELS.items() if a.model in (k,v))
    collect(root,pins,key,"avx2" if getattr(a,"avx2",False) else a.action,proof,fallback,a.out)


if __name__=="__main__":
    main()
