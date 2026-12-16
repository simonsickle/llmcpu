"""Check GPT-OSS queue expert reads. Timing evicts only the owned, locked model's cached file pages."""
from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from functools import lru_cache
from hashlib import sha256
from io import StringIO
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/batching/prefix-blocks")
ROOT = next(p for p in HERE.parents if (p/BASE/"gpt-oss/answers/scores.py").is_file())
REF = ROOT/BASE/"gpt-oss/answers"
SOURCE = ROOT/BASE/"dense/partial/launch.sha256"
CSV_FILES = {
    "scripts/table_prompts.py":"dfedda06828c9ba935176f2daabe218f486c6719a17a34399d430cf55d666e18",
    "tests/test_table_prompts.py":"8ac33f115290eb33358933e221688c3e4912e1573456856b90606bb15ea3286f",
}
BINARY = "build/linux/bin/llama-server"
DRIVER = "driver/reads.py"


def digest(raw):
    return sha256(raw).hexdigest()


def need(test,reason):
    if not test:
        raise ValueError(reason)


need(digest((REF/"scores.py").read_bytes())=="06dd3013ff885771623fb1cda21c0df5682b1c61afb69300ff74d2c08a57dd72",
     "Different historical scorer")
with patch.dict(sys.modules), patch.object(sys,"path",[str(REF),*sys.path]):
    for module in ("scores","validate","cases","gate","audit"):
        sys.modules.pop(module,None)
    import scores as old

a, gate, v = old.a, old.gate, old.v
WIDTH = a.WIDTH
CPUS = [0,2,4]
EXPERT = 2880*2880//32*17*3
FIRST = "Answer the arithmetic question with just the integer.\nQuestion: 2 + 2 = ?"
ANSWERS = ["4","2","5","7"]
DEMAND = re.compile(r"llmcpu raw GGUF demand routes (23|24) projections (69|72) selected_bytes ([1-9][0-9]{0,10}) "
                    r"hint_bytes ([0-9]{1,11}) fallback 0")
STREAM = "llmcpu enabled GGUF expert streaming"
DENSE = "llmcpu prefetched dense GGUF tensors"
STATUS = "gpt-oss-20b Expert reads used the current layer's selected projections.\n"
PAIRS = [["mapped","layer"],["layer","mapped"],["layer","mapped"],["mapped","layer"]]
ARMS = {"check":[[arm,mode] for mode in ("recompute","reuse") for arm in ("mapped","layer")],
        "time":[[arm,"reuse"] for pair in PAIRS for arm in pair]}


def encode(doc):
    return old.encode(doc)+b"\n"


def ledger(rows):
    return "".join(h+"  "+k+"\n" for k,h in sorted(rows.items())).encode()


def table(body):
    rows = {k:h for h,k in (line.split("  ",1) for line in body.decode().splitlines())}
    need(ledger(rows)==body and all(re.fullmatch("[0-9a-f]{64}",h) for h in rows.values()),"Launch manifest")
    return rows


def identity(pins):
    parent = SOURCE.read_bytes()
    need(digest(parent)=="09ae584553258e3f03ec189cbad7120a60a8d3b13afc4c554dafd8706d2f8146","Source inventory")
    names = {k for k in table(parent) if not k.startswith(("driver/","build/"))}
    need(len(names)==352,"Historical source inventory")
    names.update(CSV_FILES)
    more = {"src/desktop/"+k for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")}
    sources = table(pins)
    driver,server = sources.pop(DRIVER),sources.pop(BINARY)
    need(ledger(CSV_FILES)==(SOURCE.parent.parent/"long/focus/after.sha256").read_bytes() and
         CSV_FILES.items()<=sources.items(),"Changed CSV command or tests")
    need(driver==digest(Path(__file__).read_bytes()) and len(names)==354 and set(sources) in (names,names|more),
         "Unexpected launcher or source inventory")
    for name in ("bench_gguf_reads","bench_reads","oss_answer","bench_desktop","check_desktop"):
        key = "scripts/"+name+".py"
        need(sources[key]==table(parent)[key],"Changed GGUF or final-answer helper")
    return dict(server_sha256=server,driver_sha256=driver,pins_sha256=digest(pins),
                source_sha256=digest(ledger(sources)))


def snapshot(source,pins):
    ids = identity(pins)
    need(not (source/"build/desktop/bin/llama-server").exists() and os.access(source/BINARY,os.X_OK),
         "Expected one executable")
    for k,h in table(pins).items():
        if k!=DRIVER:
            need(digest((source/k).read_bytes())==h,"Changed input "+k)
    return ids


def prepare(source,folder,server):
    before,after,changes = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    need(set(changes)=={"scripts/local.py","scripts/batch_prompts.py","src/desktop/prefix_blocks.cmake",
                        "tests/test_prefix_blocks.py","tests/test_prefix_oss.py"} and
         before.keys()==after.keys() and before|changes==after and all(before[k]!=h for k,h in changes.items()),
         "Expected five launcher, server and test changes")
    pins = ledger(after|{BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    snapshot(source,pins)
    return pins


@lru_cache(None)
def reference():
    payload,rows,sha = old.reference("chat")
    data = encode(dict(id="short",prompt=FIRST))+payload
    return data,rows,sha


def outside_date(parts):
    """Pin every non-calendar token, including all question and role boundaries."""
    tokens,position = [],0
    expected = "".join(p["piece"] for p in parts)
    match = re.search(r"\nCurrent date: (\d{4}-\d{2}-\d{2})\n",expected)
    need(match,"Missing ordinary calendar line")
    start,end = match.span(1)
    for item in parts:
        stop = position+len(item["piece"])
        if stop<=start or position>=end:
            tokens.append(item)
        else:
            need(start<=position and stop<=end,"Tokenizer crossed the calendar boundary")
        position = stop
    return tokens


@lru_cache(None)
def previous():
    raw = (REF.parent/"integrated/raw/ossblocks58-chat.json").read_bytes()
    need(digest(raw)==old.PROOFS["chat"],"Different reference chat")
    return [outside_date(x["pieces"]) for x in a.parse(raw)["inputs"]]


def config(phase,pins):
    data,_,sha = reference()
    return dict(phase=phase,build=identity(pins),model=v.FILENAME,model_bytes=a.BYTES,model_sha256=a.MODEL,
                source_chat_sha256=sha,stdin_sha256=digest(data),cpu=CPUS,order=ARMS[phase],width=WIDTH,
                evict_owned_gguf=phase=="time",page_bytes=4096,steps=96,ctx=2048,block=256)


def command(arm,mode):
    return [v.MODEL,"--threads","3","--mask","0x15","--steps","96","--"+mode+"-prefix"]+(
        ["--tuned-ops"] if arm=="layer" else [])


def controls(arm,timed):
    base = dict(a.CONTROLS,LLMCPU_PREFIX_BLOCKS="1",LLMCPU_PREFIX_OSS=v.MODEL)
    for suffix in (["AVX512","VNNI"]+(["TEST_IDS","TEST_SLOT_LOGITS"] if timed else [])):
        del base["LLMCPU_"+suffix]
    if arm=="layer":
        base.update(LLMCPU_PREFETCH="gguf",LLMCPU_RAW_DEMAND="1",LLMCPU_RAW_META="0",LLMCPU_RAW_NEXT="0")
    return base


def metadata(arm,mode,timed):
    tuned = arm=="layer"
    slot = dict(gate.slot(mode),id=0)
    if tuned:
        slot["llmcpu_prefix_reads"]="layer"
    return dict(command=command(arm,mode),controls=controls(arm,timed),flags=old.FLAGS[:-4] if timed else old.FLAGS,
                masks=[CPUS],slot=slot,weights="stream-gguf" if tuned else "mapped",batch=a.CONFIG["batch"],
                ops=sorted(a.OPS|({STREAM} if tuned else set())),cells=None if timed else [2048,512],
                stderr=STATUS if tuned else "")


def graphs(row):
    n = row["evaluated"]
    # The last layer runs its expert branch only on logit-producing rows.
    return [(min(256,n-j),int(n-j<=256)) for j in range(0,n,256)]+[(1,1)]*(row["generated"]-1)


def coverage(launch):
    if launch["arm"]=="mapped":
        need(launch["reads"]==[] and launch["dense"] is False,"Read hints in mapped control")
        return [],[0]*4
    need(type(launch["dense"]) is bool,"Invalid shared-weight marker")
    events = iter(launch["reads"])
    logical,hints = [],[]
    for row in launch["rows"]:
        total = 0
        for width,outputs in graphs(row):
            match = DEMAND.fullmatch(next(events,""))
            need(match,"Missing expert coverage or a nonzero fallback")
            count,projections,selected,issued = map(int,match.groups())
            need(count==23+outputs and projections==count*3,"Wrong layer count for this graph")
            need(selected%EXPERT==0 and count*4<=selected//EXPERT<=23*min(4*width,32)+4*outputs and issued<=selected,
                 "Expert coverage inconsistent with graph width")
            logical.append(selected)
            total += issued
        hints.append(total)
    need(next(events,None) is None,"Extra routing events")
    need(launch["clocks"] is None or hints[0]>0,"No selected expert hints on cold request")
    return logical,hints


def phases(launch):
    c = launch["clocks"]
    a.keys(c,"line_ns whole_ns prompt_ms predicted_ms")
    lines = c["line_ns"]
    wall = [0,*lines,c["whole_ns"]]
    need(len(lines)==4 and all(type(x) is int and x>y for x,y in zip(wall[1:],wall)),"Nonmonotonic delivery")
    for name in ("prompt_ms","predicted_ms"):
        need(len(c[name])==4 and all(type(x) in (float,int) and math.isfinite(x) and x>0 for x in c[name]),
             "Missing server timing")
    for i,(p,g) in enumerate(zip(c["prompt_ms"],c["predicted_ms"])):
        need((p+g)*1e6<=wall[i+1]-wall[i]+1_000_000,"Server duration exceeds client interval")
    return dict(first=lines[0],document=lines[1]-lines[0],followups=lines[3]-lines[1],queue=lines[3],
                whole=c["whole_ns"])


def metrics(launches):
    times = [phases(x) for x in launches]
    result = {}
    for name in times[0]:
        by_arm = {arm:[t[name] for t,r in zip(times,launches) if r["arm"]==arm] for arm in PAIRS[0]}
        ratios = [m/l for m,l in zip(by_arm["mapped"],by_arm["layer"],strict=True)]
        result[name] = dict(mapped_s=median(by_arm["mapped"])/1e9,layer_s=median(by_arm["layer"])/1e9,
                            paired=median(ratios),mapped_first=median([ratios[0],ratios[3]]),
                            layer_first=median(ratios[1:3]),wins=sum(int(x>1) for x in ratios),ratios=ratios)
    return result


def prompts(inputs):
    """The native template includes the wall date. Keep the date and all public prompt pieces."""
    data,origin,_ = reference()
    day = inputs[0]["date"]
    need(date.fromisoformat(day).isoformat()==day and len(inputs)==4,"Invalid date or prompt count")
    subjects = [a.parse(line)["prompt"] for line in data.splitlines()]
    vocab,ids = {},[]
    for i,item in enumerate(inputs):
        a.keys(item,"date pieces")
        ref = origin[i-1 if i else 0]["rendered"]
        source = ref.replace("Current date: 2026-12-15","Current date: "+day)
        if not i:
            source = source.replace(subjects[1],subjects[0])
        need(item["date"]==day and source.count(subjects[i])==1 and "Current date: "+day in source,
             "Mixed dates or different public question")
        row = []
        for part in item["pieces"]:
            a.keys(part,"id piece")
            k,p = part["id"],part["piece"]
            need(a.valid_token(k) and type(p) is str and p and vocab.setdefault(k,p)==p,"Tokenizer vocabulary")
            row.append(k)
        need("".join(vocab[k] for k in row)==source,"Tokenizer pieces differ from the public chat")
        need((32<len(row)<256) if not i else len(row)==339,"Unexpected question length")
        if i:
            a.equal(outside_date(item["pieces"]),previous()[i-1],"Changed IDs outside the calendar date")
            if day=="2026-12-15":
                a.equal(row,origin[i-1]["prompt"],"Original prompt tokenization changed")
        ids.append(row)
    return day,ids


def prefix(ids,rows,mode):
    events = []
    cuts = [0]*4
    if mode=="reuse":
        for i in range(1,4):
            before,current = ids[i-1],ids[i]
            common = next((n for n,(x,y) in enumerate(zip(before,current)) if x!=y),None)
            need(common is not None,"Unexpected nested prompts")
            cut = common//256*256
            if not 1<=len(before)+rows[i-1]["generated"]-1-cut<=256:
                cut = 0
            events.append(f"{gate.MARK}{common} {len(before)} {len(current)} {cut}")
            cuts[i] = cut
        need(cuts==[0,0,256,256],"Unexpected prefix pattern")
    return events,cuts


def output(rows):
    data = reference()[0]
    text = []
    for line,row in zip(data.splitlines(),rows,strict=True):
        result = dict(id=a.parse(line)["id"],response=row["answer"],stop="eos",prompt_tokens=row["prompt_tokens"],
                      generated_tokens=row["generated"],answer_status="complete")
        text.append(json.dumps(result)+"\n")
    return "".join(text)


def compare(launch,baseline,ids,timed):
    """Compare prompt and generated histories, raw response digests, final answer and score hashes."""
    rows = launch["rows"]
    need(len(rows)==4,"Queue size")
    events,cuts = prefix(ids,rows,launch["mode"])
    a.equal(launch["prefix"],events,"Native prefix markers")
    for i,row in enumerate(rows):
        a.keys(row,"prompt_tokens prompt_sha256 evaluated cached generated output_sha256 text_sha256 answer stop scores")
        n = row["generated"]
        need(type(n) is int and 5<=n<=96 and row["stop"]=="eos" and
             type(row["answer"]) is str and row["answer"].strip()==ANSWERS[i],"Missing final answer or EOS")
        a.equal([row[k] for k in ("prompt_tokens","prompt_sha256","cached","evaluated")],
                [len(ids[i]),a.digest(ids[i]),cuts[i],len(ids[i])-cuts[i]],"Different prompt work")
        need(len(row["scores"])==(0 if timed else n) and all(re.fullmatch("[0-9a-f]{64}",h) for h in
             [*row["scores"],row["output_sha256"],row["text_sha256"]]),"Missing score or output digest")
        target = dict(baseline[i],cached=cuts[i],evaluated=len(ids[i])-cuts[i])
        if timed:
            target["scores"] = []
        a.equal(row,target,"Different generated history or score array at question "+str(i+1))
    a.equal(launch["stdout"],output(rows),"Changed JSON Lines")


def historical(ids,rows):
    compared = 0
    for i,record in enumerate(reference()[1],1):
        if ids[i]==record["prompt"]:
            row = rows[i]
            a.equal([row["output_sha256"],row["scores"],row["stop"]],
                    [a.digest(record["tokens"]),record["scores"],record["stop"]],"Earlier score check changed")
            compared += len(record["tokens"])
    return compared


def summary(doc):
    launches = doc["launches"]
    timed = doc["phase"]=="time"
    if timed:
        return dict(date=launches[0]["date"],pairs=4,metrics=metrics(launches),
                    hints=[coverage(x)[1] for x in launches if x["arm"]=="layer"])
    day,ids = prompts(launches[0]["inputs"])
    rows = launches[0]["rows"]
    reuse = launches[-1]["rows"]
    total = sum(x["generated"] for x in rows)
    return dict(date=day,historical=historical(ids,rows),generated=total,fp32=total*WIDTH,
                fresh=sum(x["evaluated"] for x in rows),reused=sum(x["evaluated"] for x in reuse),
                cached=[x["cached"] for x in reuse],answers=[x["answer"].strip() for x in rows],
                graphs=len(launches[-1]["reads"]))


def inspect_launch(entry,phase,index,first,layer):
    timed = phase=="time"
    a.keys(entry,"arm mode resident metadata date inputs prefix dense reads rows stdout clocks")
    arm,mode = ARMS[phase][index]
    need(entry["arm"]==arm and entry["mode"]==mode,"Unexpected comparison order")
    a.equal(entry["metadata"],metadata(arm,mode,timed),"Wrong controls, dispatch or command")
    pages = entry["resident"]
    need(type(pages) is int and 0<=pages<=(0 if timed else (a.BYTES+4095)//4096),"Initial GGUF residency")
    if timed:
        phases(entry)
    else:
        need(entry["clocks"] is None,"Unexpected proof clocks")
    day,ids = prompts(first["inputs"])
    need(entry["date"]==day,"Date changed")
    a.equal(entry["inputs"],None if timed else first["inputs"],"Different template or tokenization")
    compare(entry,first["rows"],ids,timed)
    logical,_ = coverage(entry)
    if layer is not None and arm=="layer":
        a.equal(logical,coverage(layer)[0],"Different logical expert volume")


def validate(raw,pins,proof=None):
    doc = a.parse(raw)
    need(encode(doc)==raw,"Unexpected report format")
    a.keys(doc,"phase config launches proof_sha256 summary")
    phase = "time" if proof is not None else "check"
    need(doc["phase"]==phase and doc["proof_sha256"]==(digest(proof) if proof is not None else None),
         "Missing or changed proof link")
    a.equal(doc["config"],config(phase,pins),"Changed inputs")
    launches = doc["launches"]
    need(len(launches)==len(ARMS[phase]),"Missing launches")
    refs = launches if proof is None else validate(proof,pins)["launches"]
    for i,row in enumerate(launches):
        inspect_launch(row,phase,i,refs[0],refs[-1] if proof is not None else None)
    a.equal(doc["summary"],summary(doc),"Different result table")
    return doc


def progress(index,entry):
    generated = sum(r["generated"] for r in entry["rows"])
    tail = (f' first {entry["clocks"]["line_ns"][0]/1e9:.3f} queue {entry["clocks"]["line_ns"][-1]/1e9:.3f}'
            if entry["clocks"] else f' scores {generated*WIDTH}')
    return f'{index+1} {entry["arm"]} {entry["mode"]} generated {generated} graphs {len(entry["reads"])}'+tail


def console(doc):
    lines = [progress(i,r) for i,r in enumerate(doc["launches"])]
    lines.append("PASS "+doc["phase"]+" "+digest(encode(doc)))
    return ("\n".join(lines)+"\n").encode()


def helpers(root):
    scripts = root/"scripts"
    sys.path.insert(0,str(scripts))
    import bench_gguf_reads as b
    import batch_prompts as bp
    import local,oss_answer,bench_reads
    for module in (bp,b,local,oss_answer,bench_reads):
        need(Path(module.__file__).resolve().parent==scripts,"Imported another launcher")
    model = local.resolve_model(v.MODEL)
    need(local.ROOT==root and local.runtime("cpu",None,{})==root/BINARY and model.name==v.FILENAME and
         (root/"models"/v.MODEL/v.FILENAME).samefile(model) and model.stat().st_size==a.BYTES,
         "Different server or GGUF")
    return bp,b,model


def masks(pid):
    found = set()
    for path in Path(f"/proc/{pid}/task").iterdir():
        try:
            found.add(tuple(sorted(os.sched_getaffinity(int(path.name)))))
        except ProcessLookupError:
            continue
    return [list(x) for x in sorted(found)]


class Lines(StringIO):
    """Measure each complete JSON line on the client, before parsing it."""
    def __init__(self):
        super().__init__()
        self.at = []

    def write(self,text):
        amount = super().write(text)
        if text.endswith("\n"):
            self.at.append(perf_counter_ns())
        return amount


def read_trace(entry,lines,answers):
    timed = entry["clocks"] is not None
    meta = entry["metadata"]
    blocked = ("using device CUDA","CPU_REPACK","llmcpu raw down","llmcpu next ","llmcpu route metadata",
               "llmcpu GGUF expert read-ahead","llmcpu selected expert read-ahead","llmcpu profile ")
    need(not any(x in s for s in lines for x in blocked),"Wrong device, weights or reader")
    markers = sorted(s for s in lines if s in a.OPS|{STREAM})
    a.equal(markers,meta["ops"],"Unexpected kernels or missing streaming marker")
    meta["ops"] = markers
    entry["dense"] = DENSE in lines
    entry["reads"] = [s for s in lines if s.startswith("llmcpu raw GGUF ")]
    entry["prefix"] = [s for s in lines if s.startswith(gate.MARK)]
    actual = iter(s for s in lines if s.startswith((gate.MARK,"llmcpu slots ","llmcpu delivered ")))
    for i,(row,tokens) in enumerate(zip(entry["rows"],answers,strict=True)):
        if i and entry["mode"]=="reuse":
            need(next(actual,None)==entry["prefix"][i-1],"Missing prefix event")
        if timed:
            continue
        for j,t in enumerate(tokens):
            pos = row["prompt_tokens"]-1+j
            start,pp = (row["cached"],1) if j==0 else (pos,0)
            count = pos+1-start
            need(next(actual,None)==f"llmcpu slots view 0 {count} 0 {start} {pp} 1 {count*pp}",
                 "Score graph position or shape")
            head = f"llmcpu slots scores 0 {pos} {pp} {WIDTH} "
            score = next(actual,"")
            need(score.startswith(head) and re.fullmatch("[0-9a-f]{64}",score[len(head):]),"Score position or digest")
            row["scores"].append(score[len(head):])
            need(next(actual,None)==f"llmcpu delivered {t}","HTTP and native IDs differ")
    need(next(actual,None) is None,"Unexpected score or delivery event")


def request_rows(entry,transcript):
    """Keep only public questions and final answers. Never serialize intermediate model output."""
    local,templates,requests,decoded,pieces = transcript
    data,_,_ = reference()
    answers = []
    for i,(line,(query,rendered),(payload,result),(body,text)) in enumerate(
            zip(data.splitlines(),templates,requests,decoded,strict=True)):
        prompt = a.parse(line)["prompt"]
        a.equal(query,local.chat_template(None,local.user_turn([],prompt),False),"Changed chat settings")
        match = re.search(r"\nCurrent date: (\d{4}-\d{2}-\d{2})\n",rendered)
        need(match and prompt in rendered,"Ordinary GPT-OSS template required")
        day = match[1]
        need(entry.setdefault("date",day)==day,"Template date changed in one launch")
        ids = payload["prompt"]
        need(all(map(a.valid_token,ids)),"Prompt IDs")
        a.equal(payload,dict(id_slot=0,prompt=ids,n_predict=96,seed=1,temperature=0,ignore_eos=False,
                             return_tokens=True,cache_prompt=entry["mode"]=="reuse" and i>0),"Wrong HTTP request")
        t,settings = result["timings"],result["generation_settings"]
        tokens = result["tokens"]
        n = result["tokens_predicted"]
        need(result["id_slot"]==result["index"]==0 and result["stop"] and not result["truncated"] and
             all(map(a.valid_token,tokens)) and n==len(tokens) and tokens[-1]==200002 and
             result["stop_type"]=="eos" and result["tokens_evaluated"]==len(ids) and
             result["tokens_cached"]==len(ids)+n-1 and t["predicted_n"]==n and not t.get("draft_n") and
             not t.get("draft_n_accepted") and settings["seed"]==1 and not settings["stream"] and
             settings["temperature"]==0 and settings["n_predict"]==96 and not settings["backend_sampling"] and
             not settings["ignore_eos"] and
             not settings["n_probs"],"Unexpected sampling or cache work")
        need(text.strip()==ANSWERS[i] and body["tokens"] and tokens[-len(body["tokens"])-1:-1]==body["tokens"],
             "Not the requested final integer")
        entry["rows"].append(dict(prompt_tokens=len(ids),prompt_sha256=a.digest(ids),generated=n,
                                  evaluated=t["prompt_n"],cached=t["cache_n"],output_sha256=a.digest(tokens),
                                  text_sha256=digest(result["content"].encode()),answer=text,stop=result["stop_type"],
                                  scores=[]))
        answers.append(tokens)
        if entry["clocks"] is None:
            need([x["id"] for x in pieces[i]]==ids and "".join(x["piece"] for x in pieces[i])==rendered,
                 "Unexpected tokenizer output")
            entry["inputs"].append(dict(date=day,pieces=pieces[i]))
        else:
            for k in ("prompt_ms","predicted_ms"):
                entry["clocks"][k].append(t[k])
    return answers


def launch(root,runtime,phase,index,resident,dry=False,partial=None):
    bp,_,model = runtime
    local = bp.local
    timed = phase=="time"
    arm,mode = ARMS[phase][index]
    meta = metadata(arm,mode,timed)
    record = dict(arm=arm,mode=mode,resident=resident,metadata=meta,rows=[],inputs=None if timed else [],clocks=None)
    if partial is not None:
        # A failure within the command can preserve already checked rows.
        # Exclude the native log, unsanitized HTTP responses and expected settings.
        partial.update(index=index,arm=arm,mode=mode,resident=resident,rows=record["rows"])
    spawn,trace,http = subprocess.Popen,local.trace_evidence,local.Client.json
    server,slots,logs,cells = [],[],[],[]
    templates,queries,bodies,pieces = [],[],[],[]
    observed = {}

    class Intercept(BaseException):
        pass

    def start(cmd,*args,**kwargs):
        need(not args and not server and list(map(str,cmd[:3]))==[str(root/BINARY),"-m",str(model)],"Server selection")
        env = kwargs["env"]
        if not timed:
            env.update(LLMCPU_TEST_SLOT_LOGITS="1",LLMCPU_TEST_IDS="1")
            cmd = [*cmd,"-lv","4","--no-log-prefix","--no-log-timestamps"]
        active = {k:z for k,z in env.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
        a.equal(active,meta["controls"],"Wrong server environment")
        flags = cmd[3:]
        pos = flags.index("--port")+1
        need(flags[pos].isdecimal() and 0<int(flags[pos])<65536,"Unexpected port")
        flags[pos] = "PORT"
        a.equal(flags,meta["flags"],"Wrong server arguments")
        observed.update(flags=flags,controls=active)
        if dry:
            raise Intercept
        need(os.fstat(kwargs["stdout"].fileno()).st_nlink==0 and kwargs["stdout"] is kwargs["stderr"],"Native log")
        child = spawn(cmd,**kwargs)
        server.append(child.pid)
        return child

    def observe(raw):
        if sys.exc_info()[0] is not None:
            return []
        if not timed:
            cells.extend(int(n) for n in re.findall(rb"creating\s+(?:non-)?SWA KV cache, size = ([0-9]+) cells",raw))
        lines = trace(raw)
        logs.append(lines)
        return lines

    def request(client,route,payload=None):
        result = http(client,route,payload)
        if route=="/props":
            need(model.samefile(result["model_path"]),"Wrong live model")
        elif route=="/slots":
            need(server==[client.pid] and (root/BINARY).samefile(f"/proc/{client.pid}/exe"),"Wrong live server")
            selected = [{k:s[k] for k in s if k in meta["slot"] or k.startswith("llmcpu_prefix_")} for s in result]
            a.equal(selected,[meta["slot"]],"Unexpected prefix slot")
            slots.append(selected[0])
            need(client.checkpoints_disabled and client.ubatch_size==256,"Checkpoint or microbatch")
            observed.update(masks=masks(client.pid),slot=selected[0],weights=client.weights,batch=client.batch)
        elif route=="/apply-template":
            templates.append((payload,result["prompt"]))
        elif route=="/tokenize":
            if not timed and payload.get("add_special"):
                parts = http(client,route,dict(payload,with_pieces=True))["tokens"]
                need([p["id"] for p in parts]==result["tokens"],"Different tokenizer with pieces")
                pieces.append(parts)
        elif route=="/completion":
            queries.append((payload,result))
        elif route=="/detokenize":
            bodies.append((payload,result["content"]))
        else:
            raise ValueError("Unexpected server endpoint")
        return result

    def scratch():
        return os.fdopen(os.memfd_create("oss-queue",os.MFD_CLOEXEC),"w+b")

    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR="/dev/shm",PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1")
    out,err = Lines(),StringIO()
    cli = command(arm,mode)
    with (patch.dict(os.environ,env,clear=True),patch.object(sys,"argv",[str(bp.__file__),*cli]),
          patch.object(sys,"stdin",StringIO(reference()[0].decode())),redirect_stdout(out),redirect_stderr(err),
          patch.object(subprocess,"Popen",start),patch.object(local.tempfile,"TemporaryFile",scratch),
          patch.object(local.Client,"json",request),patch.object(local,"trace_evidence",observe)):
        try:
            begin = perf_counter_ns()
            bp.main()
            end = perf_counter_ns()
        except Intercept:
            need(dry,"Unexpected dry launch")
            return
        except SystemExit as exc:
            raise RuntimeError("Batch command failed") from exc
    need(not dry and len(server)==len(slots)==len(logs)==1,"Missing launch or trace")
    if timed:
        record["clocks"] = dict(line_ns=[t-begin for t in out.at],whole_ns=end-begin,prompt_ms=[],predicted_ms=[])
    else:
        need(any("CPU_Mapped model buffer size" in x for x in logs[0]),"No mapped model")
    tokens = request_rows(record,(local,templates,queries,bodies,pieces))
    need(output(record["rows"])==out.getvalue(),"Unexpected final answer output")
    record["stdout"] = out.getvalue()
    if partial is not None:
        partial.update(date=record["date"],stdout=record["stdout"],clocks=record["clocks"])
    observed.update(command=cli,stderr=err.getvalue(),cells=None if timed else cells)
    expect = {k:v for k,v in meta.items() if k!="ops"}
    mismatch = sorted(k for k in set(observed)|set(expect) if observed.get(k)!=expect.get(k))
    a.equal(observed,expect,"Unexpected live metadata fields "+str(mismatch))
    meta.update(observed)
    read_trace(record,logs[0],tokens)
    return record


def collect(root,pins,phase,out,proof):
    snapshot(root,pins)
    doc = dict(phase=phase,config=config(phase,pins),launches=[],summary={},
               proof_sha256=digest(proof) if proof is not None else None)
    timed = phase=="time"
    checks = validate(proof,pins)["launches"] if timed else doc["launches"]
    runtime = helpers(root)
    _,b,model = runtime
    need(sys.platform=="linux" and os.sysconf("SC_PAGE_SIZE")==4096,"Use Linux and a 4096-byte page size")
    paths = [model,Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]
    def state():
        need(sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns) for s in map(Path.stat,paths)]
    initial = state()
    partial = {}
    try:
        # The timing helper owns a private file descriptor and a nonblocking
        # exclusive lock. It checks the exact model SHA before any eviction.
        with b.owned_gguf(model,a.MODEL,a.BYTES,timed) as ready:
            for i,_ in enumerate(ARMS[phase]):
                need(initial==state(),"Changed inputs before launch")
                pages = ready()
                entry = launch(root,runtime,phase,i,pages,partial=partial)
                doc["launches"].append(entry)
                partial.clear()
                need(initial==state(),"Changed inputs during launch")
                inspect_launch(entry,phase,i,checks[0],checks[-1] if timed else None)
                print(progress(i,entry),flush=True)
        snapshot(root,pins)
        doc["summary"] = summary(doc)
        raw = encode(doc)
        validate(raw,pins,proof)
    except Exception as exc:
        doc["rejection"] = type(exc).__name__
        if partial:
            doc["interrupted"] = partial
        with out.with_suffix(".rejected.json").open("xb") as f:
            f.write(encode(doc))
        raise
    with out.open("xb") as f:
        f.write(raw)
    need(out.read_bytes()==raw,"Incomplete capture")
    print(console(doc).decode().splitlines()[-1],flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    verbs = cli.add_subparsers(dest="action",required=True)
    for name in ("prepare","preflight","check","time","audit"):
        cmd = verbs.add_parser(name)
        cmd.add_argument("--pins",type=Path,required=True)
        if name!="audit":
            cmd.add_argument("--source",type=Path,required=True)
        if name in ("prepare","preflight"):
            cmd.add_argument("--server-sha",required=True)
        else:
            cmd.add_argument("--out",type=Path,required=True)
            if name!="check":
                cmd.add_argument("--proof",type=Path,required=name=="time")
    args = cli.parse_args()
    os.umask(0o077)
    source = args.source.resolve(strict=True) if args.action!="audit" else None
    if args.action in ("prepare","preflight"):
        pins = prepare(source,args.pins.parent,args.server_sha)
        if args.action=="prepare":
            with args.pins.open("xb") as f:
                f.write(pins)
        else:
            need(args.pins.read_bytes()==pins,"Different launch manifest")
            runtime = helpers(source)
            for phase,arms in ARMS.items():
                config(phase,pins)
                for i in range(len(arms) if phase=="check" else 2):
                    launch(source,runtime,phase,i,None,dry=True)
        print("Verified",args.action,digest(pins))
        return
    pins = args.pins.read_bytes()
    proof = args.proof.read_bytes() if getattr(args,"proof",None) else None
    if args.action=="audit":
        sys.stdout.buffer.write(console(validate(args.out.read_bytes(),pins,proof)))
        return
    need(args.out.suffix==".json" and args.out.parent.is_dir() and not os.path.lexists(args.out) and
         not os.path.lexists(args.out.with_suffix(".rejected.json")),"Use a fresh capture name")
    collect(source,pins,args.action,args.out,proof)


if __name__=="__main__":
    main()
