"""Compare uncached Qwen3 prefill with the same Linux server and optional AVX-512 tiles."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
STUDY = ROOT/"results/desktop/kv-wide"
ADAPTER = STUDY/"hint/integrated/live.py"
ADAPTER_PIN = "24e90be3a8b6b6114e3796d3388600ea1779dc8858beb1ea780fc1a9e597236f"
HINT_PIN = "3b0f3d3e4d555ad7a65b78fa252868409e8dca979427193936880bc508f410f0"
PARENT = STUDY/"four/after.sha256"
PARENT_PIN = "7e1d3569a649140d50dbb6fe8b77b03f2320d1f76e8400072e3f89dd251e5898"
if sha256((STUDY/"hint/serve/hint.py").read_bytes()).hexdigest()!=HINT_PIN:
    raise ValueError("Changed archive helper")
sys.path.insert(0,str(STUDY/"hint/serve"))
import hint as h
from hint import edit, need

MARK = "llmcpu tiled attention AVX-512"
ARMS = ("plain","wide")
LENGTHS = (512,2048,4096)
OUTPUTS = 4
FIRST = (0,1,1,0,1,0)
CHANGED = {"src/desktop/CMakeLists.txt","src/desktop/fa512.inc"}


def manifest(data):
    items = {}
    for line in data.decode().splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ((?:tests|src/desktop)/[a-zA-Z0-9_.-]+)",line)
        need(match and match[2] not in items,"Invalid or duplicate source pin")
        items[match[2]] = match[1]
    return items


def read_pins(path):
    pins = manifest(path.read_bytes())
    need(set(pins)==CHANGED,"Expected the two attention source pins")
    return pins


def adapter():
    # Retain the launcher, strict child observer and slot checks. Reserve room
    # for output after the 4,096-ID prompt and enable the tile switch alone.
    raw = ADAPTER.read_bytes()
    need(sha256(raw).hexdigest()==ADAPTER_PIN,"Different launcher observer")
    body = raw.decode().split("@contextmanager\ndef driver(")[0]
    need(body.count("4096")==5,"Unexpected launcher dimensions")
    body = edit(body.replace("4096","8192"),'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C")
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm=="wide":
        switches["LLMCPU_FA512"] = "1"''')
    live = ModuleType("prefill_launcher")
    live.__file__ = str(ADAPTER)
    exec(compile(body,str(ADAPTER),"exec"),live.__dict__)
    return live


def prompts(bank,original):
    # The middle prompt is an archived trajectory. Give the other two
    # prompts different initial IDs even before disabling cache reuse.
    directory = bank["directory"]
    def fill(n,branch,question):
        prefix,suffix = bank[branch],bank[question]
        page = directory + directory[1:]
        return prefix + page[:n-len(prefix)-len(suffix)] + suffix
    cases = {512:fill(512,"A","256"),2048:original[2048],4096:fill(4096,"B","3584")}
    need(tuple(map(len,cases.values()))==LENGTHS and len({x[0] for x in cases.values()})==3,"Prompt geometry")
    return cases


def schedule(kind):
    # Launch order is balanced per measured length. Negative pairs warm
    # the servers, and every request must reprocess its entire prompt.
    for j,n in enumerate(LENGTHS):
        for place in (0,1):
            yield n,0,-2,place,ARMS[place^(j%2)]
        if kind=="time":
            for pair,first in enumerate(FIRST):
                for place in (0,1):
                    yield n,0,pair,place,ARMS[place^first]


def trace(base,cfg,arm,events,entries):
    # The historical plain path still checks every hash, slot view, token
    # and Q8_0 dispatch. The additional marker belongs to the first prompt.
    scores = base(cfg,"plain",events,entries)
    active = arm=="wide" and not cfg["avx2"]
    markers = [e for e in events if e.startswith(("llmcpu tiled attention","llmcpu paired KV"))]
    need(markers==([MARK] if active else []),"Wrong attention path")
    if active:
        relevant = [e for e in events if e==MARK or e.startswith(("llmcpu slots ","llmcpu delivered "))]
        need(relevant[1 if cfg["kind"]=="check" else 0]==MARK,"Tile marker outside first prefill")
    return scores


def attach(p,serve,live):
    """Extend the pinned resident-server protocol with exit and stop receipts."""
    processes = {}
    send,capture,evaluate = serve.send,serve.capture,p.evaluate
    def start(stack,rr,args,cfg,arm,launch):
        client,proc = live.launch(p,stack,rr,args,cfg,arm,launch)
        processes[arm] = proc
        return client,proc

    def request(rr,client,parked,case,ids):
        stream = rr.local.events
        stop = {}
        def observe(*args,**kw):
            for when,event in stream(*args,**kw):
                if event["stop"]:
                    stop.update(finish=event["stop_type"],truncated=event["truncated"])
                yield when,event
        with patch.object(rr.local,"events",observe):
            return send(rr,client,parked,case,ids) | stop

    def record(args,proof):
        processes.clear()
        doc = capture(args,proof)
        for arm,proc in processes.items():
            doc["launches"][arm]["exit_status"] = proc.returncode
        return doc

    def inspect(doc,proof=None):
        launches,rows = {},[]
        for arm,launch in doc["launches"].items():
            classic = launch.copy()
            status = classic.pop("exit_status",None)
            need(type(status) is int and status in (0,-15),"Unexpected process status")
            launches[arm] = classic
        for row in doc["rows"]:
            classic = row.copy()
            need(classic.pop("finish",None)=="limit" and classic.pop("truncated",None) is False,
                 "Wrong stop reason or truncated input")
            rows.append(classic)
        return evaluate(dict(doc,launches=launches,rows=rows),proof)
    serve.start,serve.send,serve.capture,p.evaluate = start,request,record,inspect


@contextmanager
def driver(pins):
    live = adapter()
    parent = PARENT.read_bytes()
    need(sha256(parent).hexdigest()==PARENT_PIN and set(pins)==CHANGED,"Native source manifests")
    # Imports below are private to this context. Check both historical score
    # controls with their original verifier before adapting it to full prefill.
    with h.archive("server") as a:
        p,serve = a.p,sys.modules["serve"]
        meta,index = p.read((a.HERE/"build.json").read_bytes()),p.read(a.INDEX.read_bytes())
        refs = {}
        anchors,tools = {},p.tools
        for restricted in (False,True):
            key = "check-mapped"+("-avx2" if restricted else "")
            doc = a.capture(meta,index,key)
            refs["server/"+key+".json"] = index[key]["json"]["sha256"]
            if restricted:
                p.eq(doc["bank"],bank,"Different reference banks")
            else:
                bank = doc["bank"]
            row, = (r for r in doc["rows"] if r["case"]["arm"]=="plain" and r["case"]["length"]==2048)
            anchors[restricted] = (row["tokens"][:OUTPUTS],doc["summary"]["scores"]["2048"][:OUTPUTS])
        original = p.prompts(bank)
        def cases(ids):
            p.eq(ids,bank,"Tokenizer output changed")
            return prompts(ids,original)
        config,controls,check = p.config,p.controls,p.check_trace
        def settings(kind,weights,avx2):
            need(weights=="mapped" and (kind=="check" or (kind=="time" and avx2 is False)),
                 "Only the automatic check can authorize timing")
            return config(kind,weights,avx2) | dict(ctx=8192,batch=8192)
        def env(cfg,arm):
            switches = controls(cfg,"plain") | live.DEFAULTS
            if arm=="wide":
                switches["LLMCPU_FA512"] = "1"
            return switches
        p.PINS = meta["sources"] | h.CHANGES | live.PINS | manifest(parent) | pins
        p.SOURCES = tuple(p.PINS)
        p.OUTPUTS,p.TARGETS,p.FIRST = OUTPUTS,LENGTHS,FIRST
        p.prompts,p.config,p.controls,p.schedule = cases,settings,env,schedule
        p.check_trace = lambda *args: trace(check,*args)
        p.flags = lambda layout: live.FLAGS.copy()
        p.tools = lambda: tools() | refs | {
            "hint/serve/hint.py":HINT_PIN,"hint/integrated/live.py":ADAPTER_PIN,
            "four/after.sha256":PARENT_PIN,"prefill.py":p.digest(Path(__file__))}
        attach(p,serve,live)
        yield p,serve,bank,anchors


def verify(p,doc,server,kind,anchors,proof=None,avx2=False):
    need(p.valid(server),"Invalid SHA-256 for server")
    p.eq(doc["settings"],p.config(kind,"mapped",avx2),"Wrong dispatch or execution phase")
    p.eq(doc["server_sha256"],server,"Unexpected server")
    p.verify(doc,proof)
    repeats = 1 if kind=="check" else 1+len(FIRST)
    count = len(LENGTHS)*repeats*OUTPUTS
    for arm in ARMS:
        p.eq(doc["launches"][arm]["counts"],
             dict(n_decode_total=count,tokens_predicted_total=count,prompt_tokens_total=sum(LENGTHS)*repeats,
                  prompt_tokens_cached_total=0),"Unexpected server work")
    if kind=="time":
        verify(p,p.read(proof),server,"check",anchors)
    else:
        tokens,scores = anchors[avx2]
        p.eq(doc["summary"]["scores"]["2048"],scores,"Different archived 2048-token scores")
        for row in doc["rows"]:
            if row["case"]["length"]==2048:
                p.eq(row["tokens"],tokens,"Different archived 2048-token winners")


def show(p,doc,raw):
    cfg = doc["settings"]
    print("Qwen3 0.6B Q8_0",cfg["kind"],"avx2" if cfg["avx2"] else "auto",doc["server_sha256"],"CPUs",p.CPUS)
    for arm,launch in doc["launches"].items():
        print(arm,"status",launch["exit_status"],"tile markers",launch["events"].count(MARK),
              json.dumps(launch["counts"],sort_keys=True))
    if cfg["kind"]=="check":
        print(doc["summary"]["compared_fp32"],"FP32 values compared, four rows also match the earlier 2048-ID run")
    else:
        for n in LENGTHS:
            for key in ("prompt","first","overall","decode","server"):
                print(n,key,json.dumps(doc["summary"][str(n)][key],sort_keys=True))
    print("PASS",p.sha(raw))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit"))
    cli.add_argument("--repo",type=Path)
    cli.add_argument("--pins",type=Path,required=True,help="sha256sum list for the two new native inputs")
    cli.add_argument("--server-sha",required=True)
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--avx2",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    audit = args.action=="audit"
    if audit:
        args.action = "time" if args.proof else "check"
    need((args.action=="time")==bool(args.proof),"Only timing takes --proof")
    need(not args.avx2 or args.action=="check","AVX2 is a score control only")
    with driver(read_pins(args.pins)) as (p,serve,_,anchors):
        proof = args.proof.read_bytes() if args.proof else None
        if proof:
            verify(p,p.read(proof),args.server_sha,"check",anchors)
        if audit:
            raw = args.out.read_bytes()
            doc = p.read(raw)
        else:
            rejected = args.out.with_suffix(".rejected.json")
            need(args.repo and args.out.parent.is_dir() and
                 not any(path.exists() or path.is_symlink() for path in (args.out,rejected)),
                 "Supply --repo and a fresh report path")
            args.binary = args.repo/"build/linux/bin/llama-server"
            args.weights = "mapped"
            doc = serve.capture(args,proof)
            try:
                doc["summary"] = p.evaluate(doc,proof)
                verify(p,doc,args.server_sha,args.action,anchors,proof,args.avx2)
            except Exception:
                with rejected.open("xb") as out:
                    out.write((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
                raise
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        verify(p,doc,args.server_sha,args.action,anchors,proof,args.avx2)
        if not audit:
            with args.out.open("xb") as out:
                out.write(raw)
        show(p,doc,raw)


if __name__=="__main__":
    main()
