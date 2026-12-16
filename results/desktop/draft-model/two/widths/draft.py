"""Compare one and three draft tokens with direct Qwen3 generation on the same CPU."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import history

HERE=Path(__file__).resolve().parent
STUDY=Path("results/desktop/avx512/q4-decode/four-inputs/serve")
ROOT=next(p for p in HERE.parents if (p/STUDY/"launch.sha256").is_file())
PRIOR=ROOT/STUDY/"launch.sha256"
PRIOR_SHA="bc50f9152936dab35df3732c8b23c14a2b150542809004e0d01df9b9300af327"
SERVER="9e6690d2674316a1c1069bbd62b87c69d8b46b32621a4f2e98cf1dc9c7ca8ea3"
SOURCE="3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"


def read(path,expected=None):
    raw=path.read_bytes()
    if expected and sha256(raw).hexdigest()!=expected:
        raise ValueError("Changed width study input "+path.name)
    return raw


def module(name,path,raw):
    obj=ModuleType(name)
    obj.__file__=str(path)
    exec(compile(raw,str(path),"exec"),obj.__dict__)
    return obj


# The earlier paired-draft runner supplies process isolation, CPU affinity,
# locked GGUF validation, canonical reports, diagnostics and CLI parsing.
# No code or server from the paired build is needed in the measured product.
driver=ROOT/"results/desktop/draft-model/two/paired/draft.py"
read(driver.with_name("trace.py"),"0131b0673212000b93e1ca04912ef00b0bdc21f7fed4c08ed123f46b65ef8735")
base=module("runner",driver,read(driver,"84b4a4d0b30322b380ffe13dfa573b633a7a1199aaa02e4d083e8762312bc46d"))
g=base.g
need,same,digest,encode,table,ledger=g.need,g.same,g.digest,g.encode,g.table,g.ledger
WIDTH,CPUS,MODELS,PHASES=base.WIDTH,base.CPUS,base.MODELS,base.PHASES
DRIVER,TRACE_DRIVER,BINARY=base.DRIVER,base.TRACE_DRIVER,base.BINARY
HISTORY_DRIVER="driver/history.py"
FILES={DRIVER:HERE/"draft.py",TRACE_DRIVER:HERE/"trace.py",HISTORY_DRIVER:HERE/"history.py"}
need(Path(history.__file__).resolve()==FILES[HISTORY_DRIVER],"Unexpected history module")
TRACE=read(FILES[TRACE_DRIVER])
TOOL_HASHES={DRIVER:digest(read(FILES[DRIVER])),TRACE_DRIVER:digest(TRACE),
             HISTORY_DRIVER:digest(read(FILES[HISTORY_DRIVER]))}
trace=module("width_trace",FILES[TRACE_DRIVER],TRACE)

ARMS,QUESTIONS,STEPS=trace.ARMS,trace.QUESTIONS,trace.STEPS
TASKS=("advice","python","records","translation")
need(tuple(ARMS.items())==(("direct",0),("one",1),("three",3),("quad",3)),"Unexpected CPU settings")
need(tuple(QUESTIONS)==("warm",*TASKS,"reset") and
     digest(encode(QUESTIONS))=="4854b23e50e8e83c1ff4c89cd077028db8263ada6d7543adf7fd56a7a11468a4",
     "Changed chat prompts")
need(STEPS=={"warm":16,**dict.fromkeys(TASKS,96),"reset":16},"Unexpected chat limits")

# A Williams square and its reverse place each arm in every position twice.
# All arms in a round answer the same rotation of the four chats.
PERMUTATIONS=("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
LABELS=dict(zip("ABCD",ARMS,strict=True))
ORDER=tuple(tuple(LABELS[c] for c in word) for word in PERMUTATIONS)


def names(round_id):
    offset=max(0,round_id-1)%len(TASKS)
    return ("warm",*TASKS[offset:],*TASKS[:offset],"reset")


def identity(pins):
    files=table(pins)
    need({*FILES,BINARY}<=files.keys(),"Missing launch input")
    server=files.pop(BINARY)
    for key,path in FILES.items():
        need(files.pop(key)==TOOL_HASHES[key]==digest(read(path)),"Changed driver "+key)
    need(len(files)==360 and digest(ledger(files))==SOURCE,"Different four-input release")
    return dict(server_sha256=server,source_sha256=SOURCE,pins_sha256=digest(pins),
                driver_sha256=TOOL_HASHES[DRIVER],trace_sha256=TOOL_HASHES[TRACE_DRIVER],
                history_sha256=TOOL_HASHES[HISTORY_DRIVER])


def make_pins(folder,server):
    """Bind the original four-input product sources and this build's server."""
    original=table(read(PRIOR,PRIOR_SHA))
    need(original.pop(BINARY)==SERVER,"Different original server")
    original.pop("driver/four.py")
    code=read(folder/"source.sha256",SOURCE)
    need(code==ledger(original),"Wrong source for the four-input server")
    pins=ledger(original|{BINARY:server}|TOOL_HASHES)
    need(identity(pins)["server_sha256"]==server,"Changed server hash")
    return pins


_launch=base.launch
_analyze=base.analyze


def launch(root,local,models,m,arm,round=0,place=0,dry=False):
    """Enable four-input projection only for D, inside the launcher's clean environment."""
    running=local.running
    extra={"LLMCPU_Q4_FOUR":"1"} if arm=="quad" else {}

    @contextmanager
    def configured(*args,**kwargs):
        with patch.dict(os.environ,extra),running(*args,**kwargs) as client:
            yield client

    with patch.object(base,"QUESTIONS",names(round)),patch.object(local,"running",configured):
        return _launch(root,local,models,m,arm,round,place,dry=dry)


def metrics(rows,counts):
    """Count delivered IDs including EOG. Exclude arithmetic warm-up and reset."""
    result={}
    for row,work in zip(rows,counts,strict=True):
        key=row["name"]
        if key not in TASKS:
            continue
        c=row["clock"]
        first,last=c["arrivals_ns"][0],c["arrivals_ns"][-1]
        n=len(row["tokens"])
        # A full match ending with EOG can suppress one bonus. In that
        # case the last accepted proposal saves no further target call.
        need(n>=2 and work["views"]==n-work["accepted"]+work["bonuses"],
             "Wrong count of delivered tokens or verified positions")
        result[key]=dict(wall_ns=c["end_ns"]-c["start_ns"],ttft_ns=first-c["start_ns"],
                         decode_ns=last-first,outputs=n,continuations=n-1,
                         **{k:work[k] for k in ("views","offered","accepted","bonuses","four",
                                                "matched_eog","draft_us","verify_us")})
    need(set(result)==set(TASKS),"Wrong measured requests")
    result["total"]={k:sum(row[k] for row in result.values()) for k in result[TASKS[0]]}
    return result


def analyze(doc,pins,proof=None,fallback=None):
    """Recheck the captures, diagnostic prerequisites, rotations and historical results."""
    result=_analyze(doc,pins,proof,fallback)
    for e,stats in zip(doc["launches"],result["launches"],strict=True):
        need(tuple(row["name"] for row in e["rows"])==names(e["round"]),"Wrong question rotation")
        if e["cap"]==3:
            need(all(c["four"]>0 for c in stats["counts"][1:-1]),"Missing four-position verification")
    result["evaluated"]=sum(len(row["tokens"]) for row in doc["launches"][0]["rows"] if row["name"] in TASKS)
    if doc["phase"]!="time":
        history.compare(doc)
    return result


# Install the width-specific launch settings in a private copy of the
# runner. Its parser and report writer use the same hooks as offline replay.
base.__doc__=__doc__
base.FILES,base.TOOL_HASHES=FILES,TOOL_HASHES
base.trace,base.QUESTIONS,base.STEPS,base.ARMS=trace,QUESTIONS,STEPS,ARMS
base.TASKS,base.ORDER=TASKS,ORDER
base.identity,base.make_pins=identity,make_pins
base.launch,base.metrics,base.analyze=launch,metrics,analyze
snapshot,config,schedule=base.snapshot,base.config,base.schedule
prerequisites,validate,line,console=base.prerequisites,base.validate,base.line,base.console
prepare,preflight,collect,report=base.prepare,base.preflight,base.collect,base.report

if __name__=="__main__":
    base.main()
