"""Compare direct, eager and paired one-token decoding on four new Qwen3 chats."""
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
HISTORY = Path("results/desktop/draft-model/two/paired/launch.sha256")
PRIOR = next(p/HISTORY for p in HERE.parents if (p/HISTORY).is_file())
PRIOR_SHA = "3f46e9a63fc6228d43d73149cb3df628cb0f83704debd7ac9a94b0319c454fa8"
SERVER = "0d1f51286e1c815eaab3161d7278503584e4a18889bb548fc182a2c3ff7b6b4d"


def read(path,expected=None):
    raw=path.read_bytes()
    if expected and sha256(raw).hexdigest()!=expected:
        raise ValueError("Changed paired study input "+path.name)
    return raw


def module(name,path,raw):
    obj=ModuleType(name)
    obj.__file__=str(path)
    exec(compile(raw,str(path),"exec"),obj.__dict__)
    return obj


# Run the existing release, launcher, provenance and CLI checks in an
# isolated module. Pin both previous Python files before loading them.
manifest=read(PRIOR,PRIOR_SHA)
read(PRIOR.with_name("trace.py"),"0131b0673212000b93e1ca04912ef00b0bdc21f7fed4c08ed123f46b65ef8735")
driver=PRIOR.with_name("draft.py")
base=module("paired",driver,read(driver,"84b4a4d0b30322b380ffe13dfa573b633a7a1199aaa02e4d083e8762312bc46d"))
base.need(base.identity(manifest)["server_sha256"]==SERVER,"Server in original launch")
g=base.g
need,same,digest,encode,table,ledger=g.need,g.same,g.digest,g.encode,g.table,g.ledger
SOURCE,PARENT,NEW,BINARY=base.SOURCE,base.PARENT,base.NEW,base.BINARY
WIDTH,CPUS,MODELS,PHASES=base.WIDTH,base.CPUS,base.MODELS,base.PHASES
DRIVER,TRACE_DRIVER=base.DRIVER,base.TRACE_DRIVER
FILES={DRIVER:HERE/"draft.py",TRACE_DRIVER:HERE/"trace.py"}
TRACE=read(FILES[TRACE_DRIVER])
TOOL_HASHES={DRIVER:digest(read(FILES[DRIVER])),TRACE_DRIVER:digest(TRACE)}
trace=module("chat_trace",FILES[TRACE_DRIVER],TRACE)
ARMS,QUESTIONS,STEPS=trace.ARMS,trace.QUESTIONS,trace.STEPS
TASKS=("advice","python","records","translation")
same(ARMS,base.ARMS,"Unexpected CPU configurations")
need(tuple(QUESTIONS)==("warm",*TASKS,"reset"),"Unexpected chat questions")
need(STEPS=={"warm":16,**dict.fromkeys(TASKS,96),"reset":16},"Unexpected chat limits")

# Repeat all six launch permutations. Each of the four questions occupies
# each measured position three times per setting. The diagnostic launches
# and the first timed round use the original question order.
PERMUTATIONS=("ABC","BCA","CAB","CBA","ACB","BAC")*2
LABELS=dict(zip("ABC",ARMS,strict=True))
ORDER=tuple(tuple(LABELS[c] for c in word) for word in PERMUTATIONS)


def names(round_id):
    offset=max(0,round_id-1)%len(TASKS)
    return ("warm",*TASKS[offset:],*TASKS[:offset],"reset")


def make_pins(folder,server):
    """Require the same 361 product inputs. A rebuild has its own binary digest."""
    original=table(read(PRIOR,PRIOR_SHA))
    for name in (BINARY,*FILES):
        original.pop(name)
    code=read(folder/"source.sha256",SOURCE)
    need(code==ledger(original),"Wrong source for the paired server")
    pins=ledger(original|{BINARY:server}|TOOL_HASHES)
    need(identity(pins)["server_sha256"]==server,"Changed server hash")
    return pins


_launch=base.launch
_analyze=base.analyze


def launch(root,local,models,m,arm,round=0,place=0,dry=False):
    """Rotate just the request iteration order inside this one fresh server."""
    with patch.object(base,"QUESTIONS",names(round)):
        return _launch(root,local,models,m,arm,round,place,dry=dry)


def metrics(rows,counts):
    """Include all delivered IDs, including EOG. Exclude warm-up and reset."""
    result={}
    for row,work in zip(rows,counts,strict=True):
        key=row["name"]
        if key not in TASKS:
            continue
        c=row["clock"]
        first,last=c["arrivals_ns"][0],c["arrivals_ns"][-1]
        n=len(row["tokens"])
        # A matched end token can leave an undelivered target bonus.
        # That final acceptance does not save another target call.
        need(n>=2 and work["views"]==n-work["accepted"]+work["bonuses"],
             "Wrong count of delivered tokens or verified positions")
        result[key]=dict(wall_ns=c["end_ns"]-c["start_ns"],ttft_ns=first-c["start_ns"],
                         decode_ns=last-first,outputs=n,continuations=n-1,
                         **{k:work[k] for k in ("views","offered","accepted","bonuses","paired",
                                                "draft_us","verify_us")})
    need(set(result)==set(TASKS),"Wrong measured requests")
    result["total"]={k:sum(row[k] for row in result.values()) for k in result[TASKS[0]]}
    return result


def analyze(doc,pins,proof=None,fallback=None):
    """Keep the original checks on launches, prerequisites and client clocks."""
    result=_analyze(doc,pins,proof,fallback)
    for e in doc["launches"]:
        need(tuple(row["name"] for row in e["rows"])==names(e["round"]),"Wrong question rotation")
    # With natural stops, delivered token counts can be below the caps.
    result["evaluated"]=sum(len(row["tokens"]) for row in doc["launches"][0]["rows"] if row["name"] in TASKS)
    return result


# The previous runner owns the fresh process, CPU affinity, GGUF locks,
# append-only publication and offline replay. Supply this study's pinned
# Python inputs, chat protocol, schedule and natural-stop accounting.
base.__doc__=__doc__
base.FILES,base.TOOL_HASHES=FILES,TOOL_HASHES
base.trace,base.QUESTIONS,base.STEPS=trace,QUESTIONS,STEPS
base.TASKS,base.ORDER=TASKS,ORDER
base.make_pins,base.launch,base.metrics,base.analyze=make_pins,launch,metrics,analyze
identity,snapshot,config,schedule=base.identity,base.snapshot,base.config,base.schedule
prerequisites,validate,line,console=base.prerequisites,base.validate,base.line,base.console
prepare,preflight,collect,report=base.prepare,base.preflight,base.collect,base.report

if __name__=="__main__":
    base.main()
