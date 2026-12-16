"""Measure request-local draft selection against direct, one- and three-guess decoding."""
from contextlib import contextmanager
from hashlib import sha256
import os
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PARENT = "3df0e6b2d493db3ffeb042dab95f54d8566420a84a69aab2a13ec23aa0ca0a77"
SOURCE = "3bb186685948b4251ad826cf5505d430a1f444ac0704e3c9c57f08f1a2c06118"
BEFORE = {
    "src/desktop/simple_kv.cmake":"5403d8af5cbc8d8460e0e53c77f7762aca598091a8465cb76f41de821cd13443",
    "src/desktop/simple_kv.hpp":"31e174a7ee91211f4fb7d06fdef658b4aeb5d3d32bca7617bbe5f3907aa10545",
    "tests/simple_kv.inc":"e412eea084a1e72a9ede040549fd6dd6276b456dc6bd086bc84def4a1666b392",
}


def module(name, path, body):
    obj = ModuleType(name)
    obj.__file__ = str(path)
    exec(compile(body, str(path), "exec"), obj.__dict__)
    return obj


# The earlier runner supplies Linux affinity and file checks, diagnostic
# prerequisites, canonical output, request clocks and CLI argument handling.
# Load an isolated copy so other experiments keep their own controls.
RUNNER = Path("results/desktop/draft-model/two/paired/draft.py")
driver = next(p/RUNNER for p in HERE.parents if (p/RUNNER).is_file())
raw = driver.read_bytes()
if (sha256(raw).hexdigest() != "84b4a4d0b30322b380ffe13dfa573b633a7a1199aaa02e4d083e8762312bc46d" or
        sha256(driver.with_name("trace.py").read_bytes()).hexdigest() !=
        "0131b0673212000b93e1ca04912ef00b0bdc21f7fed4c08ed123f46b65ef8735"):
    raise ValueError("Earlier launch protocol changed")
base = module("draft_runner", driver, raw)
g = base.g
need,same,digest,encode,table,ledger = g.need,g.same,g.digest,g.encode,g.table,g.ledger
WIDTH,CPUS,MODELS,PHASES = base.WIDTH,base.CPUS,base.MODELS,base.PHASES
DRIVER,TRACE_DRIVER,BINARY = base.DRIVER,base.TRACE_DRIVER,base.BINARY
FILES = {DRIVER:HERE/"draft.py", TRACE_DRIVER:HERE/"trace.py"}
TRACE = FILES[TRACE_DRIVER].read_bytes()
TOOL_HASHES = {DRIVER:digest(FILES[DRIVER].read_bytes()), TRACE_DRIVER:digest(TRACE)}
trace = module("adaptive_trace", FILES[TRACE_DRIVER], TRACE)

ARMS,QUESTIONS,STEPS = trace.ARMS,trace.QUESTIONS,trace.STEPS
TASKS = ("advice","python","records","translation")
need(tuple(ARMS.items()) == (("direct",0),("one",1),("quad",3),("adaptive",3)), "Unexpected CPU settings")
need(tuple(QUESTIONS) == ("warm",*TASKS,"reset") and
     digest(encode(QUESTIONS)) == "aa875a8efb1747bd5dd5ecfc61a40a996d18668f76c6754f4309c08685aeb0b2",
     "Changed chat prompts")
need(STEPS == {"warm":16,**dict.fromkeys(TASKS,96),"reset":16}, "Unexpected chat limits")

# Balance launch positions and pair order. Rotate the chats together
# within each round, bracketed by the same arithmetic question.
PERMUTATIONS = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
LABELS = dict(zip("ABCD",ARMS,strict=True))
ORDER = tuple(tuple(LABELS[c] for c in word) for word in PERMUTATIONS)


def names(round_id):
    offset = max(0,round_id-1)%len(TASKS)
    return ("warm",*TASKS[offset:],*TASKS[:offset],"reset")


def identity(pins):
    files = table(pins)
    need({*FILES,BINARY,*BEFORE} <= files.keys(), "Missing launch input")
    server = files.pop(BINARY)
    for key,path in FILES.items():
        need(files.pop(key) == TOOL_HASHES[key] == digest(path.read_bytes()), "Changed driver "+key)
    need(len(files) == 360 and digest(ledger(files)) == SOURCE and
         all(files[k] != v for k,v in BEFORE.items()), "Different adaptive source")
    need(digest(ledger(files|BEFORE)) == PARENT, "Different release parent")
    return dict(server_sha256=server,source_sha256=SOURCE,pins_sha256=digest(pins),
                driver_sha256=TOOL_HASHES[DRIVER],trace_sha256=TOOL_HASHES[TRACE_DRIVER])


def make_pins(folder,server):
    parent,code,changed = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(parent)) == PARENT and set(changed) == set(BEFORE) and
         parent|changed == code, "Wrong source or patch")
    pins = ledger(code|{BINARY:server}|TOOL_HASHES)
    need(identity(pins)["server_sha256"] == server, "Different server hash")
    return pins


_launch = base.launch
_analyze = base.analyze


def launch(root,local,models,m,arm,round=0,place=0,dry=False):
    """Set only the experiment switches after the inherited environment is cleared."""
    running = local.running
    extra = {}
    if arm in ("quad","adaptive"):
        extra["LLMCPU_Q4_FOUR"] = "1"
    if arm == "adaptive":
        extra["LLMCPU_SIMPLE_ADAPT"] = "1"

    @contextmanager
    def configured(*args,**kwargs):
        with patch.dict(os.environ,extra),running(*args,**kwargs) as client:
            yield client

    with patch.object(base,"QUESTIONS",names(round)),patch.object(local,"running",configured):
        return _launch(root,local,models,m,arm,round,place,dry=dry)


def metrics(rows,counts):
    """Count delivered IDs including EOG. Exclude arithmetic warm-up and reset."""
    result = {}
    for row,work in zip(rows,counts,strict=True):
        key = row["name"]
        if key not in TASKS:
            continue
        c = row["clock"]
        first,last = c["arrivals_ns"][0],c["arrivals_ns"][-1]
        n = len(row["tokens"])
        # A full match ending with EOG can suppress one bonus. In that
        # case the last accepted proposal saves no further target call.
        need(n >= 2 and work["views"] == n-work["accepted"]+work["bonuses"],
             "Wrong count of delivered tokens or verified positions")
        result[key] = dict(wall_ns=c["end_ns"]-c["start_ns"],ttft_ns=first-c["start_ns"],
                           decode_ns=last-first,outputs=n,continuations=n-1,
                           **{k:work[k] for k in ("views","offered","accepted","bonuses","four",
                                                  "matched_eog","draft_us","verify_us")})
    need(set(result) == set(TASKS), "Wrong measured requests")
    result["total"] = {k:sum(row[k] for row in result.values()) for k in result[TASKS[0]]}
    return result


def analyze(doc,pins,proof=None,fallback=None):
    """Recheck every rotation and require both proposal widths on the measured chats."""
    result = _analyze(doc,pins,proof,fallback)
    for e,stats in zip(doc["launches"],result["launches"],strict=True):
        need(tuple(row["name"] for row in e["rows"]) == names(e["round"]), "Wrong question rotation")
        measured = stats["counts"][1:-1]
        if e["arm"] == "quad":
            need(all(c["four"] > 0 for c in measured), "Missing four-position verification")
        if e["arm"] == "adaptive":
            widths = {d[0] for c in measured for d in c["decisions"]}
            need(widths == {1,3}, "Expected the adaptive launch to exercise both widths")
    result["evaluated"] = sum(len(row["tokens"]) for row in doc["launches"][0]["rows"] if row["name"] in TASKS)
    return result


base.__doc__ = __doc__
base.FILES,base.TOOL_HASHES = FILES,TOOL_HASHES
base.trace,base.QUESTIONS,base.STEPS,base.ARMS = trace,QUESTIONS,STEPS,ARMS
base.TASKS,base.ORDER = TASKS,ORDER
base.identity,base.make_pins = identity,make_pins
base.launch,base.metrics,base.analyze = launch,metrics,analyze
snapshot,config,schedule = base.snapshot,base.config,base.schedule
prerequisites,validate,line,console = base.prerequisites,base.validate,base.line,base.console
prepare,preflight,collect,report = base.prepare,base.preflight,base.collect,base.report

if __name__ == "__main__":
    base.main()
