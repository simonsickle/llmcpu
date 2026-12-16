"""Compare two mapped Q4_K x4 inner products using the original three-worker chat protocol."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve()
PRIOR = Path("results/desktop/avx512/q4-decode/four")
ROOT = next(d for d in HERE.parents if (d/PRIOR/"gemv.py").is_file())
raw = (ROOT/PRIOR/"gemv.py").read_bytes()
if sha256(raw).hexdigest()!="4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Different Q4_K protocol")
# Bind the launch to this file, which pins the original driver above.
protocol = ModuleType("four")
protocol.__file__ = str(HERE)
exec(compile(raw,str(ROOT/PRIOR/"gemv.py"),"exec"),protocol.__dict__)
protocol.__doc__ = __doc__
need,digest,ledger,table = protocol.need,protocol.digest,protocol.ledger,protocol.table
BINARY,DRIVER = protocol.BINARY,protocol.DRIVER
PARENT_SHA = "3daefad7589e10cefb2d2e8c075939915f6195ffba79a1eaa175abfd8d1dcaf5"
BEFORE = {
    "src/desktop/dispatch.cpp":"f6386acb6cd353b27422d46d3d49b70a0fef420e514d0169cd5575ac48c5e4c4",
    "src/desktop/kquants_vl.S":"a14f3d17d80af3468cc47b6c517d8456c8150dfc5d291d8269b784cf34410fca",
    "src/desktop/q4rows_512.hpp":"c390715e0406492568addec26dcc11d04753638a3ede50e9f79b4787291ceac0",
}
NEW = "src/desktop/q4four_dp_512.inc"
CHANGES = set(BEFORE)|{NEW}
WIDTH = dict.fromkeys(protocol.MODELS,151936)
DENSE = protocol.MARKER
INDEX = "llmcpu indexed BPE specials"
MARKER = "llmcpu Q4_K x4 byte dots AVX-512 VNNI"
FIRST = ("plain","x4","x4","plain","x4","plain","plain","x4")


def identity(pins):
    files = table(pins)
    need(files.get(DRIVER)==digest(HERE.read_bytes()) and BINARY in files,"Missing driver or server")
    server,driver = files.pop(BINARY),files.pop(DRIVER)
    need(CHANGES<=files.keys() and all(files[k]!=v for k,v in BEFORE.items()),"Kernel inputs")
    parent = files|BEFORE
    del parent[NEW]
    need(digest(ledger(parent))==PARENT_SHA,"Different parent sources")
    return dict(server_sha256=server,driver_sha256=driver,pins_sha256=digest(pins),source_sha256=digest(ledger(files)))


def prepare(root,folder,server):
    parent,source,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(parent))==PARENT_SHA and NEW not in parent and
         set(after)==CHANGES and parent|after==source,"Patch inputs")
    pins = ledger({**source,BINARY:server,DRIVER:digest(HERE.read_bytes())})
    protocol.snapshot(root,pins)
    return pins


configure,control,dispatch_x4 = protocol.config,protocol.switches,protocol.dispatch
send,checked,summarize = protocol.request,protocol.checked_row,protocol.summary


def config(key,pins,phase):
    return dict(configure(key,pins,phase),fixed=True,pairs=len(FIRST) if phase=="time" else 0)


def switches(m,arm):
    # Retain the archive keys plain and x4. Both request four-row groups.
    env = control(m,"x4")
    if arm=="x4":
        env["LLMCPU_Q4_GEMV4_DP"] = "1"
    return env


def tasks(m,pair):
    return ["warm","brief","cache"] if pair and pair%2==0 else ["warm","cache","brief"]


def dispatch(m,arm,markers):
    # The original helper predates the BPE index and rejects any indexed
    # operation. Account for this one exact loader line separately.
    need(markers==sorted(set(markers)) and INDEX in markers,"BPE index or duplicate marker")
    with patch.object(protocol,"MARKER",DENSE):
        dispatch_x4(m,"x4",[s for s in markers if s!=INDEX])
    expected = [MARKER] if arm=="x4" and not m["avx2"] else []
    need([s for s in markers if "byte dots" in s]==expected,"Wrong byte-dot dispatch")


@contextmanager
def fixed(name):
    # Route warm-up through the fixed-length serializer too. Its answer
    # is checked on both paths and excluded from the timing calculation.
    if name!="warm":
        yield name
        return
    with patch.dict(protocol.CAPS,prime=protocol.CAPS[name]), \
         patch.dict(protocol.QUESTIONS,prime=protocol.QUESTIONS[name]):
        yield "prime"


def request(local,client,name,timed):
    with fixed(name) as key:
        return dict(send(local,client,key,timed),name=name)


def checked_row(row,name,m,timed):
    need(row["name"]==name,"Request order")
    with fixed(name) as key:
        return dict(checked(dict(row,name=key),key,m,timed),name=name)


def summary(launches,timed):
    result = summarize(launches,timed)
    if not timed:
        result["eos"] = 0
    return result


for key in ("CHANGES","FIRST","MARKER","identity","prepare","config","switches",
            "tasks","dispatch","request","checked_row","summary"):
    setattr(protocol,key,globals()[key])


def __getattr__(key):
    return getattr(protocol,key)


if __name__=="__main__":
    protocol.main()
