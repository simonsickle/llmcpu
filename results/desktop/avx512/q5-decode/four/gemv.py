"""Compare dense Q5_K x1 and x4 using the fixed-length chat protocol on CPUs 0,2,4."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


HERE = Path(__file__).resolve()
PRIOR = Path("results/desktop/avx512/q4-decode/four/gemv.py")
ROOT = next(d for d in HERE.parents if (d/PRIOR).is_file())
raw = (ROOT/PRIOR).read_bytes()
if sha256(raw).hexdigest() != "4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b":
    raise ValueError("Different Q4_K protocol")
# Keep the original trace, request, server, accounting and timing validators.
# The live file lock must cover this driver, which also pins the imported code.
protocol = ModuleType("four")
protocol.__file__ = str(HERE)
exec(compile(raw,str(ROOT/PRIOR),"exec"),protocol.__dict__)
protocol.__doc__ = __doc__
need, digest, ledger, table = protocol.need, protocol.digest, protocol.ledger, protocol.table
BINARY, DRIVER = protocol.BINARY, protocol.DRIVER
PARENT_SHA = "0d03d03d16867a8c38cd55aee16994b1c01eb9941092bec83274fc1d2231e245"
BEFORE = {
    "src/desktop/dispatch.cpp":"154fc58ad9327bc7b6e8283d8bcd0a9194c2e7e94518d2e8ddda5e5638aacbc9",
    "src/desktop/matrix.cpp":"adaa33089ffc3e8f02257291ed7f2cf6753539d938a9cabe165495f399de3ca3",
    "src/desktop/q5raw.inc":"8f3bc9f9a2c2d7f073451c5710e8be8556e5c483fe3401cfbae5ba1cfe4ae408",
    "src/desktop/kquants_vl.S":"e233a9ac4d568969ad526aa61f98c5a93fd365a9e5050e7116438e9804adca57",
    "tests/q4raw.inc":"790374cc1c6b82a61964791e687f345aa8c2069454c13fcedcd88ceefc1f6c33",
}
NEW = "src/desktop/q5four_512.inc"
CHANGES = set(BEFORE)|{NEW}
MODELS = {"danube":"danube3-0.5b-q5","q2":"qwen2.5-1.5b-q5"}
FILES = {
    "danube":("h2o-danube3-500m-chat-Q5_K_M.gguf",368454816,
              "32645ff099bb40bf1f9d5035b5cda887ed54d3760e0ab1b5ac2dc8cdd2f7ab42"),
    "q2":("qwen2.5-1.5b-instruct-q5_k_m.gguf",1285494304,
          "b46661073c18e5b56a41fa320975f866a00def1ff08feef4718e013258896f8c"),
}
WIDTH = {"danube":32000,"q2":151936}
MARKER = "llmcpu Q5_K dense x4 AVX-512 VNNI"
FIRST = ("plain","x4","x4","plain","x4","plain","plain","x4")


def identity(pins):
    files = table(pins)
    need(files.get(DRIVER)==digest(HERE.read_bytes()) and BINARY in files,"Missing driver or server")
    server,driver = files.pop(BINARY),files.pop(DRIVER)
    need(CHANGES<=files.keys() and all(files[k]!=v for k,v in BEFORE.items()),"Kernel inputs")
    parent = files|BEFORE
    del parent[NEW]
    need(digest(ledger(parent))==PARENT_SHA,"Different unmodified sources")
    return dict(server_sha256=server,driver_sha256=driver,pins_sha256=digest(pins),source_sha256=digest(ledger(files)))


def prepare(root,folder,server):
    parent,source,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(parent))==PARENT_SHA and NEW not in parent and
         set(after)==CHANGES and parent|after==source,"Patch inputs")
    pins = ledger({**source,BINARY:server,DRIVER:digest(HERE.read_bytes())})
    protocol.snapshot(root,pins)
    return pins


configure, control = protocol.config, protocol.switches
send, checked, summarize = protocol.request, protocol.checked_row, protocol.summary


def config(key,pins,phase):
    return dict(configure(key,pins,phase),width=WIDTH[key],fixed=True,
                pairs=len(FIRST) if phase=="time" else 0)


def switches(m,arm):
    env = control(m,"plain")
    if arm=="x4":
        env["LLMCPU_Q5_GEMV4"] = "1"
    return env


def tasks(m,pair):
    # Check the same two measured requests on both instruction paths.
    return ["warm","brief","cache"] if pair and pair%2==0 else ["warm","cache","brief"]


def dispatch(m,arm,markers):
    need(all(isinstance(s,str) and s.startswith("llmcpu ") and s.isascii() and s.isprintable() and
             not s.startswith((*protocol.TAGS,"llmcpu prefix ","llmcpu indexed slot ","llmcpu Q5_K raw stock"))
             for s in markers) and markers==sorted(set(markers)) and "llmcpu greedy AVX2" in markers,
         "Dispatch evidence")
    isa = "AVX2" if m["avx2"] else "AVX-512 VNNI"
    need([s for s in markers if s.startswith("llmcpu Q5_K raw GEMV ")]==
         ["llmcpu Q5_K raw GEMV "+isa],"Mapped Q5_K decoding")
    need([s for s in markers if s.startswith("llmcpu Q5_K raw minimum ")] in
         (["llmcpu Q5_K raw minimum fused"],["llmcpu Q5_K raw minimum split"]),"Q5_K minimum")
    need([s for s in markers if s.startswith("llmcpu Q5_K tiled ")]==
         ["llmcpu Q5_K tiled "+isa+" 128x256 fma tail 2"],"Mapped Q5_K prefill")
    if m["avx2"]:
        need(not any("AVX-512" in s or "VNNI" in s for s in markers),"AVX2 fallback")
    need([s for s in markers if "dense x4" in s]==([MARKER] if arm=="x4" and not m["avx2"] else []),
         "Wrong x4 dispatch")


@contextmanager
def fixed(name):
    # The original protocol special-cases "warm" as a short exact answer.
    # Use its fixed-length branch even for the warm-up. Keep that request
    # out of the clocks and retain its real prompt and generated tokens.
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
        # trace() has checked every vocabulary width against the model.
        width = int(launches[0]["trace"][1].split()[-2])
        result.update(eos=0,fp32=width*result["outputs"])
    return result


for key in ("CHANGES","MODELS","FILES","FIRST","MARKER","identity","prepare","config","switches",
            "tasks","dispatch","request","checked_row","summary"):
    setattr(protocol,key,globals()[key])


def __getattr__(key):
    return getattr(protocol,key)


if __name__=="__main__":
    protocol.main()
