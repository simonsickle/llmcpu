"""Isolate the extra FP16 key transpose with tiled attention enabled on both servers."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
COMMON = ROOT/"results/desktop/avx512/prompt-attention/serve"
if not (COMMON/"prefill.py").is_file():
    COMMON = ROOT/"local-runs/slot97/fa-live"
BASE_PIN = "7f70cd3275b70d486e6c9491a9df6f736023361fe3ecf6c9fc3d1477fdf97fe3"


def shared(name,pin):
    path = COMMON/(name+".py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Changed prefill helper "+name)
    mod = ModuleType("shared_"+name)
    mod.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),mod.__dict__)
    return mod


base = shared("prefill",BASE_PIN)
need,edit,read_pins,verify = base.need,base.edit,base.read_pins,base.verify
ARMS,LENGTHS,FIRST,MARK = base.ARMS,base.LENGTHS,base.FIRST,base.MARK
PACK = "llmcpu tiled attention K pack AVX-512"


def adapter():
    # As in the original measurement, observe the bundled launcher directly.
    raw = base.ADAPTER.read_bytes()
    need(sha256(raw).hexdigest()==base.ADAPTER_PIN,"Different launcher observer")
    body = raw.decode().split("@contextmanager\ndef driver(")[0]
    need(body.count("4096")==5,"Unexpected launcher dimensions")
    body = edit(body.replace("4096","8192"),'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_FA512="1")
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm=="wide":
        switches["LLMCPU_FA512_PACK"] = "1"''')
    live = ModuleType("pack_launcher")
    live.__file__ = str(base.ADAPTER)
    exec(compile(body,str(base.ADAPTER),"exec"),live.__dict__)
    return live


def trace(original,cfg,arm,events,entries):
    scores = original(cfg,"plain",events,entries)
    expected = [] if cfg["avx2"] else [MARK] if arm=="plain" else [PACK,MARK]
    markers = [e for e in events if e.startswith(("llmcpu tiled attention","llmcpu paired KV"))]
    need(markers==expected,"Wrong tiled attention or packing path")
    if expected:
        relevant = [e for e in events if e in expected or e.startswith(("llmcpu slots ","llmcpu delivered "))]
        offset = int(cfg["kind"]=="check")
        need(relevant[offset:offset+len(expected)]==expected,"Markers outside initial prefill")
    return scores


original_driver = base.driver


@contextmanager
def driver(pins):
    with original_driver(pins) as (p,serve,bank,anchors):
        controls,tools = p.controls,p.tools
        def env(cfg,arm):
            switches = controls(cfg,"wide")
            if arm=="wide":
                switches["LLMCPU_FA512_PACK"] = "1"
            return switches
        p.controls = env
        p.tools = lambda: tools() | {"pack.py":p.digest(Path(__file__))}
        yield p,serve,bank,anchors


def show(p,doc,raw):
    for arm in ARMS:
        events = doc["launches"][arm]["events"]
        print(arm,"key transpose markers",events.count(PACK))
    original_show(p,doc,raw)


# Only this isolated module receives the comparison-specific settings.
original_show = base.show
base.adapter,base.trace,base.driver,base.show = adapter,trace,driver,show


if __name__=="__main__":
    base.main()
