"""Measure exact row maxima and softmax together on the same packed Qwen3 prefill path."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
STUDY = ROOT/"results/desktop/avx512/prompt-attention"
SOURCE = STUDY/"mask/rows/serve"
ROWS_PIN = "b1552a579cb0d2dd2ed04e2d25efdf4902a1f675c1e3015397b9fbeb4eeb48b6"
WINDOWS_PIN = "15d0399497594664cbdcf476d0bd46a9fd666fd553acac4f50b25bcd8b52e360"


def parent(name,pin):
    path = SOURCE/(name+".py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Changed row-bound helper "+name)
    module = ModuleType("row_bound_"+name)
    module.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),module.__dict__)
    return module


rows = parent("rows",ROWS_PIN)
base,need,verify = rows.base,rows.need,rows.verify
ARMS,LENGTHS,FIRST = rows.ARMS,rows.LENGTHS,rows.FIRST
MARK,PACK,MASK = rows.MARK,rows.PACK,rows.MASK
MAX = "llmcpu tiled attention max AVX-512"
SOFTMAX = "llmcpu tiled attention softmax AVX-512"
CHANGED = {"src/desktop/"+k for k in ("CMakeLists.txt","fa512.inc","fa512_max.inc","fa512_softmax.inc")}


def read_pins(path):
    pins = base.manifest(path.read_bytes())
    need(set(pins)==CHANGED,"Expected four reduction source pins")
    return pins


def adapter():
    # Retain the bundled launcher, independent Popen observer and slot checks.
    raw = base.ADAPTER.read_bytes()
    need(sha256(raw).hexdigest()==base.ADAPTER_PIN,"Changed launcher observer")
    body = raw.decode().split("@contextmanager\ndef driver(")[0]
    need(body.count("4096")==5,"Unexpected launcher dimensions")
    body = base.edit(body.replace("4096","8192"),'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C",
                    LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1")
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm=="wide":
        switches.update(LLMCPU_FA512_MAX="1", LLMCPU_FA512_SOFTMAX="1")''')
    live = ModuleType("mathrows_launcher")
    live.__file__ = str(base.ADAPTER)
    exec(compile(body,str(base.ADAPTER),"exec"),live.__dict__)
    return live


def trace(original,cfg,arm,events,entries):
    scores = original(cfg,"plain",events,entries)
    markers = [e for e in events if e.startswith(("llmcpu tiled attention","llmcpu paired KV"))]
    expected = [PACK,MARK,MASK]+([MAX,SOFTMAX] if arm=="wide" else [])
    need(sorted(markers)==([] if cfg["avx2"] else sorted(expected)), "Unexpected attention paths")
    if markers:
        # Workers can encounter uniform masks and exceptional rows in different
        # orders. Each reduction needs a score product, which needs packed keys.
        need(markers.index(PACK)<markers.index(MARK) and
             all(markers.index(MARK)<markers.index(m) for m in (MAX,SOFTMAX) if m in markers),
             "Wrong attention order")
        relevant = [e for e in events if e in markers or e.startswith(("llmcpu slots ","llmcpu delivered "))]
        offset = int(cfg["kind"]=="check")
        need(relevant[offset:offset+len(markers)]==markers,"Markers outside initial prefill")
    return scores


@contextmanager
def driver(pins):
    previous = (STUDY/"windows/after.sha256").read_bytes()
    need(sha256(previous).hexdigest()==WINDOWS_PIN,"Different parent operator")
    with rows.driver(pins) as (p,serve,bank,anchors):
        # Keep the unchanged external interface and shared arithmetic in the
        # source checks even though the regular Linux build uses local functions.
        p.PINS = p.PINS | base.manifest(previous) | pins
        p.SOURCES = tuple(p.PINS)
        controls,tools = p.controls,p.tools
        def env(cfg,arm):
            switches = controls(cfg,"wide")
            if arm=="wide":
                switches.update(LLMCPU_FA512_MAX="1",LLMCPU_FA512_SOFTMAX="1")
            return switches
        p.controls = env
        p.tools = lambda: tools() | {"mathrows.py":p.digest(Path(__file__)),"windows/after.sha256":WINDOWS_PIN}
        yield p,serve,bank,anchors


def show(p,doc,raw):
    for arm in ARMS:
        events = doc["launches"][arm]["events"]
        print(arm,"maximum markers",events.count(MAX),"softmax markers",events.count(SOFTMAX))
    rows.show(p,doc,raw)


# The row-bound protocol and this prefill module are private copies. The
# collector uses a separate, unmodified instance to replay the earlier study.
base.CHANGED,base.read_pins = CHANGED,read_pins
base.adapter,base.trace,base.driver,base.show = adapter,trace,driver,show


if __name__=="__main__":
    base.main()
