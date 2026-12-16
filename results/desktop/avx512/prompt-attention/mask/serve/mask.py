"""Compare tiled attention with packed keys, with or without the AVX-512 mask path."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
PACKED = ROOT/"results/desktop/avx512/prompt-attention/pack/serve"
if not (PACKED/"pack.py").is_file():
    PACKED = ROOT/"local-runs/slot97/pack-live"
PACK_PIN = "47305ce305a7e88d53bcc66babdfa6abe03bf4195a97265e30aef1349418dd0c"


def parent(name,pin):
    path = PACKED/(name+".py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Changed packing helper "+name)
    module = ModuleType("packed_"+name)
    module.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),module.__dict__)
    return module


packed = parent("pack",PACK_PIN)
base = packed.base
need,edit,read_pins,verify = base.need,base.edit,base.read_pins,base.verify
ARMS,LENGTHS,FIRST,MARK,PACK = packed.ARMS,packed.LENGTHS,packed.FIRST,packed.MARK,packed.PACK
MASK = "llmcpu tiled attention mask AVX-512"


def adapter():
    raw = base.ADAPTER.read_bytes()
    need(sha256(raw).hexdigest()==base.ADAPTER_PIN,"Changed launcher observer")
    body = raw.decode().split("@contextmanager\ndef driver(")[0]
    need(body.count("4096")==5,"Unexpected launcher dimensions")
    body = edit(body.replace("4096","8192"),'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_FA512="1", LLMCPU_FA512_PACK="1")
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm=="wide":
        switches["LLMCPU_FA512_MASK"] = "1"''')
    live = ModuleType("mask_launcher")
    live.__file__ = str(base.ADAPTER)
    exec(compile(body,str(base.ADAPTER),"exec"),live.__dict__)
    return live


def trace(original,cfg,arm,events,entries):
    scores = original(cfg,"plain",events,entries)
    markers = [e for e in events if e.startswith(("llmcpu tiled attention","llmcpu paired KV"))]
    expected = [] if cfg["avx2"] else [PACK,MARK]
    need([e for e in markers if e!=MASK]==expected,"Wrong packing or product path")
    need(markers.count(MASK)==int(not cfg["avx2"] and arm=="wide"),"Wrong mask path")
    if expected:
        # Workers can encounter the first eligible mask at different times.
        # All three markers still belong to the initial prompt computation.
        relevant = [e for e in events if e in markers or e.startswith(("llmcpu slots ","llmcpu delivered "))]
        offset = int(cfg["kind"]=="check")
        need(relevant[offset:offset+len(markers)]==markers,"Markers outside initial prefill")
    return scores


@contextmanager
def driver(pins):
    with packed.driver(pins) as (p,serve,bank,anchors):
        controls,tools = p.controls,p.tools
        def env(cfg,arm):
            switches = controls(cfg,"wide")
            if arm=="wide":
                switches["LLMCPU_FA512_MASK"] = "1"
            return switches
        p.controls = env
        p.tools = lambda: tools() | {"mask.py":p.digest(Path(__file__))}
        yield p,serve,bank,anchors


def show(p,doc,raw):
    for arm in ARMS:
        print(arm,"mask markers",doc["launches"][arm]["events"].count(MASK))
    packed.show(p,doc,raw)


# The parent module was loaded privately so its unmodified comparison
# remains available to the archive verifier.
base.adapter,base.trace,base.driver,base.show = adapter,trace,driver,show


if __name__=="__main__":
    base.main()
