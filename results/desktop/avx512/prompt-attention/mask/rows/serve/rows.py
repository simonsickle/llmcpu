"""Time ordinary Qwen3 prefill against the combined AVX-512 implementation."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
SOURCE = ROOT/"results/desktop/avx512/prompt-attention/mask/serve"
if not (SOURCE/"mask.py").is_file():
    SOURCE = ROOT/"local-runs/slot98/mask-live"
MASK_PIN = "0bd50d12c48b389816822a1e10b15453db446c69cebdc280c8411de62d2a59f6"


def parent(name,pin):
    path = SOURCE/(name+".py")
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("Changed mask helper "+name)
    module = ModuleType("masked_"+name)
    module.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),module.__dict__)
    return module


mask = parent("mask",MASK_PIN)
base = mask.packed.shared("prefill",mask.packed.BASE_PIN)
need,read_pins,verify,show = base.need,base.read_pins,base.verify,mask.show
ARMS,LENGTHS,FIRST = mask.ARMS,mask.LENGTHS,mask.FIRST
MARK,PACK,MASK = mask.MARK,mask.PACK,mask.MASK


def adapter():
    raw = base.ADAPTER.read_bytes()
    need(sha256(raw).hexdigest()==base.ADAPTER_PIN,"Changed launcher observer")
    body = raw.decode().split("@contextmanager\ndef driver(")[0]
    need(body.count("4096")==5,"Unexpected launcher dimensions")
    body = base.edit(body.replace("4096","8192"),'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C")
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"
    if arm=="wide":
        switches.update(LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1")''')
    live = ModuleType("rows_launcher")
    live.__file__ = str(base.ADAPTER)
    exec(compile(body,str(base.ADAPTER),"exec"),live.__dict__)
    return live


def trace(original,cfg,arm,events,entries):
    if arm=="wide":
        return mask.trace(original,cfg,arm,events,entries)
    scores = original(cfg,arm,events,entries)
    need(not any(e.startswith(("llmcpu tiled attention","llmcpu paired KV")) for e in events),
         "Unexpected attention optimization on the control")
    return scores


original_driver = base.driver


@contextmanager
def driver(pins):
    with original_driver(pins) as (p,serve,bank,anchors):
        controls,tools = p.controls,p.tools
        def env(cfg,arm):
            switches = controls(cfg,arm)
            if arm=="wide":
                switches.update(LLMCPU_FA512_PACK="1",LLMCPU_FA512_MASK="1")
            return switches
        p.controls = env
        p.tools = lambda: tools() | {"rows.py":p.digest(Path(__file__)),"mask.py":MASK_PIN,"pack.py":mask.PACK_PIN}
        yield p,serve,bank,anchors


# Modify only our private prefill module. The original mask driver is
# used independently to validate the earlier controls.
base.adapter,base.trace,base.driver,base.show = adapter,trace,driver,show


if __name__=="__main__":
    base.main()
