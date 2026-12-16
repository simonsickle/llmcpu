"""Compare score scaling in registers with the earlier AVX-512 reductions on uncached Qwen3 prompts."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
STUDY = ROOT/"results/desktop/avx512/prompt-attention"
PRIOR = STUDY/"reductions/both/serve"
INTEGRATED = ROOT/"results/desktop/batching/prefix-blocks/dense/combined/integrated/source.sha256"
INTEGRATED_PIN = "52ee7a77c0da0a250f03ac7c8dc305b6f8f7fcbb1af74e6f91b922a2892437cf"
LAUNCHER = "e3c86f20b2e2ea7e3e3b6a4eb8784c37d568583577df7fe40ebe5281a008b9a6"
MATH_PIN = "c534507df4964ea82cafb4e3da11bf514a4181ae56586e76550ff0c6d7acb33d"
REDUCTIONS_PIN = "e0730f6a14bf18866a06c745d7a4c414de3081c5a6bc806775767061a1aac221"
CONTROL = {
    "check":"82f7df6aea75073617a9645e6e465454ddf521a174b1dd82463a8cb012c4fc0c",
    "avx2-check":"7dd7dc97928ab8b0ddca18d961d689bf2d471530ddb67f3d76c177175ed1b05a",
    "time":"7f6713aa0a145fcdb387db88b87738adb4b29f932ca7291e12c7a25a3073b525",
}


def pinned(path,expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError("Changed input "+str(path))
    return raw


def load(path,expected):
    module = ModuleType("score_"+path.stem)
    module.__file__ = str(path)
    exec(compile(pinned(path,expected),str(path),"exec"),module.__dict__)
    return module


mathrows = load(PRIOR/"mathrows.py",MATH_PIN)
base,need = mathrows.base,mathrows.need
ARMS,LENGTHS,FIRST = mathrows.ARMS,mathrows.LENGTHS,mathrows.FIRST
MARK,PACK,MASK,MAX,SOFTMAX = mathrows.MARK,mathrows.PACK,mathrows.MASK,mathrows.MAX,mathrows.SOFTMAX
SCORES = "llmcpu tiled attention scores AVX-512"
CHANGED = {"src/desktop/"+k for k in ("CMakeLists.txt","fa512.inc","fa512_scores.inc")}
common = load(STUDY/"serve/collect.py","b18a736f96a1d83821f43fcecc6139ede5ce25b59e87c06bada408b4af8de59f")


def control(p,key):
    path = PRIOR/"raw"/("reduce102-mapped-"+key+".json.gz")
    return p.read(gzip.decompress(pinned(path,CONTROL[key])))


def adapter():
    # Keep the independent observer of the bundled launcher's Popen call.
    body = pinned(base.ADAPTER,base.ADAPTER_PIN).decode().split("@contextmanager\ndef driver(")[0]
    need(body.count("4096")==5,"Unexpected launcher dimensions")
    body = base.edit(body.replace("4096","8192"),'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C",
                    LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1",
                    LLMCPU_FA512_MAX="1", LLMCPU_FA512_SOFTMAX="1",
                    LLMCPU_FA512_SCORES="1" if arm=="wide" else "0")
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"''')
    live = ModuleType("scores_launcher")
    live.__file__ = str(base.ADAPTER)
    exec(compile(body,str(base.ADAPTER),"exec"),live.__dict__)
    return live


def read_pins(path):
    pins = base.manifest(path.read_bytes())
    need(set(pins)==CHANGED,"Expected three source pins for score scaling")
    return pins


def trace(original,cfg,arm,events,entries):
    active = arm=="wide" and not cfg["avx2"]
    need(events.count(SCORES)==int(active),"Unexpected score fusion selection")
    # Both arms must meet the earlier wide path's complete dispatch and slot checks.
    result = mathrows.trace(original,cfg,"wide",[e for e in events if e!=SCORES],entries)
    if active:
        relevant = [e for e in events if e.startswith(("llmcpu tiled attention","llmcpu slots ","llmcpu delivered "))]
        offset = int(cfg["kind"]=="check")
        first = relevant[offset:offset+6]
        need(set(first)=={PACK,MARK,MASK,MAX,SOFTMAX,SCORES} and
             max(first.index(MARK),first.index(MASK))<first.index(SCORES),"Score marker outside first visible tile")
    return result


@contextmanager
def driver(pins):
    # The candidate also includes the integrated prefix server and its newer Python launcher.
    integrated = {k:h for h,k in (s.split("  ") for s in pinned(INTEGRATED,INTEGRATED_PIN).decode().splitlines())}
    reductions = base.manifest(pinned(PRIOR/"after.sha256",REDUCTIONS_PIN))
    with mathrows.driver(pins) as (p,serve,bank,anchors):
        keys = {"scripts/batch_prompts.py","src/desktop/prefix_blocks.cmake",
                "src/desktop/slot_context.inc","src/desktop/slots.hpp"}
        p.PINS = p.PINS | {k:integrated[k] for k in keys} | {"scripts/local.py":LAUNCHER} | reductions | pins
        p.SOURCES = tuple(p.PINS)
        controls,tools = p.controls,p.tools
        p.controls = lambda cfg,arm: controls(cfg,"wide") | {"LLMCPU_FA512_SCORES":"1" if arm=="wide" else "0"}
        p.tools = lambda: tools() | {"scores.py":p.digest(Path(__file__)),"integrated/source.sha256":INTEGRATED_PIN,
                                     "reductions/after.sha256":REDUCTIONS_PIN,"serve/collect.py":p.digest(STUDY/"serve/collect.py")}
        yield p,serve,bank,anchors


def verify(p,doc,server,kind,anchors,proof=None,avx2=False):
    mathrows.verify(p,doc,server,kind,anchors,proof,avx2)
    if kind=="check":
        common.compare(control(p,"avx2-check" if avx2 else "check"),doc)


def show(p,doc,raw):
    for arm in ARMS:
        print(arm,"fused score markers",doc["launches"][arm]["events"].count(SCORES))
    mathrows.show(p,doc,raw)


# Replace only the private prefill instance, leaving the earlier archive replay independent.
base.CHANGED,base.read_pins = CHANGED,read_pins
base.adapter,base.trace,base.driver,base.show,base.verify = adapter,trace,driver,show,verify


if __name__=="__main__":
    base.main()
