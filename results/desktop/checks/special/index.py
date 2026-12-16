"""Compare full vocabulary payloads and paired startup clocks with a special-token index."""
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType


# Use exactly the same GGUFs, checker, stream parser, clock boundaries and order
# as the earlier byte-pair study. Bind the historical payloads as well so even
# agreement across all five new configurations cannot hide a common change.
HISTORY = Path("results/desktop/checks/pieces")
HERE = Path(__file__).resolve()
ROOT = next(d for d in HERE.parents if (d/HISTORY/"pieces.py").is_file())


def historical(name, expected):
    raw = (ROOT/HISTORY/name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Changed historical input " + name)
    return raw


code = historical("pieces.py", "a59fb6336b612422602ffaaa52455afafd0820824ed819158c79e1953d0c90bf")
report = historical("captures.json", "8d2e4db07c693584777dfcd0c26ae565012c03b770eeb53517dd611c9d35a337")
STOCK = {k:v["stream"] for k,v in json.loads(report)["captures"]["check"]["summary"].items()}
engine = ModuleType("vocabulary_trial")
# prepare(), snapshot() and live() must track this driver's file in the launch manifest.
engine.__file__ = str(HERE)
exec(compile(code, str(ROOT/HISTORY/"pieces.py"), "exec"), engine.__dict__)

engine.BASE = "07f3e28858280dd1a6569904a405e8ef182f5c2cf46cf341feaec8745906c2eb"
engine.DRIVER = "driver/index.py"
engine.DIRECT = "llmcpu indexed BPE specials"
OPTION = "LLMCPU_SPECIAL_INDEX"
engine.ARMS = {"stock":{"LLMCPU_STOCK":"1"},
               "disabled":{"LLMCPU_NO_VOCAB":"1", OPTION:"1"},
               "plain":{OPTION:"0"}, "direct":{OPTION:"1"}, "auto":{}}
BEFORE = {"src/desktop/CMakeLists.txt":"e664f32ebb66be19df86ff4d36b04a637451ab351767946a517369467e1dd150",
          "src/desktop/vocab.hpp":"9222411ce29ea9040ddfd8f5a333574fdde969735a5fef9b07ccf4eba239db1f"}


def identity(pins):
    src = engine.table(pins)
    engine.need({engine.DRIVER,engine.BINARY,*BEFORE} <= src.keys(), "Missing launch files")
    driver,binary = src.pop(engine.DRIVER),src.pop(engine.BINARY)
    engine.need(driver == engine.digest(HERE.read_bytes()), "Wrong driver")
    engine.need(engine.digest(engine.ledger(src | BEFORE)) == engine.BASE and
                all(src[k] != h for k,h in BEFORE.items()), "Unexpected source delta")
    return dict(server_sha256=binary,driver_sha256=driver,pins_sha256=engine.digest(pins),
                source_sha256=engine.digest(engine.ledger(src)))


original_check = engine.check_row


def check_row(row, expected, end):
    stop = original_check(row, expected, end)
    engine.same(row["stream"], STOCK[expected["model"]], "Changed historical vocabulary")
    return stop


engine.identity = identity
engine.check_row = check_row


def __getattr__(name):
    """Expose the shared replay functions to the archive and offline tests."""
    return getattr(engine, name)


if __name__ == "__main__":
    engine.main()
