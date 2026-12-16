"""Compare fixed and dynamically assigned Q4_K strips with four-row decoding enabled."""
from functools import lru_cache
import gzip
from hashlib import sha256
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
FOUR = Path("results/desktop/avx512/q4-decode/four")
ROOT = next(p for p in HERE.parents if (p/FOUR/"gemv.py").is_file())
CAPS = ROOT/"results/desktop/grammar-qwen/forecast/stream/command/after.sha256"
ANCHORS = {
    "gemv.py":"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    "source.sha256":"7ccb88f05722cf82fd17602e11dc2445716b992b7de8ac3af87718628c064f93",
    "launch.sha256":"cf37c8ba536d4e348c35dffd9d50f8ed30262f11a150c34815ae4f284fb3ff7f",
    "raw/gemv131-q2-check.json.gz":"8bbe53e5da7fadffac0ca9d7e02af819c76cb629107ea486b90ba69b7e828207",
    "raw/gemv131-q2-avx2.json.gz":"c1bc75c765db90d841b935430035d244e5b015d2aa1bbb432df65cf33a780793",
    "raw/gemv131-q3-check.json.gz":"cfc477a0a4adb3c14c6cfbbf8a4d714d203a18caf989f34adf5dedfc8873c7ae",
    "raw/gemv131-q3-avx2.json.gz":"6d86bc8bfe806eaf55e30e1f6590cbcce8bfb6ce8be2510a3824f7ad22ee18b3",
}


def pinned(name):
    raw = (ROOT/FOUR/name).read_bytes()
    if sha256(raw).hexdigest()!=ANCHORS[name]:
        raise ValueError("Changed four-row study input "+name)
    return raw


def controller(name,path):
    # Keep the old score verifier independent from the new switch and schedule.
    mod = ModuleType(name)
    mod.__file__ = str(path)
    exec(compile(pinned("gemv.py"),str(ROOT/FOUR/"gemv.py"),"exec"),mod.__dict__)
    return mod


old = controller("four_row_reference",ROOT/FOUR/"gemv.py")
run = controller("queued_rows",__file__)
need,same,encode,digest,table,ledger = old.need,old.same,old.encode,old.digest,old.table,old.ledger
MODELS,BINARY,DRIVER = old.MODELS,old.BINARY,"driver/schedule.py"
SOURCE = pinned("launch.sha256")
CHANGES = {"src/desktop/dispatch.cpp","src/desktop/matrix.cpp","src/desktop/tiles.hpp","tests/q4raw.inc"}
Q4 = old.MARKER
MARKER = "llmcpu Q4_K x4 row queue AVX-512 VNNI"
ARMS = ("fixed","queue")
FIRST = tuple("fixed" if arm=="plain" else "queue" for arm in old.FIRST)
CHECK_ID,CHECK_CONFIG,CHECK_RUN,SUMMARY = run.identity,run.config,run.verify_launch,run.summary


def parent():
    # The release also contains the two launcher changes for capped drafts.
    raw = CAPS.read_bytes()
    need(digest(raw)=="ee95460fa4581f4a391f81948e3c143d2472ac6e13f8f24a9d7277797366038e","Draft manifest")
    base = pinned("source.sha256")
    need(old.identity(SOURCE)["source_sha256"]==digest(base),"Earlier server source")
    files,updates = table(base),table(raw)
    need(len(files)==352 and set(updates)=={"scripts/local.py","tests/test_desktop.py"}<=files.keys(),
         "Unexpected launcher edits")
    return files|updates


PARENT = parent()


@lru_cache(maxsize=4)
def reference(key,avx2):
    phase = "avx2" if avx2 else "check"
    raw = gzip.decompress(pinned(f"raw/gemv131-{key}-{phase}.json.gz"))
    doc = old.validate(raw,SOURCE)
    need(doc["phase"]==phase and doc["config"]["key"]==key,"Earlier check identity")
    # The archived validator has already compared both arms at every position.
    return doc["launches"][1],digest(raw)


def identity(pins):
    meta = CHECK_ID(pins)
    files = table(pins)
    need(set(files)==PARENT.keys()|{BINARY,DRIVER} and
         {k for k,h in PARENT.items() if files[k]!=h}==CHANGES,"Unexpected source changes")
    return meta


def prepare(root,folder,server):
    base,source,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(base==PARENT and set(after)==CHANGES and base|after==source,"Unexpected queue patch")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    run.snapshot(root,pins)
    return pins


def config(key,pins,phase):
    m = CHECK_CONFIG(key,pins,phase)
    _,ref = reference(key,m["avx2"])
    return m|dict(arms=list(ARMS),reference_sha256=ref,previous_launch_sha256=digest(SOURCE))


def schedule(m):
    if not m["pairs"]:
        return [(0,arm) for arm in ARMS]
    return [(i,arm) for i,first in enumerate(FIRST,1) for arm in (ARMS if first=="fixed" else ARMS[::-1])]


def switches(m,arm):
    need(arm in ARMS,"Unknown assignment")
    controls = old.switches(m,"x4")
    if arm=="queue":
        controls["LLMCPU_Q4_QUEUE"] = "1"
    return controls


def dispatch(m,arm,markers):
    old.dispatch(m,"x4",markers)
    expected = [MARKER] if arm=="queue" and not m["avx2"] else []
    same([s for s in markers if "Q4_K x4 row queue" in s],expected,"Unexpected Q4_K queue dispatch")
    need(not any("Q6_K dense strip" in s for s in markers),"Unexpected Q6_K test kernel")


def verify_launch(m,e,pair,arm,answers):
    CHECK_RUN(m,e,pair,arm,answers)
    if not pair:
        baseline,_ = reference(m["key"],m["avx2"])
        for key in ("rows","trace","metrics"):
            same(e[key],baseline[key],f"Changed {key} from the earlier same-ISA four-row check")


def record(a,b):
    # The original six orders stay balanced. Only the two arm names change.
    renamed = {"plain":"fixed","x4":"queue","plain_first":"fixed_first","x4_first":"queue_first"}
    return {renamed.get(k,k):v for k,v in old.record(a,b).items()}


def summary(launches,timed):
    stats = SUMMARY(launches,timed)
    if not timed:
        stats["x4_markers"] = stats["markers"]
        stats["markers"] = {e["arm"]:e["kernels"].count(MARKER) for e in launches}
    return stats


def line(e):
    return old.line(e)+" queue "+str(e["kernels"].count(MARKER))


# The archived code supplies the process launcher, template, CPU mask,
# controls, streamed timing, proof replay and validation of each event.
run.DRIVER,run.CHANGES,run.ARMS,run.FIRST = DRIVER,CHANGES,ARMS,FIRST
run.identity,run.prepare,run.config = identity,prepare,config
run.schedule,run.switches,run.dispatch = schedule,switches,dispatch
run.verify_launch,run.record,run.summary,run.line = verify_launch,record,summary,line
contract,tasks,measurements = run.contract,run.tasks,run.measurements
validate,console,snapshot = run.validate,run.console,run.snapshot


if __name__=="__main__":
    run.main()
