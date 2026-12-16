"""Check and time two bounded prefetch schedules against four-row mapped Q4_K decoding."""
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from statistics import median
from types import ModuleType


FOUR = Path("results/desktop/avx512/q4-decode/four")
ROOT = next(d for d in Path(__file__).resolve().parents if (d/FOUR/"gemv.py").is_file())
ANCHORS = {
    "gemv.py":"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    "launch.sha256":"cf37c8ba536d4e348c35dffd9d50f8ed30262f11a150c34815ae4f284fb3ff7f",
    "raw/gemv131-q2-check.json.gz":"8bbe53e5da7fadffac0ca9d7e02af819c76cb629107ea486b90ba69b7e828207",
    "raw/gemv131-q2-avx2.json.gz":"c1bc75c765db90d841b935430035d244e5b015d2aa1bbb432df65cf33a780793",
    "raw/gemv131-q3-check.json.gz":"cfc477a0a4adb3c14c6cfbbf8a4d714d203a18caf989f34adf5dedfc8873c7ae",
    "raw/gemv131-q3-avx2.json.gz":"6d86bc8bfe806eaf55e30e1f6590cbcce8bfb6ce8be2510a3824f7ad22ee18b3",
    "prefetch/capture.py":"2914e9f4a0488aeca68313c1ffb63eeee90cb35585c130782fca20d0bf3566bf",
    "prefetch/timings.tsv":"3cecc3daf9c23b5529deadb077f2c64c42a331e92deed2abb72950f40ad0212d",
}
PARENT_SHA = "16d81dd5df397793a7ea1cbc6516f8a025967dd07429e70f575cfbd8deeb3e08"
BEFORE = {
    "src/desktop/dispatch.cpp":"9c8734f8cced57e094dc640c8b5881ee397aa7b0ebb6f4aeb2a9ac6bc781699e",
    "src/desktop/q4rows_512.inc":"cf5e07865c184834bf8aa42d4562ac1fd3f7b795c26fd42fa469aa31bbd5936c",
    "src/desktop/q4rows_512.hpp":"cb320b9459adced48736b36ef53629c4cba595eac7e4d5dbdc5a102b91129e15",
    "tests/q4raw.inc":"dbd48c546fe1eef8b2c02f3d49191d9af9172c1cd7cf78f8943e71008807edca",
}
CHANGES = set(BEFORE)
DRIVER = "driver/ahead.py"
ARMS = ("x4","t0_2","t1_6")
# Every arm occupies every position once for each of the two request orders.
ORDER = tuple(tuple(ARMS[i] for i in seq) for seq in (
    (0,1,2),(0,2,1),(1,2,0),(1,0,2),(2,0,1),(2,1,0)))
MARKERS = {k:f"llmcpu Q4_K prefetch {k} AVX-512 VNNI" for k in ARMS[1:]}


def pinned(name):
    body = (ROOT/FOUR/name).read_bytes()
    if sha256(body).hexdigest()!=ANCHORS[name]:
        raise ValueError("Changed historical input "+name)
    return body


def helper(name,file,driver=None):
    obj = ModuleType(name)
    path = ROOT/FOUR/file
    obj.__file__ = str(driver or path)
    exec(compile(pinned(file),str(path),"exec"),obj.__dict__)
    return obj


# The old score comparison uses its unmodified verifier. The second copy
# binds the new driver to each launch and uses the new controls below.
old = helper("four_reference","gemv.py")
run = helper("prefetch_trial","gemv.py",__file__)
need,same,encode,digest,table,ledger = old.need,old.same,old.encode,old.digest,old.table,old.ledger
MODELS,BINARY,Q4 = old.MODELS,old.BINARY,old.MARKER
SOURCE = pinned("launch.sha256")
CONFIG,VERIFY = run.config,run.verify_launch


def screen():
    trial = helper("kernel_screen","prefetch/capture.py")
    raw = pinned("prefetch/timings.tsv")
    passed = [arm for arm,rows in trial.stats(raw).items() if trial.aggregate(rows)[-1]]
    same(passed,list(ARMS[1:]),"Qualified schedules")
    return digest(raw)


SCREEN = screen()


@lru_cache(maxsize=4)
def reference(key,avx2):
    phase = "avx2" if avx2 else "check"
    raw = gzip.decompress(pinned(f"raw/gemv131-{key}-{phase}.json.gz"))
    doc = old.validate(raw,SOURCE)
    need(doc["phase"]==phase and doc["config"]["key"]==key,"Earlier score check")
    need(doc["launches"][1]["arm"]=="x4","Earlier four-row reference")
    return doc["launches"][1],digest(raw)


def identity(pins):
    files = table(pins)
    need({BINARY,DRIVER,*BEFORE}<=files.keys(),"Incomplete launch manifest")
    server,driver = files.pop(BINARY),files.pop(DRIVER)
    need(driver==digest(Path(__file__).read_bytes()) and len(files)==358 and
         digest(ledger(files|BEFORE))==PARENT_SHA and all(files[k]!=h for k,h in BEFORE.items()),
         "Different driver, parent or kernel changes")
    return dict(server_sha256=server,driver_sha256=driver,pins_sha256=digest(pins),source_sha256=digest(ledger(files)))


def prepare(root,folder,server):
    base,source,after = (table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after"))
    need(digest(ledger(base))==PARENT_SHA and set(after)==CHANGES and base|after==source,"Wrong source files")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    run.snapshot(root,pins)
    return pins


def config(key,pins,phase):
    m = CONFIG(key,pins,phase)
    _,ref = reference(key,m["avx2"])
    return m|dict(arms=list(ARMS),reference_sha256=ref,previous_launch_sha256=digest(SOURCE),screen_sha256=SCREEN)


def schedule(m):
    if not m["pairs"]:
        return [(0,a) for a in ARMS]
    return [(i,a) for i,order in enumerate(ORDER,1) for a in order]


def switches(m,arm):
    need(arm in ARMS,"Unknown prefetch policy")
    controls = old.switches(m,"x4")
    if arm!="x4":
        controls["LLMCPU_Q4_PREFETCH"] = arm
    return controls


def dispatch(m,arm,markers):
    old.dispatch(m,"x4",markers)
    expected = [] if m["avx2"] or arm=="x4" else [MARKERS[arm]]
    same([s for s in markers if "Q4_K prefetch" in s],expected,"Unexpected prefetch dispatch")
    need(not any("Q6_K dense strip" in s or "Q4_K x4 row queue" in s for s in markers),
         "Unrelated kernel active")


def verify_launch(m,e,pair,arm,answers):
    VERIFY(m,e,pair,arm,answers)
    if not pair:
        baseline,_ = reference(m["key"],m["avx2"])
        for field in ("rows","trace","metrics"):
            same(e[field],baseline[field],f"Different {field} from the historical four-row check")


def measurements(row):
    intervals = old.measurements(row)
    # Only consecutive token arrivals in one answer. Neither endpoint
    # outside the stream, nor time between requests, is a token pause.
    intervals["gap"] = max(b-a for a,b in pairwise(row["clock"][1:-1]))
    return intervals


def record(a,b,arm):
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def split(first):
        return median(r for r,order in zip(ratios,ORDER,strict=True)
                      if (order.index("x4")<order.index(arm))==first)
    return dict(x4=median(a),variant=median(b),ratios=ratios,paired=median(ratios),
                wins=sum(x>y for x,y in zip(a,b,strict=True)),overall=sum(a)/sum(b),
                x4_first=split(True),variant_first=split(False))


def summary(launches,timed):
    if not timed:
        baseline = launches[0]
        for e in launches[1:]:
            same(e["trace"],baseline["trace"],"Changed scores or token IDs")
        counts = baseline["metrics"]
        n = counts["tokens_predicted_total"]
        return dict(requests=len(baseline["rows"]),prompts=counts["prompt_tokens_total"],
                    outputs=n,eos=1,fp32=n*151936,
                    markers={e["arm"]:sum(s in MARKERS.values() for s in e["kernels"]) for e in launches},
                    x4_markers={e["arm"]:e["kernels"].count(Q4) for e in launches})
    data = {arm:[] for arm in ARMS}
    for e in launches:
        rows = {r["name"]:measurements(r) for r in e["rows"] if r["name"]!="warm"}
        rows["total"] = {k:(max if k=="gap" else sum)(r[k] for r in rows.values()) for k in rows["cache"]}
        data[e["arm"]].append(rows)
    out = {}
    for task in ("cache","brief","total"):
        out[task] = {}
        for metric in ("first","body","wall","decode","gap"):
            values = {k:[row[task][metric] for row in series] for k,series in data.items()}
            out[task][metric] = {arm:record(values["x4"],values[arm],arm) for arm in ARMS[1:]}
    return out


def line(e):
    return old.line(e)+" prefetch "+str(sum(s in MARKERS.values() for s in e["kernels"]))


def console(doc):
    lines = [line(e) for e in doc["launches"]]
    stats = doc["summary"]
    if doc["phase"]=="time":
        value = "paired body "+", ".join(f"{a} {stats['total']['body'][a]['paired']:.6f}" for a in ARMS[1:])
    else:
        value = f"{stats['fp32']} FP32"
    lines.append(f"PASS {doc['config']['model']} {doc['phase']} {value} {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


# Retain the published process controls, model locks, pin checks, question
# templates, HTTP timing and score tracing with the new policies installed.
run.DRIVER,run.CHANGES,run.ARMS = DRIVER,CHANGES,ARMS
run.identity,run.prepare,run.config = identity,prepare,config
run.schedule,run.switches,run.dispatch = schedule,switches,dispatch
run.verify_launch,run.measurements,run.summary = verify_launch,measurements,summary
run.line,run.console = line,console
contract,tasks,validate,snapshot = run.contract,run.tasks,run.validate,run.snapshot


if __name__=="__main__":
    run.main()
