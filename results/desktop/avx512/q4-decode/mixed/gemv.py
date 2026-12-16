"""Compare the mapped Q4_K and Q6_K singleton products independently and together."""
from functools import lru_cache
import gzip
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median
from types import ModuleType

HERE = Path(__file__).resolve().parent
BASE = Path("results/desktop/avx512/q4-decode/four")
OLD = next(p/BASE for p in HERE.parents if (p/BASE/"gemv.py").is_file())
ANCHORS = {
    "gemv.py":"4e005ea117209f46f29170633fe3542a8218379d6c272fd3a5822f04f801411b",
    "launch.sha256":"cf37c8ba536d4e348c35dffd9d50f8ed30262f11a150c34815ae4f284fb3ff7f",
    "raw/gemv131-q2-check.json.gz":"8bbe53e5da7fadffac0ca9d7e02af819c76cb629107ea486b90ba69b7e828207",
    "raw/gemv131-q2-avx2.json.gz":"c1bc75c765db90d841b935430035d244e5b015d2aa1bbb432df65cf33a780793",
    "raw/gemv131-q3-check.json.gz":"cfc477a0a4adb3c14c6cfbbf8a4d714d203a18caf989f34adf5dedfc8873c7ae",
    "raw/gemv131-q3-avx2.json.gz":"6d86bc8bfe806eaf55e30e1f6590cbcce8bfb6ce8be2510a3824f7ad22ee18b3",
}


def pinned(name):
    raw = (OLD/name).read_bytes()
    if sha256(raw).hexdigest()!=ANCHORS.get(name):
        raise ValueError("Different earlier four-row study file "+name)
    return raw


def controller(name,path):
    # Load two independent namespaces. The original verifies its own records.
    # The extended controller fingerprints this file in its launch manifest.
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(pinned("gemv.py"),str(OLD/"gemv.py"),"exec"),module.__dict__)
    return module


old = controller("q4_reference",OLD/"gemv.py")
run = controller("q4_q6",__file__)
need,same,digest,encode = old.need,old.same,old.digest,old.encode
table,ledger,MODELS,BINARY,DRIVER = old.table,old.ledger,old.MODELS,old.BINARY,old.DRIVER
SOURCE = pinned("launch.sha256")
old.identity(SOURCE)
CHANGES = old.CHANGES | {"src/desktop/CMakeLists.txt","src/desktop/kquants_vl.S","tests/kquants.cpp"}
Q6 = "llmcpu Q6_K dense strip AVX-512 VNNI"
Q4 = old.MARKER
ARMS = ("plain","q4","q6","both")
# The first four rows cover every directed pair of consecutive arms once.
# Reverse the order of the rows so each row sees both question orders.
WILLIAMS = ("ABDC","BCAD","CDBA","DACB","DACB","CDBA","BCAD","ABDC")
ORDERS = [tuple(ARMS["ABCD".index(c)] for c in row) for row in WILLIAMS]
CHECK_ID,CHECK_CONFIG,CHECK_RUN = run.identity,run.config,run.verify_launch


@lru_cache(maxsize=4)
def reference(key,avx2):
    phase = "avx2" if avx2 else "check"
    raw = gzip.decompress(pinned(f"raw/gemv131-{key}-{phase}.json.gz"))
    doc = old.validate(raw,SOURCE)
    need(doc["phase"]==phase and doc["config"]["key"]==key,"Wrong earlier score capture")
    return doc["launches"][0],digest(raw)


def identity(pins):
    meta = CHECK_ID(pins)
    paths = set(table(pins))
    need(len(paths)==354 and paths==set(table(SOURCE)),"Expected the same 352 source paths")
    return meta


def prepare(root,folder,server):
    parent,source,after = (table((folder/(name+".sha256")).read_bytes()) for name in ("parent","source","after"))
    need(set(after)==CHANGES and set(parent)==set(source) and parent|after==source and
         all(parent[k]!=h for k,h in after.items()),"Expected all nine kernel and test changes")
    pins = ledger({**source,BINARY:server,DRIVER:digest(Path(__file__).read_bytes())})
    run.snapshot(root,pins)
    return pins


def config(key,pins,phase):
    m = CHECK_CONFIG(key,pins,phase)
    _,previous = reference(key,m["avx2"])
    return m | dict(pairs=len(ORDERS) if phase=="time" else 0,reference_sha256=previous,
                    previous_launch_sha256=digest(SOURCE),arms=list(ARMS))


def schedule(m):
    if not m["pairs"]:
        return [(0,a) for a in ARMS]
    return [(i,a) for i,order in enumerate(ORDERS,1) for a in order]


def switches(m,arm):
    need(arm in ARMS,"Unknown kernel setting")
    env = old.switches(m,"x4" if arm in ("q4","both") else "plain")
    if arm in ("q6","both"):
        env["LLMCPU_Q6_GEMV"] = "1"
    return env


def dispatch(m,arm,markers):
    old.dispatch(m,"x4" if arm in ("q4","both") else "plain",markers)
    active = arm in ("q6","both") and not m["avx2"]
    need([s for s in markers if "Q6_K dense" in s]==([Q6] if active else []),"Unexpected Q6_K strip selection")
    if not active and not m["avx2"]:
        need("llmcpu Q6_K dot AVX-512 VNNI" in markers,"Missing original Q6_K decoder")


def verify_launch(m,e,pair,arm,answers):
    CHECK_RUN(m,e,pair,arm,answers)
    if not pair:
        baseline,_ = reference(m["key"],m["avx2"])
        for k in ("rows","trace","metrics"):
            same(e[k],baseline[k],f"{arm} differs from the previous same-ISA baseline in {k}")


def comparison(left,right,samples):
    a,b = samples[left],samples[right]
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def order(first):
        values = [r for r,row in zip(ratios,ORDERS,strict=True)
                  if (row.index(left)<row.index(right))==first]
        need(len(values)==4,"Unbalanced relative order")
        return median(values)
    return dict(ratios=ratios,paired=median(ratios),overall=sum(a)/sum(b),
                wins=sum(x>y for x,y in zip(a,b)),left_first=order(True),right_first=order(False))


def summary(launches,timed):
    if not timed:
        first = launches[0]
        for e in launches[1:]:
            same(e["trace"],first["trace"],"Per-position scores or deliveries differ")
        n = first["metrics"]["tokens_predicted_total"]
        counts = {e["arm"]:dict(q4=e["kernels"].count(Q4),q6=e["kernels"].count(Q6)) for e in launches}
        return dict(requests=len(first["rows"]),prompts=first["metrics"]["prompt_tokens_total"],
                    outputs=n,eos=1,fp32=151936*n,markers=counts)
    data = {arm:[] for arm in ARMS}
    for e in launches:
        times = {r["name"]:old.measurements(r)|dict(prefill=r["prompt_ms"]/1000)
                 for r in e["rows"] if r["name"]!="warm"}
        times["total"] = {k:times["cache"][k]+times["brief"][k] for k in times["cache"]}
        data[e["arm"]].append(times)
    def stats(task,metric):
        samples = {a:[r[task][metric] for r in rows] for a,rows in data.items()}
        return dict(medians={a:median(rows) for a,rows in samples.items()},
                    comparisons={a+"/"+b:comparison(a,b,samples) for a,b in combinations(ARMS,2)})
    return {task:{k:stats(task,k) for k in ("first","prefill","body","wall","decode")}
            for task in ("cache","brief","total")}


def line(e):
    return old.line(e)+" q6 "+str(e["kernels"].count(Q6))


def console(doc):
    lines = [line(e) for e in doc["launches"]]
    result = doc["summary"]
    if doc["phase"]=="time":
        ratios = result["total"]["body"]["comparisons"]
        value = "paired body "+" ".join(a+" %.6f"%ratios["plain/"+a]["paired"] for a in ARMS[1:])
    else:
        value = f"{result['fp32']} FP32"
    lines.append(f"PASS {doc['config']['model']} {doc['phase']} {value} {digest(encode(doc))}")
    return ("\n".join(lines)+"\n").encode()


# Keep the verified one-shot launcher, streamed completions, affinity checks,
# source checks, token accounting, clock validation and proof replay unchanged.
run.CHANGES,run.ARMS = CHANGES,ARMS
run.identity,run.prepare,run.config = identity,prepare,config
run.schedule,run.switches,run.dispatch = schedule,switches,dispatch
run.verify_launch,run.summary,run.line,run.console = verify_launch,summary,line,console
validate,snapshot = run.validate,run.snapshot


if __name__=="__main__":
    run.main()
