"""Check visible-tile score fusion against the original graphs and the two-reduction build."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/avx512/prompt-attention/reductions/both")
BASE = next(p/PATH for p in HERE.parents if (p/PATH/"graph.py").is_file())
SCORES = "llmcpu tiled attention scores AVX-512"
FLAG = "LLMCPU_FA512_SCORES"
PINS = {
    "graph.py":"d8a090a4aab78fb04df3020f7d37ecc6f64b2107274a4ebcbb2722de3db9a2ec",
    "native.json.gz":"8a62c6401c9eb09717c266769667a2cd9c5c9de1ebbc510f8bd4851abe56b3ca",
}


def pinned(name):
    data = (BASE/name).read_bytes()
    if sha256(data).hexdigest()!=PINS[name]:
        raise ValueError("Changed reduction reference "+name)
    return data


joint = ModuleType("joint_reduction_checks")
joint.__file__ = str(BASE/"graph.py")
exec(compile(pinned("graph.py"),joint.__file__,"exec"),joint.__dict__)
guard, need = joint.guard, joint.need


def cases(pack):
    original = joint.cases(pack)
    # These probe modes include at least one tile of all positive zeros.
    # The skip and long modes have uniform hidden tiles but the remaining
    # tiles contain negative zeros, so they cannot fuse the score product.
    visible = {"positive","maskpad","diagonal","alternate"}
    tests = [t | dict(env=t["env"] | {FLAG:"1"},
                      scores=t["mask"] and t["gemm"] and t["args"][0] in visible)
             for t in original]
    baseline, = [t for t in original if t["name"]=="mask-visible"]
    for label,value in (("absent",None),("off","0"),("invalid","01")):
        env = baseline["env"] | ({} if value is None else {FLAG:value})
        tests.append(baseline | dict(name="score-"+label,env=env,scores=False))
    return tests


def check(test,row,wide):
    trace = row["candidate"]["trace"]
    active = wide and test["scores"]
    need(trace.count(SCORES)==int(active),test["name"]+" fused score dispatch")
    if active:
        need(all(m in trace and trace.index(m)<trace.index(SCORES) for m in (guard.MASK,guard.GEMM)),
             test["name"]+" early score marker")
        # The first tile can be mixed in other tests. Reductions on that
        # tile may complete before a later visible tile triggers fusion.
        if test["name"]=="mask-visible":
            need(trace.index(SCORES)<trace.index(joint.MAX),"Single-worker score order")
    candidate = row["candidate"] | dict(trace=[s for s in trace if s!=SCORES])
    joint.check(test,row | dict(candidate=candidate),wide)


def audit(report,files=False):
    # The original audit checks the patched driver, tests, links and all
    # dispatch markers. Also require each digest from the independent run.
    joint.maximum.previous_audit(report,files)
    mode = "normal" if report["wide"] else "restricted"
    raw = json.loads(gzip.decompress(pinned("native.json.gz")))
    prior = json.loads(raw["graphs"][mode])
    control = json.loads(raw["links"][mode])["control"]
    for p,h in report["links"]["previous"]["files"].items():
        if Path(p).name in guard.LIBS:
            need(h==control["llama/ggml/src/"+Path(p).name],"Different original library "+p)
    reference = {r["test"]["name"]:r["candidate"] for r in prior["cases"]}
    rows = report["cases"]
    need(len(reference)==78 and len(rows)==81 and sum(r["test"]["values"] for r in rows)==13330432,
         "Graph coverage")
    for row in rows:
        name = row["test"]["name"]
        saved = reference["mask-visible" if name.startswith("score-") else name]
        for k in ("inputs","outputs"):
            need(row["candidate"][k]==saved[k],name+" changed "+k)
    markers = (guard.GEMM,guard.PACK,guard.MASK,joint.MAX,joint.SOFTMAX,SCORES)
    counts = tuple(sum(r["candidate"]["trace"].count(m) for r in rows) for m in markers)
    need(counts==((43,39,27,31,27,21) if report["wide"] else (0,)*6),"Dispatch counts")
    print(f"PASS 81 matching graph records, {counts[3]} maximum, {counts[4]} softmax and {counts[5]} fused score selections")


def driver():
    return (joint.maximum.PINS | joint.PINS | {"both/"+k:v for k,v in PINS.items()} |
            {"graph.py":guard.digest(__file__)})


guard.driver, guard.cases, guard.check, guard.audit = driver, cases, check, audit


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action",required=True)
    run = commands.add_parser("run")
    for name in ("candidate","previous","directory"):
        run.add_argument(name,type=Path)
    run.add_argument("kind",choices=("wide","restricted"))
    run.add_argument("--pack",action="store_true",required=True)
    verify = commands.add_parser("audit")
    verify.add_argument("reports",type=Path,nargs="+")
    verify.add_argument("--files",action="store_true")
    args = cli.parse_args()
    if args.action=="run":
        guard.run(args)
    else:
        for path in args.reports:
            audit(json.loads(path.read_bytes()),args.files)
