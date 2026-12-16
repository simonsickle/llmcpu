"""Check both AVX-512 reductions together and exercise every combination of their switches."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/avx512/prompt-attention/reductions")
BASE = next(p/PATH for p in HERE.parents if (p/PATH/"max/graph.py").is_file())
PINS = {
    "max/graph.py":"db9e98cbd2e1663963989bbc7b8d2011d7ac54221267420555a66c2780ea723d",
    "max/native.json.gz":"88e9eb56ab68f181433f37dae6ac8bb10d16f2386473f4ae49661621daf5184c",
    "softmax/graph.py":"a99047e11f931628bd3521ced64794079447d0a4fabed4733f44989cbd144c30",
    "softmax/native.json.gz":"d5a6693c8179d2b58bd27ce45d48b3d87ec6ce31def2277e40845a6ff0ff4dc4",
}


def pinned(name):
    data = (BASE/name).read_bytes()
    if sha256(data).hexdigest()!=PINS[name]:
        raise ValueError("Changed reduction input "+name)
    return data


def load(name):
    module = ModuleType(name+"_checks")
    module.__file__ = str(BASE/name/"graph.py")
    exec(compile(pinned(name+"/graph.py"),module.__file__,"exec"),module.__dict__)
    return module


maximum, softmax = load("max"), load("softmax")
guard, need = maximum.guard, maximum.need
MAX, SOFTMAX = maximum.MAX, softmax.SOFTMAX
OPTIONS = (("absent",None),("off","0"),("invalid","01"),("on","1"))


def cases(pack):
    # The last three tests of each study are the individual switch controls.
    tests = []
    for left,right in zip(maximum.cases(pack)[:-3],softmax.cases(pack)[:-3],strict=True):
        need(left["name"]==right["name"],"Different reduction workloads")
        tests.append(left | dict(env=left["env"] | right["env"],softmax=right["softmax"]))
    visible, = [t for t in tests if t["name"]=="mask-visible"]
    for (a,x),(b,y) in product(OPTIONS,repeat=2):
        if x==y=="1":
            continue  # Already covered by mask-visible.
        env = visible["env"].copy()
        for k,v in (("LLMCPU_FA512_MAX",x),("LLMCPU_FA512_SOFTMAX",y)):
            if v is None:
                del env[k]
            else:
                env[k] = v
        tests.append(visible | dict(name=f"switch-{a}-{b}",env=env,maximum=x=="1",softmax=y=="1"))
    return tests


def check(test,row,wide):
    # Each original checker verifies its own marker, GEMM order, all common
    # traces, both exit codes and the full input and output digests.
    trace = row["candidate"]["trace"]
    for study,other in ((maximum,SOFTMAX),(softmax,MAX)):
        candidate = row["candidate"] | dict(trace=[s for s in trace if s!=other])
        study.check(test,row | dict(candidate=candidate),wide)
    if wide and test["name"]=="mask-visible":
        need(trace.index(MAX)<trace.index(SOFTMAX),"Single-worker reduction order")


def audit(report, files=False):
    maximum.previous_audit(report,files)
    mode = "normal" if report["wide"] else "restricted"
    rows = report["cases"]
    need(len(rows)==78 and sum(r["test"]["values"] for r in rows)==12937216,"Graph coverage")
    for name in ("max","softmax"):
        raw = json.loads(gzip.decompress(pinned(name+"/native.json.gz")))
        prior = json.loads(raw["graphs"][mode])
        reference = {r["test"]["name"]:r["candidate"] for r in prior["cases"][:63]}
        for row in rows:
            case = row["test"]["name"]
            saved = reference["mask-visible" if case.startswith("switch-") else case]
            for k in ("inputs","outputs"):
                need(row["candidate"][k]==saved[k],f"{case} changed {name} {k}")
    def hits(marker):
        return sum(r["candidate"]["trace"].count(marker) for r in rows)
    counts = hits(MAX),hits(SOFTMAX)
    need(counts==((28,24) if report["wide"] else (0,0)),"Reduction dispatch counts")
    print(f"PASS 78 matching graph records, {counts[0]} maximum and {counts[1]} softmax selections")


guard.driver = lambda: maximum.PINS | PINS | {"graph.py":guard.digest(__file__)}
guard.cases, guard.check, guard.audit = cases, check, audit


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
