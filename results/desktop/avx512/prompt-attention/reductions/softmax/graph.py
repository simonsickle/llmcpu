"""Compare the softmax candidate with both the original build and the row-bound graph records."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
PATH = Path("results/desktop/avx512/prompt-attention/mask")
BASE = next(p/PATH for p in HERE.parents if (p/PATH/"guard.py").is_file())
SOFTMAX = "llmcpu tiled attention softmax AVX-512"
PINS = {
    "guard.py":"c74f8d370c622999228515b852eff19e70a5f5e8e09dbe070810c275c71c8f3e",
    "probe.cpp":"d1125acaa24a85998bcefbe10e33feffb22d5905a9eecbd66c8793b454b54a3b",
    "rows/native.json.gz":"95f6d63a464e99f46509901f7bb7633cd4e478146f79797b60f9367d6fc4be5f",
}


def pinned(name):
    data = (BASE/name).read_bytes()
    if sha256(data).hexdigest()!=PINS[name]:
        raise ValueError("Changed graph input "+name)
    return data


# Use an isolated copy of the existing graph runner. Keep its linker,
# subprocess environment, raw byte comparison and file checks intact.
guard = ModuleType("softmax_graph_runner")
guard.__file__ = str(BASE/"guard.py")
exec(compile(pinned("guard.py"),guard.__file__,"exec"),guard.__dict__)
pinned("probe.cpp")
need, previous_cases, previous_check, previous_audit = guard.need, guard.cases, guard.check, guard.audit
baseline = json.loads(gzip.decompress(pinned("rows/native.json.gz")))["graphs"]


def cases(pack):
    need(pack is True, "The reference includes key packing")
    original = previous_cases(pack)
    visible, = [row for row in original if row["name"]=="mask-visible"]
    # In these modes every 64-lane row contains at least one -inf.
    # All other active cases have at least one fully visible row.
    hidden = {"mixed","views","mixture"}
    tests = [row | dict(env=row["env"] | {"LLMCPU_FA512_SOFTMAX":"1"},
                        softmax=row["gemm"] and row["args"][0] not in hidden)
             for row in original]
    for name, value in (("absent",None),("disabled","0"),("invalid","01")):
        flags = {} if value is None else {"LLMCPU_FA512_SOFTMAX":value}
        tests.append(visible | dict(name="softmax-"+name, env=visible["env"] | flags, softmax=False))
    return tests


def check(test, row, wide):
    trace = row["candidate"]["trace"]
    active = wide and test["softmax"]
    need(trace.count(SOFTMAX)==int(active),test["name"]+" softmax dispatch")
    if active:
        need(guard.GEMM in trace and trace.index(guard.GEMM)<trace.index(SOFTMAX), "Early softmax trace")
    # The earlier audit disallows unknown tiled attention markers.
    candidate = row["candidate"] | dict(trace=[line for line in trace if line!=SOFTMAX])
    previous_check(test,row | dict(candidate=candidate),wide)


def audit(report, files=False):
    previous_audit(report,files)
    wide = report["wide"]
    old = baseline["normal" if wide else "restricted"]
    reference = {row["test"]["name"]:row["candidate"] for row in old["cases"]}
    rows = report["cases"]
    need(len(rows)==66 and len(reference)==63, "Coverage")
    for row in rows:
        name = row["test"]["name"]
        prior = reference["mask-visible" if name.startswith("softmax-") else name]
        for key in ("inputs","outputs"):
            need(row["candidate"][key]==prior[key],name+" changed "+key)
    hits = sum(row["candidate"]["trace"].count(SOFTMAX) for row in rows)
    need(hits==(21 if wide else 0), "Softmax trace count")
    print(f"PASS 66 matching graph records, {hits} softmax selections")


guard.driver = lambda: PINS | {"graph.py":guard.digest(__file__)}
guard.cases, guard.check, guard.audit = cases, check, audit


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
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
