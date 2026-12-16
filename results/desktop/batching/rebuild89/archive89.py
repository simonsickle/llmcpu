"""Replay Qwen3 short-tail evidence and combine it with the earlier launcher checks."""
from argparse import ArgumentParser
from copy import deepcopy
from functools import lru_cache
from gzip import decompress
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
DRIVER = HERE / "driver"
SOURCE = HERE / "source"
RAW = HERE / "raw"
META = HERE / "correction.json"
INDEX = HERE / "captures.jsonl"
TABLE = HERE / "summary.md"
SEAL = HERE / "SHA256SUMS"
QUEUES = next(d for d in (HERE.parent / "rebuild85",
              *(p / "results/desktop/batching/rebuild85" for p in HERE.parents))
              if (d / "archive85.py").is_file())
PINS = {
    "archive85.py": "20fc107c3ac5214f6c9d3c476d596a75ab2ccce46ec7cca64d22812605217728",
    "correction.json": "8ddacfdcba54e35e9753dc5651e6dd9a5b60d145a4febe2c54845c6af0da4353",
}
REVISED = {
    "contract.py": "f70f9e764080f8111ebdcadb80672c129c877d1cf4c2413378bfe03a4dcc5b30",
    "replay.py": "1b3442f4bd85c97282b2f9027ddf8817d989d80731bdf436505f827c4c974f0c",
}
for folder, names in ((QUEUES, PINS), (DRIVER, REVISED)):
    for file, pin in names.items():
        if sha256((folder / file).read_bytes()).hexdigest() != pin:
            raise ValueError("Changed input " + file)
sys.path.insert(0, str(QUEUES))
import archive85 as queues
from provenance import eq, need, read, encode, sha, put, zipped

base = queues.parent
p = base.p
old = base.c
need(queues.HERE == QUEUES and base.HERE == QUEUES.parent / "rebuild83", "archive selection")
TREE = "1949e3ac26a26697e717b4801251aab0c3b18fcd93e81eb80901214be50fb5d5"
BAD = "bundle83-q3-window-9"
FAILED_JSON = "0db79f608d708a525cecefcacec6af8f8e4144a163bff0c20bae535f3d64f37c"
FAILED_LOG = "e8f6f1f0d7eac74f86858b97f3f70a0e0f0fee172603ccdd49179649b8ba3e87"
TERMINAL = "REJECT reduced reuse ['replay.py@260', 'replay.py@219', 'verify.py@170', 'contract.py@50']"
AUTO = {"bundle89-q3-" + case + "-9" for case in ("window", "raw", "chat", "fields")}
RESTRICTED = {name + "-avx2" for name in AUTO}
HEADER = """# Qwen3 partial prefix reuse at end of input

[Method](README.md) · [Rejected run](correction.json) · [Machine-readable results](captures.jsonl)

Each command reads eight requests into a window of nine. Evaluated prompt IDs
are shown for the prior server, the candidate with complete blocks, and the
candidate with partial tiles. The FP32 column counts the scores per arm.
Each row checks two ordinary candidate commands against their observed outputs.
The console links show the first twelve digits of the common output SHA-256.

| Case | Dispatch | Prior | Blocks | Partial | Generated IDs | FP32 per arm | CLI | Console |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
"""


def load(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verifier():
    # Load the exact previous verifier with an isolated reference to the new
    # scheduling oracle. Restore the original binding before checking any run.
    initial = (base.DRIVER / "contract.py").read_text().split("CASES=", 1)[1]
    revised = (DRIVER / "contract.py").read_text().split("CASES=", 1)[1]
    before = 'if m<width and arm=="blocks":'
    after = 'if m<width and arm in ("blocks","partial"):'
    need(initial.count(before) == 1 and revised == initial.replace(before, after), "oracle edit")
    contract = load(DRIVER / "contract.py", "_tail_contract")
    need(sys.modules["contract"] is old, "wrong original contract")
    try:
        sys.modules["contract"] = contract
        module = load(base.DRIVER / "verify.py", "_tail_verify")
    finally:
        sys.modules["contract"] = old
    need(module.c is contract and base.verify.c is old and queues.revised.c is old, "oracle isolation")
    return contract, module


c, verify = verifier()
CHANGED = {"scripts/batch_prompts.py": c.SCRIPTS["bundle"]["batch_prompts"], **c.TAIL_TESTS}
INPUTS = {
    "overlay.patch.gz": ("slot89/bundle89/overlay.patch", c.TAIL_PATCH),
    "release.patch.gz": ("slot89/bundle89/release.patch", "4d1f745c3762b6678f454766266dc9ed9e281110c6d8010dd1bc05f7dd223a22"),
    "stage.sh": ("slot89/build.sh", "a3da23d7bd3bc60dc59ce912efdc20928843a85e812f001677606187aba616ac"),
    "prep.log": ("slot89/prep.log", "a5d368fe9d5e06193c4a0ba3edbf9e1fe00b3fae8fc10caddfb70eee09b6b98f"),
    "tests.log": ("index-bundle89.log", "573c55ed0ce81f63d585fd965f9ac2f569e40dcf6b4c267f1c7fb6587850f669"),
    "python.log": ("slot89/bundle89/python.log", "cd9a18aca0ec5388e8ca81933e743fc44d8c716a4636011705f53049eb745ff2"),
}
REVISIONS = {"base": p.BASE, "previous": p.TREE, "tree": TREE}


def sources(root=None):
    if root:
        folder = root / "slot89/bundle89"
        need((folder / "frozen").is_file(), "incomplete export")
        for name, value in REVISIONS.items():
            need((folder / name).read_bytes() == (value + "\n").encode(), "source tree " + name)
    data = {}
    for name, (path, pin) in INPUTS.items():
        dst = SOURCE / name
        if root:
            raw = (root / path).read_bytes()
            need(sha(raw) == pin, "original " + name)
            put(dst, zipped(raw) if name.endswith(".gz") else raw)
        data[name] = decompress(dst.read_bytes()) if name.endswith(".gz") else dst.read_bytes()
        need(sha(data[name]) == pin, "archived " + name)
    need(set(SOURCE.iterdir()) == {SOURCE / k for k in INPUTS}, "source inventory")
    _, (before, _, previous), _ = p.source()
    final = p.apply(previous, data["overlay.patch.gz"])
    eq(final, p.apply(before, data["release.patch.gz"]), "full and incremental release")
    need(previous.keys() == final.keys() and {k: sha(v.encode()) for k, v in final.items()
         if previous[k] != v} == CHANGED, "changed native code, launcher or test")
    need(data["tests.log"].endswith(data["python.log"]) and data["python.log"] in data["prep.log"],
         "test receipts")
    if root:
        p.check_files(root / "index-check/bundle89", final, True)
    return final


def history(repo, final):
    p.history(repo, p.source()[1])
    # Fold the updated file set back into the original tree including modes,
    # untouched files and submodules. No staged Git objects are required.
    rows = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-rz", p.BASE])
    files = {}
    for row in rows.rstrip(b"\0").split(b"\0"):
        head, name = row.split(b"\t", 1)
        mode, _, oid = head.split()
        files[name] = mode, bytes.fromhex(oid.decode())
    for name, data in final.items():
        key = name.encode()
        files[key] = files.get(key, (b"100644", None))[0], p.object_id(b"blob", data.encode())
    eq(p.tree_id(files), TREE, "tail tree")
    print("HISTORY", TREE)


def label83(name):
    need(name in AUTO | RESTRICTED, "unrecognized corrected case")
    return name.replace("bundle89-", "bundle83-", 1)


def metadata(doc, name, rejected=False):
    source = name if rejected else label83(name)
    meta = deepcopy(base.expected_meta(source))
    cfg = meta["cfg"]
    need(cfg["model"] == old.Q and cfg["arms"] == ["prior", "blocks", "partial"] and
         cfg["window"] == 9 and cfg["ctx"] == 2048 and cfg["weights"] == "mapped", "job scope")
    if not rejected:
        meta["drivers"].update(REVISED)
        meta["sources"]["bundle"].update(CHANGED)
        meta["tail_patch"] = c.TAIL_PATCH
    fields = {"ids", "runs", "failed" if rejected else "result"}
    need(set(doc) == set(meta) | fields, "capture fields")
    eq({k: doc[k] for k in meta}, meta, "source, fixture, flags or launcher identity")
    stdin, _ = base.fixtures()[source.removesuffix("-avx2")]
    need(len(doc["ids"]) == len(stdin.splitlines()) == 8, "expected eight inputs")
    return stdin


def evidence(doc, counts):
    arms = {}
    for run in doc["runs"]:
        key = run["arm"]
        ordered = sorted(run["rows"], key=lambda r: r["i"])
        values = [[r[k] for k in ("i", "samples", "scores", "response", "count", "stop")] for r in ordered]
        if key != "prior":
            eq(run["smoke"], run["stdout"], "ordinary command output")
        arms[key] = dict(order=counts[key]["order"], credits=counts[key]["credits"],
                         evaluated=counts[key]["evaluated"], widths=counts[key]["widths"],
                         score_and_reply_sha256=old.digest(values), instrumented_stdout=run["stdout"],
                         command_stdout=run.get("smoke"))
    for field in ("score_and_reply_sha256", "instrumented_stdout"):
        need(len({x[field] for x in arms.values()}) == 1, "different " + field)
    return dict(cfg=doc["cfg"], input_sha256=doc["input"], prompt_ids_sha256=old.digest(doc["ids"]),
                requests=len(doc["ids"]), outputs=counts["prior"]["outputs"], fp32=counts["prior"]["fp32"],
                stdout=arms["prior"]["instrumented_stdout"], cli=2, arms=arms)


@lru_cache(maxsize=1)
def rejection():
    packed = (RAW / (BAD + ".rejected.json.gz")).read_bytes()
    log = (RAW / (BAD + ".log")).read_bytes()
    raw = decompress(packed)
    need(sha(raw) == FAILED_JSON and sha(log) == FAILED_LOG, "changed rejection record")
    doc = read(raw)
    need(raw == encode(doc) + b"\n" and doc["failed"] == "reduced reuse", "wrong original failure")
    stdin = metadata(doc, BAD, rejected=True)
    try:
        base.verify.audit(doc, stdin)
    except old.Invalid as exc:
        need(str(exc) == "reduced reuse", "different rejection")
    else:
        raise old.Invalid("the original verifier accepted the failed run")
    cfg = doc["cfg"]
    requests = [read(line) for line in stdin.splitlines()]
    transcript, counts = [], {}
    for arm, run in zip(cfg["arms"], doc["runs"], strict=True):
        info = base.verify.audit_run(cfg, arm, doc["ids"], run, requests)
        base.verify.compare(cfg, doc["runs"][0], run)
        counts[arm] = info
        word = "REFERENCE" if arm == "prior" else "MATCH"
        transcript.append(f'{word} {arm} {info["evaluated"]} {info["fp32"]} {info["widths"]}')
    transcript.append(TERMINAL)
    need(log == ("\n".join(transcript) + "\n").encode(), "original console")
    eq([counts[k]["evaluated"] for k in cfg["arms"]], [8708, 3332, 3588], "original work totals")
    eq(counts["partial"]["order"], old.route(doc["ids"], "partial", 8), "old fixed-endpoint order")
    return dict(admitted=False, verdict=doc["failed"], json_sha256=sha(raw), console_sha256=sha(log),
                gzip_sha256=sha(packed), result=evidence(doc, counts))


def correction(root=None):
    if root:
        path = root / "mx18"
        raw = (path / (BAD + ".rejected.json")).read_bytes()
        log = (path / (BAD + ".log")).read_bytes()
        need(sha(raw) == FAILED_JSON and sha(log) == FAILED_LOG, "original failed capture")
        put(RAW / (BAD + ".rejected.json.gz"), zipped(raw))
        put(RAW / (BAD + ".log"), log)
    info = dict(revisions=REVISIONS, changed=CHANGED, drivers=base.DRIVERS | REVISED,
                prior_binary=old.PRIOR, candidate_binary=base.SERVER,
                original_inputs=queues.FILES, queue_inputs=PINS, rejection=rejection(),
                source_digests={name: h for name, (_, h) in INPUTS.items()})
    data = (json.dumps(info, indent=2, sort_keys=True) + "\n").encode()
    if root:
        put(META, data)
    need(META.read_bytes() == data, "correction manifest")


def compare_reference(before, after):
    for field in ("cfg", "input_sha256", "prompt_ids_sha256", "outputs", "fp32", "stdout"):
        eq(before[field], after[field], "changed reference " + field)
    for arm in ("prior", "blocks", "partial"):
        for field in ("score_and_reply_sha256", "instrumented_stdout", "command_stdout"):
            eq(before["arms"][arm][field], after["arms"][arm][field], "changed reference " + field)
    for arm in ("prior", "blocks"):
        eq(before["arms"][arm]["evaluated"], after["arms"][arm]["evaluated"], "changed control work")


def inspect(name, raw, log):
    doc = read(raw)
    need(raw == encode(doc) + b"\n", "noncanonical capture")
    stdin = metadata(doc, name)
    counts = verify.audit(doc, stdin)
    eq(counts, doc["result"], "capture counters")
    need(base.console(doc, raw) == log, "different command transcript")
    result = evidence(doc, counts)
    if label83(name) == BAD:
        original = rejection()["result"]
        compare_reference(original, result)
        for arm in ("prior", "blocks"):
            eq(original["arms"][arm], result["arms"][arm], "changed control " + arm)
        need(counts["partial"]["evaluated"] < original["arms"]["partial"]["evaluated"],
             "still using the rejected partial order")
    return result


def display(name, result):
    cfg = result["cfg"]
    work = [result["arms"][k]["evaluated"] for k in cfg["arms"]]
    dispatch = "AVX2 restriction" if cfg["avx2"] else "Automatic"
    return (f'| [{cfg["case"]}](raw/{name}.json.gz) | {dispatch} | {work[0]:,} | {work[1]:,} | '
            f'{work[2]:,} | {result["outputs"]} | {result["fp32"]:,} | {result["cli"]} | '
            f'[{result["stdout"][:12]}](raw/{name}.log) |\n')


def available():
    rows, table, prior = {}, HEADER, None
    expected = {BAD + ".rejected.json.gz", BAD + ".log"}
    for line in INDEX.read_bytes().splitlines(keepends=True):
        rec = read(line)
        name = rec["name"]
        label83(name)
        need(name not in rows, "duplicate capture")
        packed = (RAW / (name + ".json.gz")).read_bytes()
        log = (RAW / (name + ".log")).read_bytes()
        raw = decompress(packed)
        result = inspect(name, raw, log)
        need(line == encode(base.item(name, prior, raw, packed, log, result)) + b"\n", "ledger " + name)
        table += display(name, result)
        rows[name] = result
        prior = sha(line)
        expected.update((name + ".json.gz", name + ".log"))
        print("VERIFIED", name, sha(raw), result["fp32"], "FP32 per arm")
    need({f.name for f in RAW.iterdir()} == expected, "tail capture inventory")
    need(TABLE.read_bytes() == table.encode(), "summary drift")
    return rows, prior


def add(paths, rows, prior):
    pending = []
    for path in paths:
        name = path.stem
        label83(name)
        need(name not in rows and path.suffix == ".json" and not path.with_suffix(".rejected.json").exists(),
             "duplicate, rejected or invalid capture")
        raw = path.read_bytes()
        log = path.with_suffix(".log").read_bytes()
        result = inspect(name, raw, log)
        packed = zipped(raw)
        line = encode(base.item(name, prior, raw, packed, log, result)) + b"\n"
        pending.append((name, packed, log, line, display(name, result).encode()))
        rows[name] = result
        prior = sha(line)
    for name, packed, log, line, row in pending:
        put(RAW / (name + ".json.gz"), packed)
        put(RAW / (name + ".log"), log)
        with INDEX.open("ab") as stream:
            stream.write(line)
        with TABLE.open("ab") as stream:
            stream.write(row)
        print("ADDED", name, sha(line))


def seal(write=False):
    paths = [f for f in HERE.rglob("*") if f.is_file() and f != SEAL and "__pycache__" not in f.parts]
    need(all(not f.is_symlink() for f in paths), "unexpected symlink")
    data = "".join(f"{sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in sorted(paths)).encode()
    if write:
        with NamedTemporaryFile("wb", dir=HERE, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(SEAL)
    need(SEAL.read_bytes() == data, "checksum inventory")


def coverage(args, rows):
    names = set(rows)
    if args.require_restricted:
        need(RESTRICTED <= names, "missing restricted tails " + str(sorted(RESTRICTED - names)))
    if not (args.complete or args.require):
        return
    older, _ = base.available()
    queue_names, _ = queues.available()
    queue_labels = {queues.label83(k) for k in queue_names}
    need(not older & queue_labels and BAD not in older, "duplicate or rejected result in original archive")
    # Historical successes, including the fields case, remain independently
    # verified. Only the corrected evidence can count toward these four slots.
    replaced = {label83(k) for k in AUTO | RESTRICTED}
    prior = {row["name"]: row["result"] for row in map(read, base.INDEX.read_bytes().splitlines())}
    for name in names:
        if label83(name) in prior:
            compare_reference(prior[label83(name)], rows[name])
    admitted = (older - replaced) | queue_labels | {label83(name) for name in names}
    profiles = set(base.profiles())
    if args.complete:
        need(AUTO <= names, "missing corrected tails " + str(sorted(AUTO - names)))
        need(profiles <= admitted, "missing automatic profiles " + str(sorted(profiles - admitted)))
    if args.require:
        missing = set(args.require) - (older | names | queue_names)
        need(not missing, "missing actual labels " + str(sorted(missing)))
    print("COMBINED", len(profiles & admitted), "of 22 automatic profiles,",
          len(queues.RESTRICTED & queue_names), "restricted queues")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--initialize", type=Path, help="Original local-runs containing slot89, index-check and mx18")
    parser.add_argument("--add", nargs="+", type=Path, help="New bundle89 JSON paths with original console logs")
    parser.add_argument("--complete", action="store_true", help="Require all 22 automatic profiles with four corrected tails")
    parser.add_argument("--require-restricted", action="store_true", help="Require all four restricted tails")
    parser.add_argument("--require", nargs="+", help="Require actual labels across all three archives")
    parser.add_argument("--bundle", type=Path, help="Check the corrected staged release export")
    parser.add_argument("--index-export", action="store_true", help="Allow missing examples in an index export")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--recreate-fixtures", action="store_true")
    parser.add_argument("--extract", type=Path, help="Recover original trial bytes in a fresh directory")
    args = parser.parse_args()
    base.seal()
    base.fixtures()
    queues.seal()
    queues.correction()
    if args.initialize:
        need(not SEAL.exists() and not INDEX.exists(), "already initialized")
        sources(args.initialize)
        correction(args.initialize)
        put(TABLE, HEADER.encode())
        put(INDEX, b"")
        seal(write=True)
    seal()
    final = sources()
    correction()
    if args.bundle:
        p.check_files(args.bundle, final, args.index_export)
    if args.history:
        history(args.history, final)
    if args.recreate_fixtures:
        base.regenerate()
    rows, prior = available()
    if args.add:
        add(args.add, rows, prior)
        rows, prior = available()
        seal(write=True)
    if args.extract:
        args.extract.mkdir()
        for f in RAW.iterdir():
            data = f.read_bytes()
            put(args.extract / f.name.removesuffix(".gz"), decompress(data) if f.suffix == ".gz" else data)
    coverage(args, rows)
    print("CORRECTED", len(AUTO & rows.keys()), "of 4 automatic,", len(RESTRICTED & rows.keys()),
          "of 4 restricted, original rejection excluded, ledger", prior)


if __name__ == "__main__":
    try:
        main()
    except (old.Invalid, c.Invalid) as exc:
        sys.exit("INVALID " + str(exc))
