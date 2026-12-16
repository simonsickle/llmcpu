"""Rebuild the activation guard and all four HTTP controllers from their archived inputs."""
from contextlib import contextmanager
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/serve.py").is_file())
DESKTOP = ROOT/"results/desktop"
COMMON = DESKTOP/"batching/eight/gaps"
PARENT = DESKTOP/"kv-wide/server"
TAG = "kvspread80"
BASE = "3a4a11cd474f3fb723c620f3e4cc9a83a9e005e1b51d1305e6af442ff9827474"
UPSTREAM = "88405c1afe4557e6e90e078650d94d61a3a568aa"
PIN = "99786cee3e48d0c9edbd22f490196c3cc20f11c72ac4472e327fd1515001bff2"
GENERATOR = "b445c34088e2f9bf0cc26b37f90e830c56af0d0b784e8b7a6550a028d453a077"
PLANS = {"kvserver.sh":"a8c99e6376cff1cf871f97ac49348958be9d2432a826d7353096e0856a1ed98c",
         "kvcase.sh":"e9a5efabeb139dd181b8ecd72daa4aa3bde212683a722daef4e03896b8d20603"}
SHARED = {"trees.py":"4b05e618d81bcbc1860d239389f9619637f4ec9f2ca2e16a2606f3fb4ded0fc4",
          "native.py":"28d367a5586f0586957e28212413c5a8d52585277b3a0864a2e13ace6023f9e3"}
SUITES = ("ungrouped", "restricted", "narrow", "rejected", "disabled", "kv512")
STEPS = ("python hash driver-check test1 test2 test3 test4 park sync compile version guard wide-marker "
         "window-build window blocks-build blocks ungrouped kv512 restricted narrow rejected disabled "
         "verify binaries complete").split()
WIDE = "llmcpu paired KV AVX-512"


def need(test, label):
    if not test:
        raise ValueError(label)


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def sha(data):
    return sha256(data).hexdigest()


def checked(path, pin):
    data = path.read_bytes()
    need(sha(data) == pin, "Different file "+str(path))
    return data


def module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def helpers():
    for name, pin in SHARED.items():
        checked(COMMON/name, pin)
    sys.path.insert(0, str(COMMON))
    try:
        import native, trees
        need(Path(trees.__file__).resolve() == COMMON/"trees.py" and
             Path(native.__file__).resolve() == COMMON/"native.py", "Unexpected Git helpers")
        return native, trees
    finally:
        sys.path.pop(0)


def check_logs(meta, logs):
    need(logs["base"] == BASE+"\n" and logs["tree"] == meta["tree"]+"\n", "Wrong Git identity")
    server = "build/"+TAG+"/llama-server"
    checker = "local-runs/index-check/raw17/build/stage/bin/check-kquants"
    need(logs["binaries.sha256"] == meta["binary"]+"  "+server+"\n" and
         logs["binaries.log"] == server+": OK\n" and
         logs["checker.sha256"] == meta["checker"]+"  "+checker+"\n", "Missing linked binaries")
    need("build 13171, commit "+UPSTREAM[:9] in logs["version.log"] and
         "GNU 14.2.0 for Linux x86_64" in logs["version.log"], "Upstream version")
    for key in ("hash.log", "verify.log"):
        need(logs[key] == "Verified 334 private export files for "+TAG+"\n", "Export receipt "+key)
    need(logs["suite.log"].endswith(logs["python.log"]) and
         re.search(r"Ran \d+ tests in [0-9.]+s\n\nOK \(skipped=4\)\n\Z", logs["python.log"]), "Python suite")
    for worker in range(1, 5):
        need(re.search(r"Ran 4 tests in [0-9.]+s\n\nOK\n\Z", logs[f"test{worker}.log"]), "HTTP fixture checks")
    need(logs["driver-check.log"] == "Workers [1, 2, 3, 4] chunks 180 enabled 50\nPatch SHA-256 "+
         meta["author_sha256"]+"\n", "Pilot generation")
    need(all(s in logs["compile.log"] for s in ("CMAKE_BUILD_TYPE=Release", "Including CPU backend",
         "ggml commit:  "+UPSTREAM[:7], "desktop-ops.cpp.o", "Linking CXX executable bin/check-kquants",
         "Linking CXX executable bin/llama-server")), "Native build")
    need(sorted(logs["wide-marker.log"].splitlines()) == sorted(["LLMCPU_KV512", WIDE]) and
         "llmcpu_prefix_block" in logs["guard.log"], "Native feature strings")
    need(not logs["window-build.log"] and not logs["blocks-build.log"] and
         logs["window.log"] == "window checks passed\n" and logs["blocks.log"] == "9261 prompt cut tests passed\n",
         "Window and prompt cuts")
    for suite in SUITES:
        log = logs[suite+".log"]
        count = 50 if suite == "kv512" else 0
        line = f"Paired KV matched all 180 chunks, {count} used AVX-512."
        ending = ("Skipped VNNI kernels. AVX2 dispatch checks passed." if suite == "restricted" else
                  "including signed extremes and output guards.")
        need(log.splitlines().count(line) == 1 and log.endswith(ending+"\n"), "Native parity "+suite)
    need(not any("Traceback (most recent call last)" in logs[step+".log"] for step in STEPS[:-1]),
         "Unexpected failed stage")
    for name in sorted(k for k in logs if k.startswith("driver-") and k != "driver-check.log"):
        need(re.search(r"(?m)^\d\d:\d\d:\d\d "+TAG+" ", logs[name]), "Missing controller transcript")
    # Every supplied full or partial controller transcript must agree with its ledger.
    if "driver-0.log" in logs:
        combined = "\n".join(logs[k] for k in sorted(logs)
                             if re.fullmatch(r"driver-\d+\.log", k))
        labels = re.findall(r"(?m)^\d\d:\d\d:\d\d "+TAG+r" ([\w-]+)$", combined)
        need(labels and labels[-1] == "complete" and all(s in STEPS for s in labels), "Incomplete controller")
        need(all(step in labels for step in STEPS[STEPS.index("park"):]), "Missing native stage")
        for suite in SUITES:
            count = 50 if suite == "kv512" else 0
            need(f"Paired KV matched all 180 chunks, {count} used AVX-512." in combined,
                 "Missing parity line in controller")


def unpack(meta, name):
    info = meta[name]
    body = checked(HERE/(name+".json.gz"), info["compressed"])
    data = json.loads(gzip.decompress(body))
    need({k:sha(v.encode()) for k,v in data.items()} == info["files"], "Changed "+name)
    return data


def check(history=None, source=None):
    native, trees = helpers()
    meta = json.loads(checked(HERE/"build.json", PIN))
    need(meta["tag"] == TAG and meta["base"] == BASE and meta["upstream"] == UPSTREAM and
         all(re.fullmatch("[a-f0-9]{64}", meta[k]) for k in ("binary","checker","tree")), "Build receipt")
    checked(HERE/"prepare.py", GENERATOR)
    gen = module("spread_generator", HERE/"prepare.py")
    patch = native.patch_bytes(HERE/"release.patch.gz", meta["patch_gzip_sha256"], meta["release"], meta)
    author = native.patch_bytes(HERE/"candidate.patch.gz", meta["author_gzip_sha256"], gen.PATCH, meta)
    need(meta["author_sha256"] == gen.PATCH, "Wrong pilot source")
    scripts = unpack(meta, "scripts")
    for key, pin in PLANS.items():
        need(sha(scripts[key].encode()) == pin, "Different build or queue driver")
    originals = {key:scripts[key].encode() for key in (gen.NATIVE,gen.TEST)}
    need(set(meta["before"]) == set(originals) and all(gen.PARENT[k] == h for k,h in meta["before"].items()),
         "Unexpected parent sources")
    result = trees.apply(meta, patch, originals)
    need(result == trees.apply(meta, author, originals), "Pilot differs from staged diff")
    if history:
        trees.reproduce(history, meta, patch, {})
        trees.reproduce(history, meta, author, {})
    pins = {name:meta["after"].get(name, original) for name,original in gen.PARENT.items()}
    drivers = {n:gen.drivers(n,[1,2,3,4],pins) for n in gen.PLACEMENTS}
    manifest = json.loads(scripts["pilot.json"])
    expected = {"candidate.patch":gen.PATCH}
    for n, group in drivers.items():
        expected.update({f"{n}/{k}":sha(v) for k,v in group.items()})
    need(manifest == dict(enabled=[1,2,3,4], placements={str(k):v for k,v in gen.PLACEMENTS.items()},
         originals=gen.ORIGINAL, before=gen.PARENT, after=pins, pilot_sha256=gen.PATCH,
         generator=GENERATOR, chunks=180, expected_enabled=50, files=expected), "Pilot files changed")
    if source:
        native.check_export(source, meta["sources"])
    check_logs(meta, unpack(meta, "logs"))
    return meta, drivers


def write_drivers(dest, groups):
    dest.mkdir(parents=True)
    for n, group in groups.items():
        base = dest/str(n)
        base.mkdir()
        for filename, data in group.items():
            with (base/filename).open("xb") as target:
                target.write(data)


@contextmanager
def runtime(groups, sources):
    # The controller records the digests of its two files. Write an ephemeral
    # exact copy so the original protocol checks its own identity unchanged.
    with TemporaryDirectory() as work:
        root = Path(work)
        staff = root/"results/desktop/document-alignment/staff.csv"
        staff.parent.mkdir(parents=True)
        staff.write_bytes((DESKTOP/"document-alignment/staff.csv").read_bytes())
        folder = root/"drivers"
        write_drivers(folder, groups)
        api = {}
        for n in groups:
            p = module("spread_protocol_"+str(n), folder/str(n)/"protocol.py")
            saved = sys.modules.get("protocol")
            try:
                sys.modules["protocol"] = p
                serve = module("spread_serve_"+str(n), folder/str(n)/"serve.py")
            finally:
                if saved is None:
                    sys.modules.pop("protocol", None)
                else:
                    sys.modules["protocol"] = saved
            need(sources == p.PINS and tuple(p.PINS) == p.SOURCES, "Controller input pins")
            api[n] = p, serve
        yield api
