"""Check full attention graphs, uniform mask dispatch and independent fallback controls."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
GEMM = "llmcpu tiled attention AVX-512"
PACK = "llmcpu tiled attention K pack AVX-512"
MASK = "llmcpu tiled attention mask AVX-512"
LIBS = ("libggml-cpu.a", "libggml.a", "libggml-base.a")
ARMS = ("previous", "candidate")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def cases(pack):
    def case(name, mode="causal", q=64, k=64, heads=16, kv=8, width=128, workers=1,
             active=False, uniform=False, **switches):
        flags = dict(TRACE="1", STOCK="0", FA512="1")
        if pack:
            flags["FA512_PACK"] = "1"
        flags.update(switches)
        env = {"LLMCPU_"+key: val for key, val in flags.items() if val is not None}
        streams = 2 if mode == "batch" else 1
        count = width * heads * q * streams
        n = 4*count + (8 if mode == "fp32" else 4)*width*k*kv*streams
        if mode != "nomask":
            n += 2 * (k + (16 if mode in ("views", "maskpad") else 0)) * q * streams * (2 if mode == "perhead" else 1)
        if mode == "offset":
            n += 18*(kv*k-1)
        if mode == "sinks":
            n += 4*heads
        if mode == "rows":
            n += 4*k
        if mode == "bias":
            n += 4*(7*heads*q + k*q)
        args = [mode, q, k, heads, kv, width, workers]
        return dict(name=name, args=args, env=env, input_bytes=n, values=count,
                    gemm=active, pack=active and flags.get("FA512_PACK") == "1", mask=uniform)

    def mask(name, mode="positive", *shape, active=True, uniform=True, **kwargs):
        kwargs.setdefault("FA512_MASK", "1")
        return case("mask-"+name, mode, *shape, active=active, uniform=uniform, **kwargs)

    return [
        # All previous cases run with the new setting absent.
        case("exact", active=True),
        case("one-row", "mixed", 65, 128, workers=2, active=True),
        case("two-rows", "causal", 66, 128, active=True),
        case("views", "views", 127, 192, 32, workers=3, active=True),
        case("offset", "offset", 69, 128, 32, active=True),
        case("rescale", "mixed", 128, 256, workers=3, active=True),
        case("skip-first", "skip", 64, 128, 32, workers=4, active=True),
        case("limit", "long", 64, 8192, active=True),
        case("oversize", "long", 64, 8256),
        case("short", q=63), case("ragged-keys", k=65), case("more-queries", q=65),
        case("width", width=64), case("query-heads", heads=24), case("kv-heads", kv=4),
        case("threads", workers=5),
        *(case(mode, mode) for mode in (
            "empty", "perhead", "nomask", "sinks", "rows", "bias", "alibi", "cap",
            "batch", "fp32", "zero", "ref")),
        case("default", FA512=None, FA512_PACK=None),
        case("disabled", FA512="0"), case("invalid", FA512="01"),
        case("no-wide", AVX512="0"), case("narrow", AVX512="256"),
        case("no-vnni", VNNI="0"), case("no-float", NO_F32="1"), case("stock", STOCK="1"),
    ] + ([
        case("pack-alone", FA512=None),
        case("gemm-only", active=True, FA512_PACK=None),
        case("pack-off", active=True, FA512_PACK="0"),
        case("pack-invalid", active=True, FA512_PACK="01"),
    ] if pack else []) + [
        # Single-case processes exercise both shortcuts, mixtures and padded layouts.
        mask("visible"),
        mask("padded", "maskpad", 127, 128, 32, workers=3),
        mask("empty", "empty", active=False),
        mask("skip-first", "skip", 64, 128, 32, workers=4),
        mask("limit", "long", 64, 8192),
        mask("causal", "diagonal", 256, 256, workers=3),
        mask("tail", "diagonal", 65, 128, workers=2),
        mask("no-pack", "diagonal", 128, 128, FA512_PACK=None),
        mask("alternate", "alternate", 128, 256, 32, workers=4),
        # Every valid row is nonuniform or contains at least one negative zero.
        mask("minus-zero", "negative", uniform=False),
        mask("signed-zeros", "signed", 67, 128, workers=3, uniform=False),
        mask("mixture", "mixture", 128, 192, 32, workers=4, uniform=False),
        mask("mixed-causal", "causal", uniform=False),
        mask("off", FA512_MASK="0", uniform=False),
        mask("invalid", FA512_MASK="01", uniform=False),
        mask("only", FA512=None, FA512_PACK=None, uniform=False, active=False),
        mask("stock", STOCK="1", uniform=False, active=False),
        mask("no-vnni", VNNI="0", uniform=False, active=False),
        mask("no-wide", AVX512="0", uniform=False, active=False),
        mask("no-float", NO_F32="1", uniform=False, active=False),
        mask("threads", workers=5, uniform=False, active=False),
        mask("ragged", k=65, uniform=False, active=False),
        mask("width", width=64, uniform=False, active=False),
    ]


def driver():
    return {name: digest(HERE/name) for name in ("guard.py", "probe.cpp")}


def link(root, out):
    libs = [root/"llama/ggml/src"/name for name in LIBS]
    before = {str(path): digest(path) for path in libs}
    exe = out.resolve()
    cmd = ["g++", "-std=c++17", "-O2", "-DNDEBUG", "-march=x86-64-v3", "-DGGML_USE_CPU",
           "-DGGML_SCHED_MAX_COPIES=4", "-I.deps/llama.cpp/ggml/include", str(HERE/"probe.cpp"),
           "-Wl,-z,noexecstack", "-Wl,--start-group", *before, "-Wl,--end-group",
           "-pthread", "-ldl", "-lm", "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return dict(command=cmd, files=before | {str(exe): digest(exe)})


def execute(exe, spec):
    env = {"PATH": os.environ["PATH"], "LC_ALL": "C"} | spec["env"]
    job = subprocess.run([exe, *map(str, spec["args"])], env=env, capture_output=True, timeout=90)
    trace = job.stderr.decode().splitlines()
    need(job.returncode == 0, f"{spec['name']} {exe} exit {job.returncode} {trace}")
    raw = memoryview(job.stdout)
    n = spec["input_bytes"]
    need(len(raw) == n + 4*spec["values"], f"{spec['name']} unexpected stream length {len(raw)}")
    return raw, dict(status=job.returncode, trace=trace, inputs=sha256(raw[:n]).hexdigest(),
                     outputs=sha256(raw[n:]).hexdigest())


def check(spec, row, wide):
    need(set(row) == {"test", *ARMS} and row["test"] == spec, "Graph configuration")
    for arm in ARMS:
        report = row[arm]
        need(report["status"] == 0, "Process exit")
        want = []
        if arm == "candidate" and wide and spec["gemm"]:
            want = ([PACK] if spec["pack"] else []) + [GEMM]
        seen = [s for s in report["trace"] if s.startswith("llmcpu tiled attention")]
        # A worker starting on a mixed tile can reach GEMM before another
        # worker finds a uniform mask. Pack still has to come before GEMM.
        count = int(arm == "candidate" and wide and spec["mask"])
        need(seen.count(MASK) == count and [s for s in seen if s != MASK] == want,
             f"{spec['name']} {arm} expected {want} and {count} mask traces, saw {report['trace']}")
    for key in ("inputs", "outputs"):
        value = row["previous"][key]
        need(re.fullmatch("[0-9a-f]{64}", value) and value == row["candidate"][key],
             spec["name"] + " different " + key)


def audit(report, files):
    need(report["source"] == driver(), "Probe source changed")
    wide, pack = report["wide"], report["pack"]
    need(type(wide) is bool and type(pack) is bool, "Variant")
    for arm in ARMS:
        link_info = report["links"][arm]
        ids, cmd = link_info["files"], link_info["command"]
        need(len(ids) == 4 and {Path(p).name for p in ids} == {*LIBS, arm}, "Link inputs")
        for path, h in ids.items():
            need(cmd.count(path) == 1 and re.fullmatch("[0-9a-f]{64}", h), "Link receipt")
            if files:
                need(digest(path) == h, "Changed file " + path)
    tests = cases(pack)
    for spec, row in zip(tests, report["cases"], strict=True):
        check(spec, row, wide)
    count = sum(s["values"] for s in tests)
    hits = sum(s["gemm"] for s in tests) if wide else 0
    packs = sum(s["pack"] for s in tests) if wide else 0
    shortcuts = sum(s["mask"] for s in tests) if wide else 0
    print(f"PASS {len(tests)} graph pairs, {count:,} FP32 outputs, {hits} wide, {packs} K packs, {shortcuts} masks")


def run(opts):
    out = opts.directory.resolve()
    out.mkdir()
    links = {arm: link(getattr(opts, arm).resolve(), out/arm) for arm in ARMS}
    wide = opts.kind == "wide"
    report = dict(source=driver(), links=links, wide=wide, pack=opts.pack, cases=[])
    for spec in cases(opts.pack):
        row = {"test": spec}
        a, row["previous"] = execute(out/"previous", spec)
        b, row["candidate"] = execute(out/"candidate", spec)
        if a != b:
            offset = next(i for i, (u, v) in enumerate(zip(a, b, strict=True)) if u != v)
            n = spec["input_bytes"]
            index = f"input byte {offset}" if offset < n else f"output float {(offset-n)//4}"
            raise ValueError(f"{spec['name']} first mismatch at {index}")
        del a, b
        check(spec, row, wide)
        report["cases"].append(row)
        print("PASS", spec["name"], spec["values"], flush=True)
    audit(report, True)
    with (out/"proof.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("run")
    for arg in ("candidate", "previous", "directory"):
        build.add_argument(arg, type=Path)
    build.add_argument("kind", choices=("wide", "restricted"))
    build.add_argument("--pack", action="store_true")
    verify = commands.add_parser("audit")
    verify.add_argument("reports", type=Path, nargs="+")
    verify.add_argument("--files", action="store_true")
    opts = parser.parse_args()
    if opts.action == "run":
        run(opts)
    else:
        for path in opts.reports:
            audit(json.loads(path.read_bytes()), opts.files)
