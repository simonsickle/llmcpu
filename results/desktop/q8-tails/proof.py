"""Offline checks of the Q8_0 trial, including its projected panel geometry."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import run
from run import check

HERE = Path(__file__).resolve().parent
NATIVE = HERE / "native"
RECEIPT = "d90bc169f7c9301838d4ed5e3eba9f1dc5b1c83d1f00483181afdea87dd32940"
# K in elements, output rows, occurrences with a multi-column input.
# Q, K+V, attention output, gate+up, down. Only one position enters FFN 28.
SHAPES = ((1024, 2048, 28), (1024, 1024, 56), (2048, 1024, 28),
          (1024, 3072, 54), (3072, 1024, 27))
MATRIX_WORKERS = sum(c for k, m, c in SHAPES) * 3
MODES = {
    "smoke": ([12, 16, 28, 31], 2, 2),
    "main": ([11, 12, 13, 14, 15, 16, 27, 28, 29, 30, 31, 32], 8, 1),
    "long": ([44, 47, 60, 63, 76, 95], 8, 1),
}
COLUMNS = "kind n round place arm workers matrix_workers mapped_workers calls panels panel_macs output logits_sha256 ns"
INPUTS = "kind n ids"
FIELDS = "format base patch_sha256 model_sha256 exe_sha256 sources env context cpus lengths rounds steps events rows summary"
TRACE = (
    "llmcpu parallel BPE vocabulary", "llmcpu VNNI encoding AVX-512VL",
    "llmcpu 32_value_rows AVX-VNNI", "llmcpu activation_offsets AVX-VNNI",
    "llmcpu 32_value_groups AVX-VNNI", "llmcpu Q8_0 rows AVX-512 VNNI",
    "llmcpu Q8_0 GEMV queue grain 128", "llmcpu Q8_0 GEMV AVX-512 VNNI",
    "llmcpu Q8_0 16-token prompt AVX-512 VNNI", run.MARKER,
)


def digest(raw):
    return sha256(raw).hexdigest()


def unique(pairs):
    value = dict(pairs)
    check(len(value) == len(pairs), "duplicate field")
    return value


def parse(data):
    def invalid(value):
        raise ValueError("invalid constant " + value)
    return json.loads(data.decode("utf-8"), object_pairs_hook=unique, parse_constant=invalid)


def patch():
    # Only two blank diff context records changed for repository storage.
    raw = (HERE / "trial.patch").read_bytes()
    check(raw.count(b"\n\n") == 2, "patch blank lines")
    original = raw.replace(b"\n\n", b"\n \n")
    check(digest(original) == run.PATCH, "original patch")
    return original


def proof():
    raw = (NATIVE / "receipt.json").read_bytes()
    check(digest(raw) == RECEIPT, "changed native receipt")
    data = parse(raw)
    check((HERE / "revision").read_text().strip() == data["base"] == run.BASE, "base version")
    check(digest(patch()) == data["patch_sha256"], "wrong patch")
    for name, expected in data["file_sha256"].items():
        check(run.sha(HERE / name) == expected, "probe input changed " + name)
    original = gzip.decompress((NATIVE / "direct.log.gz").read_bytes())
    check(digest(original) == data["direct_sha256"], "kernel transcript")
    check(original.splitlines().count(run.MARKER.encode()) == 1, "kernel trace missing")
    check(original.endswith(b"Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match upstream bit for bit, "
                            b"including signed extremes and output guards.\n"), "kernel result")
    labels = [s.split()[1] for s in (HERE / "check.sh").read_text().splitlines() if s.startswith("check ")]
    guard = data["guard_logs"]
    check(set(guard) == set(labels) and len(labels) == 17, "guard coverage")
    for name in labels:
        if name == "candidate":
            lines = guard[name].splitlines()
            check(lines.count(run.MARKER) == 1 and lines[-1] ==
                  "PASS q8_tail=1 matrix=96 attempts=1257 accepted=318 exact=705676 declines=569",
                  "candidate guard")
        else:
            check(guard[name] == "PASS q8_tail=0 matrix=0 attempts=1 accepted=0 exact=0 declines=1\n",
                  "disabled dispatch " + name)
    return data["binary_sha256"]["model"]


def panel_counts(n):
    """Predict helper attempts, completed calls and real-lane MACs per prompt."""
    attempts = completed = macs = 0
    if n % 16 < 12:
        return 0, 0, 0
    for width, rows, copies in SHAPES:
        blocks = width // 32
        for worker in range(3):
            lo = rows // 4 * worker // 3 * 4
            hi = rows // 4 * (worker + 1) // 3 * 4
            for first in range(lo, hi, 128):
                m = min(128, hi - first)
                cap = min(4, (144 * 1024 - 208 * blocks) // (576 * blocks + 64 * m))
                left = n
                while left >= 12:
                    count = min(64, left)
                    if count % 16 >= 12:
                        attempts += copies
                        if count <= 16 * cap:
                            completed += copies
                            macs += width * m * count * copies
                            break
                    full = min(count // 16, cap)
                    check(full > 0, "invalid expected panel")
                    left -= 16 * full
    return attempts, completed, macs


def same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def validate(mode, data, binary):
    lengths, rounds, steps = MODES[mode]
    check(set(data) == set(FIELDS.split()), "report fields")
    check(same([data["lengths"], data["rounds"], data["steps"]], [lengths, rounds, steps]),
          "wrong scenario")
    check(data["cpus"] == [0, 2, 4] and data["exe_sha256"] == binary, "CPU set or model probe")
    check(type(data["format"]) is int and same(data["context"], run.CONTEXT), "protocol")
    events = data["events"]
    check(type(events) is list and all(type(x) is str and x.startswith("llmcpu ") for x in events),
          "native trace")
    check(sorted(events) == sorted(TRACE), "CPU kernel markers")
    result = run.analyze(data)
    check(same(result, data["summary"]), "timing summary")
    geometry = {n: panel_counts(n) for n in lengths}
    for row in data["rows"]:
        check(type(row["n"]) is int, "length type")
        if row["kind"] == "input":
            check(set(row) == set(INPUTS.split()), "input fields")
            continue
        check(set(row) == set(COLUMNS.split()) and all(type(row[k]) is int for k in ("round", "place", "arm")),
              "trial fields")
        check(all(type(core) is int for core in row["workers"]), "worker set")
        check(row["matrix_workers"] == row["mapped_workers"] == MATRIX_WORKERS, "mapped matrix visits")
        expected = geometry[row["n"]] if row["arm"] else (0, 0, 0)
        check((row["calls"], row["panels"], row["panel_macs"]) == expected, "panel geometry")
    return result


def transcript(data):
    lines = ["  PP    current ms  tail ms  paired  wins   panels"]
    for n in data["lengths"]:
        row = data["summary"][str(n)]
        t = row["prompt"]
        lines.append(f"{n:4} {t['base_ms']:12.2f} {t['tail_ms']:8.2f} {t['paired']:6.3f} "
                     f"{t['wins']:2}/{data['rounds']:<2} {row['panels']:7}")
    lines.append(f"PASS {len(data['lengths']) * data['rounds']} measured pairs")
    return ("\n".join(lines) + "\n").encode()
