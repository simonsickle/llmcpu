"""Independent arithmetic for the archived MXFP4 strip experiment. No model or native code."""
from collections import Counter
from hashlib import sha256
from itertools import pairwise, permutations
import json
from pathlib import Path
import re
from statistics import median

import derive
import measure

ROOT = Path(__file__).resolve().parent
PIN = "2a943b6d8c35c06766e16ddbb4a00118cae30347163347777c858f4ae904ccf9"
ROUTES = "5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4"
W = (0, 64, 160, 320, 480, 960)
# Actual order expected inside one sweep process, independent of measure.ORDER.
SQUARE = ((0, 64, 960, 160, 480, 320), (64, 160, 0, 320, 960, 480),
          (160, 320, 64, 480, 0, 960), (320, 480, 160, 960, 64, 0),
          (480, 960, 320, 0, 160, 64), (960, 0, 480, 64, 320, 160))
SYNTHETIC = ("probe", "single", "pair3", "pair3-last", "pair3-rotate",
             "pair0", "pair4", "pair1-rotate", "pair2-rotate")
OBSERVED = tuple("observed" + str(i) for i in range(0, 64, 8))
LABELS = SYNTHETIC + OBSERVED
EVENTS = ["llmcpu MXFP4 AVX-VNNI", "llmcpu MXFP4 rows AVX-512 VNNI"]
VALUES = 24 * 3 * 4 * 2880
EXPERT_BYTES = 2880 * (2880 // 32) * 17


def need(ok, message):
    if not ok:
        raise ValueError(message)


def exact(left, right, message):
    def encode(x):
        return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":"))
    need(encode(left) == encode(right), message)


def distinct(pairs):
    result = dict(pairs)
    need(len(result) == len(pairs), "Repeated JSON key")
    return result


def bad_number(value):
    raise ValueError("Non-finite JSON number " + value)


def decode(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=distinct, parse_constant=bad_number)


def digest(data):
    return sha256(data).hexdigest()


def check_sources():
    raw = (ROOT / "build.json").read_bytes()
    need(digest(raw) == PIN, "Changed build manifest")
    manifest = decode(raw)
    for name, want in manifest["files"].items():
        f = ROOT / name
        need(f.is_file() and not f.is_symlink() and digest(f.read_bytes()) == want, "Source drift " + name)
    graph = (ROOT / "oracle/graph.cpp").read_bytes()
    generated = derive.edited(graph.decode("utf-8")).encode("utf-8")
    need(generated == (ROOT / "widths.cpp").read_bytes(), "Generated source differs")
    build = manifest["build"]
    need(digest(graph) == build["graph.cpp"] and digest(generated) == build["widths.cpp"],
         "Graph fingerprints differ")
    need(all(sorted(seq) == list(W) for seq in (*SQUARE, *zip(*SQUARE))), "Unbalanced positions")
    exact(sorted(p for seq in SQUARE for p in pairwise(seq)), sorted(permutations(W, 2)),
          "Unbalanced adjacent schedules")
    return manifest


def filename(label):
    need(label in LABELS, "Unknown schedule " + str(label))
    return "tickets53-" + label + ".json"


def label_for(path):
    names = {filename(k): k for k in LABELS}
    need(path.name in names, "Unrecognized report " + path.name)
    return names[path.name]


def route_source(data):
    routes = decode(data)
    masks = routes["masks"]
    expected = dict(steps=64, verify_width=1, layers=24, experts=32, top_k=4, width=201088,
                    format=1, layout="mapped", quant="MXFP4", key="database")
    exact({k:routes[k] for k in expected},expected,"Wrong trace identity or shape")
    need(type(masks) is list and len(masks) == 64, "Expected 64 route steps")
    for step in masks:
        need(type(step) is list and len(step) == 24, "Incomplete route step")
        for bits in step:
            need(type(bits) is str and re.fullmatch("[0-9a-f]{8}", bits)
                 and int(bits, 16).bit_count() == 4, "Invalid routing mask")
    return digest(data), masks


def database(data):
    source = route_source(data)
    checksum, masks = source
    need(checksum == ROUTES, "Expected the original singleton trace")
    def histogram(steps):
        counts = [0] * 5
        for i in steps:
            for a, b in zip(masks[i], masks[i+1], strict=True):
                counts[(int(a,16) & int(b,16)).bit_count()] += 1
        return counts
    exact(histogram(range(0, 64, 2)), [126,188,229,180,45], "Aligned singleton pairs")
    exact(histogram(range(63)), [224,373,493,349,73], "All neighboring singleton pairs")
    exact(histogram(range(0, 64, 8)), [20,43,61,49,19], "Eight selected pairs")
    return source


def expected_spec(label, source=None):
    need(label in LABELS, "Unknown report label")
    if label in OBSERVED:
        need(source is not None, "Supply the database used for observed masks")
        sha, routes = source
        s = int(label.removeprefix("observed"))
        masks = [[routes[s][l], routes[s+1][l]] for l in range(24)]
        return dict(case="pair", order="observed", inputs=2, file_sha256=sha, step=s, masks=masks)
    name, _, order = ("pair3" if label == "probe" else label).partition("-")
    order = order or "first"
    n = 1 if name == "single" else 2
    shared = 0 if n == 1 else int(name[-1])
    size = 4*n - shared
    # Rotate the original occupied bitfield within its own span, never across 32 bits.
    a = 0xf
    b = ((1 << shared) - 1) | (((1 << size) - 1) & ~0xf)
    masks = []
    for layer in range(24):
        shift = {"first": 0, "last": size-shared, "rotate": layer}[order] % size
        pair = []
        for bits in (a, b):
            word = ((bits << shift) | (bits >> (size-shift))) & ((1 << size)-1)
            pair.append(f"{word:08x}")
        masks.append(pair)
    return dict(case=name, order=order, inputs=n, masks=masks)


def layout(spec):
    # Walk active IDs in the actual ascending queue order. Values are input multiplicities.
    n = spec["inputs"]
    rows, histogram = [], [0]*5
    for pair in spec["masks"]:
        masks = [int(bits, 16) for bits in pair]
        hits = [sum(bool(w & (1 << expert)) for w in masks) for expert in range(32)]
        ranked = [v for v in hits if v]
        need(sum(ranked) == n*4 and 4 <= len(ranked) <= n*4, "Expert support")
        histogram[ranked.count(2)] += 1
        rows.append("".join(map(str, ranked)))
    sizes = Counter("".join(rows))
    once, both = sizes["1"], sizes["2"]
    need(once + 2*both == 96*n and sum(histogram) == 24, "Inconsistent repeated expert count")
    shape = dict(kind="shape", inputs=n, shared=both, banks=72, distinct_bytes=(once+both)*3*EXPERT_BYTES)
    # All selected widths evenly divide 2880. A shared expert prepares both input panels together.
    counts = {}
    for w in W:
        one_step, two_step = (64, 16) if w == 0 else (w, w)
        counts[w] = [3*once*len(range(0, 2880, one_step)), 3*both*len(range(0, 2880, two_step))]
    return dict(shape=shape, histogram=histogram, multiplicities=rows, panels=counts)


def comparison(matrix, control, width):
    need(control != width and control in (0, 64) and width in W, "Comparison identity")
    ratios, first, second, saved = [], [], [], []
    for order, times in zip(SQUARE, matrix, strict=True):
        ratio = times[control] / times[width]
        ratios.append(ratio)
        (first if order.index(control) < order.index(width) else second).append(ratio)
        saved.append((times[control] - times[width])/1e6)
    need(len(first) == len(second) == 3, "Comparison order")
    return dict(reference=control, width=width, ratios=ratios, paired=median(ratios),
                wins=sum(r>1 for r in ratios), control_first=median(first), width_first=median(second),
                saved_ms=median(saved))


def validated(label, data, manifest, source=None):
    obj = decode(data)
    need(data == (json.dumps(obj, indent=2, allow_nan=False)+"\n").encode(), "Changed report serialization")
    spec = expected_spec(label, source)
    exact(obj["spec"], spec, "Wrong label, rotation, observed step or database")
    exact(obj["source"], {p: manifest["files"][p] for p in ("measure.py", "derive.py", "build.sh")},
          "Launcher identity")
    exact(obj["build"], manifest["build"], "Wrong GGML, probe, sweep or graph fingerprint")
    exact(obj["cpus"], [0, 2, 4], "Worker placement")
    timed = label != "probe"
    exact([obj["rounds"], obj["reps"]], [6, 4] if timed else [0, 0], "Study requires six rounds of four")
    info = layout(spec)
    outputs = VALUES*spec["inputs"]
    for name in ("probe", "sweep"):
        if name == "sweep" and not timed:
            need(obj[name] is None, "Unexpected sweep")
            continue
        part = obj[name]
        need(set(part) == {"rows","events"}, "Unexpected launch metadata")
        exact(part["events"], EVENTS, "Kernel evidence")
        exact(part["rows"][:2], [dict(kind="masks", values=spec["masks"]), info["shape"]],
              "Recorded masks or layout")
    probe = obj["probe"]["rows"][2:]
    need(len(probe) == 24, "Probe count")
    for i, check in enumerate(probe):
        width = W[i//2 if i < 12 else 11-i//2]
        exact(check, dict(kind="check", width=width, variant=i%2, mask=0x15,
                          panels=info["panels"][width], calls=72*3, scores=outputs), "Probe coverage")
    checked = len(probe)*outputs
    result = dict(label=label, **info, rows_per_graph=outputs, changes=[],
                  checked=checked, timed=0, probe_preparations=sum(sum(p["panels"]) for p in probe))
    original = dict(comparisons=checked)
    if timed:
        samples = obj["sweep"]["rows"][2:]
        need(len(samples) == 36, "Incomplete sweep")
        matrix = []
        for i, plan in enumerate(SQUARE):
            times = {}
            for j, width in enumerate(plan):
                sample = samples[6*i+j]
                ns = sample["ns"]
                need(type(ns) is list and len(ns) == 4 and all(type(t) is int and 0 < t < 2**63 for t in ns),
                     "Expected four positive integer nanosecond measurements")
                exact(sample, dict(kind="sample", round=i+1, width=width, scores=6*outputs, ns=ns),
                      "Wrong round, width or sweep coverage")
                t = sorted(ns)
                times[width] = (t[1]+t[2])/2
            matrix.append(times)
        result["changes"] = [comparison(matrix,r,w) for r in (0,64) for w in W if r!=w]
        result["graph_ms"] = {w: median(t[w] for t in matrix)/1e6 for w in W}
        result["checked"] += 12*outputs + sum(s["scores"] for s in samples)
        result["timed"] = sum(len(s["ns"])*outputs for s in samples)
        original.update(comparisons=result["checked"], timed=result["timed"], by_width=[])
        for w in W:
            c = (comparison(matrix,0,w) if w else
                 dict(ratios=[1.]*6, paired=1., wins=0, control_first=1., width_first=None))
            original["by_width"].append(dict(width=w, panels=info["panels"][w], graph_ms=result["graph_ms"][w],
                paired=c["paired"], wins=c["wins"], baseline_first=c["control_first"],
                wider_first=c["width_first"], ratios=c["ratios"]))
    exact(obj["summary"], original, "Independent calculation differs from the recorded summary")
    measure.verify(obj)
    return result
