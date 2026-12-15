"""Check an original Q4_0 partial-panel series or append completed captures."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from statistics import median

import proof
from proof import BOUNDARY, HERE, LINK, digest, driver, need


LENGTHS = (11, 12, 15, 16, 27, 28, 31, 32, 47, 63)
SPEC = {"smoke": (3, 2, (15, 31)), **{str(i): (i, 8, LENGTHS) for i in (1, 2, 3)}}
REFS = {n: driver.load(BOUNDARY / f"raw/pp{n}.json")["profile"] for n in (15, 16, 31, 32)}
PROFILE = set("n pairs poll context batch ubatch input_sha256 logits_sha256 top width samples "
              "summary evidence basis".split())
SAMPLE = set("on wall_ns cpu_ns runqueue_ns voluntary involuntary minor major".split()) | set(driver.FIELDS)


def canonical(doc):
    return json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))


def coverage(n, mode):
    # Four attention projections per layer. The final feed-forward
    # network processes a single position and is excluded from these counts.
    rows = Counter()
    ordinary = {1536: 2*28, 256: 2*28, 8960: 2*27}
    for outputs, products in ordinary.items():
        cuts = [4*((outputs//4)*i//3) for i in range(4)]
        for lo, hi in zip(cuts, cuts[1:]):
            for start in range(lo, hi, 128):
                slab = min(128, hi-start)
                if slab >= 16:
                    rows[slab] += products
    small = sum(rows.values())
    visits = 3 * sum(ordinary.values())
    projections = 3*27
    split = projections*9
    valid = n % 16 >= 12
    active = mode if valid else 0
    retries = 0
    if active & 1:
        groups = (n+15)//16
        retries += sum(count for size, count in rows.items()
                       if 48*208 + groups*(48*576 + 64*size) > 144*1024)
    if active & 2 and n > 32:
        retries += split
    return dict(projections=projections, smalls=visits, eligible=small,
                gates=visits+projections if valid else 0,
                small_hit=small if active & 1 else 0, x2=split*(n//32),
                x1=split if n%32 >= 16 and not active & 2 else 0,
                pad1=split if active & 2 and n%32 < 16 else 0,
                pad2=split if active & 2 and n%32 >= 16 else 0,
                capacity=retries)


def identity(p):
    return (p["input_sha256"], p["top"], p["logits_sha256"], p["width"])


def record(doc, n, mode, pairs):
    need(doc["build"] == LINK and canonical(doc["settings"]) == canonical(driver.settings(mode)),
         "Changed measured build or settings")
    p = driver.validate(doc, n, mode, pairs)
    need(set(p) == PROFILE and all(type(p[k]) is int for k in
         ("n","pairs","poll","context","batch","ubatch","top","width")), "Unexpected fields")
    need(p["basis"] == REFS[15]["basis"], "Wrong input basis")
    if n in REFS:
        need(identity(p) == identity(REFS[n]), f"Disagrees with original split build at {n}")
    for s in p["samples"]:
        need(set(s) == SAMPLE, "Unexpected sample fields")
        expected = coverage(n, mode if s["on"] else 0)
        need(all(s[k] == expected[k] for k in expected), f"Wrong matrix coverage at {n}")
    need(canonical(p["summary"]) == canonical(driver.summarize(p["samples"], n)), "Summary mismatch")
    return p


def transcript(rows):
    log = StringIO()
    with redirect_stdout(log):
        for n, p in rows.items():
            driver.show(dict(lengths={str(n): p}))
    return log.getvalue().encode()


def ingest(inputs, complete):
    scores, series = {}, {}
    need(inputs.keys() <= SPEC.keys(), "Unknown series")
    if complete:
        need(inputs.keys() == SPEC.keys(), "Missing series")
    for label, (mode, pairs, lengths) in SPEC.items():
        if label not in inputs:
            continue
        files, log = inputs[label]
        need(set(files) == set(lengths), "Wrong lengths for " + label)
        rows = series[label] = {}
        for n in lengths:
            doc = json.loads(files[n], object_pairs_hook=driver.unique)
            p = record(doc, n, mode, pairs)
            need(scores.setdefault(n, identity(p)) == identity(p), f"Between-mode score difference at {n}")
            rows[n] = p
        need(log == transcript(rows), "Console differs for " + label)
    return series


def line(n, p):
    info = p["summary"]
    w, c = info["wall_ns"], info["cpu_ns"]
    off, on = (info[k]["wall_ms"] for k in ("off", "on"))
    return (f"| {n} | {off:.3f} | {on:.3f} | {w['paired']:.4f}× ({w['wins']}/8) | "
            f"{c['paired']:.4f}× ({c['wins']}/8) | {w['off_first']:.4f}× | {w['on_first']:.4f}× | "
            f"{w['block_median']:.4f}× ({w['block_wins']}/4) |")


def render(series):
    calls = sum(p["pairs"]*2 + 2 for rows in series.values() for p in rows.values())
    checks = calls - sum(map(len, series.values()))
    titles = {"1":"Ordinary projections", "2":"Down projections", "3":"Both kinds of projection"}
    result = ["# AVX-512 Q4_0 partial-panel checks", "",
              "[Protocol](README.md) · [Input and build identities](inputs.json) · "
              "[Report hashes](SHA256SUMS)", "",
              "The combined native mode checked 317,168 direct scores and 445,088 scores "
              "with guard pages. The two suites repeat shapes under different rounding modes.", "",
              f"The archive includes {len(series)} of 4 profiler series with {calls:,} prompt evaluations. "
              f"Excluding the initial reference at each length in each series, "
              f"{checks:,} full final-position vectors ({checks*151936:,} FP32 values) matched byte for byte. "
              "These are repeated comparisons on fixed token suffixes.", ""]
    if "smoke" in series:
        result += ["The [two-pair smoke check](raw/tails54-smoke.log) at 15 and 31 tokens matched "
                   "both archived production vectors. Smoke times are excluded from the tables.", ""]
    seen = {}
    for key, title in titles.items():
        if key not in series:
            continue
        rows = series[key]
        scores = [n for n in rows if n in REFS]
        active = [p["summary"]["wall_ns"]["paired"] for n,p in rows.items() if n%16 >= 12]
        controls = [p["summary"]["wall_ns"]["paired"] for n,p in rows.items() if n%16 < 12]
        result += [f"## {title} · mode {key}", "",
                   f"[Original reports](raw/tails54-{key}) · [Console](raw/tails54-{key}.log)", "",
                   f"Median of the six length-specific wall ratios with padding **{median(active):.4f}×**. "
                   f"Median of the four unchanged ratios **{median(controls):.4f}×**. "
                   f"Lengths {', '.join(map(str, scores))} match the earlier production build.", "",
                   "| Tokens | A ms | B ms | Paired wall | Paired CPU | A first | B first | Four calls |",
                   "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        result.extend(line(n, p) for n,p in rows.items())
        result.append("")
        for n,p in rows.items():
            b = next(s for s in p["samples"] if s["on"])
            if b["small_hit"] or b["pad1"] or b["pad2"]:
                seen[key,n] = b
    if seen:
        result += ["## Observed panels per padded B call", "",
                   "Each row counts actual calls. Capacity declines retry after ordinary full groups. "
                   "A and all unchanged controls have zero padded calls and zero capacity declines.", "",
                   "| Mode | Tokens | Ordinary padded | Split padded ×1 | Split padded ×2 | Normal split ×1 | "
                   "Normal split ×2 | Capacity declines |",
                   "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for (key,n), s in seen.items():
            result.append(f"| {key} | {n} | {s['small_hit']:,} | {s['pad1']:,} | {s['pad2']:,} | "
                          f"{s['x1']:,} | {s['x2']:,} | {s['capacity']:,} |")
        result += ["", "A suppresses only the experimental gate. B permits the selected mode. "
                   "Ratios above one favor B. Medians of elapsed times, paired ratios and four-call "
                   "ratios are computed independently. Each length contributes equally to the two "
                   "descriptive medians. They do not estimate an application workload.", ""]
    return "\n".join(result).rstrip().encode() + b"\n"


def read(folder, selected=None):
    out = {}
    for label, (_, _, lengths) in SPEC.items():
        path = folder/("tails54-" + label)
        log = path.with_suffix(".log")
        if selected is not None and label not in selected:
            continue
        if selected is None and not (path.exists() or log.exists()):
            continue
        need(path.is_dir() and not path.is_symlink() and log.is_file() and not log.is_symlink(),
             "Incomplete capture " + label)
        need({f.name for f in path.iterdir()} == {f"pp{n}.json" for n in lengths},
             "Missing or extra files in " + str(path))
        out[label] = ({n: (path/f"pp{n}.json").read_bytes() for n in lengths}, log.read_bytes())
    return out


def payload(records, series):
    files = {"summary.md": render(series)}
    for key, (rows, log) in records.items():
        name = "raw/tails54-" + key
        files[name + ".log"] = log
        for n, raw in rows.items():
            files[f"{name}/pp{n}.json"] = raw
    for name in (*proof.PINS["receipts"], "proof.py", "archive.py", "test_archive.py", "inputs.json", "README.md"):
        files[name] = (HERE / name).read_bytes()
    return files


def sums(files):
    return "".join(f"{digest(files[name])}  {name}\n" for name in sorted(files)).encode()


def check(records, complete):
    series = ingest(records, complete)
    files = payload(records, series)
    need((HERE/"SHA256SUMS").read_bytes() == sums(files), "Changed captures, helper or summary")
    need((HERE/"summary.md").read_bytes() == files["summary.md"], "Stale summary")
    found = {"raw/" + f.relative_to(HERE/"raw").as_posix() for f in (HERE/"raw").rglob("*") if f.is_file()}
    need(found == {k for k in files if k.startswith("raw/")}, "Extra raw reports")
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add", type=Path, help="Parent of completed tails54-* directories and logs")
    parser.add_argument("--series", choices=SPEC, nargs="+", help="Select series to add")
    parser.add_argument("--complete", action="store_true", help="Require smoke, 1, 2 and 3")
    args = parser.parse_args()
    if bool(args.add) != bool(args.series):
        parser.error("Use --add and --series together")
    proof.verify()
    raw = HERE/"raw"
    current = read(raw)
    if current or (HERE/"SHA256SUMS").exists() or (HERE/"summary.md").exists():
        check(current, args.complete and not args.add)
    else:
        need(args.add, "No archive")
    if args.add:
        incoming = read(args.add, args.series)
        need(all(current.get(key, row) == row for key,row in incoming.items()), "Changed original capture")
        updated = {**current, **incoming}
        series = ingest(updated, args.complete)
        files = payload(updated, series)
        for name, data in files.items():
            if name.startswith("raw/") and not (HERE/name).exists():
                (HERE/name).parent.mkdir(parents=True, exist_ok=True)
                with (HERE/name).open("xb") as out:
                    out.write(data)
        (HERE/"summary.md").write_bytes(files["summary.md"])
        (HERE/"SHA256SUMS").write_bytes(sums(files))
        current = read(raw)
    series = check(current, args.complete)
    print("Verified series", ", ".join(series), "and all original transcripts.")


if __name__ == "__main__":
    main()
