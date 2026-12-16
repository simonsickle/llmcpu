"""Replay the cooperative GPT-OSS reader comparisons and preserve completed runs."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import team_protocol as p

HERE = Path(__file__).resolve().parent
FIXED = ("README.md", "collect.py", "team.py", "team_protocol.py", "test_team.py")
GENERATED = ("captures.json", "summary.md", "SHA256SUMS")
PINS = "launch.sha256"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(body):
    return sha256(body).hexdigest()


def filename(case, ext):
    return f"team106-{case}.{ext}"


def pair(path):
    need(path.name in {filename(k, "json") for k in p.CASES}, f"Unknown case {path.name}")
    need(not path.with_suffix(".rejected.json").exists(), f"Rejected run {path.name}")
    return {f.name: f.read_bytes() for f in (path, path.with_suffix(".log"))}


def link(case, ext, text):
    return f"[{text}](raw/{filename(case, ext)}.gz)"


def render(captures):
    lines = [
        "# Sharing GPT-OSS 20B expert reads across three CPU workers", "",
        "[Method](README.md) · [Source and program hashes](launch.sha256) · [Full statistics](captures.json)", "",
        "Both arms issue reads for the experts chosen by the current layer. A uses worker zero. "
        "B lets the other two workers handle some of the same page checks and read requests. "
        "The table counts B’s qualifying layer routes and their windows across all launches and requests. "
        "Helper windows count those handled by the other two workers, including checks of pages already resident.", "",
        "| Case | Transcript | Pairs | FP32 scores per arm | Cooperative routes | Windows | Helper windows |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    timed = {}
    for case, item in captures.items():
        scores = f"{item['scores']:,}" if item["scores"] is not None else "—"
        lines.append(f"| {link(case, 'json', case)} | {link(case, 'log', 'Log')} | {item['pairs']} | "
                     f"{scores} | {item['routes']:,} | {item['windows']:,} | {item['assisted']:,} |")
        if case in p.PROMPTS:
            timed[case] = item["summary"]
    lines.extend(["",
                  "The score checks compare full vocabulary digests with the [earlier runs](../../down/live/summary.md). "
                  "Server checks compare generated token IDs. The smoke and score checks are excluded from timing."])
    if timed:
        lines.extend(["", "## Cold starts", "",
                      "The Linux model file starts with zero resident pages for every launch. Each interval runs from "
                      "launch to the first token or completion of the eight-token response. Times are medians in seconds. "
                      "Ratios divide A’s time by B’s time within a pair. The paired and order columns report median ratios. "
                      "Combined divides the sum of A’s times by the sum of B’s. Above one favors B.", "",
                      "| Prompt | End point | A seconds | B seconds | Paired | B wins | A first | B first | Combined |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for case, s in timed.items():
            for label, key in (("First token", "launch_ttft_s"), ("Completion", "launch_wall_s")):
                m = s[key]
                lines.append(f"| {case} | {label} | {m['layer']:.3f} | {m['team']:.3f} | {m['paired']:.3f}× | "
                             f"{m['wins']}/{len(m['ratios'])} | {m['layer_first']:.3f}× | "
                             f"{m['team_first']:.3f}× | {m['combined']:.3f}× |")
        lines.extend(["", "## Requests on a running server", "",
                      "Request intervals exclude server setup and tokenization. Each server receives the same input twice "
                      "with prompt reuse disabled. The repeat leaves the model pages under OS control. All ratios are paired medians.", "",
                      "| Prompt | Setup | First token | Completion | Repeat first token | Repeat completion |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for case, s in timed.items():
            metrics = ("setup_s", "first_ttft_s", "first_wall_s", "repeat_ttft_s", "repeat_wall_s")
            lines.append("| "+case+" | "+" | ".join(f"{s[k]['paired']:.3f}×" for k in metrics)+" |")
        lines.extend(["", "## Read volume and page faults", "",
                      "Read columns give the median GiB charged to each server through the first completion. "
                      "The other columns report medians of paired differences, B minus A. Advice measures logical bytes "
                      "of requested expert windows. Linux can merge or ignore hints.", "",
                      "| Prompt | A GiB | B GiB | Read Δ MiB | Major faults Δ | First advice Δ MiB | Repeat reads Δ MiB |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for case, s in timed.items():
            reads = s["launch_read_bytes"]
            lines.append(f"| {case} | {reads['layer']/2**30:.3f} | {reads['team']/2**30:.3f} | "
                         f"{reads['delta']/2**20:+.2f} | {s['launch_major_faults']['delta']:+.1f} | "
                         f"{s['first_advised']['delta']/2**20:+.2f} | {s['repeat_read_bytes']['delta']/2**20:+.2f} |")
    return ("\n".join(lines)+"\n").encode()


def generate(folder, packed, pins):
    original = {k: gzip.decompress(v) for k, v in packed.items()}
    cases = [k for k in p.CASES if filename(k, "json") in original]
    need(cases and set(original) == {filename(k, ext) for k in cases for ext in ("json", "log")},
         "Missing case or unpaired log")
    records = {k: original[filename(k, "json")] for k in cases}
    captures = {}
    for case in cases:
        need(set(p.prerequisites(case)) <= records.keys(), f"Missing prerequisite for {case}")
        doc = p.validate(records, pins, case)
        need(p.console(doc) == original[filename(case, "log")], f"Changed {case} transcript")
        files = {}
        for ext in ("json", "log"):
            name = filename(case, ext)
            files[name] = dict(sha256=digest(original[name]), bytes=len(original[name]))
        cfg = doc["config"]
        traces = [p.trace(cfg, "team", row["events"]) for group in doc["runs"]
                  for row in group if row["arm"] == "team"]
        captures[case] = dict(files=files, summary=doc["summary"], pairs=len(traces),
                              scores=cfg["scores"]["logits"] if case in p.SCORES else None,
                              routes=len(traces)*sum(n for n,_ in cfg["eligible"]),
                              windows=sum(sum(t["windows"]) for t in traces),
                              assisted=sum(sum(t["assisted"]) for t in traces))
    index = dict(launch_sha256=digest(pins), captures=captures)
    outputs = {"captures.json": (json.dumps(index, indent=2, sort_keys=True, allow_nan=False)+"\n").encode(),
               "summary.md": render(captures)}
    files = {k: (folder/k).read_bytes() for k in FIXED} | {PINS: pins} | outputs
    files.update({"raw/"+k+".gz": v for k, v in packed.items()})
    outputs["SHA256SUMS"] = "".join(digest(v)+"  "+k+"\n" for k, v in sorted(files.items())).encode()
    return outputs, cases


def check(folder):
    raw = folder/"raw"
    files = list(raw.iterdir())
    need(all(p.is_file() and p.suffix == ".gz" for p in files), "Unexpected raw file")
    packed = {p.stem: p.read_bytes() for p in files}
    pins = (folder/PINS).read_bytes()
    outputs, cases = generate(folder, packed, pins)
    need(outputs == {k: (folder/k).read_bytes() for k in GENERATED}, "Changed archive")
    return packed, pins, cases


def main(argv=None, folder=HERE):
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--add", type=Path, nargs="+", default=[])
    cli.add_argument("--pins", type=Path)
    cli.add_argument("--compare", type=Path, help="Directory with original JSON and console files")
    cli.add_argument("--require", choices=p.CASES)
    cli.add_argument("--complete", action="store_true")
    args = cli.parse_args(argv)
    fresh = not (folder/"SHA256SUMS").exists()
    if fresh:
        need(args.add and args.pins, "First capture requires --add and --pins")
        need(not any((folder/k).exists() for k in (*GENERATED, "raw", PINS)), "Incomplete archive")
        old, pins = {}, args.pins.read_bytes()
    else:
        old, pins, cases = check(folder)
        need(not args.pins or args.pins.read_bytes() == pins, "Different launch inputs")
    packed = old.copy()
    for path in args.add:
        for name, body in pair(path).items():
            if name in packed:
                need(gzip.decompress(packed[name]) == body, f"Conflicting {name}")
            else:
                packed[name] = gzip.compress(body, mtime=0)
    if packed != old:
        outputs, cases = generate(folder, packed, pins)
    need(not args.require or args.require in cases, "Missing case "+str(args.require))
    need(not args.complete or set(cases) == set(p.CASES), "Incomplete comparison")
    if args.compare:
        for case in cases:
            for name, body in pair(args.compare/filename(case, "json")).items():
                need(gzip.decompress(packed[name]) == body, "Original mismatch "+name)
    if packed != old:
        if fresh:
            (folder/"raw").mkdir()
            with (folder/PINS).open("xb") as out:
                out.write(pins)
        for name in sorted(packed.keys() - old.keys()):
            with (folder/"raw"/(name+".gz")).open("xb") as out:
                out.write(packed[name])
        for k, data in outputs.items():
            (folder/k).write_bytes(data)
        need(check(folder) == (packed, pins, cases), "Readback differs")
    print("PASS GPT-OSS cooperative reads, original reports and transcripts", cases)


if __name__ == "__main__":
    main()
