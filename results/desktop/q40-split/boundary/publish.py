"""Append production captures after independent validation and regenerate separate tables."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import boundary as warm
import fresh

HERE = warm.HERE
RAW = HERE/"raw"
SOURCES = ("boundary.py","generate.py","panels.inc","fresh.py","publish.py","test_boundary.py")
EXPECTED = {**{f"pp{n}":("warm",n) for n in warm.LENGTHS},
            **{f"split50-{n}":("fresh",n) for n in fresh.LENGTHS}}


def results(data, complete):
    keys = {Path(name).stem for name in data if name.endswith(".json")}
    warm.need(keys and keys<=EXPECTED.keys(), "Unknown or empty study")
    if complete:
        warm.need(keys==EXPECTED.keys(), "Missing "+", ".join(sorted(EXPECTED.keys()-keys)))
    allowed = {name+".json" for name in keys} | {name+".log" for name in keys if name.startswith("split50-")}
    warm.need(data.keys()<=allowed, "Unexpected file")
    info = None
    inside, separate = {}, {}
    for name, (kind,n) in EXPECTED.items():
        if name not in keys:
            continue
        doc = json.loads(data[name+".json"],object_pairs_hook=warm.unique)
        if kind=="warm":
            obj = warm.validate_record(doc,n,20,50,True)
            if info is None:
                info = doc["build"]
            warm.check_equal(info,doc["build"], "Mixed profiler builds")
            inside[n] = obj
        else:
            separate[n] = fresh.verify(doc,n)
            if name+".log" in data:
                warm.need(data[name+".log"]==fresh.transcript(doc), "Wrong transcript for "+name)
    return inside, separate


def wins(d):
    return f'{d["paired"]:.4f}× ({d["wins"]}/{d["pairs"]})'


def render(inside, separate):
    text = ["# Mapped Q4_0 prompt boundary", "",
            "Qwen2.5 1.5B Q4_0, three workers on CPUs 0, 2 and 4. "
            "A suppresses splitting and B permits the production gate. "
            "Ratios above one favor B. [Protocol and limitations](README.md)."]
    if inside:
        text += ["", "## Warm in-process pairs", "",
                 "Both arms check all 151,936 final-position FP32 values on every call. "
                 "Times and ratios use separate medians. Win counts require strictly shorter times.", "",
                 "| Tokens | A ms | B ms | Wall ratio | CPU ratio | A first | B first | Four-call blocks |",
                 "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n, record in inside.items():
            t = record["summary"]
            w = t["wall_ns"]
            text.append(f'| [{n}](raw/pp{n}.json) | {t["off"]["wall_ms"]:.3f} | {t["on"]["wall_ms"]:.3f} | '
                        f'{wins(w)} | {wins(t["cpu_ns"])} | {w["off_first"]:.4f}× | {w["on_first"]:.4f}× | '
                        f'{w["block_median"]:.4f}× ({w["block_wins"]}/{w["blocks"]}) |')
        text += ["", "### Measured dispatch and faults", "",
                 "All three workers enter 27 down projections in each call. A executes zero split panels. "
                 "The B counts below are constant across its timed calls. The final two columns sum "
                 "process faults over all 40 timed calls at that length.", "",
                 "| Tokens | Gate checks per call | B ×16 panels | B ×32 panels | B ordinary tail tokens | "
                 "Minor faults | Major faults |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for n, record in inside.items():
            rows = record["samples"]
            r = next(x for x in rows if x["on"])
            small, large = r["one_full"]+r["one_tail"], r["two_full"]+r["two_tail"]
            text.append(f'| {n} | {r["gates"]} | {small} | {large} | {n%16} | '
                        f'{sum(x["minor"] for x in rows)} | {sum(x["major"] for x in rows)} |')
        text += ["", "At 15 tokens neither arm reaches the gate. Its ratio measures variation between "
                 "identical paths. The profiler checks split-panel pointers and counts during the timed call. "
                 "This adds work to the split arm."]
    if separate:
        text += ["", "## Separate llama-bench processes", "",
                 "Each row uses three rotations with one prompt and one generation sample per launch after "
                 "warmup. Generation uses eight new tokens and serves as a control. Ratios pair the two "
                 "AVX-512 arms in the same rotation. All stock samples remain in the raw files.", "",
                 "| Tokens | Stock prompt IDs/s | A prompt IDs/s | B prompt IDs/s | "
                 "Prompt ratio | Generation ratio |", "|---:|---:|---:|---:|---:|---:|"]
        for n, run in separate.items():
            prompt, decode = run["prompt"],run["decode"]
            rate = prompt["summary"]["median_tokens_s"]
            text.append(f'| [{n}](raw/split50-{n}.json) | {rate[fresh.STOCK]:.3f} | '
                        f'{rate[fresh.OFF]:.3f} | {rate[fresh.ON]:.3f} | '
                        f'{prompt["median"]:.4f}× ({prompt["wins"]}/3) | '
                        f'{decode["median"]:.4f}× ({decode["wins"]}/3) |')
        text += ["", "Startup and scheduling conditions differ between the two experiments. "
                 "Use each series separately. Three fresh rotations alone provide little evidence for "
                 "choosing an exact threshold."]
    return ("\n".join(text)+"\n").encode()


def generated(data, complete=False):
    inside, separate = results(data, complete)
    manifest = dict(inputs={k:warm.digest(HERE/k) for k in SOURCES},
                    parent={**warm.BASE,"check_fresh.py":warm.digest(warm.PARENT/"check_fresh.py")},
                    bench_avx512_sha256=fresh.BENCH_HASH, proof_sha256=fresh.PROOF_HASH,
                    files={name:dict(sha256=sha256(data[name]).hexdigest(), bytes=len(data[name]))
                           for name in sorted(data)})
    return {"summary.md":render(inside,separate),
            "manifest.json":(json.dumps(manifest,indent=2)+"\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--add",type=Path,nargs="+",help="New production ppN.json or split50-N.json records")
    parser.add_argument("--complete",action="store_true",help="Require all nine warm and five fresh lengths")
    args = parser.parse_args()
    data = {p.name:p.read_bytes() for p in RAW.iterdir()} if RAW.exists() else {}
    if data or (HERE/"manifest.json").exists() or (HERE/"summary.md").exists():
        for name, expected in generated(data,args.complete and not args.add).items():
            warm.need((HERE/name).read_bytes()==expected,"Changed input or "+name)
    else:
        warm.need(args.add, "No records")
    if args.add:
        extra = {}
        for p in args.add:
            warm.need(p.suffix==".json" and p.stem in EXPECTED and p.name not in extra,"Wrong or duplicate name")
            extra[p.name] = p.read_bytes()
            log = p.with_suffix(".log")
            if p.stem.startswith("split50-") and log.is_file():
                extra[log.name] = log.read_bytes()
        warm.need(all(k not in data or data[k]==v for k,v in extra.items()),"Refusing changed replacement")
        material = generated({**data,**extra},args.complete)
        RAW.mkdir(exist_ok=True)
        for k,v in extra.items():
            if k not in data:
                with (RAW/k).open("xb") as stream:
                    stream.write(v)
        for k,v in material.items():
            (HERE/k).write_bytes(v)
        data.update(extra)
    print("Verified",sum(k.endswith(".json") for k in data),"reports")
    print((HERE/"summary.md").read_text(),end="")


if __name__=="__main__":
    main()
