"""Validate streamed Qwen3 worker captures with their exact regenerated protocol."""
import argparse
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import re

import buildproof as b
from buildproof import HERE, TAG, need, encode, sha

RAW = HERE/"raw"
INDEX = HERE/"captures.json"
TABLE = HERE/"summary.md"
SEALS = HERE/"SHA256SUMS"
PRIMARY = {f"{n}-mapped-{phase}" for n in (1,2,4) for phase in ("check","time")}
RESTRICTED = {"2-mapped-avx2-check", "4-mapped-avx2-check", "2-repack-avx2-check", "4-repack-avx2-check"}


def spec(key):
    hit = re.fullmatch(r"([1-4])-(mapped|repack)(-avx2)?-(smoke|check|time)",key)
    need(hit, "Wrong capture name "+key)
    count,layout,restricted,phase = hit.groups()
    need(not (restricted and phase == "time"), "Cannot report timing on a disabled control")
    proof = key.removesuffix("-time")+"-check" if phase == "time" else None
    return dict(workers=int(count), weights=layout, avx2=bool(restricted), phase=phase, proof=proof)


def label(key):
    spec(key)
    return TAG+"-"+key


def pair(key, ext, packed):
    name = label(key)+"."+ext+".gz"
    data = gzip.decompress(packed)
    return data, dict(bytes=len(data), sha256=sha(data), gzip_sha256=sha(packed), name=name)


def evaluate(meta, runtime, key, raw, log, proof):
    case = spec(key)
    p, serve = runtime[case["workers"]]
    doc = p.verify(p.read(raw), proof)
    p.eq(doc["settings"],p.config(case["phase"],case["weights"],case["avx2"]),"Run label or placement changed")
    need(doc["server_sha256"] == meta["binary"] and doc["sources"] == meta["sources"],"Unexpected native identity")
    stream = StringIO()
    with redirect_stdout(stream):
        serve.show(doc,raw)
    need(stream.getvalue().encode() == log, "Changed console transcript "+key)
    return doc


def inputs(path):
    key = path.stem.removeprefix(TAG+"-")
    need(path.name == label(key)+".json", "Wrong filename "+path.name)
    return key, {ext:path.with_suffix("."+ext).read_bytes() for ext in ("json","log")}


def read_existing():
    index = json.loads(INDEX.read_bytes())
    expected = set()
    records = {}
    for key, item in index.items():
        records[key] = {}
        for ext in ("json","log"):
            name = label(key)+"."+ext+".gz"
            expected.add(name)
            blob = (RAW/name).read_bytes()
            _, stamp = pair(key,ext,blob)
            need(stamp == item[ext], "Wrong stored identity "+name)
            records[key][ext] = blob
    need({path.name for path in RAW.iterdir()} == expected, "Missing or unclaimed raw files")
    return records


def extended(prior, paths):
    records = prior.copy()
    for path in paths:
        key, files = inputs(path)
        if key in records:
            for ext, data in files.items():
                need(gzip.decompress(records[key][ext]) == data, "Refusing to overwrite "+key)
        else:
            records[key] = {ext:gzip.compress(data,compresslevel=9,mtime=0) for ext,data in files.items()}
    return records


def requirements(keys, complete, required):
    names = set(keys)
    for name in required:
        key = name.removeprefix(TAG+"-").removesuffix(".json")
        spec(key)
        need(key in names, "Missing "+key)
    if complete:
        need(PRIMARY <= names and RESTRICTED & names,
             "Need mapped check and time at 1/2/4 workers plus an AVX2 check at 2 or 4")


def verify(meta, runtime, records):
    docs = {}
    index = {}
    bank = None
    for key in sorted(records):
        case = spec(key)
        proof = case["proof"]
        if proof:
            need(proof in docs, "Missing exact score proof "+proof)
        values = {}
        item = {"args":case}
        for ext in ("json","log"):
            values[ext], item[ext] = pair(key,ext,records[key][ext])
        earlier = gzip.decompress(records[proof]["json"]) if proof else None
        doc = evaluate(meta, runtime, key, values["json"], values["log"], earlier)
        if bank is None:
            bank = doc["bank"]
        runtime[case["workers"]][0].eq(doc["bank"], bank, "Prompt bank drift "+key)
        index[key] = item
        docs[key] = doc
    return index, docs


def summary(docs):
    lines = ["# Qwen3 0.6B streamed requests by CPU placement", "",
             "[Method](README.md) · [Raw record hashes](captures.json) · [Native build](build.json)", "",
             "Both arms use one resident CPU server per placement and the same executable. Only one server "
             "runs at a time. The candidate enables paired AVX-512 attention on eligible singleton operations. "
             "Baseline and candidate must agree within the same placement, instruction setting and weight layout.", ""]
    checked = {k:v for k,v in docs.items() if spec(k)["phase"] != "time"}
    if checked:
        lines += ["## Output checks", "",
                  "| Record | CPU IDs | FP32 values compared | Cached tokens per arm | First paired position |",
                  "| --- | --- | ---: | ---: | ---: |"]
        for key,doc in checked.items():
            cfg = doc["settings"]
            active = cfg["kind"] == "check" and not cfg["avx2"]
            first = "2,048" if active else "None"
            cached = doc["launches"]["wide"]["counts"]["prompt_tokens_cached_total"]
            cpus = ", ".join(map(str,cfg["cpus"]))
            lines.append(f"| [{key}](raw/{label(key)}.json.gz) | {cpus} | "
                         f"{doc['summary']['compared_fp32']:,} | {cached:,} | {first} |")
        lines += ["", "Positions are zero-based. Full checks use six prompts and two cache replays. Smoke checks "
                  "use a short prompt and one cache replay. All count one comparison per FP32 vocabulary element. "
                  "Within each record, the two servers agreed on the returned tokens, text and every score-vector digest.", ""]
    timed = {k:v for k,v in docs.items() if spec(k)["phase"] == "time"}
    if timed:
        lines += ["## Warm decode", "",
                  "Times are median milliseconds from the first complete token event through the sixteenth. "
                  "Each pair divides the default time by the candidate time for 15 decode steps. Ratios above one "
                  "favor the candidate. Each order split contains four pairs.", "",
                  "| Record | Prompt IDs | Default ms | Paired ms | Median ratio | Wins | Default first | Paired first | Combined | Server ratio |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key, doc in timed.items():
            for n in ("2049","3585"):
                s = doc["summary"][n]
                d = s["decode"]
                lines.append(f"| [{key}](raw/{label(key)}.log.gz) | {int(n):,} | {d['plain_ms']:.2f} | "
                             f"{d['wide_ms']:.2f} | {d['median']:.4f}× | {d['wins']}/8 | "
                             f"{d['plain_first']:.4f}× | {d['wide_first']:.4f}× | {d['combined']:.4f}× | "
                             f"{s['server']['median']:.4f}× |")
        lines += ["", "The combined ratio divides total measured wall time for each arm. The server ratio uses "
                  "its reported generation interval. Aligned cache replays process one prompt token before the "
                  "first delivery. Startup and first-token time fall outside this interval.", "",
                  "## Whole request and first token", "",
                  "Elapsed measurements include one-token prompt processing and streaming in a warm process. "
                  "Whole-request ratios use eight matched pairs per length.", "",
                  "| Record | Prompt IDs | First default ms | First paired ms | Whole default ms | Whole paired ms | Median whole ratio | Wins |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key,doc in timed.items():
            for n in ("2049","3585"):
                s = doc["summary"][n]
                f,o = s["first"],s["overall"]
                lines.append(f"| [{key}](raw/{label(key)}.json.gz) | {int(n):,} | {f['plain_ms']:.2f} | "
                             f"{f['wide_ms']:.2f} | {o['plain_ms']:.2f} | {o['wide_ms']:.2f} | "
                             f"{o['median']:.4f}× | {o['wins']}/8 |")
        lines.append("")
    return "\n".join(lines).encode()


def checksum():
    files = [p for p in HERE.iterdir() if p.is_file() and p != SEALS]+list(RAW.iterdir())
    return "".join(f"{sha(p.read_bytes())}  {p.relative_to(HERE)}\n" for p in sorted(files)).encode()


def checked(meta, runtime):
    need(SEALS.read_bytes() == checksum(), "Sealed file changed")
    old = read_existing()
    index, docs = verify(meta,runtime,old)
    need(INDEX.read_bytes() == encode(index) and TABLE.read_bytes() == summary(docs), "Stale index or table")
    return old


def commands(index):
    for key in sorted(index):
        item = spec(key)
        cfg = index[key]["settings"]
        cpus = ",".join(map(str,cfg["cpus"]))
        proof = ' --proof "$out/'+label(item["proof"])+'.json"' if item["proof"] else ""
        avx = " --avx2" if item["avx2"] else ""
        worker = item["workers"]
        print(f'taskset -c {cpus} python3 -BuS "$drivers/{worker}/serve.py" {item["phase"]} '
              f'--repo "$repo" --binary "$binary" --server-sha "$sha" --weights {item["weights"]}{avx}{proof} '
              f'--out "$out/{label(key)}.json" >"$out/{label(key)}.log" 2>&1')


def replay(directory,runtime,docs):
    server = None
    for key, archived in docs.items():
        case = spec(key)
        prior = case["proof"]
        proof = (directory/(label(prior)+".json")).read_bytes() if prior else None
        ext = directory/(label(key)+".json")
        _, pairfiles = inputs(ext)
        p, launcher = runtime[case["workers"]]
        raw = pairfiles["json"]
        current = p.verify(p.read(raw),proof)
        if server is None:
            server = current["server_sha256"]
        need(server == current["server_sha256"], "Multiple fresh servers")
        console = StringIO()
        with redirect_stdout(console):
            launcher.show(current,raw)
        need(console.getvalue().encode() == pairfiles["log"], "Fresh transcript drift")
        for field in ("settings","bank","sources","tools"):
            p.eq(current[field], archived[field], "Different replay "+field)
        for a, b in zip(current["rows"], archived["rows"], strict=True):
            for name in ("case","tokens","text","input_sha256"):
                p.eq(a[name],b[name],"Wrong request or answer")
        if case["phase"] != "time":
            p.eq(current["summary"], archived["summary"], "Changed FP32 scores")
    print("Verified fresh captures",len(docs),server)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--history", type=Path, help="Reconstruct both Git edits from the measured base")
    ap.add_argument("--source", type=Path, help="Check a patched source export")
    ap.add_argument("--initialize", action="store_true", help="Initialize a new empty archive")
    ap.add_argument("--add", nargs="+", type=Path, default=[])
    ap.add_argument("--require", nargs="+", default=[])
    ap.add_argument("--complete", action="store_true")
    ap.add_argument("--drivers", type=Path, help="Write the regenerated HTTP drivers to a new directory")
    ap.add_argument("--patch", type=Path, help="Write the staged Git diff to a new path")
    ap.add_argument("--commands", action="store_true", help="Print Linux replay commands to stdout")
    ap.add_argument("--compare", type=Path, help="Check a fresh set of replay reports and console logs")
    args = ap.parse_args()
    meta, groups = b.check(args.history,args.source)
    with b.runtime(groups,meta["sources"]) as runtime:
        if args.initialize:
            need(not any(p.exists() for p in (INDEX,TABLE,RAW,SEALS)), "Existing archive")
            prior = {}
        else:
            prior = checked(meta,runtime)
        current = extended(prior,args.add)
        requirements(current,args.complete,args.require)
        index, docs = verify(meta,runtime,current)
        if args.initialize or current.keys()!=prior.keys():
            RAW.mkdir(exist_ok=True)
            for key in current.keys()-prior.keys():
                for ext, data in current[key].items():
                    with (RAW/(label(key)+"."+ext+".gz")).open("xb") as out:
                        out.write(data)
            INDEX.write_bytes(encode(index))
            TABLE.write_bytes(summary(docs))
            SEALS.write_bytes(checksum())
            need(checked(meta,runtime)==current, "Archive readback")
        if args.drivers:
            b.write_drivers(args.drivers,groups)
        if args.patch:
            with args.patch.open("xb") as output:
                output.write(gzip.decompress((HERE/"release.patch.gz").read_bytes()))
        if args.compare:
            need(docs, "No archived runs")
            replay(args.compare,runtime,docs)
        if args.commands:
            commands(docs)
        else:
            print("PASS",len(docs),"HTTP captures, regenerated drivers, build and summary")


if __name__ == "__main__":
    main()
