"""Add and revalidate full-score GPT-OSS answer checks. No model or launched command is needed."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import gzip
from io import StringIO
from pathlib import Path

import scores as s
from scores import HERE, ROOT, PROFILES, need, sha

RAW = HERE/"raw"
META = HERE/"manifest.json"
TABLE = HERE/"summary.md"
SEAL = HERE/"SHA256SUMS"
PATCH = HERE/"release.patch.gz"
BASE = "7e42badc378ba05b8f6945462c9076e14f4addf551d8827c96bdf1873d0e98cd"
DIFF = "a547b9ea0e02a09463c588a54efb01e7bba491c42ab94ce9c32c86d49792ad94"
STAGED = "d5d495c70f78e3f411852187be527e37e6ab7d08d516053ea5c6b8b07bfc18ee"
DRIVER = "06dd3013ff885771623fb1cda21c0df5682b1c61afb69300ff74d2c08a57dd72"


def console(doc, raw):
    out = StringIO()
    with redirect_stdout(out):
        s.show(doc, raw)
    return out.getvalue().encode()


def names(profile):
    need(profile in PROFILES, "unexpected profile")
    return RAW/(profile+".json.gz"), RAW/(profile+".log")


def evaluate(server, captures, complete):
    need(captures and (not complete or set(captures) == set(PROFILES)), "missing required captures")
    pinned = dict(base=BASE, tree=STAGED, release_patch_sha256=DIFF, server_sha256=server,
                  score_driver_sha256=DRIVER, model_sha256=s.a.MODEL, source=s.SOURCES, records={})
    lines = ["# GPT-OSS 20B final answer checks", "",
             "[Method](README.md) · [Input and build identities](manifest.json) · [Staged source](release.patch.gz)", "",
             "Each row covers three arithmetic prompts on each of two fresh servers. One recomputed every "
             "prompt and one reused eligible blocks. Each position compares all 201,088 FP32 scores with "
             "the matching earlier template. Prompt tokens count all three questions together.", "",
             "| Profile | Prompt IDs processed, fresh | With reuse | Generated | FP32 per policy | Answers | Log |",
             "| --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for key in PROFILES:
        if key not in captures:
            continue
        packed, log = captures[key]
        raw = gzip.decompress(packed)
        doc = s.inspect(raw, key, server)
        need(console(doc, raw) == log, "console drift " + key)
        arms = doc["arms"]
        replies = arms["reuse"]["rows"]
        processed = [sum(r["evaluated"] for r in arms[m]["rows"]) for m in s.MODES]
        n = sum(r["generated"] for r in replies)
        fp32 = doc["fp32_per_arm"]
        need(sum(len(r["scores"]) for r in replies)*s.a.WIDTH == fp32, "score width " + key)
        answer = "3 null, limit" if key == "short" else "3 exact, EOS"
        lines.append(f"| [{key}](raw/{key}.json.gz) | {processed[0]:,} | {processed[1]:,} | {n} | "
                     f"{fp32:,} | {answer} | [Console](raw/{key}.log) |")
        pinned["records"][key] = dict(input_sha256=doc["stdin_sha256"], reference_sha256=doc["reference_sha256"],
                                      json_sha256=sha(raw), gzip_sha256=sha(packed), log_sha256=sha(log),
                                      stdout_sha256=arms["reuse"]["stdout_sha256"])
    lines += ["", "The short control repeats the first four decisions per question of ordinary chat. "
              "It counts those decisions again. The final-channel profile changes the model input. "
              "These controls provide no throughput measurement.", ""]
    return s.encode(pinned) + b"\n", "\n".join(lines).encode()


def checksum():
    files = [f for f in HERE.rglob("*") if f.is_file() and f != SEAL and "__pycache__" not in f.parts]
    return "".join(f"{sha(f.read_bytes())}  {f.relative_to(HERE)}\n" for f in sorted(files)).encode()


def verify(complete, server=None):
    need(SEAL.read_bytes() == checksum(), "changed archive")
    need(sha(gzip.decompress(PATCH.read_bytes())) == DIFF, "release diff")
    index = s.a.parse(META.read_bytes())
    binary = index["server_sha256"]
    need(not server or binary == server, "server digest changed")
    captures = {k: tuple(p.read_bytes() for p in names(k)) for k in index["records"]}
    need(set(RAW.iterdir()) == {f for k in captures for f in names(k)}, "unexpected raw files")
    need(evaluate(binary,captures,complete) == (META.read_bytes(), TABLE.read_bytes()), "table or manifest")
    return captures, binary


def extend(args):
    initial = not META.exists()
    if initial:
        need(args.server_sha and not any(p.exists() for p in (RAW, PATCH, TABLE, SEAL)), "missing SHA or partial result")
        patch = gzip.compress(s.read(args.patch, DIFF), mtime=0)
        captures, server = {}, args.server_sha
    else:
        captures, server = verify(False, args.server_sha)
    previous = set(captures)
    for file in args.add:
        need(file.suffix == ".json", "expected JSON")
        raw = file.read_bytes()
        profile = s.a.parse(raw)["profile"]
        need(profile in PROFILES and profile not in captures, "profile already present or unknown")
        captures[profile] = gzip.compress(raw, mtime=0), file.with_suffix(".log").read_bytes()
    meta, summary = evaluate(server, captures, args.complete)
    if initial:
        with PATCH.open("xb") as stream:
            stream.write(patch)
        RAW.mkdir()
    for key in captures.keys() - previous:
        for path, content in zip(names(key), captures[key], strict=True):
            with path.open("xb") as stream:
                stream.write(content)
    META.write_bytes(meta)
    TABLE.write_bytes(summary)
    SEAL.write_bytes(checksum())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--add", type=Path, nargs="+")
    parser.add_argument("--patch", type=Path, default=ROOT/"local-runs/slot83/bundle83/release.patch")
    parser.add_argument("--server-sha")
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    s.read(HERE/"scores.py", DRIVER)
    if args.add:
        extend(args)
    records, server = verify(args.complete, args.server_sha)
    print("Verified", sorted(records), "for server", server)


if __name__ == "__main__":
    main()
