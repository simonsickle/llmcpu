"""Compare the normal mapped Qwen3 4B command and --tuned-ops with its default loading mode."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/four/build.json").is_file())
STUDY = ROOT/"results/desktop/kv-wide"
sys.path.insert(0, str(STUDY/"four/preset"))
import preset
from preset import digest, need

GGUF = "models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
MODEL_SHA = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
DOCUMENT = "results/desktop/row-forecast.md"
DOC_SHA = "2719e0db836ea5ccca9f79d5060f6ec79bda600703d4ba7609d9af51a02d4a1d"
QUESTION = ("In the example at the start, what are the first three input fields? "
            "Return just a comma-separated list of the three names.")
ARGS = ["scripts/local.py","qwen3-4b",QUESTION,"--context-file",DOCUMENT,"--ctx","4096",
        "--threads","3","--batch-threads","3","--steps","32","--ubatch-size","256",
        "--mask","0x15","--batch-mask","0x15"]
COMMANDS = [ARGS+["--weights","mapped"], ARGS+["--tuned-ops"]]
MARKERS = ["llmcpu paired KV "+s+"AVX-512" for s in ("","prefetch ","four queries ")]
ON = "qwen3-4b Paired attention used AVX-512, four queries per KV head, prefetch."
OFF = ("qwen3-4b Four-query pairing stayed off. It needs AVX-512 VNNI, three workers, "
       "32 query heads and 8 FP16 KV heads, a visible key at position 2,049 "
       "and at most 4,096 cache positions including padding.")


def identity(manifest):
    parent = preset.identity()
    need(parent["driver"] == "627e96455ad35f7624752b2d8c5916d1e8d1a540fb39cf180965973b452dc0fc",
         "Previous preset")
    changes = {}
    for row in manifest.read_text().splitlines():
        h, path = row.split("  ", 1)
        need(path not in changes and re.fullmatch("[0-9a-f]{64}", h), "Bad source pin")
        changes[path] = h
    need(set(changes) == {"scripts/local.py","tests/test_desktop.py"}, "Launcher delta")
    need(digest(ROOT/DOCUMENT) == DOC_SHA, "Document bytes")
    return dict(files=parent["scripts"] | changes | {preset.live.SERVER:parent["server"],DOCUMENT:DOC_SHA},
                driver=digest(Path(__file__)), model=MODEL_SHA, manifest=digest(manifest))


def inspect(source, inputs, model):
    for name, h in inputs["files"].items():
        need(digest(source/name) == h, name)
    need(not (source/"build/desktop/bin/llama-server").exists(), "Ambiguous server")
    if model:
        need(digest(source/GGUF) == MODEL_SHA, "Model bytes")


def request(source, argv, switches):
    env = dict(PATH=os.environ["PATH"], LC_ALL="C.UTF-8", TMPDIR=os.environ["TMPDIR"],
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", LLMCPU_REPORT_COMMAND="1")
    call = sp.run([sys.executable,"-B",*argv], cwd=source, env=env | switches,
                  capture_output=True, timeout=480)
    need(call.returncode == 0, "CLI error "+call.stderr.decode(errors="replace")[-1200:])
    lines = call.stderr.decode().splitlines()
    row, = [json.loads(s.removeprefix("LLMCPU_RESULT ")) for s in lines if s.startswith("LLMCPU_RESULT ")]
    chat = row["chat"]
    t = chat["timings"]
    traces = row["evidence"]
    need(call.stdout == (chat["text"]+"\n").encode(), "Unexpected stdout")
    if switches:
        need(not any("VNNI" in s or "AVX-512" in s for s in traces), "Wide SIMD in fallback")
    return dict(argv=argv, status=[s for s in lines if s.startswith(("qwen3-4b Paired ","qwen3-4b Four-query "))],
                markers=[s for s in traces if s.startswith("llmcpu paired KV")],
                weights=row["weights"], batch=row["batch"], prompt=t["prompt_n"], cached=t.get("cache_n",0),
                predicted=t["predicted_n"], finish=chat["finish"], answer=chat["text"],
                stdout_sha256=sha256(call.stdout).hexdigest())


def audit(doc, inputs, avx2):
    need(doc["inputs"] == inputs and doc["switches"] == (preset.RESTRICT if avx2 else {}), "Inputs")
    a, b = doc["requests"]
    need([a["argv"],b["argv"]] == COMMANDS, "Commands")
    need(a["status"] == a["markers"] == [] and b["markers"] == ([] if avx2 else MARKERS), "Dispatch")
    need(b["status"] == [OFF if avx2 else ON], "Preset status")
    need(a["weights"] == "mapped" and a["cached"] == 0 and 2048 < a["prompt"] <= 4064, "Mapped context")
    need(1 < a["predicted"] <= 32 and a["answer"].strip() and a["finish"] in ("stop","length"), "Answer")
    need(a["stdout_sha256"] == sha256((a["answer"]+"\n").encode()).hexdigest(), "Output bytes")
    need(a == dict(b,argv=COMMANDS[0],status=[],markers=[]), "The chat result or batch settings changed")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight","run","audit"))
    cli.add_argument("--source", type=Path)
    cli.add_argument("--pins", type=Path, default=HERE/"after.sha256")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--avx2", action="store_true")
    args = cli.parse_args()
    inputs = identity(args.pins)
    if args.action == "audit":
        doc = json.loads(args.out.read_bytes())
    else:
        source = args.source.resolve()
        inspect(source, inputs, args.action == "run")
        if args.action == "preflight":
            print("PASS launcher", inputs["files"][preset.live.SERVER])
            return
        need(os.sched_getaffinity(0) == {0,2,4}, "Worker placement")
        rejected = args.out.with_suffix(".rejected.json")
        need(not any(p.exists() or p.is_symlink() for p in (args.out,rejected)), "Fresh output required")
        doc = dict(inputs=inputs, switches=preset.RESTRICT if args.avx2 else {}, requests=[])
        try:
            for argv in COMMANDS:
                doc["requests"].append(request(source,argv,doc["switches"]))
            audit(doc, inputs, args.avx2)
            inspect(source, inputs, False)
        except Exception:
            with rejected.open("x") as f:
                json.dump(doc, f, indent=2)
            raise
        with args.out.open("x") as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write("\n")
    audit(doc, inputs, args.avx2)
    for row in doc["requests"]:
        print(row["prompt"], row["predicted"], row["weights"], row["markers"], repr(row["answer"]))
    print("PASS", digest(args.out))


if __name__ == "__main__":
    main()
