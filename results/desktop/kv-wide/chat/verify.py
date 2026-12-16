"""Check the actual CLI responses and optionally write the shorter question driver."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import chat

HERE = Path(__file__).resolve().parent
BASE = "47f806ae6f241e1b328d8956009a41ba0273f735cde974e42a77e75b967c2596"
BINARY = "c8f7ab2832b6aa182d106ee19d8185ff9b6e853ecd97fe4c61dd479e3add9c1d"
SHORT = ("In the example at the start, what are the first three input fields? "
         "Return just a comma-separated list of the three names.")
POOL = dict(threads=3, mask="0x15", strict=False, min_tokens=2, expert_rows=0, expert_strip=0, matrix_rows=0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def changed(text, old, new):
    require(text.count(old) == 1, "Unexpected driver source")
    return text.replace(old, new)


def natural():
    text = changed((HERE / "chat.py").read_text(), chat.PROMPT, SHORT)
    text = changed(text, '"--steps","96"', '"--steps","32"')
    return changed(text, '<=96', '<=32').encode()


def check(record, layout, short):
    require(layout in ("mapped", "repack") and record["layout"] == layout, "Layout")
    args = chat.CMD + [layout]
    driver = (HERE / "chat.py").read_bytes()
    if short:
        args[2] = SHORT
        args[args.index("--steps") + 1] = "32"
        driver = natural()
    require(record["argv"] == args, "Command")
    require(record["model_sha256"] == chat.MODEL_HASH and record["document_sha256"] == chat.DOC_HASH,
            "Changed inputs")
    require(record["driver_sha256"] == sha256(driver).hexdigest() and record["binary_sha256"] == BINARY,
            "Changed program")
    a, b = record["requests"]
    for arm, entry in enumerate((a, b)):
        require(entry["wide"] is bool(arm) and type(entry["markers"]) is int and entry["markers"] == arm,
                "Dispatch")
        require(entry["weights"] == layout and entry["batch"] == POOL, "Pool or weights")
        expected = (3268, 0, 19, "stop") if short else (3265, 0, 96, "length")
        require(tuple(entry[k] for k in ("prompt", "cached", "predicted", "finish")) == expected,
                "Unexpected token or stop counts")
        require(entry["text"] and entry["stdout_sha256"] == sha256((entry["text"] + "\n").encode()).hexdigest(),
                "stdout bytes")
    require(a == dict(b, wide=False, markers=0), "Paired answers differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, help="Local Git repository with the original source revision")
    parser.add_argument("--write-natural", type=Path, help="Create the exact second driver in a new file")
    args = parser.parse_args()
    sources = None
    for short, tag in enumerate(("kvchat70", "kvnatural72")):
        for layout in ("mapped", "repack"):
            path = HERE / "raw" / (tag + "-" + layout + ".json")
            report = json.loads(path.read_bytes())
            check(report, layout, short)
            if sources is None:
                sources = report["sources"]
            require(report["sources"] == sources, "Helper source changed between commands")
            print("Verified", path.name)
    require(len(sources) == 9 and chat.APP in sources, "Unexpected helper set")
    if args.history:
        for name, expected in {**sources, chat.DOCUMENT: chat.DOC_HASH}.items():
            data = subprocess.check_output(["git", "-C", str(args.history), "show", BASE + ":" + name])
            require(sha256(data).hexdigest() == expected, name)
        print("Verified launcher, helpers and document at", BASE)
    for name, active in (("ungrouped", 0), ("enabled", 12), ("restricted", 0)):
        text = (HERE / "raw" / (name + ".log")).read_text()
        messages = [s for s in text.splitlines() if s.startswith("Paired KV ")]
        require(messages == [f"Paired KV matched all 33 chunks, {active} used AVX-512."], name)
    if args.write_natural:
        with args.write_natural.open("xb") as f:
            f.write(natural())


if __name__ == "__main__":
    main()
