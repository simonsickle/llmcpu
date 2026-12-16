"""Replay direct and one-proposal diagnostics against the earlier Qwen3 chats."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType

CHAT = Path("results/desktop/draft-model/two/paired/chat")
HERE = Path(__file__).resolve().parent
PRIOR = next(p/CHAT for p in HERE.parents if (p/CHAT/"SHA256SUMS").is_file())
SEAL = "85cfe41bb4962acf1d9e7d96bf3e4b8cab9277893712e86092237489b7226bad"


def checked(name, expected):
    raw = (PRIOR/name).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Modified chat reference " + name)
    return raw


SUMS = {path: h for h, path in (line.split("  ", 1) for line in
        checked("SHA256SUMS", SEAL).decode().splitlines())}


def helper(name):
    path = name + ".py"
    module = ModuleType("chat_" + name)
    module.__file__ = str(PRIOR/path)
    exec(compile(checked(path, SUMS[path]), module.__file__, "exec"), module.__dict__)
    return module


trace, quality = helper("trace"), helper("quality")
need, same = trace.need, trace.same


def reference(phase):
    need(phase in ("check", "avx2"), "Expected a score diagnostic")
    path = f"raw/follow260-{phase}.json.gz"
    doc = json.loads(gzip.decompress(checked(path, SUMS[path])))
    same(doc["phase"], phase, "Reference CPU path")
    return doc, SUMS[path]


def compare(doc):
    """Compare only the two settings shared with the previous study.

    Both replays use the previous verifier, including the position of every
    delivered ID and its corresponding score digest. Speculative scores for
    rejected branches are consumed but excluded from equality checks.
    """
    phase = doc["phase"]
    prior, checksum = reference(phase)
    for key in ("phase", "avx2", "timed", "width", "target", "draft", "questions_sha256",
                "steps", "cpus", "mask", "threads", "weights", "context", "ubatch"):
        same(doc["config"][key], prior["config"][key], "Different chat setting " + key)

    # Prior x4 establishes the committed scores. Prior eager supplies
    # the one-token verdicts. The verifier then treats both as read-only.
    expected = {}
    for old in prior["launches"][:2]:
        trace.verify_launch(prior["config"], old, old["arm"], expected)
    runs = [run for run in doc["launches"] if run["arm"] in ("direct", "one")]
    same([run["arm"] for run in runs], ["direct", "one"], "Expected both reference settings once")
    for run, old in zip(runs, prior["launches"][:2], strict=True):
        same([run["round"], run["place"]], [0, old["place"]], "Diagnostic order")
        trace.verify_launch(doc["config"], dict(run, arm=old["arm"]), old["arm"], expected)

    # Reproduce the original evidence digests, including the arithmetic
    # reset which the verifier checks against the warm-up separately.
    rows = runs[0]["rows"]
    answers = {r["name"]: [r[k] for k in ("prompt", "ids", "tokens", "text", "stop")] for r in rows}
    scores = {name: expected["warm" if name == "reset" else name]["scores"] for name in answers}
    decisions = dict(expected["draft"], reset=expected["draft"]["warm"])
    evidence = {k: trace.digest(trace.encode(v)) for k, v in
                (("answers", answers), ("scores", scores), ("decisions", decisions))}
    evidence["quality"] = quality.inspect(rows)
    recorded = json.loads(checked("captures.json", SUMS["captures.json"]))["captures"][phase]["evidence"]
    for key, value in evidence.items():
        same(value, recorded[key], "Previous chat report differs on " + key)

    n = sum(len(item["tokens"]) for item in rows)
    return dict(phase=phase, prior_sha256=checksum, outputs=n, fp32=n*trace.WIDTH,
                accepted=sum(map(sum, decisions.values())), offered=sum(map(len, decisions.values())),
                **evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Diagnostic JSON or JSON.gz")
    path = parser.parse_args().capture
    data = path.read_bytes()
    doc = json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)
    print(json.dumps(compare(doc), ensure_ascii=False, sort_keys=True, indent=2))
