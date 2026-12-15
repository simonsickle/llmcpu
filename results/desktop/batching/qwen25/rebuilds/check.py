"""Compare complete vocabulary rows between Linux builds with the same Qwen2.5 layout."""
import json
from pathlib import Path
import sys
from hashlib import sha256

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tests/slot_audit.py").is_file())
RAW = ROOT / "results/desktop/batching/qwen25/raw"
sys.path.insert(0, str(ROOT / "tests"))
import slot_audit

NORMAL = "7eba758430deadcd2a5aba9464a47f0d8114907ef17061b58d3739f6258e13c8"
AVX2 = "5dcc3e6d1349f06cc757533a2cc553cc4b2721a7b6bc80951202ceb18957d65a"
CASES = {
    "cpu": ("more45-q25", NORMAL),
    "avx2-only": ("more45-q25", AVX2),
    "avx2-boundary": ("batch46-q25-boundary", AVX2),
    "cpu-pressure": ("batch46-q25-pressure", NORMAL),
    "cpu-mapped": ("more45-q25-mapped", NORMAL),
    "avx2-mapped": ("more45-q25-mapped", AVX2),
}


def rows(run):
    return {r["case"]: (r["input_sha256"], r["output_sha256"], r["scores_sha256"]) for r in run["rows"]}


def compare(doc, original, binary):
    require = slot_audit.require
    for data in (doc, original):
        require(slot_audit.audit(data)[0] == 4, "Slots")
        require(data["model"] == "qwen2.5-1.5b" and data["slot_ctx"] in (256, 512) and
                data["logit_audit"] is True and data["steps_base"] == 6 and len(data["rounds"]) == 1 and
                data["cpus"] == [0, 2, 4], "Wrong replay")
    for k in ("weights", "gguf_sha256", "scenario", "slot_ctx", "mask"):
        require(doc[k] == original[k], "Changed " + k)
    require(doc["server_sha256"] == binary and doc["forced_avx2"] is (binary == AVX2), "Build")
    reference = original["rounds"][0]["solo"]
    group = doc["rounds"][0]
    require(list(group) == ["solo", "exact"], "Expected solo and ordered generation")
    for arm, run in group.items():
        if binary == NORMAL:
            require(any("Q4_K" in s and "AVX-512 VNNI" in s for s in run["kernels"]), "Missing dispatch")
        require(run["probe_sha256"] == reference["probe_sha256"] and rows(run) == rows(reference),
                f"Different token or FP32 vector for {arm}")
    return group["exact"]["calls"]


def check():
    expected = json.loads((HERE / "sha256.json").read_text())
    slot_audit.require(set(expected) == CASES.keys() and
                       set(p.stem for p in HERE.glob("*.json")) == set(CASES) | {"sha256"}, "Record set")
    for name, (base, binary) in CASES.items():
        raw = (HERE / f"{name}.json").read_bytes()
        slot_audit.require(sha256(raw).hexdigest() == expected[name], "Changed report " + name)
        calls = compare(json.loads(raw), json.loads((RAW / f"{base}.json").read_bytes()), binary)
        print(name, "76 positions, 11,547,136 scores matched,", calls, "ordered calls")


if __name__ == "__main__":
    check()
