"""Validate the x8 arithmetic and graph evidence without running native code."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
MANIFEST = "c2459061e44bce34ef891538362d80d8a4c709eea475c66bd73d9ffba46217cf"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def manifest(base=None, candidate=None):
    raw = (HERE / "build.json").read_bytes()
    require(sha256(raw).hexdigest() == MANIFEST, "Build manifest changed")
    meta = json.loads(raw)
    for folder, key in ((HERE, "artifacts"), (base, "original"), (candidate, "candidate")):
        if folder is not None:
            for name, digest in meta[key].items():
                require(sha256((folder / name).read_bytes()).hexdigest() == digest, f"Changed {key} {name}")
    patch = (HERE / "candidate.patch").read_bytes().replace(b"\n\n", b"\n \n")
    require(sha256(patch).hexdigest() == meta["raw_patch_sha256"], "Git patch mismatch")
    require(set(re.findall(r"^\+\+\+ b/(\S+)$", patch.decode(), re.M)) == set(meta["candidate"]),
            "Unexpected changed paths")
    return meta


def verify(lines):
    oracle = 4 * (sum(range(1, 17)) * (6 * 24 + 136) + (1 + 2 + 3 + 4 + 15 + 16) * 960)
    require(lines[:2] == ["llmcpu MXFP4 x8 mapped fallback",
                           f"PASS mapped reference rows={oracle} widths=1..16 E8M0=256"],
            "Missing guarded activation fallback or direct dot comparison")
    launches = []
    for line in lines[2:]:
        if line == "repack: repack tensor  with mxfp4_8x8":
            launches.append([])
        else:
            require(launches and line.startswith(("llmcpu ", "PASS ")), "Unexpected graph output")
            launches[-1].append(line)
    require(len(launches) == 4, "Expected one active and three disabled launches")
    one = [(n, s) for s in (1, 4) for n in (1, 5)]
    many = [(n, s) for s in (1, 4) for n in (1, 2, 3, 4, 5, 16, 17, 33)]
    shapes = {f"llmcpu MXFP4 x8 mapped AVX-512 VNNI {phase} slots={s}"
              for phase in ("decode", "prefill") for s in (1, 4)}
    packed = {"llmcpu MXFP4 GEMV AVX-512 VNNI", "llmcpu MXFP4 routed AVX-512 VNNI"}
    for i, run in enumerate(launches):
        schedule = one + (many if i == 0 else one)
        rows = sum(n for n, _ in schedule) * 4 * 2880
        skipped = sum(t % 7 == 1 for n, _ in schedule if n > 16 for t in range(n))
        markers = [s for s in run[:-1] if s.startswith("llmcpu MXFP4 x8 mapped ")]
        if i == 0:
            require(set(markers) == shapes and len(markers) == 4, "Missing or unexpected candidate path")
            events = [s for s in run if s.startswith("llmcpu MXFP4 x8 graph")]
            require(events == [f"llmcpu MXFP4 x8 graph tokens={n} slots={s}" for n, s in schedule],
                    "Wrong GGML graph sequence")
        else:
            require(markers == ([] if i == 1 else ["llmcpu MXFP4 x8 mapped declined"]),
                    "Incorrect negative control")
            require(not any(s.startswith("llmcpu MXFP4 x8 graph") for s in run), "Active disabled graph")
        require(set(run) & packed == (packed if i == 1 else set()), "Ordinary packed arithmetic")
        require(("llmcpu MXFP4 stock" in run) == (i == 3), "Stock control")
        expected = f"PASS active={int(i == 0)} graphs={len(schedule)} FP32={rows} "
        require(sum(s.startswith("PASS ") for s in run) == 1 and run[-1].startswith(expected),
                "Missing graph pass or unexpected element count")
        diff = re.fullmatch(r"mapped_vs_packed=(\d+) inactive=(\d+)", run[-1][len(expected):])
        require(diff and 0 < int(diff[1]) <= rows and int(diff[2]) == skipped, "Insensitive control or slot count")
    return [run[-1] for run in launches]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--log", type=Path, default=HERE / "graph.log")
    args = parser.parse_args()
    manifest(args.base, args.candidate)
    for row in verify(args.log.read_text().splitlines()):
        print(row)
