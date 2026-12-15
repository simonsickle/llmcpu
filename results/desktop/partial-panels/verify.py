"""Offline verification of the 28–31 token CPU panel study. Standard library only."""
import argparse
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
SOURCE_SHA256 = "70742e4486935276982ee00222012b7f3113e33b9f75e1f4443c059bb4ff2066"
Q8_TRACE = "llmcpu Q8_0 partial prompt AVX-512 VNNI"
Q4_TRACE = "llmcpu Q4_0 padded prompt AVX-512 VNNI"
SPLIT = ("llmcpu Q4_0 padded x1 AVX-512 VNNI", "llmcpu Q4_0 padded x2 AVX-512 VNNI")
Q8_OFF = ("prior", "disabled", "malformed", "stock", "novnni", "narrow", "avx2", "nopairs",
          "nogroups", "nooffsets", "nosgemm", "notile", "ordered", "regroup", "transpose4", "transpose8")
Q8_MISS = "PASS q8_tail=0 matrix=0 attempts=1 accepted=0 exact=0 declines=1"
Q8_HIT = "PASS q8_tail=1 matrix=36 attempts=1128 accepted=258 exact=353932 declines=519"


def require(condition, why):
    if not condition:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def read_checksums(data):
    result = {}
    for line in data.decode().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([a-zA-Z0-9_./-]+)", line)
        require(match and match[2] not in result, "Malformed or duplicate checksum")
        result[match[2]] = match[1]
    return result


def patches(data):
    """Parse these ordinary same-path text diffs, with or without Git index lines."""
    prefix, *parts = re.split(rb"(?m)^diff --git ", data)
    require(not prefix and parts, "Missing patch header")
    files = {}
    for part in parts:
        head, *body = re.split(rb"(?m)^@@ ", part)
        lines = head.decode().splitlines()
        require(body and len(lines) in (3, 4), "Unexpected file header")
        name = lines[0].split(" ", 1)[0][2:]
        require(name not in files and lines[0] == f"a/{name} b/{name}" and
                lines[-2:] == ["--- a/" + name, "+++ b/" + name], "Wrong patch path")
        hunks = []
        for block in body:
            header, content = block.split(b"\n", 1)
            match = re.fullmatch(rb"-(\d+),(\d+) \+(\d+),(\d+) @@.*", header)
            require(match, "Malformed hunk in " + name)
            start, old_n, target, new_n = map(int, match.groups())
            rows = content.splitlines(keepends=True)
            require(all(row[:1] in (b" ", b"-", b"+") for row in rows), "Bad context in " + name)
            old = [r[1:] for r in rows if r[:1] != b"+"]
            new = [r[1:] for r in rows if r[:1] != b"-"]
            require(start and target and len(old) == old_n and len(new) == new_n, "Hunk size in " + name)
            hunks.append((start - 1, target - 1, old, new))
        files[name] = hunks
    return files


def replay(data, hunks, reverse=False):
    lines, result, pos = data.splitlines(keepends=True), [], 0
    for start, target, old, new in hunks:
        if reverse:
            start, target, old, new = target, start, new, old
        require(pos <= start and lines[start:start+len(old)] == old, "Patch context mismatch")
        result.extend(lines[pos:start])
        require(len(result) == target, "Patch offset mismatch")
        result.extend(new)
        pos = start + len(old)
    return b"".join(result + lines[pos:])


def unpack(name, data, spec):
    require(len(data) == spec["bytes"] and digest(data) == spec["sha256"], "File changed " + name)
    if "expanded" in spec:
        require(data[:8] == bytes.fromhex("1f8b080000000000"), "Expected unnamed, untimed gzip")
        data = unpack(name, decompress(data), spec["expanded"])
    return data


def archive():
    source = (HERE / "source.json").read_bytes()
    require(digest(source) == SOURCE_SHA256, "Source manifest changed")
    meta = json.loads(source)
    files = {name: unpack(name, (HERE / name).read_bytes(), spec) for name, spec in meta["artifacts"].items()}
    receipts = "native/receipts/"
    for file, field in (("base.txt", "parent"), ("tree.txt", "tree")):
        require(files[receipts+file].decode().strip() == meta[field], "Wrong revision")
    for label in ("binaries", "probes"):
        registry = read_checksums(files[receipts+label+".sha256"])
        require(registry == meta[label], "Wrong executable hashes")
        for path in registry:
            require((path + ": OK").encode() in files[receipts+"guard-session.txt"].splitlines(),
                    "Missing executable check " + path)
    require(read_checksums(files["native/logs/q8-guard.sha256"]) ==
            {"build/paired59-guard/q8/guard": meta["probes"]["build/paired59-guard/q8/guard"]},
            "Wrong Q8 guard executable")
    for key, state in (("base", "before"), ("candidate", "after")):
        hashes = read_checksums(files["native/"+key+".sha256"])
        require(hashes == {p: f[state] for p, f in meta["files"].items()}, "Source hash mismatch")
    for path, kind in (("release.patch.gz", "staged"), (receipts+"author.patch.gz", "author")):
        patch = files[path]
        require(digest(patch) == meta[kind+"_patch_sha256"], "Wrong expanded patch")
        require(set(patches(patch)) == set(meta["files"]), "Unexpected patch scope")
    return meta, files


def check_source(root, after, meta, files):
    given, other = ("after", "before") if after else ("before", "after")
    for key in ("release.patch.gz", "native/receipts/author.patch.gz"):
        for name, hunks in patches(files[key]).items():
            data = (root / name).read_bytes()
            require(digest(data) == meta["files"][name][given], "Wrong " + given + " file " + name)
            result = replay(data, hunks, reverse=after)
            require(digest(result) == meta["files"][name][other], "Replay mismatch " + name)


def check_q4(modes, guard):
    for mode, count in enumerate((0, 232920, 84248, 317168)):
        lines = modes[mode].splitlines()
        require("Q4_0 large prompts match the linked matrix at all four rounding modes." in lines,
                "Q4 rounding control missing")
        expected = (f"Q4_0 padded mode {mode} matched {count} direct scores plus padded SGEMM controls."
                    if mode else "Q4_0 padded prompt disabled.")
        require(lines[-1:] == [expected], f"Wrong Q4 mode {mode} result")
        for marker, bit in ((Q4_TRACE, 1), (SPLIT[0], 2), (SPLIT[1], 2)):
            require(lines.count(marker) == int(bool(mode & bit)), f"Wrong Q4 mode {mode} dispatch")
    # Four individual settings, nine incompatible options, four malformed
    # values, then modes 3 and 2 with large projections disabled.
    expected_modes = [0, 1, 2, 3] + [0]*13 + [1, 0]
    totals = [(0, 0, 2), (267144, 192, 333), (177944, 128, 285), (445088, 320, 429)]
    expected = []
    for mode in expected_modes:
        scores, accepted, declines = totals[mode]
        expected.append(f"PASS protected Q4_0 mode={mode} scores={scores} accepted={accepted} declines={declines}")
    require(guard.splitlines() == expected, "Q4 protected-buffer result mismatch")


def check_q8(cases, guard):
    require(set(cases) == set(Q8_OFF) | {"candidate"}, "Missing or extra Q8 process")
    for key in Q8_OFF:
        require(cases[key].splitlines() == [Q8_MISS], "Q8 control did not decline " + key)
    success = cases["candidate"].splitlines()
    require(success.count(Q8_TRACE) == 1 and success[-1:] == [Q8_HIT], "Q8 dispatch or score count")
    summary = guard.splitlines()
    require(len(summary) == 18 and summary[:-1] == [Q8_MISS]*16 + [Q8_HIT] and
            summary[-1].endswith("/guard: OK"), "Q8 process summary mismatch")


def check_kquants(q8, legacy):
    require(q8.splitlines().count(Q8_TRACE) == 1 and q8.endswith(
            "Q4_K, Q5_K, Q6_K, Q5_0 and Q8_0 match upstream bit for bit, including signed extremes and output guards.\n"),
            "Q8 kernel checks missing or incomplete")
    require(Q4_TRACE not in q8 and all(marker not in q8 for marker in SPLIT), "Unexpected Q4 tail")
    require("AVX-512" not in legacy and "VNNI encoding" not in legacy and
            legacy.endswith("Skipped VNNI kernels. AVX2 dispatch checks passed.\n"), "Legacy dispatch mismatch")


def check_logs(files, run=None):
    if run:
        def log(name):
            return (run / (name+".log")).read_text()
        cases = {p.stem: p.read_text() for p in (run / "q8/checks").glob("*.log")}
    else:
        def log(name):
            suffix = ".txt.gz" if name in ("kq8", "legacy") else ".txt"
            return files["native/logs/"+name+suffix].decode()
        cases = {}
        for key, item in json.loads(files["native/logs/q8-cases.json"]).items():
            require(digest(item["text"].encode()) == item["sha256"], "Wrong Q8 case hash " + key)
            cases[key] = item["text"]
    check_q4([log("kq4-"+str(mode)) for mode in range(4)], log("q4-guard"))
    check_q8(cases, log("q8-guard"))
    check_kquants(log("kq8"), log("legacy"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--before", type=Path, help="Replay both patches on the eight original files")
    p.add_argument("--after", type=Path, help="Reverse both patches on the eight patched files")
    p.add_argument("--run", type=Path, help="Also check a fresh native replay directory")
    args = p.parse_args()
    meta, files = archive()
    check_logs(files)
    print(f"Verified {len(files)} artifacts, 4 Q4 modes, 19 Q4 guard runs, 17 Q8 guard runs and AVX2 fallback.")
    for path, reverse in ((args.before, False), (args.after, True)):
        if path:
            check_source(path, reverse, meta, files)
            print("Verified both patches in reverse." if reverse else "Verified both patches forward.")
    if args.run:
        check_logs(files, args.run)
        print("Fresh native results match expected dispatch, parity and guard counts.")


if __name__ == "__main__":
    main()
