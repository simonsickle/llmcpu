"""Verify the native Q4_0 proof or restore the original profiler inputs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path


HERE = Path(__file__).resolve().parent
SPLIT = next(root / "results/desktop/q40-split" for root in HERE.parents
             if (root / "results/desktop/q40-split/profile.cpp").is_file())
ROOT = SPLIT.parents[2]
BOUNDARY = SPLIT / "boundary"
NATIVE = HERE / "native"
PIN = "7777b46bf8c7096f80439424cb14f5b2a80548aa7055c274119168ec9b06da62"


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return sha256(raw).hexdigest()


def verify_inputs():
    raw = (HERE / "inputs.json").read_bytes()
    need(digest(raw) == PIN, "Changed native manifest")
    pins = json.loads(raw)
    for base, group in ((HERE, "receipts"), (SPLIT, "dependencies")):
        for name, expected in pins[group].items():
            need(digest((base/name).read_bytes()) == expected, "Changed source or receipt " + name)
    return pins


PINS = verify_inputs()
need(Path(os.getenv("Q40_BOUNDARY", BOUNDARY)).resolve() == BOUNDARY,
     "The archive uses the published boundary profiler")
import profile as driver

need(Path(driver.__file__).resolve() == HERE / "profile.py", "Wrong profiler module")
need(driver.gen.HERE == BOUNDARY, "Wrong parent generator")
LINK = driver.load(NATIVE / "link.json")


def patch():
    # The text copy omits the single space prefix on blank context lines.
    # Restore all four before reproducing the exact source used for the link.
    lines = (HERE / "candidate.diff").read_bytes().splitlines(keepends=True)
    need(lines.count(b"\n") == 4, "Unexpected blank patch lines")
    data = b"".join(b" \n" if line == b"\n" else line for line in lines)
    need(digest(data) == driver.PINS["candidate_sha256"], "Wrong patch")
    return data


def prepare(out):
    need(ROOT in out.resolve().parents, "Use a new directory inside the current repository")
    files = {name: (HERE/name).read_bytes()
             for name in ("profile.py", "panels.inc", "sources.json", "guard.sh", "guard.cpp")}
    files["test_profile.py"] = (NATIVE / "test_profile.py.txt").read_bytes()
    files["candidate.patch"] = patch()
    out.mkdir()
    for name, raw in files.items():
        with (out/name).open("xb") as target:
            target.write(raw)
    print("Original runner and patch restored in", out)


def sources(root, state):
    for name, info in driver.PINS["files"].items():
        need(digest((root / name).read_bytes()) == info[state], "Wrong " + state + " file " + name)
    print("Verified source hashes", state)


def counts(mask, protected):
    # Enumerate the actual shape sweeps in guard.cpp and tests/q40raw.inc.
    ordinary = [(32,20), (48,128), (128,17), (280,60), (280,32), (280,97)]
    pages = [(1,16), (32,17), (48,128), (128,31), (280,32), (280,60), (280,96), (280,97), (280,128)]
    scores = accepted = declines = 0
    for k, rows in (pages if protected else ordinary):
        for n in (11,12,13,14,15,16,27,28,29,30,31,32,44,45,46,47,60,61,62,63,64):
            if not mask and (n != 15 or (k, rows) not in ((1,16), (280,32))):
                continue
            if not protected and n % 16 < 12:
                continue
            groups = (n + 15) // 16
            fits = (groups == 1 or (groups == 2 and rows <= 96)) if k == 280 else (
                208 * k + groups * (576 * k + 64 * rows) <= 144 * 1024)
            if not fits or n % 16 < 12 or not (mask & (2 if k == 280 else 1)):
                declines += 1
                continue
            scores += rows * n * 4
            accepted += 4
            declines += 4  # −128 at the very end, once per rounding direction.
    return scores, accepted, declines


def verify_direct(mask, log):
    lines = log.splitlines()
    markers = set()
    if mask & 1:
        markers.add(driver.MARKERS["small"])
    if mask & 2:
        markers.update((driver.MARKERS["pad1"], driver.MARKERS["pad2"]))
    actual = [x for x in lines if x.startswith("llmcpu Q4_0 padded")]
    need(sorted(markers) == sorted(actual), "Incorrect direct dispatch")
    need("Q4_0 large prompts match the linked matrix at all four rounding modes." in lines,
         "Missing full-panel control")
    scores = counts(mask, False)[0]
    msg = f"Q4_0 padded mode {mask} matched {scores} direct scores plus padded SGEMM controls."
    need(lines[-1] == (msg if mask else "Q4_0 padded prompt disabled."), "Direct score count")
    return scores


def verify_guard(log):
    # Four normal runs, eight disabled controls, four malformed masks, two split-off controls.
    expected = []
    for mode in [0, 1, 2, 3] + [0]*12 + [1, 0]:
        scores, accepted, declines = counts(mode, True)
        expected.append(f"PASS protected Q4_0 mode={mode} scores={scores} accepted={accepted} declines={declines}")
    need(log.splitlines() == expected, "Protected-page counts or control order")
    return counts(3, True)


def verify():
    patch()
    need(driver.PINS["base"] == PINS["base"], "Different source revision")
    need((NATIVE / "tree").read_text().strip() == PINS["source_tree"], "Different source tree")
    need(driver.code() == LINK["source"] and set(LINK["archives"]) == set(driver.LIBS),
         "Profiler and measured link differ")
    probe = (NATIVE / "probes.sha256").read_text().splitlines()
    need(probe[-1].split()[0] == LINK["binary"], "Wrong linked profiler")
    direct = [verify_direct(i, (NATIVE/f"direct{i}.log").read_text()) for i in range(4)]
    guard = verify_guard((NATIVE/"guard.log").read_text())
    need(direct[1] + direct[2] == direct[3], "Direct coverage")
    print(f"Combined mode verified {direct[3]:,} direct scores and {guard[0]:,} guarded scores "
          f"with {guard[1]} accepted and {guard[2]} declined guarded calls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", type=Path, help="Restore original runner and patch under a new directory")
    mode.add_argument("--before", type=Path, help="Confirm the five files before applying the patch")
    mode.add_argument("--after", type=Path, help="Confirm all five patched files")
    args = parser.parse_args()
    verify()
    if args.prepare:
        prepare(args.prepare)
    if args.before or args.after:
        sources(args.before or args.after, "before" if args.before else "after")
