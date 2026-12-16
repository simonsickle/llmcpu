"""Model-free checks of two pinned independent-prompt schedulers (Python 3.11+)."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, pairwise, permutations, product
from pathlib import Path
import ast
import gzip
import json
import random
import re
import sys
from types import ModuleType

BEFORE = "617f464dda255f98babe41840a6849f3765a72fe312856a132c4da89a3d1b8c6"
AFTER = "486ad30f3747ccf0a1766cd6ecd871d047f46e17b3bfb238a7998a8aebec2981"
FIXTURE = "803a4fc5388771c0d6e7e8fda7d4841c35b1ccad9c1a1221091c2d08df0d945c"
RAW = Path("prefix-blocks/window/scores/raw/window52-proof_qwen3-0.6b.json.gz")
LOCAL = "80afc43765a4f777fb9489c6d0398cb26928763b9a5db77757da891b730579a5"
PINS = {
    "rebuild83/source/preimages.json.gz": "d79d15ad666edd796e1cf9cab3a6549ed302bbc13faa04fba278ff9d7ed72008",
    "rebuild83/source/release.patch.gz": "a547b9ea0e02a09463c588a54efb01e7bba491c42ab94ce9c32c86d49792ad94",
    "rebuild89/source/release.patch.gz": "4d1f745c3762b6678f454766266dc9ed9e281110c6d8010dd1bc05f7dd223a22",
    "rebuild89/source/overlay.patch.gz": "fbad81115646244389ae18f48fcb334425eedcab41cd6be2a02635f2e8038578",
}
BATCH, HELPER = "scripts/batch_prompts.py", "scripts/local.py"


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def archives(explicit):
    if explicit is not None:
        return explicit
    here = Path(__file__).resolve().parent
    for root in (here.parent, *(p / "results/desktop/batching" for p in here.parents)):
        if (root / "rebuild83/source/preimages.json.gz").is_file():
            return root
    raise ValueError("Pass --batching with the public results/desktop/batching directory")


def unpack(path, pin):
    raw = gzip.decompress(path.read_bytes())
    require(sha256(raw).hexdigest() == pin, f"Unexpected archived bytes in {path}")
    return raw


def patched(original, patch, name):
    """Apply only this pre-existing file, with exact offsets and context."""
    marker = f"a/{name} b/{name}\n".encode()
    parts = [s for s in re.split(rb"(?m)^diff --git ", patch) if s.startswith(marker)]
    require(len(parts) == 1, "Expected one entry for " + name)
    meta, *hunks = re.split(rb"(?m)^@@ ", parts[0])
    require(hunks and meta.endswith(f"--- a/{name}\n+++ b/{name}\n".encode()), "Unexpected path")
    src = original.splitlines(keepends=True)
    pos = 0
    out = []
    for hunk in hunks:
        header, *lines = hunk.splitlines(keepends=True)
        m = re.fullmatch(rb"-(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@.*\n", header)
        require(m and all(line[:1] in (b" ", b"-", b"+") for line in lines), "Malformed hunk")
        a, n, b, k = (int(x or 1) for x in m.groups())
        start = a-1
        old = [line[1:] for line in lines if line[:1] != b"+"]
        new = [line[1:] for line in lines if line[:1] != b"-"]
        require(pos <= start <= len(src) and len(out)+start-pos == b-1, "Shifted patch")
        require(len(old) == n and len(new) == k and src[start:start+n] == old, "Changed preimage")
        out.extend(src[pos:start])
        out.extend(new)
        pos = start+n
    return b"".join(out + src[pos:])


def reconstruct(root):
    files = {n: unpack(root / n, pin) for n, pin in PINS.items()}
    pre = json.loads(files["rebuild83/source/preimages.json.gz"])
    def release(build):
        patch = files[f"rebuild{build}/source/release.patch.gz"]
        return {n: patched(pre[n].encode("utf-8"), patch, n) for n in (BATCH, HELPER)}
    before, after = release(83), release(89)
    require(before[HELPER] == after[HELPER], "Helper changed between releases")
    via_overlay = patched(before[BATCH], files["rebuild89/source/overlay.patch.gz"], BATCH)
    require(via_overlay == after[BATCH], "Overlay and release disagree")
    return before, after


def load(files, tag, pin, export):
    # An optional export must be byte-identical to the archived reconstruction.
    if export is not None:
        require(all((export / name).read_bytes() == data for name, data in files.items()),
                f"Changed source export in {export}")
    script, source = f"{tag}/{BATCH}", files[BATCH]
    require(sha256(source).hexdigest() == pin, "Unexpected launcher bytes in " + tag)
    require(sha256(files[HELPER]).hexdigest() == LOCAL, "Unexpected helper bytes")
    names = {"PREFIX_BLOCK": 256, "PREFIX_TILE": 16}
    tree = ast.parse(files[HELPER])
    configured = {t.id: ast.literal_eval(item.value) for item in tree.body
                  if isinstance(item, ast.Assign) for t in item.targets
                  if isinstance(t, ast.Name) and t.id in names}
    require(configured == names, "Wrong prefix widths")
    stub = ModuleType("local")
    vars(stub).update(names)
    sys.modules["local"] = stub
    bp = sys.modules[tag] = ModuleType(tag)
    bp.__file__ = str(script)
    exec(compile(source, str(script), "exec"), vars(bp))
    del sys.modules["local"]
    return bp


@lru_cache(maxsize=192)
def edges(row):
    """Legal prefix edges for one prompt, independent of its neighbor."""
    # A complete block always leaves one or more actual prompt tokens.
    complete = frozenset((0, row[:end]) for end in range(256, len(row), 256))
    k = 256 * len(complete)
    # The terminal branch carries a reserve class. It can never match
    # another full-block edge, or a branch in the opposite attention class.
    reserve = 16 if len(row) - k < 64 else 64
    extra = frozenset((reserve, row[:end]) for end in range(k+16, len(row)-reserve+1, 16))
    return complete, extra


def matrices(rows):
    pairs = list(map(edges, rows))
    full = tuple(tuple(256 * len(x & y) for y, _ in pairs) for x, _ in pairs)
    tile = tuple(tuple(full[i][j] + 16 * len(x & y) for j, (_, y) in enumerate(pairs))
                 for i, (_, x) in enumerate(pairs))
    # A contiguous traversal earns one hit for each repeated prefix edge.
    total = 0
    bounds = []
    for family in range(2):
        counts = Counter(edge for p in pairs for edge in p[family])
        total += (256 if family == 0 else 16) * sum(n-1 for n in counts.values())
        bounds.append(total)
    return (full, bounds[0]), (tile, bounds[1])


def hits(m, path):
    return sum(m[i][j] for i, j in pairwise(path))


def prior(path):
    return frozenset(path[:path.index(1)])


def work(rows, m, path):
    part = path[:path.index(1)+1]
    return sum(len(rows[i]) for i in part) - hits(m, part)


def objective(m, path):
    # Finishing one row releases it only if all earlier outputs are ready.
    ranks = [0] * len(path)
    for rank, i in enumerate(path, 1):
        ranks[i] = rank
    return -hits(m, path), tuple(accumulate(ranks, max)), path


@lru_cache(maxsize=4096)
def exhaustive(m):
    """Direct search with no greedy step, bound formula or scheduler calls."""
    n = len(m)
    require(2 <= n <= 8, "Permutation budget")
    fixed = [(0, *mid, n-1) for mid in permutations(range(1, n-1))]
    score = max(hits(m, p) for p in fixed)
    optimal = tuple(p for p in fixed if hits(m, p) == score)
    allowed = frozenset.intersection(*(prior(p) for p in optimal))
    best = None
    unrestricted = -1
    for rest in permutations(range(1, n)):
        path = (0, *rest)
        unrestricted = max(unrestricted, hits(m, path))
        if prior(path) <= allowed:
            cost = objective(m, path)
            if best is None or cost < best:
                best = cost
    return score, optimal, unrestricted, allowed, best


def check_policy(before, after, rows, table, partial, brute, stats):
    m, u = table
    old_credit = before.partial_reusable if partial else before.reusable
    new_credit = after.partial_reusable if partial else after.reusable
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            require(old_credit(a, b) == new_credit(a, b) == m[i][j], "Bad overlap")
    fixed = tuple(before.prefix_order(rows, old_credit))
    require(fixed == tuple(after.prefix_order(rows, new_credit)), "Changed full window")
    tail = tuple(after.prefix_tail_order(rows, new_credit))
    if not partial:
        require(tail == tuple(after.prefix_tail_order(rows)) ==
                tuple(before.prefix_tail_order(rows)), "Changed complete-block tail")
    n = len(rows)
    require(fixed[0] == tail[0] == 0 and fixed[-1] == n-1, "Bad endpoint")
    require(sorted(tail) == sorted(fixed) == list(range(n)), "Missing or duplicate work")
    s, h = m[0][-1], m[0][1]
    mandatory = frozenset([0] + [i for i in range(2, n-1) if m[0][i] > max(h, s)])
    # Only the shared groups containing both endpoints and excluding at least
    # one row have to split under the fixed rule. Under protection the second
    # row must be the excluded one. Weights are already in prompt tokens.
    fixed_bound = u - (s - min(m[0][1:]))
    tail_bound = u - max(0, s-h)
    require(hits(m, fixed) == fixed_bound, "Suboptimal fixed endpoints")
    require(hits(m, tail) == tail_bound >= fixed_bound, "Suboptimal protected tail")
    require(prior(tail) == mandatory <= prior(fixed), "Changed mandatory predecessors")
    require(work(rows, m, tail) <= work(rows, m, fixed), "More prefill through reply two")
    if brute:
        f, opt, free, allowed, best = exhaustive(m)
        require((f, free, -best[0]) == (fixed_bound, u, tail_bound) and mandatory <= allowed,
                "Independent optimum disagrees with edge bound")
        require(fixed in opt, "Not a fixed-endpoint optimum")
        require(objective(m, tail) == best, f"Delivery tie break {tail}, expected {best[-1]}")
        require(all(prior(tail) <= prior(p) and work(rows, m, tail) <= work(rows, m, p)
                    for p in opt), "Worse than some optimal fixed-endpoint plan through reply two")
    label = "partial" if partial else "whole"
    stats[label + "_strict_gain_over_fixed"] += tail_bound > fixed_bound
    stats[label + "_earlier_second_by_rank"] += tail.index(1) < fixed.index(1)
    return (fixed, tail, fixed_bound, tail_bound)


def case(before, after, rows, stats, brute=True):
    require(2 <= len(rows) <= 64 and all(1 <= len(row) <= 2045 for row in rows),
            "Input outside measured limits")
    tables = matrices(rows)
    try:
        first, second = (check_policy(before, after, rows, table, mode, brute, stats)
                         for mode, table in enumerate(tables))
        fw, tw, wf, wt = first
        fp, tp, pf, pt = second
        require(pt >= wt and pf >= wf, "Reduced partial credit relative to whole")
        # The protected partial penalty can grow only by the extra credit
        # of the first and last row. They already contribute at least that.
        require(tables[1][1]-tables[0][1] >= tables[1][0][0][-1]-tables[0][0][0][-1],
                "Insufficient common terminal edges")
        stats["permutation_cases" if brute else "wide_cases"] += 1
        stats["old_partial_fixed_below_whole_tail"] += pf < wt
        stats["partial_adds_predecessor_vs_whole"] += bool(prior(tp) - prior(tw))
        return dict(whole_fixed=wf, whole_tail=wt, partial_fixed=pf, partial_tail=pt,
                    whole_order=tw, old_partial_order=fp, partial_order=tp)
    except AssertionError as e:
        raise AssertionError(f"{e}. Lengths {list(map(len,rows))}, matrices {tables}") from e


def crafted():
    # A 48-token pair can save 32 tokens on its own branch, even though
    # the full-block protected policy need not prioritize that pair.
    a, b, c = ((i,) * 48 for i in (1, 2, 3))
    yield a, b, a, c
    yield a, b, a
    yield a, b, c, a, b, c, a, b
    # Whole blocks and final tiles are logically separate branches.
    k = (11,) * 256
    yield tuple(k + (8,) * n for n in (63, 64, 80, 32, 255, 256, 257))
    yield tuple(k * m + (4,) * n for m, n in
                ((7, 253), (1, 16), (7, 240), (7, 252), (3, 64), (3, 80), (7, 253)))
    yield tuple((0,) * n for n in (1, 15, 16, 31, 32, 47, 48, 63))
    yield tuple((0,) * n for n in (64, 65, 79, 80, 95, 96, 112))
    yield tuple((0,) * n for n in (255, 256, 257, 511, 512, 513))


def layouts():
    # All assignments, including repetitions, prefixes and attention changes.
    k = (11,) * 256
    small = ((1,)*31, (1,)*48, (1,)*32+(2,)*31, (1,)*64, (1,)*80,
             (1,)*95+(2,), k, k+(3,)*32, k+(3,)*63, k+(4,)*64)
    yield from product(small, repeat=4)
    nested = (k+(1,)*48, k+(1,)*32+(2,)*16, k+(3,)*48, k*2+(3,)*80, (2,)*513)
    yield from product(nested, repeat=5)


def random_rows(rng, n):
    limits = (1, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 79, 80, 81,
              95, 96, 127, 128, 129, 176, 192, 224, 239, 240, 241, 252, 253, 255, 256)
    base = rng.randrange(8)
    hot = rng.choice(limits)
    bank = []
    for _ in range(n):
        if bank and rng.randrange(7) == 0:
            bank.append(rng.choice(bank))
            continue
        blocks = base if rng.randrange(4) else rng.randrange(8)
        end = hot if rng.randrange(4) == 0 else rng.choice(limits)
        length = min(2045, 256*blocks + end)
        if bank and rng.randrange(4):
            source = rng.choice(bank)
            # Include exact boundary splits, token offsets, repeats and
            # terminal lengths just short or long enough to change reserve.
            cut = rng.choice((len(source), blocks*256, rng.randrange(1,129)*16 +
                              rng.choice((-1,0,0,1)), max(0, min(length,len(source))-rng.choice(limits))))
            start = source[:min(length,cut)]
        else:
            start = ()
        bank.append(start + (rng.randrange(1,5),)*(length-len(start)))
    rng.shuffle(bank)
    return tuple(bank)


def queue(bp, before, rows, width, partial):
    """Drive the real generator with fake prompt IDs, no tokenizer or model."""
    n = len(rows)
    emitted, reads, eof = [], [], 0
    calls = []
    credit = bp.partial_reusable if partial else bp.reusable

    def stream():
        nonlocal eof
        for i in range(n):
            base = i - i % width
            require(len(emitted) >= base, "Peeked into the following full window")
            if i > base:
                require(len(emitted) > base, "Read before first answer")
            reads.append(i)
            yield bp.Request(i+1, "same-id", str(i), 1)
        if n % width == 0:
            require(len(emitted) == n, "Looked past full window before delivery")
        eof += 1

    def complete(client, item, slot, tokens, prev, **kw):
        i = item.line-1
        require(slot == 0 and tokens == rows[i], "Bad queue assignment")
        require(prev == (rows[calls[-1]] if calls else []), "Lost preceding served prompt")
        require(kw.get("credit", bp.reusable) is credit, "Scored by the wrong policy")
        calls.append(i)
        return i

    orig = bp.prompt_ids, bp.complete_ids
    try:
        bp.prompt_ids = lambda client, item, ctx, raw: rows[item.line-1]
        bp.complete_ids = complete
        for i, value in enumerate(bp.prefix_queue(None, stream(), 2048, True, True, width,
                                                  partial_prefix=partial)):
            require(value == i, "Out-of-order or missing delivery")
            expected = i+1 if i % width == 0 else min(n, (i//width + 1)*width)
            require(len(reads) == expected, "Read on wrong side of boundary")
            emitted.append(value)
    finally:
        bp.prompt_ids, bp.complete_ids = orig
    require(len(emitted) == n and eof == 1, "Did not drain queue")
    planned = []
    for offset in range(0, n, width):
        group = rows[offset:offset+width]
        if len(group) == width or (bp is before and partial):
            path = bp.prefix_order(group, credit)
        elif bp is before:
            path = bp.prefix_tail_order(group)
        else:
            path = bp.prefix_tail_order(group, credit)
        planned.extend(offset + i for i in path)
    require(calls == planned, "Wrong short-window policy")
    return tuple(calls)


def streams(before, after, fixture, stats):
    for width, n in [(8, 8), (9, 8), (16, 8), (4, 0), (4, 1), (4, 2), (4, 3),
                     (8, 16), (9, 17), (8, 19), (4, 13), (64, 63), (64, 64)]:
        rows = (fixture*9)[:n]
        for partial in (False, True):
            a = queue(before, before, rows, width, partial)
            b = queue(after, before, rows, width, partial)
            bound = n if not partial else n // width * width
            require(a[:bound] == b[:bound], "Changed prior full windows or whole-block policy")
            if partial and n == 8 and width > 8:
                require(a != b, "Did not exercise the reported schedule change")
            stats["stream_pairs"] += 1


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--batching", type=Path, help="Public results/desktop/batching directory")
    p.add_argument("--before", type=Path, help="Also compare a local export of the earlier source")
    p.add_argument("--after", type=Path, help="Also compare a local export of the revised source")
    p.add_argument("--raw", type=Path, help="Alternate copy of the pinned gzip Qwen3 score record")
    p.add_argument("--seed", type=int, default=892042)
    p.add_argument("--random", type=int, default=128)
    p.add_argument("--wide", type=int, default=16)
    p.add_argument("--smoke", action="store_true", help="Only the regression, boundary and streaming profiles")
    args = p.parse_args()
    require(args.random >= 0 and args.wide >= 0, "Negative trial count")
    root = archives(args.batching)
    prior_files, candidate_files = reconstruct(root)
    before = load(prior_files, "rebuild83", BEFORE, args.before)
    after = load(candidate_files, "rebuild89", AFTER, args.after)
    raw = unpack(args.raw or root / RAW, FIXTURE)
    rows = tuple(tuple(r["ids"]) for r in json.loads(raw)["runs"]["fresh"]["rows"])
    require(len(rows) == 8, "Expected eight public inputs")
    stats = Counter()
    result = case(before, after, rows, stats)
    require(result["whole_fixed"] == 5120 and result["whole_tail"] == 5376,
            "Wrong public full-block control")
    require(result["partial_fixed"] < result["whole_tail"] <= result["partial_tail"],
            "Failed to reproduce or repair the old loss")
    print("window", json.dumps(result, sort_keys=True), flush=True)
    streams(before, after, rows, stats)
    for i, sample in enumerate(crafted()):
        r = case(before, after, sample, stats)
        if i == 0:
            require(r["whole_order"] == (0, 1, 2, 3) and r["partial_order"] == (0, 2, 1, 3),
                    "Missed cross-policy predecessor example")
    for n in (0, 1, 2, 3, 4, 63, 64):
        for sample in ([(1,) * 2045] * n, [(j,) * 2045 for j in range(n)]):
            for credit in (after.reusable, after.partial_reusable):
                require(after.prefix_tail_order(sample, credit) == list(range(n)), "Bad tie or edge case")
    if not args.smoke:
        for sample in layouts():
            case(before, after, sample, stats)
        generator = random.Random(args.seed)
        for i in range(args.random):
            case(before, after, random_rows(generator, 2+i%7), stats)
        for i in range(args.wide):
            width = (9, 16, 31, 63, 64)[i%5]
            case(before, after, random_rows(generator, width), stats, brute=False)
        stats.update(random=args.random, seed=args.seed, exhaustive_layouts=10000+3125)
    print("checked", json.dumps(dict(stats), sort_keys=True))


if __name__ == "__main__":
    main()
