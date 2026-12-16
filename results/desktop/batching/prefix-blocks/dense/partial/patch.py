"""Generate mapped Q4_K_M final-block reuse over the combined command source."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(body, old, new):
    if body.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return body.replace(old, new)


def blocks(body):
    end = "} // namespace llmcpu_prefix"
    return once(body, end, '''
// Mapped dense Q4_K_M models retain a whole 64-query tile in each
// terminal chunk. Discard only aligned groups of four 8-column products.
// Never shift a subsequent microbatch or use a previous answer as input.
constexpr int dense_step = 32;

inline int dense_partial(int common, int previous, int current) {
    const int base = reusable(common, previous, current);
    if (common <= base || common > current || previous <= base || current <= base ||
        previous > 2048 || current > 2048) return base;
    const int old_tail = previous - base;
    const int new_tail = current - base;
    if (old_tail > block || new_tail > block) return base;
    const int room = std::min({common - base, old_tail - tiled_queries, new_tail - tiled_queries});
    return room < dense_step ? base : base + room - room % dense_step;
}
''' + end)


def context(body):
    body = once(body, '''        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_PARTIAL") ||
        std::getenv("LLMCPU_PREFIX_BANKS") || std::getenv("LLMCPU_SLOT_OSS")) return false;''',
                '''        std::getenv("LLMCPU_PREFIX_OSS") || std::getenv("LLMCPU_PREFIX_BANKS") ||
        std::getenv("LLMCPU_SLOT_OSS")) return false;''')
    old = '''        !dense_qwen(ctx,"LLMCPU_PREFIX_DENSE")) return false;'''
    return once(body, old, old + '''

    // The partial path is a narrower opt-in within the validated dense
    // layout. Both selectors must identify the same mapped model.
    if (const auto * partial=std::getenv("LLMCPU_PREFIX_PARTIAL")) {
        if (!option("LLMCPU_PREFIX_DENSE",partial) || p.n_threads!=3 || p.n_threads_batch!=3 ||
            !option("LLMCPU_MATRIX_ROWS","0") || !option("LLMCPU_BATCH_MIN","2") ||
            std::getenv("LLMCPU_ORDERED") || std::getenv("LLMCPU_PANEL") ||
            std::getenv("LLMCPU_GROUPED_KV") || std::getenv("LLMCPU_FA512") ||
            std::getenv("LLMCPU_KV512")) return false;
        if ((std::getenv("LLMCPU_AVX512") || std::getenv("LLMCPU_VNNI")) &&
            !(option("LLMCPU_AVX512","0") && option("LLMCPU_VNNI","0"))) return false;
    }''')


def server(body):
    body = once(body, '''                slot.llmcpu_partial = slot.llmcpu_blocks && qwen && mapped && llmcpu_slots::partial_qwen(ctx_tgt);''',
                '''                slot.llmcpu_partial = slot.llmcpu_blocks && mapped && (
                    (qwen && llmcpu_slots::partial_qwen(ctx_tgt)) ||
                    (!slot.llmcpu_dense.empty() && std::getenv("LLMCPU_PREFIX_PARTIAL")));''')
    body = once(body, '''        if (llmcpu_partial) res["llmcpu_prefix_partial"] = llmcpu_prefix::partial_step;''',
                '''        if (llmcpu_partial) res["llmcpu_prefix_partial"] = llmcpu_dense.empty()
            ? llmcpu_prefix::partial_step : llmcpu_prefix::dense_step;''')
    return once(body, '''                                        n_past = slot.llmcpu_partial
                                            ? llmcpu_prefix::partial(common, prior, current)
                                            : llmcpu_prefix::reusable(common, prior, current);''',
                '''                                        if (!slot.llmcpu_partial) {
                                            n_past = llmcpu_prefix::reusable(common, prior, current);
                                        } else if (!slot.llmcpu_dense.empty()) {
                                            n_past = llmcpu_prefix::dense_partial(common, prior, current);
                                        } else {
                                            n_past = llmcpu_prefix::partial(common, prior, current);
                                        }''')


def local(body):
    body = once(body, "PREFIX_TILE = 16\n", '''PREFIX_TILE = 16
PREFIX_DENSE_TILE = 32
PARTIAL_PREFIX_MODELS = ("qwen3-0.6b", *PREFIX_DENSE_WORKERS)
''')
    body = once(body, '''            independent_prefix != "qwen3-0.6b" or ctx != PREFIX_CTX or''',
                '''            independent_prefix not in PARTIAL_PREFIX_MODELS or ctx != PREFIX_CTX or''')
    body = once(body, '''Partial prefix reuse requires three Qwen3 0.6B CPU workers, 2048 positions and default or AVX2 dispatch.''',
                '''Partial prefix reuse requires a supported Qwen model, three CPU workers, 2048 positions and default or AVX2 dispatch.''')
    return once(body, '''raise ValueError("Partial prefix reuse requires the bundled Qwen3 0.6B Q8_0 file.")''',
                '''raise ValueError(f"Partial prefix reuse requires the bundled {independent_prefix} file.")''')


def batch(body):
    marker = '''        dense = next((name for name in local.PREFIX_DENSE_WORKERS if model.name == local.MODEL_FILES[name]), None)
'''
    body = once(body, marker, "")
    body = once(body, '''        tile = rows[0].get("llmcpu_prefix_partial")
        if partial_prefix and (type(tile) is not int or tile != local.PREFIX_TILE):
            raise RuntimeError("Missing Qwen3 partial prefix support. Rebuild the bundled desktop server.")''',
                marker + '''        tile = rows[0].get("llmcpu_prefix_partial")
        step = local.PREFIX_DENSE_TILE if dense else local.PREFIX_TILE
        if partial_prefix and (type(tile) is not int or tile != step):
            raise RuntimeError("Missing Qwen partial prefix support. Rebuild the bundled desktop server.")''')
    mark = "def prefix_order(prompts, credit=reusable):"
    body = once(body, mark, '''def dense_partial_reusable(previous, current):
    """Keep a full attention tile in both final Q4_K_M prompt chunks."""
    cut = reusable(previous, current)
    longest = max(len(previous), len(current))
    if longest > local.PREFIX_CTX or longest - cut > local.PREFIX_BLOCK:
        return cut
    tile = local.PREFIX_DENSE_TILE
    end = min(len(previous), len(current)) - 64
    while cut + tile <= end and previous[cut:cut+tile] == current[cut:cut+tile]:
        cut += tile
    return cut


''' + mark)
    body = once(body, '''def prefix_queue(client, items, ctx, raw, reuse, window=1, *, partial_prefix=False):
    credit = partial_reusable if partial_prefix else reusable''',
                '''def prefix_queue(client, items, ctx, raw, reuse, window=1, *, partial_prefix=False, dense_partial=False):
    credit = partial_reusable if partial_prefix else reusable
    if dense_partial:
        if not partial_prefix or not reuse or window != 1 or ctx != local.PREFIX_CTX:
            raise ValueError("Dense partial reuse needs one 2048-token slot in input order.")
        credit = dense_partial_reusable''')
    mark = "    if model not in local.PREFIX_DENSE_WORKERS:\n        return None"
    body = once(body, mark, '''    partial_prefix = vars(args).get("partial_prefix", False)
    if type(partial_prefix) is not bool or partial_prefix and (
            mode != "reuse" or model not in local.PARTIAL_PREFIX_MODELS or
            args.threads is not None and (type(args.threads) is not int or args.threads != 3) or
            args.slots != 1 or args.ctx != local.PREFIX_CTX or args.weights != "mapped"):
        return ("--partial-prefix requires --reuse-prefix on one mapped Qwen3 0.6B, Qwen3 4B or "
                "Qwen2.5 1.5B slot with --ctx 2048 and --threads 3.")
''' + mark)
    body = once(body, '''    if type(partial_prefix) is not bool or partial_prefix and (
            prefix_mode != "reuse" or args.model != "qwen3-0.6b" or args.threads not in (None, 3) or
            args.slots != 1 or args.ctx != local.PREFIX_CTX or args.weights != "mapped"):
        raise ValueError("--partial-prefix requires --reuse-prefix on one mapped Qwen3 0.6B slot with three workers.")
''', "")
    body = once(body, '''                                    partial_prefix=partial_prefix)''',
                '''                                    partial_prefix=partial_prefix,
                                    dense_partial=partial_prefix and args.model in local.PREFIX_DENSE_WORKERS)''')
    body = once(body, '''                   help="Experimental. Extend --reuse-prefix by aligned 16-token groups on mapped Qwen3 0.6B. "
                        "Uses --ctx 2048 with three workers and supports --prefix-window.")''',
                '''                   help="Experimental. Extend --reuse-prefix on mapped Qwen3 0.6B by groups of 16, "
                        "or on Qwen2.5 1.5B and Qwen3 4B by groups of 32. Uses --ctx 2048 with three workers. "
                        "Only Qwen3 0.6B supports --prefix-window. Omit --tuned-ops.")''')
    return once(body, '''        if (args.prefix_mode != "reuse" or args.model != "qwen3-0.6b" or
                args.ctx != local.PREFIX_CTX or args.threads not in (None, 3)):
            p.error("--partial-prefix requires qwen3-0.6b with --reuse-prefix, --ctx 2048 and --threads 3.")
''', "")


def small_tests(body):
    return once(body, '''invalid.extend([flags[0], alias, *flags[2:]] for alias in ("granite-moe", "qwen3-4b"))''',
                '''invalid.extend([flags[0], alias, *flags[2:]] for alias in ("granite-moe", "qwen2.5-1.5b-q5"))''')


def tests(body):
    body = once(body, '''                                  ["--partial-prefix"], ["--prefix-window", "4"], ["--answer-only"]):
                        bad.append([name, flag, *extra])''',
                '''                                  ["--prefix-window", "4"], ["--answer-only"]):
                        bad.append([name, flag, *extra])
                    if flag == "--recompute-prefix":
                        bad.append([name, flag, "--partial-prefix"])''')
    body = once(body, '''                        dict(threads=True), dict(threads=0), dict(independent_partial=True),''',
                '''                        dict(threads=True), dict(threads=0), dict(independent_partial=True, threads=2),''')
    mark = "    def test_bad_launch(self):"
    return once(body, mark, Path(__file__).with_name("cases.inc").read_text() + "\n\n" + mark)


def render(source):
    parts = []
    for path, edit in sorted({
        "src/desktop/prefix_blocks.hpp": blocks,
        "src/desktop/prefix_blocks.cmake": server,
        "src/desktop/slot_context.inc": context,
        "scripts/local.py": local,
        "scripts/batch_prompts.py": batch,
        "tests/test_prefix_blocks.py": tests,
        "tests/test_partial_prefix.py": small_tests,
    }.items()):
        old = (source / path).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/" + path, "b/" + path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    delta = render(args.source)
    with args.output.open("xb") as f:
        f.write(delta)
