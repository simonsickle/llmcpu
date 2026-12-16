"""Rebase only the ownership-checked v3 slot map on the current b13171 launcher."""
from argparse import ArgumentParser
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
import gzip
import re

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop/batching/eight/gaps/gapsafe62/release.patch.gz")
V3 = next(p/REL for p in HERE.parents if (p/REL).is_file())
DIGEST = "48d3188f9fb2dfe9cd1b32b451782a8209420c2d14044560be492eb096962a2e"
DESKTOP = "src/desktop/"


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Expected exactly one copy of " + repr(old))
    return text.replace(old, new)


def original(source):
    # Recover the three new files and apply the old hunks by exact context.
    # The two CMake hooks need current anchors to preserve the prefix loader.
    blob = V3.read_bytes()
    if sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Wrong v3 patch")
    bodies = {}
    for change in gzip.decompress(blob).decode().split("diff --git ")[1:]:
        first, rest = change.split("\n", 1)
        key = first.split()[0][2:]
        if first != f"a/{key} b/{key}" or key in bodies:
            raise ValueError("Unexpected patch header")
        initial = source/key
        text = initial.read_text() if initial.is_file() else ""
        if key not in (DESKTOP+"CMakeLists.txt", DESKTOP+"slots.cmake"):
            chunks = re.split(r"(?m)^@@ [^\n]*@@[^\n]*\n", rest)[1:]
            if not chunks:
                raise ValueError("Missing patch body for " + key)
            for chunk in chunks:
                lines = chunk.splitlines(True)
                if any(s[0] not in " +-" for s in lines):
                    raise ValueError("Unsupported diff in " + key)
                before, after = ("".join(s[1:] for s in lines if s[0] != flag) for flag in "+-")
                text = once(text, before, after)
        bodies[key] = text
    expected = {DESKTOP + f for f in ("CMakeLists.txt", "slots.cmake", "slots.hpp",
                "slot_context.inc", "slot_order.inc", "gap_plan.hpp", "gap_matrix.inc", "gap_rows.cmake")}
    if set(bodies) != expected | {"tests/slot_windows.cpp"}:
        raise ValueError("Wrong v3 files")
    return bodies


def native(source):
    bodies = original(source)
    file = DESKTOP+"CMakeLists.txt"
    line = 'set(PRIVATE_ROUTER "${CMAKE_CURRENT_BINARY_DIR}/desktop-graph.cpp")'
    bodies[file] = once(bodies[file], line, 'include("${CMAKE_CURRENT_SOURCE_DIR}/gap_rows.cmake")\n'+line)

    file = DESKTOP+"slots.cmake"
    line = '    set(order "    if (verify.flags == 15 && llmcpu_verify_pool(")'
    text = once(bodies[file], line, '''    set(binding "    const auto gparams = graph_params(res, ubatch, mctx, gtype);")
    replace_once(CONTEXT_TEXT "${binding}"
        "    llmcpu_slots::execution_scope live_graph(this,ubatch);\\n${binding}")
''' + line)
    marker = '                llmcpu_mode==llmcpu_slots::exact ? "exact" : "serial";'
    bodies[file] = once(text, marker, marker + '''
        if (llmcpu_mode==llmcpu_slots::pool8 && llmcpu_slots::allow_gaps())
            res["llmcpu_slot_gaps"]="rows-v3";''')

    file = DESKTOP+"slots.hpp"
    bodies[file] = once(bodies[file], '''// separate decode. Only ordered, independent generation rows share a
// graph. Each sequence gets a singleton at the 512-column KV crossover.''',
                       '''// separate decode. Only the optional eight-slot path can share a graph
// across gaps. At the 512-column KV crossover each sequence runs alone.''')

    file = DESKTOP+"slot_context.inc"
    marker = "    if (requested==pool8) {\n"
    bodies[file] = once(bodies[file], marker, marker + '''        if (allow_gaps() && (p.n_threads!=3 || p.n_threads_batch!=3)) return native;
''')

    file = DESKTOP+"slot_order.inc"
    line = "        if (gaps && llmcpu_slots::trace()) {"
    bodies[file] = once(bodies[file], line, r'''        if (gaps) {
            static const bool indexed=llmcpu_slots::option("LLMCPU_TRACE","1") &&
                std::fprintf(stderr,"llmcpu indexed slot rows\n");
            (void)indexed;
        }
''' + line)
    return bodies


def launcher(text):
    line = "            independent_slots=None, independent_alias=None, independent_prefix=None, independent_partial=False):"
    text = once(text, line, line[:-2]+",\n            slot_gaps=False):")
    line = "    if independent_slots == 8:\n        alias = next("
    text = once(text, line, '''    if type(slot_gaps) is not bool or slot_gaps and (
            independent_slots != 8 or type(threads) is not int or threads != 3 or
            matrix_rows is not None or batch_min is not None or
            (env.get("LLMCPU_AVX512"), env.get("LLMCPU_VNNI")) not in ((None, None), ("0", "0"))):
        raise ValueError("--slot-gaps needs eight slots, three workers and automatic or AVX2 dispatch.")
''' + line)
    line = '            env["LLMCPU_SLOT_POLICY"] = "pool8"'
    return once(text, line, line + '''
            if slot_gaps:
                env["LLMCPU_SLOT_GAPS"] = "1"''')


def batch(text):
    signature = "def verify_pool(client, slots, ctx, model, *, prefix=False, partial_prefix=False):"
    text = once(text, signature, signature[:-2]+", slot_gaps=False):")
    line = '        raise RuntimeError("Missing independent CPU slots. Rebuild the bundled desktop server or use --slots 1.")'
    text = once(text, line, line + '''
    if slot_gaps:
        if slots != 8 or ctx != 256 or any(s.get("llmcpu_slot_gaps") != "rows-v3" for s in rows):
            raise RuntimeError("Missing indexed slot attention. Rebuild the bundled desktop server or omit --slot-gaps.")
    elif any("llmcpu_slot_gaps" in s for s in rows):
        raise RuntimeError("Unexpected indexed slot attention.")''')
    line = "def prefix_options_error(args, mode, window):"
    text = once(text, line, line + '''
    gaps = vars(args).get("slot_gaps", False)
    if type(gaps) is not bool or gaps and (
            mode is not None or window not in (None, 1) or args.model not in local.EIGHT_SLOT_MODELS or
            args.weights != "repack" or type(args.slots) is not int or args.slots != 8 or
            type(args.ctx) is not int or args.ctx != 256 or type(args.threads) is not int or args.threads != 3):
        return ("--slot-gaps needs granite-moe or qwen3-0.6b, eight repacked slots, "
                "256 positions and three CPU workers. Omit prefix modes.")''')
    line = "    prefix = prefix_mode is not None\n    with local.running("
    text = once(text, line, '''    gap_options = {"slot_gaps": True} if vars(args).get("slot_gaps") else {}
''' + line)
    text = once(text, '''                       independent_prefix=args.model if prefix else None, independent_partial=partial_prefix) as client:
        verify_pool(client, args.slots, args.ctx, model, prefix=prefix, partial_prefix=partial_prefix)''',
                '''                       independent_prefix=args.model if prefix else None, independent_partial=partial_prefix,
                       **gap_options) as client:
        verify_pool(client, args.slots, args.ctx, model, prefix=prefix, partial_prefix=partial_prefix,
                    **gap_options)''')
    line = "            yield from process(client, items, args.slots, args.ctx, args.raw)"
    text = once(text, line, line + '''
    if gap_options:
        used = "llmcpu indexed slot rows" in client.evidence
        status = "ran" if used else "was not observed"
        print(f"{args.model} Indexed slot attention {status}.", file=sys.stderr)''')
    line = '    p.add_argument("--slots", type=int, choices=(1, 2, 4, 8),'
    text = once(text, line, '''    p.add_argument("--slot-gaps", action="store_true",
                   help="Try grouping separated active requests on Granite or Qwen3 0.6B. "
                        "Selects --slots 8 --ctx 256 --threads 3 --weights repack. Reports use on stderr.")
''' + line)
    line = "    args.slots = args.slots or (1 if prefix else 4)"
    return once(text, line, '''    if args.slot_gaps:
        args.slots = args.slots or 8
        args.ctx = args.ctx or 256
        if args.threads is None:
            args.threads = 3
''' + line)


def render(source):
    changes = native(source)
    changes["scripts/local.py"] = launcher((source/"scripts/local.py").read_text())
    changes["scripts/batch_prompts.py"] = batch((source/"scripts/batch_prompts.py").read_text())
    tests = "tests/test_eight_slots.py"
    line = "    def test_refill_in_order(self):"
    changes[tests] = once((source/tests).read_text(), line, (HERE/"cases.inc").read_text()+"\n"+line)
    parts = []
    for key,new in sorted(changes.items()):
        path = source/key
        old = path.read_text() if path.is_file() else ""
        if old == new or not new.endswith("\n"):
            raise ValueError("No change or missing newline in "+key)
        parts.append(f"diff --git a/{key} b/{key}\n")
        if not old:
            parts.append("new file mode 100644\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True),
                                  "a/"+key if old else "/dev/null","b/"+key))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    args = cli.parse_args()
    patch = render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
