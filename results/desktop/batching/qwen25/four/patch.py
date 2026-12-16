"""Offer grouped Q4_K products to independent Qwen2.5 queues of four."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def edit(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} occurrences of {old!r}")
    return text.replace(old, new)


def launcher(text):
    text = edit(text, "q4_two_slots(", "q4_queue(", 2)
    text = edit(text, 'alias == "qwen2.5-1.5b" and type(slots) is int and slots == 2 and',
                'alias == "qwen2.5-1.5b" and type(slots) is int and slots in (2, 4) and')
    text = edit(text, "def q4_two_status(evidence):", "def q4_queue_status(slots, evidence):")
    text = edit(text, '''    # Short prompts can also enter these kernels. Require evidence that
    # the server grouped tokens from both slots during generation.
    seen = [s for s in evidence if s.startswith(("llmcpu Q4_K two ", "llmcpu Q4_K raw rows "))]
    if "llmcpu independent rows 3" in evidence and len(seen) == 1 and seen[0] in paths:
        return f"Two-input Q4_K ran on {paths[seen[0]]}."
    return "Two-input Q4_K was not observed."''', '''    if slots == 4:
        paths["llmcpu Q4_K four split AVX-512 VNNI"] = "AVX-512 VNNI"
    label = "Grouped" if slots == 4 else "Two-input"
    # Short prompts can also enter these kernels. Require a grouped
    # generation step. A four-slot queue can use both split products.
    prefixes = ("llmcpu Q4_K two ", "llmcpu Q4_K four ", "llmcpu Q4_K raw rows ")
    seen = [s for s in evidence if s.startswith(prefixes)]
    modes = {paths.get(s) for s in seen}
    if ("llmcpu independent rows 3" in evidence and len(seen) == len(set(seen)) and
            len(modes) == 1 and None not in modes):
        return f"{label} Q4_K ran on {paths[seen[0]]}."
    return f"{label} Q4_K was not observed."''')
    text = edit(text, "tuned_pair", "tuned_queue", 3)
    text = edit(text, "                  q4_queue(independent_alias,", "                   q4_queue(independent_alias,")
    text = edit(text, "Two-input Q4_K needs plain independent requests", "Grouped Q4_K needs plain independent requests")
    text = edit(text, '''        raise ValueError("Tuned queues need three workers and either two mapped Qwen2.5 slots at 256 "
                         "positions or complete Qwen3 or GPT-OSS prefix blocks.")''',
                '''        raise ValueError("Tuned queues need three workers and either two or four mapped Qwen2.5 "
                         "slots at 256 positions or complete Qwen3 or GPT-OSS prefix blocks.")''')
    line = '        operators = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")'
    return edit(text, line, line + '''
        if independent_slots == 4:
            # Keep the pair available when two of the requests finish.
            operators["LLMCPU_Q4_FOUR"] = "1"''')


def batch(text):
    text = edit(text, "local.q4_two_slots(", "local.q4_queue(")
    text = edit(text, "local.q4_two_status(client.evidence)", "local.q4_queue_status(args.slots, client.evidence)")
    text = edit(text, '''            return ("Independent --tuned-ops needs qwen2.5-1.5b with --slots 2 --ctx 256 "
                    "--weights mapped and three workers.")''',
                '''            return ("Independent --tuned-ops needs qwen2.5-1.5b with --slots 2 or 4, --ctx 256, "
                    "--weights mapped and three workers.")''')
    return edit(text, '''                   help="Try two-input Q4_K on qwen2.5-1.5b with --slots 2 --ctx 256 --weights mapped. "''',
                '''                   help="Try grouped Q4_K on qwen2.5-1.5b with --ctx 256 --weights mapped "
                        "and --slots 2 or 4 (default 4 for independent prompts). "''')


def tests(text):
    text = edit(text, '''    def test_two_slot_cli(self):
        alias = "qwen2.5-1.5b"
        model = Path(bp.local.MODEL_FILES[alias])
        flags = ["batch_prompts.py", alias, "--slots", "2", "--ctx", "256", "--weights", "mapped", "--mask", "0x15"]''',
                '''    def test_two_slot_cli(self):''')
    last = '                 ([rows, wide + " extra"], absent), ([rows, narrow, wide], absent))'
    text = edit(text, last, last+'''
        self.check_q4_cli(2, cases)

    def test_four_slot_cli(self):
        rows = "llmcpu independent rows 3"
        two = "llmcpu Q4_K two split AVX-512 VNNI"
        four = "llmcpu Q4_K four split AVX-512 VNNI"
        narrow = "llmcpu Q4_K raw rows AVX2"
        wide = "Grouped Q4_K ran on AVX-512 VNNI."
        absent = "Grouped Q4_K was not observed."
        cases = (([rows, four], wide), ([rows, two], wide), ([two, rows, four], wide),
                 ([rows, narrow], "Grouped Q4_K ran on AVX2."),
                 (["llmcpu Q4_K raw rows AVX-VNNI", rows], "Grouped Q4_K ran on AVX-VNNI."),
                 ([], absent), ([four], absent), ([rows], absent), ([rows, "note " + four], absent),
                 ([rows, four, narrow], absent), ([rows, four, four], absent),
                 ([rows, two, four + " extra"], absent))
        self.check_q4_cli(4, cases)

    def check_q4_cli(self, slots, cases):
        alias = "qwen2.5-1.5b"
        model = Path(bp.local.MODEL_FILES[alias])
        flags = ["batch_prompts.py", alias, "--slots", str(slots), "--ctx", "256",
                 "--weights", "mapped", "--mask", "0x15"]''')
    text = edit(text, '(alias, 2, None))', '(alias, slots, None))')
    text = edit(text, '''    def test_two_slot_rejections(self):
        opts = dict(model="qwen2.5-1.5b", slots=2, ctx=256, threads=3, weights="mapped", tuned_ops=True)''',
                r'''    def test_four_slot_live_and_defaults(self):
        alias = "qwen2.5-1.5b"
        model = Path(bp.local.MODEL_FILES[alias])
        argv = ["batch_prompts.py", alias, "--ctx", "256", "--weights", "mapped", "--tuned-ops", "--live"]
        with patch.object(sys, "platform", "linux"), patch.object(sys, "argv", argv), \
                patch.object(bp.local, "resolve_model", return_value=model), \
                patch.object(bp.local, "running") as launch, patch.object(bp, "verify_pool"), \
                patch.object(bp.select, "poll", create=True), \
                patch.object(bp, "live_rows", return_value=iter([bp.Request(1, "x", "Hi", 1)])), \
                patch.object(bp, "process_live", return_value=[]) as live, \
                patch.object(sys, "stderr", io.StringIO()) as err:
            launch.return_value.__enter__.return_value.evidence = []
            bp.main()
        self.assertEqual(launch.call_args.args, (model, "cpu", 3, 256))
        self.assertEqual(launch.call_args.kwargs["independent_slots"], 4)
        self.assertEqual(live.call_args.args[2:4], (4, 256))
        self.assertEqual(err.getvalue(), f"{alias} Grouped Q4_K was not observed.\n")

    def test_q4_queue_rejections(self):
        for slots in (2, 4):
            self.check_q4_rejections(slots)

    def check_q4_rejections(self, slots):
        opts = dict(model="qwen2.5-1.5b", slots=slots, ctx=256, threads=3, weights="mapped", tuned_ops=True)''')
    text = edit(text, '''(dict(slots=1), dict(slots=4), dict(slots=2.0), dict(ctx=512), dict(ctx=256.0),''',
                '''(dict(slots=1), dict(slots=8), dict(slots=float(slots)), dict(ctx=512), dict(ctx=256.0),''')
    text = edit(text, '''    def test_two_slot_operators(self):
        local = bp.local''', '''    def test_two_slot_operators(self):
        self.check_q4_operators(2)

    def test_four_slot_operators(self):
        self.check_q4_operators(4)

    def check_q4_operators(self, slots):
        local = bp.local''')
    text = edit(text, '''                    independent_alias=alias, independent_slots=2, one_shot=True)
        expected = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")''',
                '''                    independent_alias=alias, independent_slots=slots, one_shot=True)
        expected = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")
        if slots == 4:
            expected["LLMCPU_Q4_FOUR"] = "1"''')
    text = edit(text, '''(dict(independent_alias=None), dict(independent_slots=4), dict(ctx=512),''',
                '''(dict(independent_alias=None), dict(independent_slots=float(slots)), dict(ctx=512),''')
    text = edit(text, '                with patch.dict(os.environ, clear=True, LLMCPU_Q4_RAW_BATCH="0",',
                '''                # TemporaryFile caches its directory for the whole test process.
                scratch = {k: os.environ[k] for k in ("TMPDIR", "TEMP", "TMP") if k in os.environ}
                with patch.dict(os.environ, scratch, clear=True, LLMCPU_Q4_RAW_BATCH="0",''')
    text = edit(text, '''                                LLMCPU_Q4_GEMV4="1", LLMCPU_TEST_SLOT_LOGITS="1", **features):''',
                '''                                LLMCPU_Q4_FOUR="1", LLMCPU_Q4_GEMV4="1", LLMCPU_TEST_SLOT_LOGITS="1",
                                **features):''')
    line = '                        self.assertNotIn("LLMCPU_Q4_GEMV4", env)'
    return edit(text, line, line + '''
                        if slots == 2 or not tuned:
                            self.assertNotIn("LLMCPU_Q4_FOUR", env)''')


def render(tree):
    edits = {"scripts/batch_prompts.py": batch, "scripts/local.py": launcher,
             "tests/test_batch_prompts.py": tests}
    pieces = []
    for key, fn in sorted(edits.items()):
        old = (tree / key).read_bytes().decode()
        new = fn(old)
        if old == new or not new.endswith("\n"):
            raise ValueError("Expected a change to " + key)
        pieces.append(f"diff --git a/{key} b/{key}\n")
        pieces.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/" + key, "b/" + key))
    return "".join(pieces).encode()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with args.out.open("xb") as output:
        output.write(render(args.source))
