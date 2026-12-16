"""Offer two-input Q4_K kernels to the two-slot Qwen2.5 JSON Lines client."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def launcher(text):
    anchor = "def q4_decode_status(operators, evidence):"
    text = once(text, anchor, '''def q4_two_slots(alias, slots, ctx, weights, threads):
    return (alias == "qwen2.5-1.5b" and type(slots) is int and slots == 2 and
            type(ctx) is int and ctx == 256 and weights == "mapped" and type(threads) is int and threads == 3)


def q4_two_status(evidence):
    paths = {"llmcpu Q4_K two split AVX-512 VNNI": "AVX-512 VNNI",
             "llmcpu Q4_K raw rows AVX-VNNI": "AVX-VNNI",
             "llmcpu Q4_K raw rows AVX2": "AVX2"}
    # Short prompts can also enter these kernels. Require evidence that
    # the server grouped tokens from both slots during generation.
    seen = [s for s in evidence if s.startswith(("llmcpu Q4_K two ", "llmcpu Q4_K raw rows "))]
    if "llmcpu independent rows 3" in evidence and len(seen) == 1 and seen[0] in paths:
        return f"Two-input Q4_K ran on {paths[seen[0]]}."
    return "Two-input Q4_K was not observed."


''' + anchor)
    text = once(text, '''    if independent_slots is not None and (type(tuned_ops) is not bool or tuned_ops and (
''', '''    tuned_pair = (tuned_ops is True and independent_prefix is None and
                  q4_two_slots(independent_alias, independent_slots, ctx, weights, threads))
    if tuned_pair:
        if (one_shot is not True or server is not None or bench or profile or park_idle or
                batch_threads is not None and type(batch_threads) is not int or
                batch_min is not None or matrix_rows is not None or expert_rows is not None or
                expert_strip is not None or create or pack_dir or screen_vocab or check_screen or fast_prefill):
            raise ValueError("Two-input Q4_K needs plain independent requests and default scheduling.")
    elif independent_slots is not None and (type(tuned_ops) is not bool or tuned_ops and (
''')
    text = once(text, '''        raise ValueError("Tuned queues need complete Qwen3 or GPT-OSS prefix blocks and three CPU workers.")''',
                '''        raise ValueError("Tuned queues need three workers and either two mapped Qwen2.5 slots at 256 "
                         "positions or complete Qwen3 or GPT-OSS prefix blocks.")''')
    return once(text, '''    # Qwen2.5 only adds decoding. Keep Qwen3's attention controls and
    # the shared benchmark and queue profiles unchanged.
    if tuned_decode and model.name == MODEL_FILES["qwen2.5-1.5b"]:''',
                '''    if tuned_pair:
        # The server selects the wide or narrow path after checking CPU features.
        operators = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")
        env.update(operators)
    elif tuned_decode and model.name == MODEL_FILES["qwen2.5-1.5b"]:''')


def batch(text):
    text = once(text, '''    if type(tuned) is not bool or tuned and (
''', '''    if tuned is True and mode is None:
        threads = 3 if args.threads is None else args.threads
        if (window not in (None, 1) or vars(args).get("partial_prefix", False) or
                not local.q4_two_slots(model, args.slots, args.ctx, args.weights, threads)):
            return ("Independent --tuned-ops needs qwen2.5-1.5b with --slots 2 --ctx 256 "
                    "--weights mapped and three workers.")
    elif type(tuned) is not bool or tuned and (
''')
    anchor = '''    elif tuned:
        print(f"{args.model} {local.prompt_attention_status(client.evidence)}", file=sys.stderr)'''
    text = once(text, anchor, '''    elif tuned and not prefix:
        print(f"{args.model} {local.q4_two_status(client.evidence)}", file=sys.stderr)
''' + anchor)
    return once(text, '''                   help="Request AVX-512 attention on Qwen3 or selected expert reads on GPT-OSS 20B (Linux). "
                        "Uses complete prefix blocks in input order with three workers. Reports actual use on stderr.")''',
                '''                   help="Try two-input Q4_K on qwen2.5-1.5b with --slots 2 --ctx 256 --weights mapped. "
                        "With complete prefix blocks in input order, request AVX-512 attention on Qwen3 "
                        "or selected expert reads on GPT-OSS 20B (Linux). "
                        "Uses three workers and reports actual use on stderr.")''')


def tests(text):
    anchor = "    def test_isolated_settings(self):"
    return once(text, anchor, r'''    def test_two_slot_cli(self):
        alias = "qwen2.5-1.5b"
        model = Path(bp.local.MODEL_FILES[alias])
        flags = ["batch_prompts.py", alias, "--slots", "2", "--ctx", "256", "--weights", "mapped", "--mask", "0x15"]
        rows = "llmcpu independent rows 3"
        wide = "llmcpu Q4_K two split AVX-512 VNNI"
        narrow = "llmcpu Q4_K raw rows AVX2"
        absent = "Two-input Q4_K was not observed."
        cases = (([rows, wide], "Two-input Q4_K ran on AVX-512 VNNI."),
                 ([rows, narrow], "Two-input Q4_K ran on AVX2."),
                 (["llmcpu Q4_K raw rows AVX-VNNI", rows], "Two-input Q4_K ran on AVX-VNNI."),
                 ([], absent), ([wide], absent), ([rows], absent), ([rows, "note " + wide], absent),
                 ([rows, wide + " extra"], absent), ([rows, narrow, wide], absent))
        with patch.object(bp.local, "resolve_model", return_value=model), \
                patch.object(bp.local, "running") as launch, patch.object(bp, "verify_pool"), \
                patch.object(bp, "process", return_value=[dict(id=1), dict(id=2)]):
            for i, (trace, status) in enumerate(cases):
                argv = flags + ["--tuned-ops"] + (["--threads", "3"] if i else [])
                launch.return_value.__enter__.return_value.evidence = trace
                with self.subTest(trace=trace), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stdin", io.StringIO('{"prompt":"hello"}\n' * 2)), \
                        patch.object(sys, "stdout", io.StringIO()) as out, \
                        patch.object(sys, "stderr", io.StringIO()) as err:
                    bp.main()
                self.assertEqual(launch.call_args.args, (model, "cpu", 3, 256))
                opts = launch.call_args.kwargs
                self.assertEqual((opts["independent_alias"], opts["independent_slots"], opts["independent_prefix"]),
                                 (alias, 2, None))
                self.assertEqual((opts["mask"], opts["weights"]), ("0x15", "mapped"))
                self.assertIs(opts["tuned_ops"], True)
                self.assertEqual(out.getvalue(), '{"id": 1}\n{"id": 2}\n')
                self.assertEqual(err.getvalue(), f"{alias} {status}\n")

    def test_two_slot_rejections(self):
        opts = dict(model="qwen2.5-1.5b", slots=2, ctx=256, threads=3, weights="mapped", tuned_ops=True)
        with patch.object(bp.local, "resolve_model") as resolve:
            for changes in (dict(slots=1), dict(slots=4), dict(slots=2.0), dict(ctx=512), dict(ctx=256.0),
                            dict(weights="repack"), dict(threads=2), dict(threads=3.0), dict(tuned_ops=1),
                            dict(model="qwen3-0.6b"), dict(partial_prefix=True), dict(slot_gaps=True)):
                args = bp.argparse.Namespace(**(opts | changes))
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    list(bp.run(args, []))
            for mode, window in (("reuse", 1), ("recompute", 1), (None, 4)):
                with self.assertRaises(ValueError):
                    list(bp.run(bp.argparse.Namespace(**opts), [], prefix_mode=mode, prefix_window=window))
            resolve.assert_not_called()

    def test_two_slot_operators(self):
        local = bp.local
        alias = "qwen2.5-1.5b"
        opts = dict(model=Path(local.MODEL_FILES[alias]), backend="cpu", weights="mapped", threads=3, ctx=256,
                    independent_alias=alias, independent_slots=2, one_shot=True)
        expected = dict(LLMCPU_Q4_TWO="split", LLMCPU_Q4_RAW_BATCH="1")
        with patch.object(local, "runtime", return_value=Path(__file__)), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket") as sock, patch.object(local.subprocess, "Popen") as launch, \
                patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            launch.return_value.poll.return_value = None
            for changes in (dict(independent_alias=None), dict(independent_slots=4), dict(ctx=512),
                            dict(weights="repack"), dict(threads=4), dict(batch_threads=3.0),
                            dict(matrix_rows=16), dict(batch_min=8), dict(one_shot=False), dict(bench=True),
                            dict(park_idle=True), dict(tuned_decode=True), dict(independent_partial=True)):
                with self.subTest(changes=changes), self.assertRaises(ValueError), \
                        local.running(**(opts | changes), tuned_ops=True):
                    pass
            launch.assert_not_called()
            for features in ({}, dict(LLMCPU_AVX512="256"), dict(LLMCPU_AVX512="0", LLMCPU_VNNI="0")):
                with patch.dict(os.environ, clear=True, LLMCPU_Q4_RAW_BATCH="0", LLMCPU_Q4_TWO="t0_2",
                                LLMCPU_Q4_GEMV4="1", LLMCPU_TEST_SLOT_LOGITS="1", **features):
                    for tuned in (False, True, False):
                        with local.running(**opts, tuned_ops=tuned) as client:
                            self.assertEqual(client.operators, expected if tuned else None)
                        cmd = launch.call_args.args[0]
                        env = launch.call_args.kwargs["env"]
                        self.assertEqual(env["LLMCPU_SLOT_DENSE"], alias)
                        self.assertEqual(env["LLMCPU_SLOT_POLICY"], "exact")
                        self.assertNotIn("LLMCPU_TEST_SLOT_LOGITS", env)
                        self.assertNotIn("LLMCPU_Q4_GEMV4", env)
                        self.assertEqual({k: env[k] for k in features}, features)
                        controls = {k: v for k, v in env.items() if k.startswith("LLMCPU_")}
                        if tuned:
                            self.assertEqual(cmd, plain_command)
                            self.assertEqual(controls, plain_controls | expected)
                        else:
                            self.assertTrue(expected.keys().isdisjoint(controls))
                            plain_command, plain_controls = cmd, controls
                    self.assertEqual(os.environ["LLMCPU_Q4_TWO"], "t0_2")

''' + anchor)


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
    data = render(args.source)
    with args.out.open("xb") as f:
        f.write(data)
