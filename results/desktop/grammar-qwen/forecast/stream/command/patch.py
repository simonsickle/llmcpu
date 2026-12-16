"""Generate an isolated choice of the three measured Qwen forecast widths."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def launcher(text):
    text = once(text, 'FORECAST_TOKENS = 63\n', '''FORECAST_TOKENS = 63


def forecast_limit(tokens, ctx, ubatch_size):
    """Reserve one extra decision for the target beyond the proposed prefix."""
    if tokens is None:
        tokens = FORECAST_TOKENS
    if type(tokens) is not int or tokens not in (15, 31, FORECAST_TOKENS):
        raise ValueError("--schema-forecast accepts --draft-tokens 15, 31 or 63.")
    if (type(ctx) is not int or ctx <= tokens or
            ubatch_size is not None and (type(ubatch_size) is not int or ubatch_size <= tokens)):
        raise ValueError(f"--schema-forecast needs room for {tokens+1} tokens in both --ctx and --ubatch-size.")
    if ubatch_size is not None and ubatch_size > 2048:
        raise ValueError("--schema-forecast supports --ubatch-size up to 2048.")
    return tokens
''')
    text = once(text, '''    if draft_tokens is None:
        draft_tokens = default_proposals(model, "simple" if draft_model is not None else None)''',
                '''    if type(schema_forecast) is not bool:
        raise ValueError("Use a boolean for --schema-forecast.")
    if schema_forecast:
        draft_tokens = forecast_limit(draft_tokens, ctx, ubatch_size)
    elif draft_tokens is None:
        draft_tokens = default_proposals(model, "simple" if draft_model is not None else None)''')
    text = once(text, '''                draft != "schema" or draft_model or draft_tokens != FORECAST_TOKENS or
                grammar_rows or grammar_scan or think or independent_slots is not None or
                (ubatch_size is not None and ubatch_size <= FORECAST_TOKENS)):
            raise ValueError("--schema-forecast needs mapped Qwen3 0.6B or Qwen2.5 1.5B with 63 CPU schema proposals.")''',
                '''                draft != "schema" or draft_model or grammar_rows or grammar_scan or think or
                independent_slots is not None):
            raise ValueError("--schema-forecast needs mapped Qwen3 0.6B or Qwen2.5 1.5B with CPU schema proposals.")''')
    text = once(text, '''            if env.setdefault(key, "1") != "1":
                raise ValueError(f"{key} conflicts with --schema-forecast.")''',
                '''            # At 15 the early guess alone is enabled. Longer caps also extend aligned guesses.
            expected = "0" if key == "LLMCPU_SCHEMA_WIDE" and draft_tokens == 15 else "1"
            if env.setdefault(key, expected) != expected:
                raise ValueError(f"{key} conflicts with --schema-forecast.")''')
    text = once(text, '''                        "Requires --schema. Selects mapped CPU weights and up to 63 target-verified proposals.")''',
                '''                        "Requires --schema. Selects mapped CPU weights and up to 63 target-verified proposals. "
                        "Use --draft-tokens 15, 31 or 63 (default). Smaller limits can shorten streaming pauses.")''')
    text = once(text, '''        if (args.draft_model or args.draft not in (None, "schema") or args.draft_tokens not in (None, FORECAST_TOKENS)
                or args.weights not in ("auto", "mapped") or args.exact_pack):
            p.error("--schema-forecast selects --draft schema --draft-tokens 63 --weights mapped.")''',
                '''        if (args.draft_model or args.draft not in (None, "schema") or
                args.weights not in ("auto", "mapped") or args.exact_pack):
            p.error("--schema-forecast selects --draft schema --weights mapped.")''')
    return once(text, '''        if args.ctx <= FORECAST_TOKENS or (args.ubatch_size is not None and args.ubatch_size <= FORECAST_TOKENS):
            p.error("--schema-forecast needs room for 64 tokens in both --ctx and --ubatch-size.")
        args.draft, args.draft_tokens, args.weights = "schema", FORECAST_TOKENS, "mapped"''',
                '''        try:
            args.draft_tokens = forecast_limit(args.draft_tokens, args.ctx, args.ubatch_size)
        except ValueError as exc:
            p.error(str(exc))
        args.draft, args.weights = "schema", "mapped"''')


def tests(text):
    text = once(text, '''                for args, width in [(["--draft", "schema"], 15), (["--schema-forecast"], 63),
                                    (["--schema-forecast", "--draft", "schema", "--draft-tokens", "63",
                                      "--weights", "mapped"], 63)]:
                    active = width == 63
                    client.evidence = (["llmcpu schema seed 12", "llmcpu schema wide 63"] if active
                                       else ["llmcpu schema draft 5"])''',
                '''                cases = [(["--draft", "schema"], 15, None),
                         (["--draft", "schema", "--draft-tokens", "47"], 47, None),
                         (["--schema-forecast"], 63, 512)]
                for n in (15, 31, 63):
                    cases.append((["--schema-forecast", "--draft", "schema", "--draft-tokens", str(n),
                                   "--weights", "mapped"], n, 512))
                    cases.append((["--schema-forecast", "--draft-tokens", str(n), "--ubatch-size", str(n+1),
                                   "--ctx", str(n+1), "--steps", "1"], n, n+1))
                for args, width, microbatch in cases:
                    active = "--schema-forecast" in args
                    client.evidence = ["llmcpu schema seed 12"] if active else ["llmcpu schema draft 5"]
                    if active and width > 15:
                        client.evidence.append(f"llmcpu schema wide {width}")''')
    text = once(text, '''                    self.assertEqual(options["ubatch_size"], 512 if active else None)''',
                '''                    self.assertEqual(options["ubatch_size"], microbatch)
                    self.assertEqual("wider batches" in err.getvalue(), active and width > 15)''')
    text = once(text, '''"--draft suffix", "--draft-tokens 15", "--weights repack", "--think",''',
                '''"--draft suffix", "--weights repack", "--think",''')
    text = once(text, '''                   "--ubatch-size 63", "--ctx 63")''',
                '''                   "--ubatch-size 63", "--ctx 63", "--ubatch-size 2049",
                   *(f"--draft-tokens {n}" for n in (-1, 0, 1, 14, 16, 30, 32, 62, 64, 127)),
                   *(f"--draft-tokens {n} --{key} {n}" for n in (15, 31, 63) for key in ("ctx", "ubatch-size")))''')
    start = text.index("                def options(**kw):", text.index("    def test_schema_forecast_launch(self):"))
    end = text.index("    def test_schema_forecast_status(self):", start)
    return text[:start] + r'''                for count in (None, 15, 31, 63):
                    width = count if count is not None else 63
                    wide = "0" if width == 15 else "1"

                    def options(**kw):
                        return local.running(model, "cpu", 3, 2048, draft="schema", weights="mapped",
                                             draft_tokens=count, ubatch_size=width+1, **kw)

                    with self.subTest(alias=alias, count=count), self.assertRaises(Stop), options(schema_forecast=True):
                        self.fail("Server started")
                    cmd = launch.call_args.args[0]
                    env = launch.call_args.kwargs["env"]
                    self.assertEqual(cmd[cmd.index("--spec-ngram-simple-size-m")+1], str(width))
                    self.assertEqual(cmd[cmd.index("--ubatch-size")+1], str(width+1))
                    self.assertEqual(env["LLMCPU_STABLE"], "15")
                    self.assertEqual(env["LLMCPU_SUFFIX"], "schema")
                    self.assertEqual(env["LLMCPU_QWEN_GRAMMAR"], alias)
                    self.assertEqual((env["LLMCPU_AVX512"], env["LLMCPU_VNNI"]), ("0", "0"))
                    for key in ("LLMCPU_SCHEMA_SEED", "LLMCPU_SCHEMA_WIDE", "LLMCPU_SCHEMA_SOURCE",
                                "LLMCPU_SOURCE", "LLMCPU_ROW_PROBE", "LLMCPU_GREEDY"):
                        expected = wide if key == "LLMCPU_SCHEMA_WIDE" else "1"
                        self.assertEqual(env[key], expected)
                        self.assertNotIn(key, os.environ)
                        wrong = "0" if expected == "1" else "1"
                        with patch.dict(os.environ, {key: wrong}), self.assertRaisesRegex(ValueError, key), \
                                options(schema_forecast=True):
                            self.fail("Conflicting control")
                    with patch.dict(os.environ, {"LLMCPU_SCHEMA_WIDE": wide}), self.assertRaises(Stop), \
                            options(schema_forecast=True):
                        self.fail("Matching control")
                    with patch.dict(os.environ, {"LLMCPU_STABLE": "0"}), self.assertRaisesRegex(ValueError, "ordered"), \
                            options(schema_forecast=True):
                        self.fail("Unordered checks")
                    with self.assertRaises(Stop), options():
                        self.fail("Server started")
                    ordinary = launch.call_args.kwargs["env"]
                    self.assertNotIn("LLMCPU_SCHEMA_SEED", ordinary)
                    self.assertNotIn("LLMCPU_SCHEMA_WIDE", ordinary)
                    cmd = launch.call_args.args[0]
                    # The CLI resolves ordinary schema to 15 before entering
                    # running(). A direct call without a count defaults to 2.
                    self.assertEqual(cmd[cmd.index("--spec-ngram-simple-size-m")+1],
                                     str(2 if count is None else count))

    def test_schema_forecast_limit_guards(self):
        base = dict(model=Path(local.MODEL_FILES["qwen3-0.6b"]), backend="cpu", threads=3, ctx=2048,
                    draft="schema", weights="mapped", schema_forecast=True)
        invalid = [dict(draft_tokens=n) for n in (True, False, 15., "31", 31., 63., 0, 16, 32, 64)]
        invalid.extend([dict(schema_forecast=1), dict(schema_forecast="0"), dict(ubatch_size=2049),
                        dict(ubatch_size=64.), dict(ctx=2048.), dict(ctx=63), dict(ubatch_size=63)])
        for n in (15, 31, 63):
            invalid.extend([dict(draft_tokens=n, ctx=n), dict(draft_tokens=n, ubatch_size=n)])
        with patch.object(local, "runtime") as runtime:
            for bad in invalid:
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "--schema-forecast"), \
                        local.running(**(base | bad)):
                    self.fail("Invalid width reached the server")
            runtime.assert_not_called()

''' + text[end:]


def render(source):
    parts = []
    for path, edit in [("scripts/local.py", launcher), ("tests/test_desktop.py", tests)]:
        old = (source/path).read_bytes().decode()
        new = edit(old)
        if new == old or not new.endswith("\n"):
            raise ValueError(path)
        parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(parts).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    patch = render(args.source)
    with args.output.open("xb") as f:
        f.write(patch)
