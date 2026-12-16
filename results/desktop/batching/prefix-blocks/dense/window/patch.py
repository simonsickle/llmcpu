"""Enable full-block prefix windows for both dense Qwen aliases."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def launcher(text):
    text = once(text, '''    if window not in (None, 1):
        return f"{model} prefix blocks use input order. Omit --prefix-window."''',
                '''    if window not in (None, 1) and (
            mode != "reuse" or partial_prefix or args.slots != 1 or args.weights != "mapped" or
            args.ctx not in local.PREFIX_CONTEXTS[model]):
        return (f"{model} --prefix-window needs --reuse-prefix on one mapped slot "
                "with --ctx 2048 or 4096. Omit --partial-prefix.")''')
    return once(text, '''                        "Only Qwen3 0.6B supports --prefix-window. Omit --tuned-ops.")
    p.add_argument("--prefix-window", type=int, metavar="N",
                   help="Group 4 to 64 rows with --reuse-prefix on Granite or Qwen3 0.6B. "''',
                '''                        "Only Qwen3 0.6B can combine this with --prefix-window. Omit --tuned-ops.")
    p.add_argument("--prefix-window", type=int, metavar="N",
                   help="Group 4 to 64 rows with --reuse-prefix on Granite, Qwen3 0.6B, "
                        "Qwen2.5 1.5B or Qwen3 4B. Omit --tuned-ops. "''')


CASES = r'''    def test_dense_window_cli(self):
        with patch.object(bp, "run", return_value=[]) as run:
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                for ctx in (2048, 4096):
                    for window in (4, 64):
                        argv = ["batch_prompts.py", name, "--reuse-prefix", "--prefix-window", str(window),
                                "--ctx", str(ctx)]
                        with self.subTest(argv=argv), patch.object(sys, "argv", argv):
                            bp.main()
                            args = run.call_args.args[0]
                            self.assertEqual((args.model, args.slots, args.ctx, args.weights), (name, 1, ctx, "mapped"))
                            self.assertEqual(run.call_args.kwargs, dict(prefix_mode="reuse", prefix_window=window))

    def test_dense_window_rejections(self):
        with patch.object(local, "resolve_model") as resolve:
            for name in ("qwen2.5-1.5b", "qwen3-4b"):
                for flags in ([], ["--recompute-prefix"], ["--reuse-prefix", "--tuned-ops"],
                              ["--reuse-prefix", "--partial-prefix"], ["--reuse-prefix", "--slots", "2"],
                              ["--reuse-prefix", "--weights", "repack"], ["--reuse-prefix", "--ctx", "8192"],
                              ["--reuse-prefix", "--ctx", "4096", "--threads", "2"]):
                    argv = ["batch_prompts.py", name, "--prefix-window", "8", *flags]
                    with self.subTest(argv=argv), patch.object(sys, "argv", argv), \
                            patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit) as stop:
                        bp.main()
                    self.assertEqual(stop.exception.code, 2)
                args = dict(model=name, slots=1, weights="mapped", ctx=2048, threads=3)
                for change in (dict(slots=2), dict(ctx=8192), dict(weights="repack"), dict(partial_prefix=True),
                               dict(tuned_ops=True), dict(ctx=4096, threads=4)):
                    with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                        list(bp.run(argparse.Namespace(**(args | change)), [], prefix_mode="reuse", prefix_window=8))
            resolve.assert_not_called()

    def test_dense_window_delivery(self):
        # The full window ends with the first document of the next
        # window. At EOF the last question can move up to join its group.
        docs = [1, 2, 1, 3, 2, 2, 1, 3, 1]
        lines = [json.dumps(dict(id=i%2, prompt=str(i))) for i in range(len(docs))]
        for name in ("qwen2.5-1.5b", "qwen3-4b"):
            for ctx in (2048, 4096):
                model = Path(local.MODEL_FILES[name])
                props, slots = pool(model)
                props["default_generation_settings"]["n_ctx"] = ctx
                slots[0].update(n_ctx=ctx, llmcpu_prefix_dense=name)
                shared = ctx - 256
                order, credits = [], []

                def request(route, payload=None):
                    if route == "/props":
                        return props
                    if route == "/slots":
                        return slots
                    if route == "/tokenize":
                        i = int(payload["content"])
                        return dict(tokens=[docs[i]]*shared + [10+i])
                    self.assertEqual(route, "/completion")
                    self.assertEqual(payload["id_slot"], 0)
                    self.assertIs(payload["cache_prompt"], bool(order))
                    i = payload["prompt"][-1] - 10
                    credits.append(shared if order and docs[order[-1]] == docs[i] else 0)
                    order.append(i)
                    return answer(shared+1, credits[-1]) | dict(content=str(i))

                args = argparse.Namespace(model=name, slots=1, weights="mapped", ctx=ctx, threads=3,
                                          mask=None, steps=4, raw=True)
                with self.subTest(name=name, ctx=ctx), patch.object(local, "resolve_model", return_value=model), \
                        patch.object(local, "cpu_options", return_value=(3, None)), patch.object(local, "running") as run:
                    run.return_value.__enter__.return_value.json.side_effect = request
                    replies = list(bp.run(args, lines, prefix_mode="reuse", prefix_window=5))
                    self.assertEqual(order, [0, 2, 3, 1, 4, 5, 6, 8, 7])
                    self.assertEqual(credits, [0, shared, 0, 0, shared, shared, 0, shared, 0])
                    self.assertEqual([(r["id"], r["response"]) for r in replies],
                                     [(i%2, str(i)) for i in range(len(docs))])

'''


def tests(text):
    text = once(text, '["--prefix-window", "4"], ["--answer-only"]',
                '["--prefix-window", "3"], ["--answer-only"]')
    text = once(text, '["--partial-prefix"], ["--prefix-window", "4"],',
                '["--partial-prefix"], ["--prefix-window", "65"],')
    text = once(text, '''                with self.assertRaisesRegex(ValueError, "input order"):
                    list(bp.run(args, [], prefix_mode="reuse", prefix_window=4))''',
                '''                self.assertEqual(list(bp.run(args, [], prefix_mode="reuse", prefix_window=4)), [])''')
    anchor = "    def test_dense_long_rejections(self):"
    return once(text, anchor, CASES + anchor)


def render(source):
    parts = []
    for path, edit in (("scripts/batch_prompts.py", launcher), ("tests/test_prefix_blocks.py", tests)):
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
    body = render(args.source)
    with args.output.open("xb") as f:
        f.write(body)
