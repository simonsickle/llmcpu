"""Prepare the Linux short-question KV allocation policy in an isolated export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


POLICY = '''def short_chat_pages(args, q8, q4):
    """Use demand-zero KV only for short one-shot requests in the tested chat profiles."""
    # q8 and q4 were checked against pristine parser defaults. Worker
    # counts are available only after resolving the user's CPU settings.
    if (not (q8 or q4) or not args.tuned_ops or sys.platform != "linux" or
            args.ctx not in (4096, 8192) or args.steps > 512 or args.context_file or
            not args.prompt or len(args.prompt) > 128 or args.mask is not None or args.batch_mask is not None or
            args.threads not in ((3, 4) if q8 else (3,)) or args.batch_threads not in (None, args.threads) or
            (q8 and args.weights == "mapped")):
        return False
    if not hasattr(os, "uname") or os.uname().machine.lower() not in ("x86_64", "amd64"):
        return False
    if any(name.startswith(("LLMCPU_", "GGML_", "LLAMA_")) for name in os.environ):
        return False
    try:
        return len(args.prompt.encode("utf-8")) <= 128
    except UnicodeEncodeError:
        return False


'''


def launcher(text):
    # Reuse the Q8 package and option checks for explicit tuning too.
    text = once(text, '    """Consider only plain Linux chat with the packaged Q8_0 alias."""',
                '    """Check the plain Linux Q8_0 profile for automatic or explicit tuning."""')
    text = once(text, '"weights", "threads", "batch_threads", "mask"}',
                '"weights", "threads",\n             "batch_threads", "mask", "tuned_ops"}')
    text = once(text, 'def q4_decode_status(operators, evidence):',
                POLICY + 'def q4_decode_status(operators, evidence):')
    text = once(text, 'tuned_ops=False, tuned_decode=False, share_cores=None,',
                'tuned_ops=False, tuned_decode=False, kv_pages=False, share_cores=None,')
    text = once(text, '\n    if independent_alias is not None:\n',
                '''
    if kv_pages:
        env.setdefault("LLMCPU_KV_PAGES", "1")
    if independent_alias is not None:
''')
    text = once(text, 'Skip automatic AVX-512 attention in plain Linux qwen3-0.6b chat',
                'Skip automatic AVX-512 attention and KV paging in plain Linux qwen3-0.6b chat')
    text = once(text, '                        "For long Qwen3 conversations on AVX-512 VNNI, "',
                '''                        "Short Qwen questions on Linux x86-64 can use KV pages on demand "
                        "(up to 128 UTF-8 bytes, 512 output tokens and a 4096 or 8192 context). "
                        "For long Qwen3 conversations on AVX-512 VNNI, "''')
    text = once(text, "    models = {args.model: model, **others}",
                '''    kv_pages = short_chat_pages(args, auto_attention, tuned_decode)
    models = {args.model: model, **others}''')
    return once(text, '                share_cores=args.share_cores,\n',
                '                kv_pages=kv_pages, share_cores=args.share_cores,\n')


Q8_TEST = r'''    def test_short_chat_pages(self):
        with patch.object(os, "uname", create=True, return_value=SimpleNamespace(machine="x86_64")):
            for n in (3, 4):
                for ctx in ("4096", "8192"):
                    opts = ("--threads", str(n), "--batch-threads", str(n), "--ctx", ctx)
                    for mode in ("auto", "repack"):
                        for flags in ((), ("--tuned-ops",)):
                            result = self.run_chat(*opts, "--weights", mode, *flags, prompt="é"*64)
                            self.assertIs(result.kwargs["kv_pages"], True)
                    self.assertIs(self.run_chat(*opts, "--plain-ops").kwargs["kv_pages"], False)
            for options in (("--ctx", "2048"), ("--steps", "513"), ("--weights", "mapped"),
                            ("--batch-threads", "3"), ("--threads", "5"), ("--threads", "2"),
                            ("--mask", "0"), ("--batch-mask", "0x15"), ("--bench", "1"),
                            ("--context-file", __file__), ("--backend", "stock"),
                            ("--ubatch-size", "128"), ("--draft", "suffix")):
                with self.subTest(options=options):
                    self.assertIs(self.run_chat(*options, "--tuned-ops").kwargs["kv_pages"], False)
            for setting in (dict(prepared=True), dict(size=1), dict(platform="win32"), dict(prompt=None),
                            dict(prompt="é"*64+"a"), dict(prompt="a"*129), dict(prompt="\udc80"),
                            dict(env={"LLMCPU_KV_PAGES":"0"}), dict(env={"GGML_TEST":"1"}),
                            dict(env={"LLAMA_TEST":"1"})):
                with self.subTest(setting=setting):
                    self.assertIs(self.run_chat("--tuned-ops", **setting).kwargs["kv_pages"], False)
        with patch.object(os, "uname", create=True, return_value=SimpleNamespace(machine="aarch64")):
            self.assertIs(self.run_chat().kwargs["kv_pages"], False)

'''


DENSE_TEST = r'''    def test_page_policy_in_child_environment(self):
        key = "LLMCPU_KV_PAGES"
        with patch.object(sys, "platform", "linux"), \
                patch.object(os, "uname", create=True, return_value=SimpleNamespace(machine="x86_64")):
            for alias in (self.q2, self.q3):
                for mode in ("mapped", "auto"):
                    for ctx in ("4096", "8192"):
                        _, env = self.capture(alias, "--tuned-ops", "--weights", mode, "--ctx", ctx)
                        self.assertEqual(env[key], "1")
                for settings in (dict(workers=4), dict(prompt=None), dict(prompt="a"*129),
                                 dict(env={"GGML_TEST":"1"}), dict(env={"LLAMA_TEST":"1"}),
                                 dict(env={"LLMCPU_Q4_GEMV4":"0"})):
                    _, env = self.capture(alias, "--tuned-ops", **settings)
                    self.assertNotIn(key, env)
                self.assertNotIn(key, self.capture(alias, "--weights", "mapped")[1])
            for alias, mode in (("qwen3-0.6b", "repack"), (self.q2, "mapped"), (self.q3, "mapped")):
                for setting in ("0", "1"):
                    _, env = self.capture(alias, "--tuned-ops", "--weights", mode, env={key:setting})
                    self.assertEqual(env[key], setting)
            _, env = self.capture("qwen3-0.6b", "--weights", "repack")
            self.assertEqual(env[key], "1")
            _, env = self.capture("qwen3-0.6b", "--plain-ops", "--weights", "repack")
            self.assertNotIn(key, env)

'''


def tests(text):
    text = once(text, "                        self.assertEqual(auto.kwargs, dict(plain.kwargs, tuned_ops=True))",
                """                        self.assertIs(plain.kwargs["kv_pages"], False)
                        self.assertEqual(dict(auto.kwargs, kv_pages=False), dict(plain.kwargs, tuned_ops=True))""")
    text = once(text, '    def test_chat_controls_keep_original_operators(self):',
                Q8_TEST + '    def test_chat_controls_keep_original_operators(self):')
    text = once(text, 'def capture(self, alias, *options, prompt="hello", size=None, filename=None, env=None):',
                'def capture(self, alias, *options, prompt="hello", size=None, filename=None, env=None, workers=3):')
    text = once(text, '''                patch.object(local, "cpu_options", return_value=(3, None)), \\
                patch.object(local, "runtime", return_value=Path("server")),''',
                '''                patch.object(local, "cpu_options", return_value=(workers, None)), \\
                patch.object(local, "runtime", return_value=Path("server")),''')
    return once(text, "    def test_q4_chat_launch(self):", DENSE_TEST + "    def test_q4_chat_launch(self):")


def render(root):
    parts = []
    for path, edit in [("scripts/local.py", launcher), ("tests/test_desktop.py", tests)]:
        old = (root/path).read_bytes().decode()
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
