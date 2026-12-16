"""Prepare the plain Qwen3 0.6B CPU chat candidate in an isolated export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def launcher(text):
    text = once(text, "def operator_profile(filename):", '''def automatic_qwen_chat(parser, args, model):
    """Consider only plain Linux chat with the packaged Q8_0 alias."""
    alias = "qwen3-0.6b"
    if (sys.platform != "linux" or args.model != alias or model.name != MODEL_FILES[alias] or
            args.ctx not in (2048, 4096, 8192) or args.weights not in ("auto", "mapped", "repack")):
        return False
    # Check untouched parser defaults so a new option, an explicit profile,
    # a benchmark or a reporting run cannot silently pick up this policy.
    plain = {"model", "prompt", "context_file", "steps", "ctx", "weights", "threads", "batch_threads", "mask"}
    if any(name not in plain and value != parser.get_default(name) for name, value in vars(args).items()):
        return False
    if any(name.startswith(("LLMCPU_", "GGML_", "LLAMA_")) for name in os.environ):
        return False
    return (model.stat().st_size == fetch_desktop.SINGLE_FILE_BYTES[alias] and
            (args.weights != "auto" or not weight_cache.directory(model).is_dir()))


def operator_profile(filename):''')
    text = once(text, '    p.add_argument("--tuned-ops", action="store_true",',
                '''    p.add_argument("--plain-ops", action="store_true",
                   help="Skip automatic AVX-512 attention in plain Linux qwen3-0.6b chat "
                        "(three or four workers, 2048, 4096 or 8192 positions). "
                        "Explicit environment switches still apply.")
    p.add_argument("--tuned-ops", action="store_true",''')
    text = once(text, '''    args = p.parse_args()
    model = resolve_model(args.model)''', '''    args = p.parse_args()
    if args.plain_ops and (args.tuned_ops or args.low_latency):
        p.error("Use --plain-ops without --tuned-ops or --low-latency.")
    model = resolve_model(args.model)
    auto_attention = automatic_qwen_chat(p, args, model)''')
    return once(text, '''    models = {args.model: model, **others}''', '''    # Request the same guarded kernels as --tuned-ops. Leave worker
    # selection, microbatch boundaries and weight layout unchanged.
    if auto_attention and args.threads in (3, 4) and args.batch_threads in (None, args.threads):
        args.tuned_ops = True
    models = {args.model: model, **others}''')


def tests(text):
    return once(text, "class ChatSession(unittest.TestCase):", r'''class AutomaticQwenChat(unittest.TestCase):
    def run_chat(self, *options, name="qwen3-0.6b", workers=4, prompt="How?", platform="linux",
                 filename=None, size=None, prepared=False, env=None):
        alias = "qwen3-0.6b"

        class Package(type(Path())):
            def stat(self):
                expected = local.fetch_desktop.SINGLE_FILE_BYTES[alias]
                return SimpleNamespace(st_size=expected if size is None else size)

        model = Package(filename or local.MODEL_FILES[alias])
        argv = ["local.py", name, *([prompt] if prompt else []), *options]
        # Stop at the real launch boundary, before a server or model is needed.
        class Launch(Exception):
            pass

        def choose(path, requested, mask):
            return (workers if requested is None else requested), mask

        with patch.object(sys, "argv", argv), patch.dict(os.environ, env or {}, clear=True), \
                patch.object(sys, "platform", platform), patch.object(local, "resolve_model", return_value=model), \
                patch.object(local, "cpu_options", side_effect=choose), patch.object(cache, "directory") as directory, \
                patch.object(local, "running", side_effect=Launch) as start, self.assertRaises(Launch):
            directory.return_value.is_dir.return_value = prepared
            local.main()
        start.assert_called_once()
        return start.call_args

    def test_default_chat_keeps_pools_layout_and_context(self):
        with patch.dict(os.environ, {"LLMCPU_KV512": "0"}):
            for prompt in (None, "What is a cache?"):
                for workers in (3, 4):
                    with self.subTest(prompt=prompt, workers=workers):
                        auto = self.run_chat(prompt=prompt, workers=workers)
                        plain = self.run_chat("--plain-ops", prompt=prompt, workers=workers)
                        explicit = self.run_chat("--tuned-ops", prompt=prompt, workers=workers)
                        self.assertEqual(auto, explicit)
                        self.assertIs(auto.kwargs["tuned_ops"], True)
                        self.assertIs(plain.kwargs["tuned_ops"], False)
                        self.assertEqual(auto.args, plain.args)
                        self.assertEqual(auto.kwargs, dict(plain.kwargs, tuned_ops=True))
                        self.assertEqual(auto.args[1:4], ("cpu", workers, 4096))
                        self.assertEqual(auto.kwargs["weights"], "auto")
                        self.assertIsNone(auto.kwargs["ubatch_size"])
                        self.assertIs(auto.kwargs["one_shot"], bool(prompt))
            self.assertEqual(os.environ["LLMCPU_KV512"], "0")
        for layout, ctx in (("repack", "2048"), ("mapped", "8192")):
            args = ["--threads", "3", "--batch-threads", "3", "--mask", "0x15", "--steps", "8",
                    "--weights", layout, "--ctx", ctx, "--context-file", __file__]
            auto = self.run_chat(*args, prepared=True)
            self.assertIs(auto.kwargs["tuned_ops"], True)
            self.assertEqual(auto, self.run_chat(*args, "--tuned-ops", prepared=True))
            self.assertEqual(auto.kwargs["weights"], layout)

    def test_chat_controls_keep_original_operators(self):
        for options in ("--plain-ops", "--bench 1", "--server custom", "--backend stock", "--backend cuda",
                        "--threads 2", "--threads 5", "--batch-threads 3", "--batch-mask 0x15", "--ctx 1024",
                        "--ctx 16384", "--ubatch-size 256", "--batch-min 8", "--weights resident", "--think",
                        "--draft suffix", "--schema " + str(Path(__file__).parent / "qwen/string-list.json")):
            with self.subTest(options=options):
                self.assertIs(self.run_chat(*options.split(maxsplit=1)).kwargs["tuned_ops"], False)
        for setting in (dict(workers=1), dict(workers=8), dict(prepared=True), dict(platform="win32"),
                        dict(size=1), dict(filename="other.gguf"), dict(name="qwen3-4b"), dict(name="granite-moe"),
                        dict(name=local.MODEL_FILES["qwen3-0.6b"])):
            with self.subTest(setting=setting):
                self.assertIs(self.run_chat(**setting).kwargs["tuned_ops"], False)

    def test_chat_environment_preserves_controls_and_explicit_requests(self):
        for key in ("LLMCPU_REPORT_COMMAND", "LLMCPU_AVX512", "LLMCPU_FA512_MASK", "LLMCPU_KV512",
                    "LLMCPU_TEST", "GGML_TEST", "LLAMA_TEST"):
            with self.subTest(key=key):
                self.assertIs(self.run_chat(env={key: "1"}).kwargs["tuned_ops"], False)
                self.assertIs(self.run_chat("--tuned-ops", env={key: "1"}).kwargs["tuned_ops"], True)
        self.assertIs(self.run_chat(env={"LLMCPU_FA512": "0"}).kwargs["tuned_ops"], False)
        for option in ("--tuned-ops", "--low-latency"):
            with self.subTest(option=option), patch.object(sys, "argv", ["local.py", "qwen3-0.6b", "--plain-ops", option]), \
                    patch.object(sys, "stderr", io.StringIO()) as err, patch.object(local, "resolve_model") as resolve, \
                    self.assertRaises(SystemExit) as stop:
                local.main()
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("--plain-ops", err.getvalue().splitlines()[-1])
            resolve.assert_not_called()


class ChatSession(unittest.TestCase):''')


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
