"""Prepare a CLI-only mapped Q4_K chat preset in a clean source export."""
from argparse import ArgumentParser
from difflib import unified_diff
from pathlib import Path


def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return text.replace(old, new)


def launcher(text):
    anchor = "def select_operators(model, backend, server, env):"
    text = once(text, anchor, '''def q4_chat_decode(parser, args, model):
    """Request four-row decoding only for explicit tuning of ordinary chat."""
    if not args.tuned_ops or args.model not in ("qwen2.5-1.5b", "qwen3-4b"):
        return False
    # Check untouched defaults before presets and proposal limits are resolved.
    plain = {"model", "prompt", "context_file", "steps", "ctx", "weights", "threads",
             "batch_threads", "mask", "batch_mask", "tuned_ops"}
    return (args.weights in ("auto", "mapped") and model.name == MODEL_FILES[args.model] and
            all(k in plain or v == parser.get_default(k) for k, v in vars(args).items()) and
            model.stat().st_size == fetch_desktop.SINGLE_FILE_BYTES[args.model])


def q4_decode_status(operators, evidence):
    if operators["LLMCPU_Q4_GEMV4"] != "1":
        return "Four-row Q4_K decoding was disabled by the environment."
    if "llmcpu Q4_K dense x4 AVX-512 VNNI" in evidence:
        return "Four-row Q4_K decoding ran on AVX-512 VNNI."
    return "Four-row Q4_K decoding was not observed."


''' + anchor)
    text = once(text, "            tuned_ops=False, share_cores=None,",
                "            tuned_ops=False, tuned_decode=False, share_cores=None,")
    anchor = '    if tuned_ops and model.name == MODEL_FILES["qwen3-4b"]:'
    text = once(text, anchor, '''    if tuned_decode:
        if (tuned_decode is not True or tuned_ops is not True or backend != "cpu" or server is not None or
                model.name not in (MODEL_FILES["qwen2.5-1.5b"], MODEL_FILES["qwen3-4b"]) or
                weights not in ("auto", "mapped") or create is not None or pack_dir is not None or
                independent_slots is not None or bench or draft or draft_model or prefix_dir or
                grouped or park_idle or grammar_rows or grammar_scan or think):
            raise ValueError("Four-row Q4_K tuning requires plain, mapped Qwen CPU chat.")
        weights = "mapped"
''' + anchor)
    anchor = "    operators = select_operators(model, backend, server, env) if tuned_ops else None"
    text = once(text, anchor, '''    # Qwen2.5 only adds decoding. Keep Qwen3's attention controls and
    # the shared benchmark and queue profiles unchanged.
    if tuned_decode and model.name == MODEL_FILES["qwen2.5-1.5b"]:
        operators = {}
    else:
        operators = select_operators(model, backend, server, env) if tuned_ops else None
    if tuned_decode:
        operators["LLMCPU_Q4_GEMV4"] = env.setdefault("LLMCPU_Q4_GEMV4", "1")''')
    anchor = '                        "For long Qwen3 conversations on AVX-512 VNNI, "'
    text = once(text, anchor, '''                        "In plain qwen2.5-1.5b and qwen3-4b chat, auto selects mapped weights "
                        "and requests four-row Q4_K decoding on AVX-512 VNNI. "
''' + anchor)
    anchor = '''    if args.schema_forecast:
        if (not args.schema or model.name not in FORECAST_MODELS or args.backend != "cpu" or'''
    text = once(text, anchor, '''    tuned_decode = q4_chat_decode(p, args, model)
    if args.tuned_ops and args.model == "qwen2.5-1.5b" and not tuned_decode:
        p.error("Qwen2.5 1.5B --tuned-ops needs plain bundled CPU chat, the packaged Q4_K_M "
                "model and --weights mapped or auto.")
''' + anchor)
    anchor = '                fast_prefill=args.fast_prefill, tuned_ops=args.tuned_ops, share_cores=args.share_cores,'
    text = once(text, anchor, '''                fast_prefill=args.fast_prefill, tuned_ops=args.tuned_ops, tuned_decode=tuned_decode,
                share_cores=args.share_cores,''')
    anchor = '            if instance.operators and instance.operators.get("LLMCPU_RAW_DEMAND") == "1":'
    return once(text, anchor, '''            if instance.operators and "LLMCPU_Q4_GEMV4" in instance.operators:
                print(f"{name} {q4_decode_status(instance.operators, instance.evidence)}", file=sys.stderr)
''' + anchor)


def tests(text):
    anchor = "class Pools(unittest.TestCase):"
    return once(text, anchor, r'''class TunedDenseChat(unittest.TestCase):
    q2 = "qwen2.5-1.5b"
    q3 = "qwen3-4b"
    key = "LLMCPU_Q4_GEMV4"

    def capture(self, alias, *options, prompt="hello", size=None, filename=None, env=None):
        class Package(type(Path())):
            def stat(self):
                return SimpleNamespace(st_size=local.fetch_desktop.SINGLE_FILE_BYTES[alias] if size is None else size)

        class Stop(Exception):
            pass

        model = Package(filename or local.MODEL_FILES[alias])
        argv = ["local.py", alias, *([prompt] if prompt else []), *options]
        with patch.object(sys, "argv", argv), patch.object(local, "resolve_model", return_value=model), \
                patch.dict(os.environ, env or {}, clear=True), patch.object(local, "tuned_host", return_value=False), \
                patch.object(local, "cpu_options", return_value=(3, None)), \
                patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(local.socket, "socket") as sock, \
                patch.object(local.subprocess, "Popen", side_effect=Stop) as start, \
                self.assertRaises(Stop):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
            local.main()
        start.assert_called_once()
        return start.call_args.args[0], start.call_args.kwargs["env"]

    def test_q4_chat_launch(self):
        for alias in (self.q2, self.q3):
            for prompt in (None, "hello"):
                for mode in ("mapped", "auto"):
                    with self.subTest(alias=alias, prompt=prompt, mode=mode):
                        cmd, env = self.capture(alias, "--tuned-ops", "--weights", mode, prompt=prompt)
                        self.assertEqual(cmd[cmd.index("--load-mode")+1], "mmap")
                        self.assertIn("--no-repack", cmd)
                        self.assertEqual(env[self.key], "1")
                        self.assertNotIn("LLMCPU_Q4_QUEUE", env)
                        self.assertNotIn("LLMCPU_Q6_GEMV", env)
                        if alias == self.q3:
                            for key, value in local.operator_profile(local.MODEL_FILES[alias]).items():
                                self.assertEqual(env[key], value)
                        else:
                            self.assertNotIn("LLMCPU_KV512", env)
            _, env = self.capture(alias, "--weights", "mapped")
            self.assertNotIn(self.key, env)

    def test_q4_chat_controls(self):
        for alias in (self.q2, self.q3):
            for overrides in ({self.key: "0"}, {"LLMCPU_AVX512": "0", "LLMCPU_VNNI": "0"},
                              {"LLMCPU_NO_PAIRS": "1"}, {"LLMCPU_NO_SGEMM": "1"}):
                _, env = self.capture(alias, "--tuned-ops", env=overrides)
                for key, value in overrides.items():
                    self.assertEqual(env[key], value)
        for options in (("--bench", "1"), ("--think",), ("--draft", "suffix"), ("--matrix-rows", "64")):
            _, env = self.capture(self.q3, "--tuned-ops", *options)
            self.assertNotIn(self.key, env)
            self.assertEqual(env["LLMCPU_FA512"], "1")
        _, env = self.capture(self.q3, "--tuned-ops", size=1)
        self.assertNotIn(self.key, env)
        invalid = [(opts, {}) for opts in (("--weights", "repack"), ("--backend", "stock"), ("--backend", "cuda"),
                                          ("--server", "other"), ("--bench", "1"), ("--draft", "suffix"))]
        invalid.extend([((), dict(size=1)), ((), dict(filename="unrelated.gguf"))])
        for options, changes in invalid:
            with self.subTest(options=options, changes=changes), patch.object(sys, "stderr", io.StringIO()) as log, \
                    self.assertRaises(SystemExit) as stop:
                self.capture(self.q2, "--tuned-ops", *options, **changes)
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("plain bundled CPU chat", log.getvalue())

    def test_q4_chat_is_separate_from_shared_profiles(self):
        q3 = Path(local.MODEL_FILES[self.q3])
        with patch.object(local, "runtime", return_value=Path("server")), \
                patch.object(local, "tuned_host", return_value=False), \
                patch.object(local.socket, "socket"), patch.dict(os.environ, {}, clear=True), \
                patch.object(local.subprocess, "Popen", side_effect=InterruptedError) as launch:
            with self.assertRaises(InterruptedError), local.running(q3, "cpu", 3, 2048, tuned_ops=True):
                self.fail("Unexpected server launch")
            self.assertNotIn(self.key, launch.call_args.kwargs["env"])
            launch.reset_mock()
            for changes in (dict(tuned_ops=False), dict(bench=True), dict(backend="stock"), dict(backend="cuda"),
                            dict(server="external"), dict(weights="repack"), dict(draft="suffix")):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    opts = dict(backend="cpu", threads=3, ctx=2048, tuned_ops=True, tuned_decode=True)
                    with local.running(q3, **(opts | changes)):
                        self.fail("Unexpected server launch")
            launch.assert_not_called()

    def test_q4_chat_status(self):
        marker = "llmcpu Q4_K dense x4 AVX-512 VNNI"
        self.assertEqual(local.q4_decode_status({self.key: "1"}, [marker]),
                         "Four-row Q4_K decoding ran on AVX-512 VNNI.")
        for evidence in ([], [marker+" unavailable"], ["llmcpu Q4_K raw GEMV AVX-512 VNNI"]):
            self.assertEqual(local.q4_decode_status({self.key: "1"}, evidence),
                             "Four-row Q4_K decoding was not observed.")
        self.assertEqual(local.q4_decode_status({self.key: "0"}, []),
                         "Four-row Q4_K decoding was disabled by the environment.")


''' + anchor)


def render(source):
    result = []
    for path, edit in (("scripts/local.py", launcher), ("tests/test_desktop.py", tests)):
        old = (source/path).read_bytes().decode()
        new = edit(old)
        if not new.endswith("\n") or old == new:
            raise ValueError(path)
        result.append(f"diff --git a/{path} b/{path}\n")
        result.extend(unified_diff(old.splitlines(True), new.splitlines(True), "a/"+path, "b/"+path))
    return "".join(result).encode()


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    data = render(args.source)
    with args.output.open("xb") as f:
        f.write(data)
