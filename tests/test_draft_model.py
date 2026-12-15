"""Offline command checks for the local two-model CPU experiment."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import local


class LocalDraft(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.model, self.draft = folder / "target.gguf", folder / "small file.gguf"
        self.model.touch()
        self.draft.touch()
        stack.enter_context(patch.dict(os.environ, {"LLMCPU_DRAFT_ADAPTIVE": "1"}, clear=True))
        stack.enter_context(patch.object(local, "runtime", return_value=Path(__file__)))
        stack.enter_context(patch.object(local, "tuned_host", return_value=False))
        sock = stack.enter_context(patch.object(local.socket, "socket"))
        sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 1)
        self.process = stack.enter_context(patch.object(local.subprocess, "Popen"))
        self.process.return_value.poll.return_value = None
        stack.enter_context(patch.object(local.Client, "request", side_effect=lambda *a, **kw: io.StringIO('{"status":"ok"}')))
        self.slots = stack.enter_context(patch.object(local.Client, "json",
            return_value=[dict(speculative=True, llmcpu_simple_kv=True)]))
        self.bench = stack.enter_context(patch.object(local, "benchmark", return_value={}))

    def command(self, *args):
        command = ["local.py", str(self.model), "write code", "--bench", "1", "--threads", "3",
                   "--mask", "0x15", "--draft-model", str(self.draft), *args]
        with patch.object(sys, "argv", command), contextlib.redirect_stderr(io.StringIO()), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            local.main()
            return json.loads(output.getvalue())

    def test_greedy_cpu_launch(self):
        for weights, count, extra in (("repack", 1, ()), ("mapped", 15, ("--weights", "mapped", "--draft-tokens", "15"))):
            result = self.command(*extra)
            self.assertEqual((result["draft"], result["draft_model"], result["draft_tokens"], result["weights"]),
                             ("simple", self.draft.name, count, weights))
            self.slots.assert_called_with("/slots")
            args = self.process.call_args.args[0]
            env = self.process.call_args.kwargs["env"]
            for key, value in {"--spec-type": "draft-simple", "--spec-draft-model": str(self.draft.resolve()),
                               "--spec-draft-n-max": str(count), "--spec-draft-sampling": "greedy",
                               "--spec-draft-device": "none", "--spec-draft-ngl": "0",
                               "--spec-draft-threads": "3", "--spec-draft-threads-batch": "3",
                               "--spec-draft-cpu-mask": "0x15", "--spec-draft-cpu-mask-batch": "0x15",
                               "--poll": "0", "--poll-batch": "0", "--spec-draft-poll": "0",
                               "--spec-draft-poll-batch": "0", "--ctx-checkpoints": "0",
                               "--ubatch-size": "512", "--spec-draft-n-ubatch": "512"}.items():
                self.assertEqual(args[args.index(key)+1], value)
            for flag in ("--offline", "--no-cache-prompt", "--no-context-shift", "--no-spec-draft-backend-sampling"):
                self.assertIn(flag, args)
            self.assertEqual("--no-repack" in args, weights == "mapped")
            self.assertEqual(env["LLMCPU_STABLE"], "15")
            for flag in ("GREEDY", "SIMPLE_REQUIRED", "SIMPLE_KV", "DRAFT_POOL", "TRACE_DRAFT", "STARTUP_PROBE"):
                self.assertEqual(env["LLMCPU_"+flag], "1")
            self.assertNotIn("LLMCPU_DRAFT_ADAPTIVE", env)
            self.assertNotIn("LLMCPU_INDEPENDENT", env)

    def test_reject_incompatible_launch_before_start(self):
        for extra in (("--draft-model", str(self.model)), ("--draft-model", "absent.gguf"),
                      ("--draft", "edit"), ("--draft-span", "2"), ("--draft-tokens", "0"),
                      ("--draft-tokens", "16"), ("--draft-recent",), ("--draft-scan",),
                      ("--batch-threads", "2"), ("--batch-mask", "1"), ("--ubatch-size", "128"),
                      ("--backend", "cuda"), ("--backend", "stock"), ("--server", "another"),
                      ("--weights", "adaptive"), ("--cache-document",), ("--think",), ("--schema", "file")):
            with self.subTest(extra=extra), self.assertRaises((ValueError, SystemExit)):
                self.command(*extra)
        with patch.dict(os.environ, {"LLMCPU_STABLE": "0"}), self.assertRaises(ValueError):
            self.command()
        self.process.assert_not_called()

    def test_stale_server_or_silent_fallback_never_receives_prompt(self):
        for slots in ([], [dict(speculative=True)], [dict(speculative=False, llmcpu_simple_kv=True)]):
            self.slots.return_value = slots
            with self.assertRaisesRegex(RuntimeError, "verified draft-model slot"):
                self.command()
        self.bench.assert_not_called()


if __name__ == "__main__":
    unittest.main()
