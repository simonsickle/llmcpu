"""Exercise the optional profiler on small-model aliases without launching a server."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import profile_desktop as profile


class ProfileOptions(unittest.TestCase):
    def test_mapped_profile_and_context_boundary(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        args = ["profile_desktop.py", "gpt-oss-20b", "--weights", "mapped", "--threads", "3",
                "--mask", "0x15", "--inputs", "4094", "--outputs", "2", "--out", str(out)]
        path = Path(profile.MODEL_FILES["gpt-oss-20b"])
        events = []

        @contextmanager
        def server(model, engine, threads, ctx, **kwargs):
            self.assertEqual((model, engine, threads, ctx), (path, "cpu", 3, 4096))
            self.assertEqual((kwargs["weights"], kwargs["mask"]), ("mapped", "0x15"))
            self.assertTrue(kwargs["profile"] and kwargs["bench"])
            yield SimpleNamespace(reset_profile=lambda: events.append("reset"),
                                  evidence=["llmcpu profile 4094 weights=2048 MUL_MAT_ID/mxfp4=34",
                                            "llmcpu profile 1 weights=64 MUL_MAT/q8_0=8"],
                                  batch={}, checkpoints_disabled=True, weights="mapped")

        def measure(client, prompt, count, expected):
            self.assertEqual(expected, 4094)
            events.append(count)
            return dict(tokens=[2]*count)

        with (patch.object(sys, "argv", args), patch.object(profile, "resolve_model", return_value=path),
              patch.object(profile, "running", server), patch.object(profile, "measure", measure),
              patch.object(profile, "workload", return_value=("test", [1]*4094)),
              redirect_stdout(io.StringIO())):
            profile.main()
            with self.assertRaises(FileExistsError):
                profile.main()
        self.assertEqual(events, [2, "reset", 2])
        row = json.loads((out / "gpt-oss-20b-cpu.json").read_text())
        self.assertEqual(row["weights"], "mapped")
        self.assertEqual(row["warmup_tokens"], 2)
        self.assertEqual(row["phases"]["decode"]["by_operator_us"], {"MUL_MAT/q8_0": 8})
