"""Check rollback benchmark pair order, ID guards and dispatch evidence."""
from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_probe as probe


class RollbackProbe(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(model=root/"model.gguf", threads=2, mask="0x5", ctx=1024,
                                    steps=3, weights="mapped", rounds=2)
        self.args.model.write_bytes(b"model")
        server = root/"server"
        server.write_bytes(b"server")
        self.enterContext(patch.object(probe.local, "runtime", return_value=server))
        self.enterContext(patch.object(probe.time, "perf_counter", return_value=3.0))
        self.enterContext(patch.dict(os.environ, LLMCPU_STOCK="1"))
        self.enterContext(redirect_stdout(io.StringIO()))
        self.order = []
        self.trace = True
        self.changed = False

        @contextmanager
        def runtime(*args, **kwargs):
            self.assertNotIn("LLMCPU_STOCK", os.environ)
            self.assertTrue(kwargs["one_shot"] and kwargs["bench"])
            enabled = os.environ["LLMCPU_STARTUP_PROBE"] == "1"
            self.order.append(enabled)
            log = [] if enabled or not self.trace else ["llmcpu qwen3 partial rollback, no probe"]
            yield SimpleNamespace(setup=0.5, started=0.0 if enabled else 1.0,
                                  weights=kwargs["weights"], checkpoints_disabled=True,
                                  evidence=log, json=lambda *a: {"tokens":[1]})

        def measure(*args, **kwargs):
            self.assertEqual(kwargs["expected"], 1)
            return dict(wall_s=1.0, ttft_s=0.25, tokens=[3, 4, 6 if self.changed and len(self.order)>2 else 5])
        self.enterContext(patch.object(probe.local, "running", side_effect=runtime))
        self.enterContext(patch.object(probe.local, "measure", side_effect=measure))

    def test_alternating_pairs(self):
        data = probe.run(self.args)
        self.assertEqual(self.order, [True, False, False, True])
        self.assertEqual(data["median_paired_speedup"]["finished_s"], 1.5)
        self.assertEqual(data["median_s"]["skip"]["first_s"], 1.25)
        self.assertEqual(os.environ["LLMCPU_STOCK"], "1")

    def test_no_false_speedups(self):
        self.trace = False
        with self.assertRaisesRegex(ValueError, "rollback"):
            probe.run(self.args)
        self.trace, self.changed = True, True
        self.order.clear()
        with self.assertRaisesRegex(ValueError, "Token IDs"):
            probe.run(self.args)
