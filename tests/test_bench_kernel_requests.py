"""Exercise the mapped client benchmark without starting a server."""
import argparse
from contextlib import contextmanager, redirect_stdout
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_kernel_requests as bench


class RequestBenchmark(unittest.TestCase):
    def test_actual_product_is_required(self):
        for kernel, enabled, disabled in [
            ("q8-tile16", [bench.ROWS, bench.TILE], [bench.ROWS]),
            ("q8-avx2", [bench.Q8_ONE, bench.Q8_PROMPT], ["llmcpu Q8_0 stock"]),
            ("q5", [bench.Q5_ROW, "llmcpu Q5_K tiled AVX-512 VNNI 128x256 fma tail 2"], [bench.Q5_STOCK]),
        ]:
            self.assertEqual(bench.dispatch(kernel, "new", enabled), sorted(enabled))
            bench.dispatch(kernel, "off", disabled)
            for mode, bad in [("new", disabled), ("off", enabled), ("new", enabled[:1])]:
                with self.assertRaises(ValueError):
                    bench.dispatch(kernel, mode, bad)
        with self.assertRaises(ValueError):
            bench.dispatch("q8-avx2", "new", [bench.Q8_ONE, bench.Q8_PROMPT, bench.TILE])
        for stray in ("raw dot AVX-512 VNNI", "raw GEMV AVX2", "routed tiled AVX2",
                      "tiled AVX-VNNI 128x256 fma tail 2"):
            with self.subTest(stray=stray), self.assertRaises(ValueError):
                bench.dispatch("q5", "off", [bench.Q5_STOCK, "llmcpu Q5_K " + stray])
        with self.assertRaises(ValueError):
            bench.dispatch("q5", "new", [bench.Q5_ROW, "llmcpu Q5_K tiled AVX2 128x256 fma tail 2"])

    def test_isolated_settings(self):
        with patch.dict(os.environ, LLMCPU_STOCK="1", LLMCPU_VNNI="0", GGML_CPU_TILED_MM="0"):
            enabled = bench.settings("q5", "new")
            self.assertEqual({k for k in enabled if k.startswith(("LLMCPU_", "GGML_"))}, {"LLMCPU_AVX512"})
            off = bench.settings("q5", "off")
            self.assertEqual(off["LLMCPU_FOLD5"], off["LLMCPU_RAW_Q5"])
            self.assertEqual(off["LLMCPU_FOLD5"], "0")

    def drive(self, change=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / bench.local.EXE).write_bytes(b"server")
            model = root / "sample.gguf"
            model.write_bytes(b"abc")
            options = argparse.Namespace(kernel="q8-tile16", model=model, mask=5, threads=2, inputs=["64", "code"],
                                         warmup="32", steps=8, rounds=2, current=root, previous=None)

            @contextmanager
            def running(*args, **kwargs):
                events = [bench.ROWS]
                active = not os.getenv("LLMCPU_NO_Q8_TILE16")
                if active:
                    events.append(bench.TILE)
                yield argparse.Namespace(active=active, weights="mapped", checkpoints_disabled=True,
                                          setup=1., evidence=events)
                if change == "model":
                    model.write_bytes(b"longer")

            def measure(client, text, count, expected):
                self.assertIn(expected, (3, 32, 64))
                answer = dict(wall_s=2. if client.active else 3., ttft_s=1., visible_s=1., itl_p95_ms=0.,
                              itl_max_ms=0., timings=dict(prompt_ms=900., predicted_per_second=2.),
                              text="same", tokens=list(range(count)))
                if client.active and change in ("text", "tokens"):
                    answer[change] = "other" if change == "text" else [0] * count
                return answer

            with (patch.object(bench.local, "running", running),
                  patch.object(bench.local, "measure", measure),
                  patch.object(bench, "workload", side_effect=lambda _, case: (
                      "query", [3, 2, 1] if case == "code" or (case == "64" and change == "short")
                      else list(range(int(case))))),
                  redirect_stdout(io.StringIO())):
                return bench.run(options)

    def test_interleaved_and_paired(self):
        report = self.drive()
        self.assertEqual([list(r) for r in report["rounds"]], [["off", "new"], ["new", "off"]])
        self.assertEqual(report["summary"]["64"]["wall_s"]["paired_vs"]["off"], 1.5)
        self.assertEqual(report["answers"]["32"]["outputs"], 4)
        self.assertEqual(report["prompt_eligible"], ["64"])
        self.assertEqual(report["prompt_min_tokens"], 16)
        self.assertEqual(report["evidence_scope"], "server including warm-up")

    def test_warmup_cannot_be_the_only_eligible_prompt(self):
        with self.assertRaisesRegex(ValueError, "timed prompt"):
            self.drive("short")

    def test_changes_abort(self):
        for change in ("model", "text", "tokens"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.drive(change)


if __name__ == "__main__":
    unittest.main()
