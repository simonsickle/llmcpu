"""Check Linux CPU worker comparisons without starting a model."""
import io
import os
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_barrier as barrier


class Barrier(unittest.TestCase):
    def test_launch_sends_exact_suffix_and_checks_delivered_ids(self):
        args = SimpleNamespace(threads=2, inherit=False, clipped=False, steps=4, inputs=8, weights="mapped", model=Path("model"))
        def tokenize(path, data):
            self.assertEqual(path, "/tokenize")
            self.assertFalse(data["add_special"])
            return dict(tokens=list(range(16)))

        def measure(c, ids, n, expected):
            self.assertEqual((ids, expected), (list(range(8, 16)), 8))
            return dict(timings=dict(predicted_n=n), tokens=list(range(n)), ttft_s=.2, wall_s=.3)

        client = SimpleNamespace(weights="mapped", pid=17, checkpoints_disabled=True,
            batch=dict(threads=2, mask="0x5", strict=False), json=tokenize,
            evidence=[f"llmcpu delivered {i}" for n in (3, 4) for i in range(n)])
        with (patch.object(barrier.local, "running", return_value=nullcontext(client)),
              patch.object(barrier.local, "measure", measure),
              patch.object(barrier, "check_affinity"),
              patch.object(barrier, "cpu_ticks", side_effect=[30,42,99,111])):
            self.assertEqual(barrier.launch(args, [0,2], "auto", "0x5")["cpu_ticks"], 12)
            with self.assertRaisesRegex(ValueError, "settings"):
                barrier.launch(args, [0,2], "auto", "0x25")
            client.evidence[-1] = "llmcpu delivered 20"
            with self.assertRaisesRegex(ValueError, "delivery"):
                barrier.launch(args, [0,2], "auto", "0x5")

    def test_clipped_mask_never_widens_taskset(self):
        self.assertEqual(barrier.requested_mask([0,2], False, False), "0x5")
        self.assertIsNone(barrier.requested_mask([1,700], True, False))
        with patch.object(Path, "read_text", return_value="0-2,4\n"):
            self.assertEqual(barrier.requested_mask([0,2], False, True), "0x25")
        for value in ("0-511", "0-2,700", "0-1", ""):
            with patch.object(Path, "read_text", return_value=value), self.assertRaises(ValueError):
                barrier.requested_mask([0,2], False, True)

    def test_server_affinity(self):
        tasks = [Path(str(i)) for i in (2, 3, 4)]
        with (patch.object(Path, "iterdir", return_value=tasks),
              patch.object(os, "sched_getaffinity", create=True) as mask):
            mask.side_effect = [{0,2}, ProcessLookupError(), {0,2}, {0,2}]
            barrier.check_affinity(2, [0, 2], 2)
            for masks in [[{0,2}, {0,2}, {1}], [{0}, {0,2}, {2}], [{0,2}, {0,2}, {0}, {0,2}]]:
                mask.side_effect = masks
                with self.assertRaises(ValueError):
                    barrier.check_affinity(2, [0,2], 2)

    def test_dispatch_and_inherited_environment(self):
        forced = ["llmcpu thread sync mode 4", "llmcpu thread sync spins 0"]
        auto = [*forced, "llmcpu thread sync automatic 3 workers 2 CPUs"]
        barrier.dispatch(auto * 2, "auto", 3, 2)
        marker = "llmcpu thread sync bound 3 workers 2 CPUs"
        barrier.dispatch(auto + [marker], "auto", 3, 2, clipped=True)
        barrier.dispatch(["llmcpu thread sync bound 2 workers 2 CPUs"], "auto", 2, 2, clipped=True)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            barrier.dispatch(auto, "auto", 3, 2, clipped=True)
        barrier.dispatch([], "auto", 2, 2)
        barrier.dispatch(forced, "park", 2, 2)
        for trace, mode in ((auto, "spin"), (auto, "park"), ([], "auto"), (forced, "auto"),
                            (auto + ["llmcpu thread sync spins 64"], "auto")):
            with self.assertRaises(ValueError):
                barrier.dispatch(trace, mode, 3, 2)
        with patch.dict(os.environ, LLMCPU_SYNC="3", LLMCPU_SYNC_SPINS="123", GGML_CPU_TILED_MM="1"):
            self.assertNotIn("LLMCPU_SYNC", barrier.settings("auto"))
            self.assertNotIn("LLMCPU_SYNC_SPINS", barrier.settings("spin"))
            self.assertNotIn("GGML_CPU_TILED_MM", barrier.settings("auto"))
            self.assertEqual(barrier.settings("park")["LLMCPU_SYNC_SPINS"], "0")

    def simulate(self, fault=None):
        args = SimpleNamespace(threads=3, inherit=False, clipped=False, steps=4, inputs=8, rounds=3,
                               model=Path("private.gguf"), weights="repack")

        def launch(a, cpus, mode, mask):
            self.assertEqual(mask, "0x5")
            return dict(input_sha256="test", output_sha256="different" if fault==mode else "answer",
                        wall_s={"auto":2, "spin":6, "park":3}[mode], cpu_ticks=5)
        with (patch.object(os, "sched_getaffinity", return_value={0, 2}, create=True),
              patch.object(os, "sysconf", return_value=100, create=True),
              patch.object(barrier.local, "runtime", return_value=Path("private")),
              patch.object(barrier.weight_cache, "shards", return_value=[args.model]),
              patch.object(barrier.weight_cache, "identity", return_value=1),
              patch.object(barrier.weight_cache, "sha256", return_value="hash"),
              patch.object(barrier, "launch", launch), redirect_stdout(io.StringIO())):
            return barrier.run(args)

    def test_order_totals_and_token_identity(self):
        result = self.simulate()
        self.assertEqual([list(group) for group in result["rounds"]],
                         [["auto","spin","park"], ["spin","park","auto"], ["park","auto","spin"]])
        self.assertEqual(result["summary"]["auto"], dict(cpu_s=.05, wall_s=2, paired_vs_spin=3, wins=3))
        self.assertNotIn("private", str(result))
        with self.assertRaisesRegex(ValueError, "Token stream"):
            self.simulate("park")
