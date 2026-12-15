"""Check the width, positions, timings and CPU path in ordered graph traces."""
from pathlib import Path
import struct
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_avx2_routes as routes


class RouteTiming(unittest.TestCase):
    def run_trial(self, change="", grouped=True):
        header = bytes(4*routes.prefix) + struct.pack("<3i", 0x4c435055, 2, routes.steps)
        output = header + struct.pack("<2i2f", 0, 1, 0., 1.)*routes.steps
        trace = ["llmcpu Q4_K AVX2-FMA", "llmcpu verification order 15"]
        if grouped != (change == "dispatch"):
            trace.append("llmcpu Q4_K routed AVX2-FMA")
        for pos in range(routes.prefix, routes.prefix+routes.steps, 4):
            trace.append(f"llmcpu verification group {pos} 4 35")
        if change == "missing":
            trace.pop()
        if change == "order":
            trace[1] = "llmcpu verification order 7"
        if change == "position":
            trace[-1] = trace[-2]
        if change in ("nan", "0", "-5"):
            trace[-1] = trace[-1].replace(" 35", " " + change)
        proc = subprocess.CompletedProcess([], 0, output, "\n".join(trace).encode())
        with patch.object(routes.subprocess, "run", return_value=proc) as run:
            scores, times, _ = routes.trial("checker", "model", 3, 4, grouped)
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["LLMCPU_VNNI"], "0")
            self.assertEqual(env.get("LLMCPU_NO_PAIRS"), None if grouped else "1")
            self.assertEqual(scores["positions"], routes.steps)
            self.assertEqual(times, [35.]*8)

    def test_distinguish_modes(self):
        for grouped in (True, False):
            self.run_trial(grouped=grouped)
            for error in ("dispatch", "order", "missing", "position", "nan", "0", "-5"):
                with self.subTest(grouped=grouped, error=error), self.assertRaises(ValueError):
                    self.run_trial(error, grouped)

    def test_verify_all_scores_before_timing(self):
        values = [({"logits_sha256": h}, []) for h in ("original", "different")]
        with (patch.object(routes.bench, "check_logits", side_effect=values),
              patch.object(routes, "trial") as trial, self.assertRaisesRegex(ValueError, "Full scores")):
            routes.run(Path(__file__), Path(__file__), 3, 1)
        trial.assert_not_called()
