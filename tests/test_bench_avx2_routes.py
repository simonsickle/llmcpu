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
    def run_trial(self, change="", grouped=True, mapped=False):
        header = bytes(4*routes.prefix) + struct.pack("<3i", 0x4c435055, 2, routes.steps)
        output = header + struct.pack("<2i2f", 0, 1, 0., 1.)*routes.steps
        trace = ["llmcpu Q4_K AVX2-FMA", "llmcpu verification order 15"]
        if mapped:
            trace[0] = "llmcpu Q6_K dot AVX-512 VNNI"
            if change != "layout":
                trace.append("llmcpu checker repack disabled")
            trace.append("llmcpu Q4_K rows AVX-512 VNNI" if grouped != (change=="dispatch")
                         else "llmcpu Q4_K raw stock")
        elif grouped != (change == "dispatch"):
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
            scores, times, _ = routes.trial("checker", "model", 3, 4, grouped, mapped)
            env = run.call_args.kwargs["env"]
            if mapped:
                self.assertEqual(env["LLMCPU_RAW_Q4"], str(int(grouped)))
                self.assertEqual(env["LLMCPU_CHECK_ROW_MAJOR"], "1")
                self.assertEqual(env["LLMCPU_AVX512"], "1")
                self.assertNotIn("LLMCPU_NO_PAIRS", env)
            else:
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

    def test_mapped_requires_both_activation_and_layout(self):
        for grouped in (True, False):
            self.run_trial(grouped=grouped, mapped=True)
            for error in ("dispatch", "layout"):
                with self.assertRaises(ValueError):
                    self.run_trial(error, grouped, True)

    def test_verify_all_scores_before_timing(self):
        values = [({"logits_sha256": h}, []) for h in ("original", "different")]
        with (patch.object(routes.bench, "check_logits", side_effect=values),
              patch.object(routes, "trial") as trial, self.assertRaisesRegex(ValueError, "Full scores")):
            routes.run(Path(__file__), Path(__file__), 3, 1)
        trial.assert_not_called()

    def test_pair_order_alternates_for_each_width(self):
        for mapped in (False, True):
            path = Path(__file__)
            with (patch.object(routes.bench, "check_logits", return_value=({}, [])),
                  patch.object(routes, "trial", return_value=({}, [1.], []))):
                trials = routes.run(path, path, 3, 4, mapped)["trials_us"]
            for width in trials[0]:
                orders = [tuple(t[width]) for t in trials]
                self.assertEqual(orders.count(("separate", "grouped")), 2)
                self.assertEqual(orders.count(("grouped", "separate")), 2)
            self.assertEqual(len({next(iter(t)) for t in trials}), len(trials[0]))
