"""Check row prediction accounting and instruction checks without serving a model."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_rows as rows


class RowRequests(unittest.TestCase):
    def test_instructions(self):
        array = json.dumps(rows.NAMES, indent=2)
        self.assertTrue(rows.correct("list", array))
        self.assertFalse(rows.correct("list", "```json\n" + array + "\n```"))
        self.assertFalse(rows.correct("list", json.dumps(rows.NAMES)))
        table = "\n".join(",".join(row) for row in rows.ROWS)
        self.assertTrue(rows.correct("csv", table))
        self.assertFalse(rows.correct("csv", table.replace("Bogotá", "Bogota")))
        self.assertTrue(rows.correct("copy", rows.PASSAGE))
        self.assertFalse(rows.correct("code", "\n".join(rows.NAMES)))
        self.assertTrue(rows.correct("near", "\n".join(reversed(rows.NAMES[:12]))))
        getters = "\n\n".join(f'def read_{n}(obj):\n    return obj["{n}"]' for n in rows.FIELDS)
        self.assertTrue(rows.correct("getters", getters))
        self.assertFalse(rows.correct("getters", getters.replace('["city"]', '["name"]')))
        self.assertFalse(rows.correct("getters", getters + "\nprint(1)"))

    def simulate(self, fault=None, rounds=1, budget=False, early=False):
        args = SimpleNamespace(threads=3, mask="0x15", model=Path(__file__), steps=256, rounds=rounds,
                               include_budget=budget, include_early=early)

        @contextlib.contextmanager
        def server(model, backend, threads, ctx, **options):
            self.assertEqual((backend, threads, options["mask"]), ("cpu", 3, "0x15"))
            self.assertEqual((options["batch_threads"], options["batch_mask"]), (3, "0x15"))
            self.assertTrue(options["bench"] and options["record_ids"] and options["one_shot"])
            self.assertEqual(os.environ["LLMCPU_STABLE"], "15")
            source = os.environ["LLMCPU_SOURCE"] == "1"
            if options["draft"]:
                self.assertEqual((options["draft"], options["draft_tokens"]), ("splice", 127))
            mode = "new" if source else "old" if options["draft"] else "direct"
            if os.environ.get("LLMCPU_LOOKUP_BUDGET") == "1":
                mode = "budget"
            self.assertEqual(os.environ["LLMCPU_ROW_PROBE"], os.environ["LLMCPU_COPY_REJOIN"])
            if os.environ["LLMCPU_ROW_PROBE"] == "1":
                self.assertEqual(mode, "new")
                mode = "early"
            evidence = ["llmcpu lookup budget"] if mode == "budget" and fault != "control" else []
            yield SimpleNamespace(mode=mode, checkpoints_disabled=True, evidence=evidence)

        def chat(client, messages, steps, **opts):
            self.assertFalse(opts["cache"] or opts["display"])
            self.assertEqual(len(messages), 1)
            prompt = messages[0]["content"]
            source = client.mode in ("new", "budget", "early")
            t = dict(prompt_n=4, predicted_n=3, cache_n=int(fault == "cache"))
            lines = client.evidence
            if source and prompt == rows.CASES["list"]:
                if (client.mode == "early" and fault != "missing") or fault == "early_leak":
                    lines.append("llmcpu row probe 5 candidate tokens")
                if client.mode == "budget":
                    lines.append("llmcpu lookup prefix 5 2 0 0")
                lines.extend(["llmcpu row forecast 5 candidate tokens", "llmcpu verification order 15",
                              "llmcpu verified batch 3"])
                t.update(draft_n=2, draft_n_accepted=1)
            if source and fault == "leak" and prompt == rows.QUESTION and lines:
                lines.append("llmcpu row forecast 8 candidate tokens")
            lines.extend(["llmcpu delivered 1", "llmcpu delivered 2"])
            if fault != "short":
                lines.append("llmcpu delivered 9" if source and fault == "digest" else "llmcpu delivered 3")
            return dict(text="Paris", finish="stop", timings=t, wall_s=2 if source else 1, ttft_s=.1)

        with (patch.object(rows.local, "running", server), patch.object(rows.local, "chat", chat),
              contextlib.redirect_stdout(io.StringIO())):
            return rows.run(args)

    def test_rotation_forecasts_and_slow_failures(self):
        report = self.simulate(rounds=3)
        self.assertEqual([next(iter(batch)) for batch in report["rounds"]], rows.MODES)
        self.assertFalse(report["answers"]["list"]["passed"])
        self.assertEqual(report["median_paired_new_over"]["list"]["direct"], .5)
        for batch in report["rounds"]:
            self.assertEqual(len(batch["new"]["list"]["forecasts"]), 1)
            self.assertFalse(batch["new"]["near"]["forecasts"])
            self.assertEqual(batch["new"]["list"]["accepted"], 1)

    def test_cost_control_evidence_and_rotation(self):
        data = self.simulate(rounds=4, budget=True)
        self.assertEqual([next(iter(r)) for r in data["rounds"]], [*rows.MODES, "budget"])
        trial = data["rounds"][0]["budget"]["list"]
        self.assertEqual((trial["lookup_proposed"], trial["lookup_kept"]), (5, 2))
        with self.assertRaisesRegex(ValueError, "budget"):
            self.simulate(fault="control", budget=True)

    def test_early_proposals(self):
        data = self.simulate(rounds=4, early=True)
        self.assertEqual([next(iter(r)) for r in data["rounds"]], [*rows.MODES, "early"])
        self.assertEqual(data["rounds"][0]["early"]["list"]["forecasts"][0],
                         "llmcpu row probe 5 candidate tokens")
        for fault in ("early_leak", "missing"):
            with self.assertRaisesRegex(ValueError, "early proposal"):
                self.simulate(fault=fault, early=True)

    def test_reject_missing_or_mismatched_ids_cache_reuse_and_state_leaks(self):
        for fault in ("digest", "short", "cache", "leak"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.simulate(fault)


if __name__ == "__main__":
    unittest.main()
