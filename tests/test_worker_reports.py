"""Drive both worker CLIs on in-memory server events, with no model or network."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_tune_workers as verify
import confirm_workers as confirm
import tune_workers as tune


MODEL, BINARY = ["b"*64, "c"*64], "d"*64
POOLS = {
    2: {"default": dict(threads=2, mask=None), "one_pool": dict(threads=1, mask=None)},
    3: {"default": dict(threads=4, mask=None), "one_pool": dict(threads=3, mask="0x15"),
        "split": dict(threads=3, mask="0x15", batch_threads=4, batch_mask="0x17", batch_min=128)},
    4: {"default": dict(threads=8, mask=None), "one_pool": dict(threads=16, mask="0x55555555"),
        "three_quarters": dict(threads=12, mask="0x555555"), "pinned": dict(threads=8, mask="0x5555")},
}


class WorkerReports(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.folder / "report.json"
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(redirect_stdout(StringIO()))
        files = [Path("mock-a"), Path("mock-b")]
        server = Path("mock-runner")
        for owner, key, value in (
            (tune.local, "resolve_model", lambda alias: files[0]),
            (tune.local, "runtime", lambda *a: server),
            (tune.local, "tuned_host", lambda: False),
            (tune.local, "running", self.serve),
            (tune.local, "measure", self.measure),
            (tune, "check_masks", lambda *a: None),
            (tune.weight_cache, "identity", lambda p: {"size": 19}),
            (tune.weight_cache, "shards", lambda model: files),
            (tune.weight_cache, "sha256", dict(zip([*files, server], [*MODEL, BINARY])).__getitem__),
        ):
            self.enterContext(patch.object(owner, key, value))

    @contextmanager
    def serve(self, model, backend, threads, **options):
        self.assertTrue(backend == "cpu" and options["record_ids"] and options["bench"])
        self.mode, = [name for name, config in self.plans.items() if config["threads"] == threads and
                      options.get("batch_threads") == config.get("batch_threads") and
                      all(options.get(k) == v for k, v in config.items() if k != "threads")]
        self.starts += 1
        self.lines = []
        batch = tune.local.batch_options(model, backend, threads, options["mask"],
                                         *(options.get(k) for k in ("batch_threads", "batch_mask", "batch_min")))
        client = SimpleNamespace(pid=42, setup=.1, weights="mapped", checkpoints_disabled=True, batch=batch,
                                 json=lambda *a: {"tokens": list(range(800))})
        yield client
        client.evidence = tune.local.trace_evidence(("\n".join(self.lines)+"\n").encode())

    def measure(self, client, ids, steps, expected):
        self.assertEqual(len(ids), expected)
        tokens = list(range(steps))
        if self.mode == "one_pool":
            if self.fault == "changed" and expected == 64:
                tokens[0] += 1
            if self.fault in ("prefix", "last") and steps == 64:
                tokens[0 if self.fault == "prefix" else -1] += 1
        self.lines.extend(f"llmcpu delivered {i}" for i in tokens)
        if self.fault == "stream":
            tokens[-1] += 1
        cost = self.costs.get(self.mode, 1.)
        return dict(tokens=tokens, ttft_s=cost/2, wall_s=cost, text="private content",
                    timings=dict(predicted_n=steps, prompt_n=expected, prompt_ms=500*cost, predicted_ms=500*cost))

    def collect(self, count, costs, *extra, confirmation=False, fault=None):
        self.plans, self.starts, self.fault, self.costs = POOLS[count], 0, fault, costs
        allowance = list(range({2: 2, 3: 5, 4: 32}[count]))
        entry = confirm if confirmation else tune
        argv = [entry.__name__, "offline", "--weights", "mapped", "--out", str(self.path), *extra]
        with patch.object(sys, "argv", argv), patch.object(tune, "plans", return_value=(self.plans, allowance)):
            entry.main()
        self.assertNotIn("private", self.path.read_text())
        return verify.read(self.path)

    def audit(self, report):
        return verify.audit(report, model=MODEL, binary=BINARY)

    def test_searches(self):
        for n, prices, winner, expected in (
            (2, {"one_pool": .8}, "one_pool", 12),
            (3, {"one_pool": .8, "split": .79}, "one_pool", 9),
            (3, {"one_pool": .9, "split": .75}, "split", 9),
            (4, {"pinned": .80, "three_quarters": .79, "one_pool": .95}, "pinned", 16),
            (4, {"pinned": .90, "three_quarters": .71}, "three_quarters", 16),
        ):
            report = self.collect(n, prices)
            self.assertEqual(self.starts, expected)
            self.assertEqual(self.audit(report)["selected"], winner)
            self.path.unlink()

    def test_changed_candidate(self):
        report = self.collect(4, {"one_pool": .50}, fault="changed")
        self.assertEqual(self.audit(report)["selected"], "default")
        self.assertEqual(report["stats"]["one_pool"]["changed_ids"], ["64"])
        with self.assertRaises(ValueError):
            verify.audit(report, require_all_ids=True)

    def test_search_corruption(self):
        report = self.collect(4, {"pinned": .8})
        self.audit(report)
        inconsistent = deepcopy(report)
        inconsistent["settings"]["pinned"]["mask"] = inconsistent["launcher"][-1] = "0xaaaa"
        for trial in inconsistent["rounds"]:
            trial["pinned"]["batch"]["mask"] = "0xaaaa"
        with self.assertRaisesRegex(ValueError, "Non-nested"):
            self.audit(inconsistent)
        for name, change in (
            ("wrong winner", lambda r: r.update(selected="default")),
            ("wrong flags", lambda r: r["launcher"].append("--raw")),
            ("wrong fingerprints", lambda r: r["model_sha256"].reverse()),
            ("worker mask", lambda r: r["settings"]["pinned"].update(mask="0x555555")),
            ("worker allowance", lambda r: r["available_cpus"].pop(0)),
            ("mask syntax", lambda r: r["settings"]["one_pool"].update(mask="0X55555555")),
            ("phase", lambda r: r["stats"]["pinned"]["paired_median"].update(predicted_ms=8.)),
            ("wrong wins", lambda r: r["stats"]["pinned"].update(wins=3)),
            ("boolean type", lambda r: r["stats"]["pinned"].update(qualified=1)),
            ("incomplete", lambda r: r["rounds"].pop()),
            ("launch order", lambda r: r["rounds"][0].update(default=r["rounds"][0].pop("default"))),
            ("wrong lengths", lambda r: r["input_lengths"].reverse()),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                altered = deepcopy(report)
                change(altered)
                self.audit(altered)
        for name, change in (
            ("ids", lambda s: s["requests"]["32"].update(output_sha256="a"*64)),
            ("input", lambda s: s["requests"]["64"].update(input_sha256="a"*64)),
            ("count", lambda s: s["requests"]["reset"]["timings"].update(predicted_n=3)),
            ("order", lambda s: s["requests"].update(warm=s["requests"].pop("warm"))),
            ("missing probe", lambda s: s["requests"].pop("reset")),
            ("batch", lambda s: s["batch"].update(min_tokens=128)),
            ("layout", lambda s: s.update(weights="repack")),
            ("time", lambda s: s["requests"]["248"].update(wall_s=math.nan)),
            ("first token", lambda s: s["requests"]["509"].update(ttft_s=5.)),
            ("privacy", lambda s: s.update(tokens=[1])),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                altered = deepcopy(report)
                change(altered["rounds"][1]["pinned"])
                self.audit(altered)

    def test_confirmations(self):
        for n, mode, repeat in ((3, "split", 2), (4, "three_quarters", 4)):
            report = self.collect(n, {mode: .80}, "--rounds", str(repeat), "--candidate", mode, confirmation=True)
            self.assertEqual(self.starts, 4*repeat)
            result = self.audit(report)
            self.assertEqual(result["candidate"], mode)
            self.assertEqual(result["ratios"]["64"]["58"]["median"]["wall"], 1.25)
            self.assertEqual(report["input_lengths"], [58, 192] if n == 3 else [58])
            positions = [[(k,m) for k,pair in r.items() for m in pair] for r in report["rounds"]]
            if repeat == 4:
                self.assertTrue(all(len(set(col)) == 4 for col in zip(*positions)))
            self.path.unlink()

    def test_confirmation_corruption(self):
        report = self.collect(2, {"one_pool": .9}, confirmation=True)
        for fault in ("prefix", "last", "order", "ratio", "binary", "third round"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                bad = deepcopy(report)
                pair = bad["rounds"][1]["64"]
                row = pair["one_pool"]["requests"]["58"]
                if fault == "prefix": row["prefix_sha256"] = "1"*64
                if fault == "last": row["output_sha256"] = "1"*64
                if fault == "order": pair["one_pool"] = pair.pop("one_pool")
                if fault == "ratio": bad["ratios"]["64"]["58"]["median"]["wall"] = 17.
                if fault == "binary": bad["binary_sha256"] = "0"*64
                if fault == "third round": bad["rounds"].append(bad["rounds"][0])
                self.audit(bad)
        self.path.unlink()
        for problem in ("prefix", "last", "stream"):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                self.collect(2, {}, confirmation=True, fault=problem)
            self.assertFalse(self.path.exists())

    def test_unpublished_after_errors(self):
        with self.assertRaises(SystemExit):
            self.collect(3, {}, "--rounds", "3", confirmation=True)
        self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError):
            self.collect(3, {}, "--candidate", "pinned", confirmation=True)
        self.assertFalse(self.path.exists())
        hashes = iter([{"size": 19}]*3 + [{"size": 23}]*3)
        with patch.object(tune.weight_cache, "identity", side_effect=hashes), self.assertRaises(ValueError):
            self.collect(2, {}, confirmation=True)
        self.assertFalse(self.path.exists())
        self.path.write_text("reserved")
        with self.assertRaises(SystemExit):
            self.collect(2, {}, confirmation=True)
        self.assertEqual(self.path.read_text(), "reserved")

    def test_audit_cli_and_duplicate_keys(self):
        self.collect(3, {"split": .75})
        other = self.folder / "second.json"
        self.path.rename(other)
        self.collect(3, {"one_pool": .8}, confirmation=True)
        cmd = ["audit_tune_workers", str(self.path), str(other), "--same-binary",
               "--model-sha256", MODEL[0], "--model-sha256", MODEL[1]]
        with patch.object(sys, "argv", cmd):
            verify.main()
            different = verify.read(other)
            different["binary_sha256"] = "1"*64
            other.write_text(json.dumps(different))
            with self.assertRaises(SystemExit):
                verify.main()
        for invalid in ('{"a":1,"a":2}', '{"a":NaN}'):
            other.write_text(invalid)
            with self.assertRaises(ValueError):
                verify.read(other)


if __name__ == "__main__":
    unittest.main()
