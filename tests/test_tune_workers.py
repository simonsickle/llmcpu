"""Exercise worker counts, Linux masks, rotation and token checks without inference."""
from contextlib import contextmanager, redirect_stderr
import io
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tune_workers as tune


class WorkerTuning(unittest.TestCase):
    def choices(self, allowed, default, ceiling, platform="linux", tuned=False, failure=False):
        with (patch.object(sys, "platform", platform),
              patch.object(tune.local, "cpu_options", return_value=(default, None)),
              patch.object(tune.local, "tuned_host", return_value=tuned),
              patch.object(tune, "available", return_value=allowed),
              patch.object(tune, "representatives", side_effect=ValueError if failure else None, return_value=allowed),
              patch.object(tune.cpu_cache, "linux_worker_limit", side_effect=lambda n: min(n, ceiling))):
            return tune.plans(Path("model.gguf"))[0]

    def test_distinct_allowed_cores_and_l2_spread(self):
        cpus = [1, 3, 4, 5, 33]
        cores = {1: "2,00000002", 3: "8", 4: "10", 5: "20", 33: "2,00000002"}
        caches = [(2, 1 << 20, 64, 8, group) for group in ((1 << 33) | 10, 16, 32)]
        with (patch.object(sys, "platform", "linux"),
              patch.object(tune.cpu_cache, "topology", return_value=caches),
              patch.object(Path, "read_text", lambda path, **kw: cores[int(path.parts[-3][3:])])):
            self.assertEqual(tune.representatives(cpus), [1, 4, 5, 3])
            self.assertEqual(tune.representatives([4, 33]), [4, 33])
            cores[1] = "0"
            with self.assertRaises(ValueError):
                tune.representatives(cpus)

    def test_quotas_fallback_and_windows_count_only(self):
        allow = [0, 2, 4, 1, 3]
        options = self.choices(allow, 4, 4)
        self.assertEqual(options["one_pool"], dict(threads=3, mask="0x15"))
        self.assertEqual(options["split"], dict(threads=3, mask="0x15", batch_threads=4,
                                                batch_mask="0x17", batch_min=128))
        for allowed, fail in (([513, 516], False), (allow, True)):
            opts = self.choices(allowed, 2, 2, failure=fail)
            self.assertIsNone(opts["split"]["mask"])
            self.assertIsNone(opts["split"]["batch_mask"])
        self.assertEqual(list(self.choices([1], 1, 1)), ["default"])
        self.assertEqual(list(self.choices(allow, 4, 4, tuned=True)), ["default"])
        self.assertEqual(list(self.choices([], 8, 8, "win32")), ["default"])
        opts = self.choices(list(range(48)), 8, 48, "win32")
        self.assertEqual(opts["one_pool"], dict(threads=24, mask=None))
        self.assertEqual(opts["split"]["threads"], 8)
        self.assertIsNone(opts["split"]["batch_mask"])

    @unittest.skipUnless(sys.platform == "linux", "Linux scheduler API")
    def test_affinity_observed_on_worker_threads(self):
        opts = dict(threads=2, mask="0x5", batch_threads=3, batch_mask="0x15")
        ids = [{0, 2}, {0, 2}, {0, 2, 4}, {0, 2, 4}]
        with (patch.object(Path, "iterdir", return_value=[Path(str(i)) for i in range(4)]),
              patch.object(os, "sched_getaffinity", side_effect=lambda i: ids[i])):
            tune.check_masks(0, opts)
            ids[0], ids[2] = ids[2], ids[0]  # same counts, wrong final coordinator
            with self.assertRaises(ValueError):
                tune.check_masks(0, opts)
            ids[0], ids[2] = ids[2], ids[0]
            ids[0] = {0, 1}
            with self.assertRaises(ValueError):
                tune.check_masks(0, opts)

    def simulate(self, problem=None, repeats=3, modes=None, costs=None):
        args = SimpleNamespace(model=Path("/private/user.gguf"), steps=12, weights="auto",
                               rounds=repeats, out=Path("trial.json"))
        modes = modes or {"default": dict(threads=4), "one_pool": dict(threads=3),
                 "split": dict(threads=3, batch_threads=4, batch_min=128)}
        state = SimpleNamespace(sequence=0)

        @contextmanager
        def server(model, backend, threads, **options):
            self.assertTrue(options["record_ids"] and options["bench"])
            self.assertNotIn("LLMCPU_STOCK", os.environ)
            state.mode, = [name for name, plan in modes.items()
                           if plan["threads"] == threads and plan.get("mask") == options.get("mask")
                           and plan.get("batch_threads") == options.get("batch_threads")]
            state.sequence += 1
            state.request = 0
            state.trace = ["private trace"]
            batch = dict(threads=options.get("batch_threads", threads),
                         mask=options.get("batch_mask", options.get("mask")),
                         min_tokens=options.get("batch_min", 2), strict=problem == "batch")
            client = SimpleNamespace(setup=0.1, pid=7, checkpoints_disabled=True,
                                     weights="mapped", batch=batch,
                                     json=lambda *a: {"tokens": list(range(800))})
            yield client
            client.evidence = tune.local.trace_evidence(("\n".join(state.trace)+"\n").encode())

        def measure(client, ids, steps, expected):
            self.assertEqual(len(ids), expected)
            self.assertIn(expected, tune.workload(len(modes)))
            state.request += 1
            values = [7]*steps
            if problem == "count":
                values.pop()
            if state.mode == "three_quarters" and ((problem == "quarter" and expected == 64)
                    or (problem == "reset" and state.request == len(modes)+2)):
                values[0] += 1
            if problem == "reference" and state.mode == "default" and state.sequence > 1:
                values[0] += 1
            if problem == "ids" and state.mode == "split" and expected == 509:
                values[0] += 1
            state.trace.extend(f"llmcpu delivered {i}" for i in values)
            if problem == "stream":
                values[1] += 1
            if problem == "mask":
                state.trace.append("warn: failed to set affinity mask 0x99")
            scale = (costs or {"default": 1., "one_pool": .99, "split": .8}).get(state.mode, 1.)
            if isinstance(scale, list):
                scale = scale[(state.sequence-1)//len(modes)]
            if problem == "noise" and state.mode == "split":
                scale = .99
            if problem == "short" and state.mode == "split" and expected == 32:
                scale = 1.1
            prompt = 600*scale
            if state.mode == "split" and problem in ("generation", "prompt"):
                prompt = 300 if problem == "generation" else 650
            return dict(ttft_s=prompt/1000, wall_s=scale, tokens=values, text="private output",
                        timings=dict(predicted_n=steps, prompt_ms=prompt, predicted_ms=1000*scale-prompt,
                                     additional="private field"))

        with (patch.dict(os.environ, LLMCPU_STOCK="1"),
              patch.object(tune, "plans", return_value=(modes, [0, 1, 2, 3])),
              patch.object(tune.local, "running", server), patch.object(tune.local, "measure", measure),
              patch.object(tune.local, "runtime", return_value=Path("/private/server")),
              patch.object(tune.weight_cache, "identity", return_value={}),
              patch.object(tune.weight_cache, "sha256", return_value="digest"),
              patch.object(tune, "check_masks"), redirect_stderr(io.StringIO())):
            result = tune.run(args)
            self.assertEqual(os.environ["LLMCPU_STOCK"], "1")
            return result

    def test_rule_and_report(self):
        result = self.simulate()
        self.assertEqual([next(iter(t)) for t in result["rounds"]], ["default", "one_pool", "split"])
        self.assertEqual(result["selected"], "split")
        self.assertEqual(result["launcher"], ["--weights", "mapped", "--threads", "3",
                                              "--batch-threads", "4", "--batch-min", "128"])
        self.assertAlmostEqual(result["stats"]["split"]["paired_median"]["wall"], 1.25)
        self.assertNotIn("private", json.dumps(result))
        self.assertEqual(self.simulate(repeats=1)["selected"], "default")
        self.assertEqual(self.simulate(repeats=4)["selected"], "default")
        self.assertEqual(self.simulate(repeats=6)["selected"], "split")
        for kind, key in (("generation", "predicted_ms"), ("prompt", "prompt_ms"), ("short", "32")):
            trial = self.simulate(kind)
            candidate = trial["stats"]["split"]
            self.assertGreater(candidate["paired_median"]["wall"], 1.1)
            self.assertEqual(candidate["regressions"], [key])
            self.assertEqual(trial["selected"], "default")
        self.assertEqual(self.simulate("noise")["selected"], "default")
        changed = self.simulate("ids")
        self.assertEqual(changed["selected"], "default")
        self.assertEqual(changed["stats"]["split"]["changed_ids"], ["509"])
        for problem in ("reference", "stream", "mask", "batch", "count"):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                self.simulate(problem)

    def linux(self, siblings, domains, allowed=None, quota="max 100000"):
        # Mock the CPU files and the quota of a parent cgroup. The launcher's
        # real automatic count and quota implementation still run here.
        def read(path, **kwargs):
            if path.name == "cgroup":
                return "0::/guest/leaf\n"
            if path.name == "cpu.max":
                return quota if path.parent.name == "guest" else "max 100000"
            self.assertEqual(path.name, "thread_siblings")
            cpu = int(path.parts[-3][3:])
            return f"{siblings[cpu]:x}"

        cpus = set(range(len(siblings))) if allowed is None else set(allowed)
        caches = [(2, 1 << 20, 64, 8, mask) for mask in domains]
        with (patch.object(sys, "platform", "linux"),
              patch.object(tune.local, "tuned_host", return_value=False),
              patch.object(os, "cpu_count", return_value=len(siblings)),
              patch.object(os, "sched_getaffinity", return_value=cpus, create=True),
              patch.object(Path, "read_text", read),
              patch.object(tune.cpu_cache, "topology", return_value=caches)):
            return tune.plans(Path("guest.gguf"))[0]

    def smt_guest(self, **kw):
        masks = [3 << (i*2) for i in range(16)]
        return self.linux([mask for mask in masks for _ in range(2)], masks, **kw)

    def test_linux_smt_and_quota(self):
        modes = self.smt_guest()
        self.assertEqual(modes, {
            "default": {"threads": 8, "mask": None},
            "one_pool": {"threads": 16, "mask": "0x55555555"},
            "three_quarters": {"threads": 12, "mask": "0x555555"},
            "pinned": {"threads": 8, "mask": "0x5555"},
        })
        # Five visible vCPUs, singleton sibling masks and three L2 domains.
        quota = self.linux([1, 2, 4, 8, 16], [3, 12, 16], quota="400000 100000")
        self.assertEqual(quota, {
            "default": {"threads": 4, "mask": None},
            "one_pool": {"threads": 3, "mask": "0x15"},
            "split": {"threads": 3, "mask": "0x15", "batch_threads": 4,
                      "batch_mask": "0x17", "batch_min": 128},
        })
        # A disallowed first sibling cannot leak into either pool.
        odd = self.smt_guest(allowed=range(1, 32, 2))
        self.assertNotIn("pinned", odd)
        self.assertEqual(odd["three_quarters"], dict(threads=12, mask="0xaaaaaa"))
        self.assertEqual(odd["split"]["batch_mask"], "0xaaaaaaaa")
        limited = self.smt_guest(quota="790000 100000")
        self.assertEqual(limited["pinned"], dict(threads=8, mask="0x5555"))
        self.assertEqual(limited["split"]["batch_threads"], 8)
        self.assertNotIn("three_quarters", limited)
        self.assertEqual(list(self.smt_guest(quota="100000 100000")), ["default"])

    def test_balanced_four_pool_rotation_and_flags(self):
        modes = self.smt_guest()
        costs = {"one_pool": .95, "pinned": .9, "three_quarters": .75}
        report = self.simulate(repeats=None, modes=modes, costs=costs)
        self.assertEqual(report["input_lengths"], [32, 64, 248, 509])
        self.assertEqual(len(report["rounds"]), 4)
        self.assertEqual(report["selected"], "three_quarters")
        self.assertEqual(report["launcher"], ["--weights", "mapped", "--threads", "12", "--mask", "0x555555"])
        # Each setting and each request length occupies each position once
        # and has every other entry as immediate predecessor once.
        orders = [list(t) for t in report["rounds"]]
        lengths = [list(t["default"]["requests"])[1:-1] for t in report["rounds"]]
        for trial, expected in zip(report["rounds"], lengths):
            self.assertTrue(all(list(s["requests"]) == ["warm", *expected, "reset"] for s in trial.values()))
        for rows in (orders, lengths):
            self.assertTrue(all(len(set(col)) == 4 for col in zip(*rows)))
            self.assertEqual(len({pair for row in rows for pair in zip(row, row[1:])}), 12)
        self.assertEqual(self.simulate(repeats=3, modes=modes, costs=costs)["selected"], "default")
        for mode in modes:
            trial = self.simulate(repeats=4, modes=modes, costs={mode: .8})
            self.assertEqual(trial["selected"], mode)
            if mode != "default":
                self.assertEqual(trial["launcher"][-1], modes[mode]["mask"])

    def test_four_pool_tokens_and_noise(self):
        modes = self.smt_guest()
        for problem, case in (("quarter", "64"), ("reset", "reset")):
            data = self.simulate(problem, 4, modes, {"three_quarters": .6})
            self.assertEqual(data["selected"], "default")
            self.assertEqual(data["stats"]["three_quarters"]["changed_ids"], [case])
        costs = {"pinned": .80, "three_quarters": .79}
        noisy = self.simulate(repeats=4, modes=modes, costs=costs)
        self.assertTrue(noisy["stats"]["three_quarters"]["qualified"])
        self.assertEqual(noisy["selected"], "pinned")
        jitter = {"three_quarters": [.5, .9, 1.2, 1.01]}
        self.assertEqual(self.simulate(repeats=4, modes=modes, costs=jitter)["selected"], "default")
        self.assertEqual(self.simulate(costs={"one_pool": .8, "split": .79})["selected"], "one_pool")
