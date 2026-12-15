"""Exercise worker handoffs without starting a server or reading a model."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_idle as idle


class Idle(unittest.TestCase):
    def test_switching_small_aliases_requests_parking_for_each_server(self):
        local = idle.local
        for others in ([], ["danube3-0.5b-q5", "qwen3-0.6b"]):
            names = ["smollm2-135m", *others]
            args = ["local.py", names[0], "--threads", "2", "--weights", "mapped"]
            if others:
                args.extend(["--keep-models", *others])
            with (patch.object(sys, "argv", args),
                  patch.object(local, "resolve_model", side_effect=lambda key: Path(local.MODEL_FILES[key])),
                  patch.object(local, "running", side_effect=lambda *a, **kw: nullcontext(
                      SimpleNamespace(setup=0.1, weights=kw["weights"]))) as launch,
                  patch.object(local, "interactive") as chat):
                local.main()
            self.assertEqual(list(chat.call_args.args[0]), names)
            self.assertEqual([call.kwargs["park_idle"] for call in launch.call_args_list],
                             [bool(others)] * len(names))
            self.assertTrue(all(not call.kwargs["grouped"] for call in launch.call_args_list))

    def test_parking_for_resident_linux_models_only(self):
        local = idle.local
        for platform, backend, server, preset, expected in (
                ("linux", "cpu", None, None, "1"), ("linux", "cpu", None, "0", "0"),
                ("linux", "stock", None, None, None), ("linux", "cpu", "custom", None, None),
                ("win32", "cpu", None, None, None)):
            env = {} if preset is None else {"LLMCPU_IDLE_PARK": preset}
            with (patch.object(sys, "platform", platform), patch.dict(os.environ, env, clear=True),
                  patch.object(local, "runtime", side_effect=RuntimeError("preflight")) as runtime,
                  self.assertRaisesRegex(RuntimeError, "preflight")):
                with local.running(Path("small.gguf"), backend, 2, 2048, server, park_idle=True):
                    self.fail("Unexpected launch")
            self.assertEqual(runtime.call_args.args[2].get("LLMCPU_IDLE_PARK"), expected)

    def test_controls(self):
        with patch.dict(os.environ, LLMCPU_IDLE_PARK="1", LLMCPU_SYNC="4", LLAMA_ARG_POLL="0"):
            for name in idle.MODES:
                env, extra = idle.policy(name)
                self.assertNotIn("LLMCPU_SYNC", env)
                self.assertNotIn("LLAMA_ARG_POLL", env)
                self.assertEqual(env["LLMCPU_IDLE_PARK"], "1" if name == "idle" else "0")
                self.assertEqual(extra, ("--poll", "0", "--poll-batch", "0") if name == "off" else ())

    def test_trace_rejects_control_and_partial_transitions(self):
        tokens = ["llmcpu delivered 8", "llmcpu delivered 9"]
        rows = [dict(case="alternating", timings=dict(predicted_n=2), tokens=[8, 9]) for _ in range(2)]

        def check(mode, events):
            return idle.check_log(SimpleNamespace(evidence=events), rows, mode, 2)

        events = [*tokens, idle.MARKER, *tokens]
        self.assertEqual(check("idle", events), 1)
        for control in ("default", "off"):
            self.assertEqual(check(control, tokens * 2), 0)
            with self.assertRaisesRegex(ValueError, "Unexpected idle"):
                check(control, events)
        with self.assertRaisesRegex(ValueError, "Missing"):
            check("idle", tokens * 2)
        with self.assertRaisesRegex(ValueError, "Unexpected idle"):
            check("idle", [tokens[0], idle.MARKER, tokens[1], *tokens])
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            check("idle", events[:-1] + ["llmcpu delivered 7"])

    def test_steady_and_alternating_accounting(self):
        args = SimpleNamespace(threads=2, batch_threads=2, model=Path("missing"), weights="repack",
                               inputs=2, steps=2, turns=4)
        def client(pid):
            return SimpleNamespace(pid=pid, checkpoints_disabled=True, weights="repack", evidence=[],
                batch=dict(mask="0x5", threads=2, strict=False), json=lambda *a: dict(tokens=[1, 4, 8]))

        def measure(c, ids, n, expected):
            self.assertEqual((ids, n, expected), ([4, 8], 2, 2))
            c.evidence.extend(["llmcpu delivered 5", "llmcpu delivered 2", idle.MARKER])
            return dict(tokens=[5, 2], timings=dict(predicted_n=2), wall_s=.125, ttft_s=.05, itl_max_ms=75.)

        launches = [nullcontext(client(i)) for i in (7, 8)]
        with (patch.object(idle.local, "running", side_effect=launches),
              patch.object(idle.local, "measure", measure),
              patch.object(idle.workers, "cpu_ticks", side_effect=range(10)) as ticks,
              patch.object(idle.workers, "check_affinity"),
              patch.object(idle.time, "sleep")):
            row = idle.launch(args, [0,2], "0x5", "idle", Path("unused"))
        self.assertEqual(row["handoffs"], [8, 3])
        self.assertEqual([t["server"] for t in row["alternating"]], [1,0,1,0])
        self.assertEqual([t.args[0] for t in ticks.call_args_list], [7,7,7,7,8,8,7,7,8,8])
        result = idle.summarize([dict.fromkeys(idle.MODES, row)], 100, 2)["idle"]
        self.assertEqual(result["idle_cpu_ms"], 10)
        summary = result["alternating"]
        self.assertEqual((summary["mean_inactive_cpu_ms"], summary["p95_ms"]), (10, 125))
        self.assertEqual((summary["stream_tokens_s"], summary["paired_vs_default"]), (16, 1))


if __name__ == "__main__":
    unittest.main()
