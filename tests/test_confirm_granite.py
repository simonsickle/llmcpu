"""Exercise the Granite confirmation CLI and real worker sampling checks without inference."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import confirm_granite as app
from confirm_granite import local, tune, weight_cache


class Confirmation(unittest.TestCase):
    def cli(self, problem="", *, workers=3, layout="mapped", rounds=6, error=False):
        model = Path(local.MODEL_FILES[app.MODEL])
        digest = local.fetch_desktop.PACKAGES[app.MODEL][2][model.name]
        launches = []

        @contextmanager
        def server(path, backend, threads, **options):
            self.assertEqual((path, backend, threads), (model, "cpu", workers))
            self.assertTrue(options["bench"] and options["record_ids"])
            self.assertEqual((options["ctx"], options["weights"]), (1024, layout))
            env = os.environ.copy()
            local.cpu_kernel_options(path, backend, env)
            self.assertEqual(env["LLMCPU_STOCK"], "0")
            self.assertNotIn("LLMCPU_AVX512", env)
            active = env.get(app.FLAG) == "1"
            launches.append(active)
            q4 = "Q4_Kx8" if layout == "repack" and problem != "layout" else "Q4_K"
            raw = "raw " if layout == "mapped" else ""
            lines = [f"llmcpu Q4_K {raw}GEMV AVX-512 VNNI", "llmcpu Q6_K dot AVX-512 VNNI",
                     "llmcpu Q8_K quantize AVX-512 VNNI"]
            if (active and problem != "old") or problem == "leak":
                lines.append(f"llmcpu Granite {q4} rows AVX-512 VNNI")
                if problem != "missing_q6":
                    lines.append("llmcpu Granite Q6_K rows AVX-512 VNNI")
            if problem == "avx2":
                lines = ["llmcpu Q4_K raw GEMV AVX2"]
            tokens = list(range(800))
            if active and problem == "inputs":
                tokens[-1] += 1
            client = SimpleNamespace(active=active, pid=1, setup=0.1, calls=0, log=lines, weights=layout,
                                     checkpoints_disabled=True, json=lambda *args: {"tokens": tokens},
                                     batch=local.batch_options(path, backend, threads, None))
            yield client
            client.evidence = lines if problem == "unobserved" else local.trace_evidence("\n".join(lines).encode())

        def measure(client, ids, steps, expected):
            self.assertEqual(len(ids), expected)
            client.calls += 1
            tokens = list(range(steps))
            text = "private completion"
            wall = 1.
            if client.active:
                wall = .80
                if problem == "flat":
                    wall = .99
                if problem == "order" and len(launches) in (3, 7):
                    wall = 1.01
                if problem == "regression" and expected == 128:
                    wall = 1.08
                if (problem == "ids" and expected == 509) or (problem == "reset" and client.calls == 5):
                    tokens[-1] += 2
                if problem == "text" and expected == 128:
                    text += "!"
            if problem == "unstable" and len(launches) == 4:
                tokens[0] += 1
            client.log.extend(f"llmcpu delivered {v}" for v in tokens)
            if problem == "stream":
                tokens[1] += 1
            first = .1 if client.active and problem == "decode" else .4*wall
            return dict(tokens=tokens, text=text, wall_s=wall, ttft_s=first,
                        timings=dict(predicted_n=steps, prompt_ms=first*1000, predicted_ms=(wall-first)*1000))

        out, err = StringIO(), StringIO()
        with (TemporaryDirectory() as folder, redirect_stdout(out), redirect_stderr(err),
              patch.dict(os.environ, LLMCPU_GRANITE_ROWS="1", LLMCPU_STOCK="1", LLMCPU_AVX512="0"),
              patch.object(local, "resolve_model", lambda alias: model),
              patch.object(local, "runtime", lambda *args: Path("server")),
              patch.object(local, "running", server), patch.object(local, "measure", measure),
              patch.object(tune, "available", lambda: list(range(5))),
              patch.object(weight_cache, "sha256", lambda p: digest if p == model and problem != "gguf" else "a"*64),
              patch.object(weight_cache, "identity", lambda p: int(bool(launches) and problem == "changed"))):
            report = Path(folder) / "result.json"
            argv = ["--threads", str(workers), "--weights", layout, "--rounds", str(rounds), "--out", str(report)]
            if error:
                with self.assertRaises(SystemExit) as exc:
                    app.main(argv)
                self.assertEqual(exc.exception.code, 2)
                self.assertFalse(report.exists())
                self.assertNotIn("scripts/local.py", out.getvalue())
                return err.getvalue()
            app.main(argv)
            self.assertEqual(os.environ["LLMCPU_STOCK"], "1")
            self.assertEqual(os.environ[app.FLAG], "1")
            self.assertNotIn("private completion", report.read_text())
            self.assertEqual(launches, [order for i in range(rounds) for order in (bool(i%2), not i%2)])
            return json.loads(report.read_text()), out.getvalue()

    def test_qualified_both_layouts(self):
        for n, layout in ((2, "mapped"), (3, "mapped"), (4, "repack")):
            doc, out = self.cli(workers=n, layout=layout)
            self.assertTrue(doc["stats"]["qualified"])
            self.assertAlmostEqual(doc["stats"]["paired_median"]["wall"], 1.25)
            self.assertIn("LLMCPU_GRANITE_ROWS=1 python3 scripts/local.py granite-moe", out)
            self.assertIn('cmd.exe /d /c "set LLMCPU_GRANITE_ROWS=1&&python scripts/local.py granite-moe', out)
            self.assertEqual(out.count(f"--threads {n} --weights {layout} --ctx 1024 --steps 32"), 2)
            for i, trial in enumerate(doc["rounds"]):
                self.assertEqual(list(trial), ["rows", "usual"] if i%2 else ["usual", "rows"])
                self.assertEqual(list(trial["rows"]["requests"])[1:-1],
                                 [["32","128","509"],["128","509","32"],["509","32","128"]][i%3])
                self.assertEqual(trial["usual"]["requests"]["509"]["text_sha256"],
                                 trial["rows"]["requests"]["509"]["text_sha256"])
                self.assertEqual(len(trial["rows"]["markers"]), 5)

    def test_noise_order_and_regressions(self):
        for reason, message in (("flat","too small"),("order","orders"),("regression","128_wall"),
                                ("decode","after_first"),("short","incomplete rotation")):
            with self.subTest(reason=reason):
                doc, out = self.cli(reason, rounds=2 if reason=="short" else 6)
                self.assertFalse(doc["stats"]["qualified"])
                self.assertIn(message, out)
                self.assertIn("Leave LLMCPU_GRANITE_ROWS unset", out)
                self.assertNotIn("scripts/local.py", out)

    def test_old_servers_and_unsupported_dispatch(self):
        for reason in ("old", "missing_q6", "layout", "leak"):
            with self.subTest(reason=reason):
                self.assertIn("Rebuild the bundled server", self.cli(reason, layout="repack", error=True))
        self.assertIn("AVX-512 VNNI", self.cli("avx2", error=True))
        self.assertIn("Missing CPU dispatch", self.cli("unobserved", error=True))
        for n in (1, 5):
            self.cli(workers=n, error=True)

    def test_answer_and_machine_drift(self):
        for reason in ("ids", "inputs", "text", "reset", "stream", "unstable", "changed", "gguf"):
            with self.subTest(reason=reason):
                self.assertIn("Leave LLMCPU_GRANITE_ROWS unset", self.cli(reason, error=True))


if __name__ == "__main__":
    unittest.main()
