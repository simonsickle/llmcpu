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

    def test_q40_defaults_and_probe(self):
        with patch.dict(os.environ, LLMCPU_RAW_Q40="0", LLMCPU_Q40_PROMPT_256="1", LLMCPU_STOCK="1"):
            for kernel, var, value in (("q40-avx2", "LLMCPU_VNNI", "0"), ("q40-vnni256", "LLMCPU_AVX512", "256")):
                active = bench.settings(kernel, "new")
                self.assertEqual({k:v for k,v in active.items() if k.startswith("LLMCPU_")}, {var:value})
                self.assertEqual(bench.settings(kernel, "off"), dict(active, LLMCPU_Q40_PROMPT_256="0"))
        flags = b'{"AVX2":1, "AVX_VNNI":0, "VNNI_VL":0, "VNNI_512":0}'
        with patch.object(bench.subprocess, "check_output", return_value=flags), self.assertRaises(ValueError):
            bench.narrow_features("probe")

    def test_q50_defaults_and_products(self):
        with patch.dict(os.environ, LLMCPU_RAW_Q50="0", LLMCPU_Q50_PROMPT_256="1", LLMCPU_STOCK="1"):
            for kernel, var, value in (("q50-avx2", "LLMCPU_VNNI", "0"), ("q50-vnni256", "LLMCPU_AVX512", "256")):
                active = bench.settings(kernel, "new")
                self.assertEqual({k:v for k,v in active.items() if k.startswith("LLMCPU_")}, {var:value})
                self.assertEqual(bench.settings(kernel, "off"), dict(active, LLMCPU_Q50_PROMPT_256="0"))
        isa = "q50-vnni256"
        gemv = "llmcpu Q5_0 raw GEMV AVX-VNNI"
        strip = "llmcpu Q5_0 raw prompt AVX-VNNI"
        tile = bench.Q50_VL
        flags = dict(VNNI_VL=1, VNNI_512=1)
        for n, products in [(8, [strip]), (16, [tile]), (29, [tile, strip])]:
            events = [bench.VL, gemv] + products
            bench.dispatch(isa, "new", events, lengths=[n], features=flags)
            with self.assertRaises(ValueError):
                bench.dispatch(isa, "off", events, lengths=[n], features=flags)
            for s in events:
                with self.assertRaises(ValueError):
                    bench.dispatch(isa, "new", [x for x in events if x != s], lengths=[n], features=flags)
        bench.dispatch(isa, "off", [bench.VL, gemv], lengths=[29], features=flags)
        with self.assertRaises(ValueError):
            bench.dispatch(isa, "new", [gemv, strip], lengths=[8], features=dict(VNNI_VL=0, VNNI_512=0))

    def test_q40_actual_vex_and_evex(self):
        gemv = "llmcpu Q4_0 raw GEMV AVX-VNNI"
        strip = "llmcpu Q4_0 raw prompt AVX-VNNI"
        tile = "llmcpu Q4_0 3x8 mapped prompt AVX-512VL"
        def run(lengths, markers, vex, evex, mode="new"):
            flags = dict(AVX_VNNI=int(vex), VNNI_512=int(evex), VNNI_VL=int(evex and not vex))
            lines = markers + ([bench.VL] if flags["VNNI_VL"] else [])
            return bench.dispatch("q40-vnni256", mode, lines, lengths=lengths, features=flags)
        run([256], [gemv, strip], True, False)
        run([256], [gemv, tile], True, True)
        run([256], [gemv], False, True, "off")
        run([8], [gemv, strip], False, True)
        run([29], [gemv, strip, tile], False, True)
        run([517], [gemv, tile], False, True)
        for lengths, markers, vex, evex in [
            ([7], [gemv, strip], True, False), ([8], [gemv, tile], False, True),
            ([29], [gemv, tile], False, True), ([8, 256], [gemv, tile], True, True),
            ([256], [gemv, strip], True, True), ([256], [gemv, tile], True, False),
            ([256], [strip, tile], False, True), ([256], [gemv, tile + " extra"], False, True),
            ([256], [gemv, tile, "llmcpu Q4_0 raw stock"], False, True),
            ([256], [gemv, tile, "llmcpu Q4_0 raw GEMV AVX-512 VNNI"], False, True),
        ]:
            with self.subTest(lengths=lengths, markers=markers), self.assertRaises(ValueError):
                run(lengths, markers, vex, evex)
        for disabled in ([gemv, strip], [gemv, tile], ["llmcpu Q4_0 raw stock"]):
            with self.assertRaises(ValueError):
                run([256], disabled, False, True, "off")

    def drive(self, change=None, kernel="q8-tile16"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / bench.local.EXE).write_bytes(b"server")
            (root / "check-kquants").write_bytes(b"probe")
            model = root / "sample.gguf"
            model.write_bytes(b"abc")
            narrow = kernel in bench.NARROW
            options = argparse.Namespace(kernel=kernel, model=model, mask=5, threads=2, inputs=["64", "code"],
                                         warmup="4" if narrow else "32", steps=8, rounds=2, current=root, previous=None)

            @contextmanager
            def running(*args, **kwargs):
                events = [bench.ROWS]
                active = not os.getenv("LLMCPU_NO_Q8_TILE16")
                if narrow:
                    self.assertTrue(kwargs["record_ids"])
                    five = kernel in bench.Q50
                    block = "Q5_0" if five else "Q4_0"
                    active = ("LLMCPU_Q50_PROMPT_256" if five else "LLMCPU_Q40_PROMPT_256") not in os.environ
                    vnni = bench.NARROW[kernel] == "vnni256"
                    events = [f"llmcpu {block} raw GEMV " + ("AVX-VNNI" if vnni else "AVX2")]
                    if vnni:
                        events.append(bench.VL)
                    if active:
                        tile = bench.Q50_VL if five else bench.Q40_VL
                        events.append(tile if vnni else f"llmcpu {block} raw prompt AVX2-FMA")
                elif active:
                    events.append(bench.TILE)
                yield argparse.Namespace(active=active, weights="mapped", checkpoints_disabled=True,
                                          setup=1., evidence=events)
                if change == "model":
                    model.write_bytes(b"longer")

            def measure(client, text, count, expected):
                self.assertIn(expected, (3, 4, 32, 64))
                answer = dict(wall_s=2. if client.active else 3., ttft_s=1., visible_s=1., itl_p95_ms=0.,
                              itl_max_ms=0., timings=dict(prompt_ms=900., predicted_per_second=2.),
                              text="same", tokens=list(range(count)))
                if narrow:
                    answer["timings"].update(predicted_n=count, prompt_n=expected)
                    ids = list(range(count))
                    if change == "short_delivery":
                        ids.pop()
                    if change == "wrong_delivery":
                        ids.reverse()
                    client.evidence.extend(f"llmcpu delivered {i}" for i in ids)
                    if change == "cache":
                        answer["timings"]["cache_n"] = 1
                if client.active and change in ("text", "tokens"):
                    answer[change] = "other" if change == "text" else [0] * count
                return answer

            flags = b'{"AVX2":1, "AVX_VNNI":0, "VNNI_VL":1, "VNNI_512":1}'
            with (patch.object(bench.subprocess, "check_output", return_value=flags) as probe,
                  patch.object(bench.local, "running", running),
                  patch.object(bench.local, "measure", measure),
                  patch.object(bench, "workload", side_effect=lambda _, case: (
                      "query", [3, 2, 1] if case == "code" or (case == "64" and change == "short")
                      else list(range(int(case))))),
                  redirect_stdout(io.StringIO())):
                report = bench.run(options)
                if bench.NARROW.get(kernel) == "vnni256":
                    self.assertEqual(probe.call_args.kwargs["env"]["LLMCPU_AVX512"], "1")
                else:
                    probe.assert_not_called()
                return report

    def test_narrow_stream_and_delivery(self):
        for kernel in bench.NARROW:
            result = self.drive(kernel=kernel)
            self.assertEqual(result["sha256"]["off"], result["sha256"]["new"])
            self.assertEqual("probe" in result["sha256"], bench.NARROW.get(kernel) == "vnni256")
            self.assertEqual(result["prompt_eligible"], ["64"])
            self.assertEqual(result["prompt_min_tokens"], 8)
            self.assertEqual(result["answers"]["code"]["output_sha256"], bench.digest(list(range(8))))
            self.assertTrue(result["delivery_checked"])
            self.assertNotIn("llmcpu delivered", str(result))
            for change in ("wrong_delivery", "short_delivery", "text", "tokens", "cache", "short"):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    self.drive(change, kernel=kernel)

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
