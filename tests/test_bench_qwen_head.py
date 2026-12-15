"""Standalone BF16 head benchmark checks using small synthetic process logs."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_qwen_head as bench


class HeadTrials(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = SimpleNamespace(model=root/"secret.gguf", current=root/"qwen", previous=None,
                                    input=root/"prompts.ids", threads=1, steps=3, repeat=2, rounds=2)
        self.args.model.write_bytes(b"model")
        self.args.current.write_bytes(b"binary")
        self.args.input.write_text("10\n" + " ".join(["3"]*26) + "\n")
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(os, "sched_getaffinity", return_value={1,3}, create=True))
        self.order = []
        self.fault = ""

    def simulate(self, cmd, threads):
        self.assertEqual(threads, 1)
        self.assertIn("--profile", cmd)
        self.assertEqual(cmd[cmd.index("--group")+1], "24")
        mode = ("shadow" if "--shadow-head" in cmd else "screen" if "--screen-head" in cmd else
                "previous" if cmd[0] == self.args.previous else "full")
        self.order.append(mode)
        timed = self.order.count(mode) > 1
        greedy = mode == "screen"
        shadow = mode == "shadow"
        packed = 0 if greedy else 206177904
        if self.fault == "retained_pack" and greedy and timed:
            packed = 206177904
        if self.fault == "no_pack_" + mode:
            packed = 0
        if self.fault == "size_" + mode and (timed or shadow):
            packed += 64
        if self.fault == "bad_size" and not greedy:
            packed = 1088
        body = 545493568 + int(self.fault == "body" and greedy and timed)
        lines = ["initial_worker_cpus 3" if self.fault=="move" and greedy else "initial_worker_cpus 1",
                 f"threads=1 context=28 setup_s=0.4000 backend=lossless body_bytes={body} vocab_bytes={packed}"]
        output = []
        for i in range(4):
            tokens = [4, 1, i%2]
            if self.fault == "ids" and greedy and timed and i==3:
                tokens[-1] = 7
            if self.fault == "range":
                tokens[0] = 151936
            decode = 1. if greedy else 2.
            row = dict(trial=1+i//2, prompt_tokens=26 if i%2 else 1, streams=1, generated=3,
                       passes=3, drafts=0, accepted=0, hits=0, leaves=0, draft_model_tokens=0,
                       prefill_s=.2 if i%2 else 0., decode_s=decode, tps=3/decode, outputs=[tokens])
            if self.fault == "draft":
                row["draft_model_tokens"] = 1
            if self.fault == "time":
                row["decode_s"] = float("nan")
            output.append(json.dumps(row))
            passes = 3 if self.fault=="profile" or not i%2 else 5
            lines.append(f"passes={passes} logits_passes=3 ms_per_pass qkv=0.1000 vocab=1.5000")
        if shadow or greedy:
            kept = 101 if greedy and (self.fault=="preflight" or (timed and self.fault=="kept")) else 100
            plane = 151936 * (1536 + 16) if self.fault == "width" and greedy and timed else 138565632
            lines.append(f"head_screen={'shadow' if shadow else 'greedy'} plane_bytes={plane}")
            lines.append(f"head_storage={'packed' if shadow else 'mapped'}")
            lines.append(f"screen_rows=1823232 screen_kept={kept} screen_errors=0 screen_fallbacks=0")
            lines.append(f"screen_checked={1823232 if shadow else 0}")
        if self.fault == "changed":
            self.args.current.write_bytes(b"replacement")
        return "\n".join(output), lines, 6. if greedy else 10., 3000000000 if greedy else 2700000000

    def test_real_shadow_precedes_rotations(self):
        with patch.object(bench, "invoke", side_effect=self.simulate):
            report = bench.run(self.args)
        self.assertEqual(self.order, ["full","shadow","screen","full","screen","screen","full"])
        self.assertEqual(report["validation"]["shadow"]["screen"]["checked"], 151936*12)
        self.assertEqual(report["validation"]["shadow"]["screen"]["storage"], "packed")
        self.assertEqual(report["rounds"][0]["screen"]["screen"]["checked"], 0)
        self.assertEqual(report["rounds"][0]["screen"]["screen"]["storage"], "mapped")
        self.assertEqual(report["rounds"][0]["screen"]["packed_vocab_bytes"], 0)
        self.assertEqual(report["layout"]["full_packed_vocab_bytes"], 206177904)
        self.assertEqual(report["auxiliary_head_bytes"], dict(full=206177904, screen=138565632,
                                                              shadow=345351280, saved_by_screen=67612272))
        self.assertEqual(report["layout"]["worker_cpus"], [1])
        self.assertEqual(report["width"], 896)
        self.assertEqual(report["rounds"][0]["full"]["vocab_ms_per_token"], 2.)
        self.assertEqual(report["summary"]["paired_screen_over_full"]["decode_tps"],
                         dict(median_speedup=2., wins=2))
        self.assertEqual(report["summary"]["median_extra_peak_rss_bytes"], 300000000)
        outputs = [[[4, 1, 0]], [[4, 1, 1]]] * 2
        self.assertEqual(report["sha256"]["output"], hashlib.sha256(json.dumps(outputs).encode()).hexdigest())
        self.assertNotIn(str(self.args.model.parent), json.dumps(report))
        self.assertNotIn("secret", json.dumps(report))

    def test_validation_only_with_baseline(self):
        self.args.rounds = 0
        self.args.previous = self.args.current.with_name("old")
        self.args.previous.write_bytes(b"previous")
        with patch.object(bench, "invoke", side_effect=self.simulate):
            report = bench.run(self.args)
        self.assertEqual(self.order, ["previous","full","shadow","screen"])
        self.assertIn("previous", report["sha256"])
        self.assertEqual(report["rounds"], [])
        self.assertEqual(report["auxiliary_head_bytes"]["saved_by_screen"], 67612272)

    def test_reject_inconsistent_head_storage(self):
        for self.fault in ("retained_pack", "no_pack_shadow", "no_pack_full", "size_shadow",
                           "size_full", "bad_size", "width", "body"):
            self.order.clear()
            with self.subTest(self.fault), patch.object(bench, "invoke", side_effect=self.simulate), self.assertRaises(ValueError):
                bench.run(self.args)

    def test_reject_inactive_wrong_or_partial_shadow(self):
        lines = ["head_screen=shadow plane_bytes=138565632", "head_storage=packed",
                 "screen_rows=151936 screen_kept=42 screen_errors=0 screen_fallbacks=0",
                 "screen_checked=151936"]
        self.assertEqual(bench.screen_stats(lines, "shadow", 1)["checked"], 151936)
        for old, new in (("shadow","greedy"), ("packed","mapped"), ("138565632","32"), ("checked=151936","checked=0"),
                         ("rows=151936","rows=151935"), ("errors=0","errors=1"),
                         ("fallbacks=0","fallbacks=1"), ("kept=42","kept=0")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                bench.screen_stats([s.replace(old, new) for s in lines], "shadow", 1)
        for bad in ([], lines[1:], lines + lines, lines[:1] + lines[2:], lines + [lines[1]],
                    ["head_screen=disabled reason=unsupported_weights"]):
            with self.assertRaises(ValueError):
                bench.screen_stats(bad, "shadow", 1)
        with self.assertRaises(ValueError):
            bench.screen_stats(["head_storage=mapped"], "full", 1)
        with self.assertRaises(ValueError):
            bench.screen_stats([lines[0].replace("shadow","greedy"), "head_storage=mapped", *lines[2:]], "screen", 1)

    def test_reject_bad_requests_logs_or_changed_inputs(self):
        for self.fault in ("preflight","kept","move","range","ids","draft","profile","time","changed"):
            self.order.clear()
            with self.subTest(self.fault), patch.object(bench, "invoke", side_effect=self.simulate), self.assertRaises(ValueError):
                bench.run(self.args)
            if self.fault == "preflight":
                self.assertEqual(self.order, ["full","shadow","screen"])

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux reports per-child RSS in KiB")
    def test_process_accounting(self):
        out, lines, elapsed, rss = bench.invoke([sys.executable,"-B","-S","-c",
            "import os,sys;print(os.getenv('OMP_PROC_BIND'));print('log',file=sys.stderr)"], 1)
        self.assertEqual((out.strip(), lines), ("close", ["log"]))
        self.assertGreater(min(elapsed, rss), 0)


if __name__ == "__main__":
    unittest.main()
