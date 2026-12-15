"""Exercise the desktop ISA benchmark without model weights or AVX-512 hardware."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_avx512 as bench


# Each mock still runs in a fresh process, with the real env, pipes and arguments.
TOOL = r'''
import json, os, struct, sys
from pathlib import Path
args = sys.argv
def opt(k, default=None):
    return args[args.index(k)+1] if k in args else default

env = os.environ
assert "LLMCPU_Q4_TILES" not in env and env["LLMCPU_TRACE"] == "1"
folder, tool = Path(args[0]).parent.name, Path(args[0]).stem
avx2 = env.get("LLMCPU_VNNI") == "0"
if tool == "check-kquants":
    assert args[1:] == ["--features"] and (avx2 or env["LLMCPU_AVX512"] == "1")
    print(json.dumps(dict(AVX2=1, VNNI_512=int(not avx2), VNNI_VL=int(not avx2), AVX_VNNI=0)))
    sys.exit()

if avx2:
    assert folder == "cpu" and env["LLMCPU_STOCK"] == "0"
    mode = "avx2"
    print("llmcpu Q4_K AVX2-FMA\nllmcpu Q4_K_batch AVX2-FMA\nllmcpu Q6_K stock", file=sys.stderr)
elif folder == "cpu":
    mode = "stock" if env["LLMCPU_STOCK"] == "1" else env["LLMCPU_AVX512"]
else:
    mode = folder
if mode not in ("native","avx2"):
    print("llmcpu mapped /private/model.gguf", file=sys.stderr)
    print("llmcpu Q4_K " + ("stock" if mode in ("stock","base") else "AVX-VNNI"), file=sys.stderr)
if mode == "1":
    print("llmcpu Q4_K GEMV AVX-512 VNNI", file=sys.stderr)
if tool == "check-desktop-logits":
    assert mode != "native" and args[2:] == ["3","3"]
    sys.stdout.buffer.write(struct.pack("<3i", 0x4c435055, 2, 456))
    # Only the losing logit changes.
    changed = mode == "1" and "BAD_SCORE" in env
    sys.stdout.buffer.write(struct.pack("<2i2f", 0, 1, 0.5 if changed else 0., 1.) * 456)
else:
    assert tool == "llama-bench" and "--no-warmup" not in args
    assert opt("-C") == "0x15" and opt("--cpu-strict") == "1"
    assert opt("-o") == "jsonl" and opt("-ngl") == "0"
    for p, n in [(int(opt("-p")), 0), (0, int(opt("-n")))]:
        t = {"stock":4, "avx2":2, "256":2, "1":1, "base":5, "native":3}[mode]
        print(json.dumps(dict(model_filename=opt("-m"), n_prompt=p, n_gen=n, n_depth=0,
                              n_gpu_layers=0, n_threads=int(opt("-t")), backends="CPU",
                              cpu_mask=opt("-C"), cpu_strict=opt("--cpu-strict") == "1",
                              samples_ns=[0 if "BAD_SAMPLE" in env else t * 1000] * int(opt("-r")))))
'''


class Benchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "secret-00001-of-00002.gguf"
        self.model.write_bytes(b"first")
        (self.root / "secret-00002-of-00002.gguf").write_bytes(b"last")
        self.out = self.root / "results" / "trial.json"
        for directory in ("cpu", "base", "native"):
            folder = self.root / directory
            folder.mkdir()
            for tool in ("check-kquants", "check-desktop-logits", "llama-bench"):
                (folder / (tool + bench.EXE)).write_text(TOOL, encoding="utf-8")

    def invoke(self, *extra):
        args = ["bench_avx512.py", str(self.model), "--bin-dir", str(self.root/"cpu"),
                "--threads", "3", "--mask", "0x15", "--out", str(self.out), *extra]
        # Use the current interpreter to run the mocks on Windows too.
        start = subprocess.Popen
        with (patch.object(sys, "argv", args), patch.dict(os.environ, LLMCPU_Q4_TILES="3"),
              patch.object(subprocess, "Popen", lambda cmd, **kw: start([sys.executable, *cmd], **kw)),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            bench.main()

    def test_pairing_privacy_and_controls(self):
        self.invoke("--base-dir", str(self.root/"base"), "--native-dir", str(self.root/"native"),
                    "--repeats", "2")
        data = self.out.read_text(encoding="utf-8")
        self.assertNotIn("secret", data)
        self.assertNotIn("private", data)
        report = json.loads(data)
        self.assertEqual([s["sha256"] for s in report["shards"]],
                         [hashlib.sha256(a).hexdigest() for a in (b"first", b"last")])
        order = ["stock", "vnni256", "avx512", "base", "native"]
        self.assertEqual(report["parity"]["matching"], order[:-1])
        self.assertEqual(report["parity"]["logits"], 912)
        self.assertEqual(report["timing_only"], ["native"])
        self.assertEqual([list(r) for r in report["rounds_ns"]],
                         [order[i:]+order[:i] for i in range(5)])
        self.assertEqual(report["rounds_ns"][0]["avx512"]["decode"], [1000, 1000])
        self.assertEqual(report["prompt"]["median_paired_avx512_over"],
                         {"stock": 4, "vnni256": 2, "base": 5, "native": 3})
        self.assertNotEqual(report["prompt"]["median_tokens_s"], report["decode"]["median_tokens_s"])

    def test_changed_losing_score_stops_before_timing(self):
        with patch.dict(os.environ, BAD_SCORE="1"), patch.object(bench, "measure") as measure:
            with self.assertRaisesRegex(ValueError, "logits differ"):
                self.invoke()
            measure.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_include_avx2(self):
        self.invoke("--include-avx2", "--rounds", "1")
        report = json.loads(self.out.read_text())
        self.assertEqual(report["parity"]["matching"], ["stock", "avx2", "vnni256", "avx512"])
        self.assertEqual(report["prompt"]["median_paired_avx512_over"]["avx2"], 2)
        self.assertIn("llmcpu Q4_K AVX2-FMA", report["parity"]["evidence"]["avx2"])

    def test_only_avx2(self):
        self.invoke("--only-avx2", "--base-dir", str(self.root/"base"))
        report = json.loads(self.out.read_text())
        self.assertEqual(report["features"]["VNNI_512"], 0)
        self.assertEqual(report["parity"]["matching"], ["stock", "avx2", "base"])
        self.assertEqual(report["decode"]["median_paired_avx2_over"], {"stock":2, "base":2.5})
        self.assertNotIn("median_paired_avx512_over", report["decode"])

    def test_bad_dispatch(self):
        narrow = b"llmcpu Q4_K AVX-VNNI\nllmcpu VNNI encoding AVX-512VL"
        wide = narrow + b"\nllmcpu Q6_K dot AVX-512 VNNI"
        fallback = b"llmcpu Q4_K AVX2-FMA\n"
        for mode, trace in [("avx512", narrow), ("stock", narrow), ("vnni256", wide),
                            ("avx2", b"llmcpu Q4_K stock"), ("avx2", b"llmcpu F32 AVX2-FMA"),
                            ("avx2", fallback + wide), ("avx2", fallback + b"llmcpu Q4_K_batch stock"),
                            ("avx2", fallback + narrow), ("stock", fallback),
                            ("native", wide), ("base", b"")]:
            with self.assertRaises(ValueError):
                bench.evidence(mode, trace)

    def test_invalid_sample(self):
        with patch.dict(os.environ, BAD_SAMPLE="1"), self.assertRaisesRegex(ValueError, "samples"):
            self.invoke("--rounds", "1")
        self.assertFalse(self.out.exists())

    def test_mask_limits(self):
        with patch.object(os, "name", "posix"):
            self.assertEqual(bench.parse_mask(hex(1 << 511)), 1 << 511)
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.parse_mask(hex(1 << 512))
        with patch.object(os, "name", "nt"):
            self.assertEqual(bench.parse_mask(hex(1 << 63)), 1 << 63)
            with self.assertRaises(argparse.ArgumentTypeError):
                bench.parse_mask(hex(1 << 64))

    def test_ratios_are_paired_within_round(self):
        rounds = [dict(stock=dict(decode=[s]), avx512=dict(decode=[v]))
                  for s,v in [(10, 10), (30, 10), (40, 20)]]
        summary = bench.summarize(rounds, "decode", 1)
        self.assertEqual(summary["median_paired_avx512_over"]["stock"], 2)


if __name__ == "__main__":
    unittest.main()
