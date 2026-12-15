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


CUDA_LOG = """llama-bench: benchmark 1/2: starting
llama_prepare_model_devices: using device CUDA0 (NVIDIA Test GPU) (private:00) - 4096 MiB free
load_tensors: layer   0 assigned to device CUDA0, is_swa = 0
load_tensors: layer   1 assigned to device CUDA0, is_swa = 0
load_tensors: offloaded 2/2 layers to GPU
load_tensors:        CUDA0 model buffer size =   456.70 MiB
sched_reserve:      CUDA0 compute buffer size =    64.00 MiB
llama-bench: benchmark 1/2: warmup prompt run
llama-bench: benchmark 1/2: prompt run 1/2
ggml_backend_cuda_graph_compute: CUDA graph warmup complete
llama-bench: benchmark 1/2: prompt run 2/2
llama-bench: benchmark 2/2: starting
sched_reserve:      CUDA0 compute buffer size =    32.00 MiB
llama-bench: benchmark 2/2: warmup generation run
llama-bench: benchmark 2/2: generation run 1/2
CUDA Graph id 2 reused
llama-bench: benchmark 2/2: generation run 2/2
"""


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
    vex = env.get("Q40_CPU") in ("vex", "dual")
    wide = not avx2 and env.get("Q40_CPU") != "vex"
    print(json.dumps(dict(AVX2=1, VNNI_512=int(wide), VNNI_VL=int(wide and not vex), AVX_VNNI=int(vex))))
    sys.exit()

mapped = env.get("LLMCPU_CHECK_ROW_MAJOR") == "1" or opt("--repack") == "0"
if avx2:
    assert folder == "cpu" and env["LLMCPU_STOCK"] == "0"
    mode = "avx2"
    if not mapped:
        print("llmcpu Q4_K AVX2-FMA\nllmcpu Q4_K_batch AVX2-FMA\nllmcpu Q6_K stock", file=sys.stderr)
elif folder == "cpu":
    mode = "stock" if env["LLMCPU_STOCK"] == "1" else env["LLMCPU_AVX512"]
else:
    mode = folder
if mode == "upstream":
    assert "LLMCPU_STOCK" not in env and tool == "check-desktop-logits"
    print("llmcpu checker upstream b13171", file=sys.stderr)
elif mode not in ("native","avx2","cuda"):
    print("llmcpu mapped /private/model.gguf", file=sys.stderr)
    print("llmcpu Q4_K " + ("stock" if mode in ("stock","base") else "AVX-VNNI"), file=sys.stderr)
if mode == "1":
    print("llmcpu Q4_K GEMV AVX-512 VNNI", file=sys.stderr)
if env.get("Q8_ONE") and mode in ("stock", "avx2", "256", "1"):
    assert mapped
    marker = "stock"
    if mode == "avx2":
        assert env["LLMCPU_Q8_PROMPT_AVX2"] == "1"
        print("llmcpu Q8_0 prompt AVX2-FMA", file=sys.stderr)
        if env["LLMCPU_Q8_ONE_AVX2"] == "1":
            marker = "GEMV AVX2-FMA"
    elif mode == "256":
        marker = "GEMV AVX-VNNI" if env["LLMCPU_Q8_ONE_VNNI"] == "1" else "GEMV sequential AVX-VNNI"
    elif mode == "1":
        marker = "GEMV AVX-512 VNNI"
    print("llmcpu Q8_0 " + marker, file=sys.stderr)
    grain = env.get("LLMCPU_Q8_ONE_GRAIN", "0")
    if grain != "0" and tool != env.get("Q8_SKIP_QUEUE"):
        print("llmcpu Q8_0 GEMV queue grain " + grain, file=sys.stderr)
if mapped and mode in ("avx2", "256", "1"):
    isa = {"avx2":"AVX2", "256":"AVX-VNNI", "1":"AVX-512 VNNI"}[mode]
    if env.get("BLOCK32") == "Q4_0":
        if env.get("LLMCPU_RAW_Q40") == "0":
            assert "LLMCPU_Q40_PROMPT_256" not in env
            print("llmcpu Q4_0 raw stock", file=sys.stderr)
        else:
            print(f"llmcpu Q4_0 raw GEMV {isa}", file=sys.stderr)
            if mode == "1":
                print("llmcpu Q4_0 raw rows AVX-512 VNNI", file=sys.stderr)
                if not (env.get("NO_TILE") and tool == "llama-bench"):
                    print("llmcpu Q4_0 raw prompt AVX-512 VNNI", file=sys.stderr)
                if env.get("Q40_SPLIT"):
                    assert env.get("LLMCPU_Q40_LARGE") in (None, "0")
                    if "LLMCPU_Q40_LARGE" not in env and env.get("Q40_SKIP") != tool:
                        checking = tool == "check-desktop-logits"
                        n = int(opt("-p", "0"))
                        if checking or n % 32 >= 16:
                            print("llmcpu Q4_0 split prompt x1 AVX-512 VNNI", file=sys.stderr)
                        if checking or n >= 32:
                            print("llmcpu Q4_0 split prompt x2 AVX-512 VNNI", file=sys.stderr)
            elif "LLMCPU_Q40_PROMPT_256" not in env and env.get("Q40_MISSING") != tool:
                checking = tool == "check-desktop-logits"
                n = int(opt("-p", "0"))
                vl = mode == "256" and env.get("Q40_CPU") != "vex"
                if checking or (n >= 8 and (not vl or n < 16)):
                    print("llmcpu Q4_0 raw prompt " + ("AVX2-FMA" if avx2 else isa), file=sys.stderr)
                if vl and (checking or n >= 16):
                    print("llmcpu Q4_0 3x8 mapped prompt AVX-512VL", file=sys.stderr)
    if env.get("BLOCK32") == "Q5_0":
        assert env.get("LLMCPU_RAW_Q50") == env.get("LLMCPU_Q50_PROMPT")
        active = env.get("LLMCPU_RAW_Q50") != "0"
        if mode == "1":
            print("llmcpu Q5_0 rows AVX-512 VNNI", file=sys.stderr)
            if active:
                print("llmcpu Q5_0 compact rows AVX-512 VNNI", file=sys.stderr)
                print("llmcpu Q5_0 16-token prompt AVX-512 VNNI", file=sys.stderr)
        elif active:
            print(f"llmcpu Q5_0 raw GEMV {isa}", file=sys.stderr)
            assert env.get("LLMCPU_Q50_PROMPT_256") in (None, "0")
            if "LLMCPU_Q50_PROMPT_256" not in env and env.get("Q50_MISSING") != tool:
                checking = tool == "check-desktop-logits"
                n = int(opt("-p", "0"))
                vl = mode == "256" and env.get("Q40_CPU") != "vex"
                if checking or (n >= 8 and (not vl or n < 16)):
                    print("llmcpu Q5_0 raw prompt " + ("AVX2-FMA" if avx2 else isa), file=sys.stderr)
                if vl and (checking or n >= 16):
                    print("llmcpu Q5_0 3x8 mapped prompt AVX-512VL", file=sys.stderr)
        else:
            print("llmcpu Q5_0 stock" if avx2 else "llmcpu 32_value_rows AVX-VNNI", file=sys.stderr)
    if env.get("Q8_MODEL") and mode == "avx2":
        if env.get("LLMCPU_Q8_ONE_AVX2", "1") == "1":
            print("llmcpu Q8_0 GEMV AVX2-FMA", file=sys.stderr)
        else:
            print("llmcpu Q8_0 stock", file=sys.stderr)
        if (env.get("LLMCPU_Q8_PROMPT_AVX2", "1") == "1" and
                not (env.get("Q8_MISSING") and tool == "llama-bench")):
            print("llmcpu Q8_0 prompt AVX2-FMA", file=sys.stderr)
    elif env.get("Q5_MODEL"):
        if env.get("LLMCPU_RAW_Q5") == "0":
            assert env["LLMCPU_FOLD5"] == "0"
            print("llmcpu Q5_K raw stock", file=sys.stderr)
        else:
            print(f"llmcpu Q5_K raw GEMV {isa}", file=sys.stderr)
            if not (env.get("Q5_MISSING") and tool == "llama-bench"):
                print(f"llmcpu Q5_K tiled {isa} 128x256 fma tail 2", file=sys.stderr)
    else:
        print(f"llmcpu Q4_K raw GEMV {isa}\nllmcpu Q4_K tiled {isa} 128x256 fma tail 2", file=sys.stderr)
    if env.get("LLMCPU_FOLD6") != "0":
        print(f"llmcpu folded Q6_K tiled prompt {isa} 96x256 fma tail 2", file=sys.stderr)
if tool == "check-desktop-logits":
    assert mode != "native" and args[2:] == ["3","3"]
    if env.get("LLMCPU_CHECK_ROW_MAJOR") == "1" and "OLD_CHECKER" not in env:
        print("llmcpu checker repack disabled", file=sys.stderr)
    sys.stdout.buffer.write(struct.pack("<3i", 0x4c435055, 2, 456))
    # Only the losing logit changes.
    changed = (mode == "1" and "BAD_SCORE" in env) or (mode == "upstream" and "BAD_REF" in env)
    sys.stdout.buffer.write(struct.pack("<2i2f", 0, 1, 0.5 if changed else 0., 1.) * 456)
else:
    assert tool == "llama-bench" and "--no-warmup" not in args
    assert opt("-C") == "0x15" and opt("--cpu-strict") == "1"
    cuda = mode == "cuda"
    assert opt("-o") == "jsonl" and opt("-ngl") == ("999" if cuda else "0")
    audit = cuda and "--progress" in args
    if cuda:
        assert opt("--device") == "CUDA0" and "--verbose" in args and "LLMCPU_STOCK" not in env
        assert env.get("GGML_CUDA_GRAPH_DEBUG") == ("1" if audit else None)
        if audit:
            assert opt("-r") == "2"
        for line in CUDA_LOG.splitlines():
            if audit or line.startswith(("llama_prepare_", "load_tensors:", "sched_reserve:")):
                print(line, file=sys.stderr)
    context = dict(n_batch=2048, n_ubatch=512, type_k="f16", type_v="f16", poll=50, embeddings=False,
                   flash_attn=-1, fit_target=0, fit_min_ctx=0, devices="CUDA0" if cuda else "auto",
                   no_op_offload=0, n_cpu_moe=0, main_gpu=0, no_kv_offload=False, no_host=False,
                   split_mode="layer", load_mode="auto", lazy_mode="auto", repack=opt("--repack") != "0" or "BAD_LAYOUT" in env,
                   gpu_info="NVIDIA Test GPU" if cuda else "", tensor_buft_overrides="none")
    if cuda and not audit and "BAD_CONTEXT" in env:
        context["type_k"] = "q8_0"
    for p, n in [(int(opt("-p")), 0), (0, int(opt("-n")))]:
        t = {"stock":4, "avx2":2, "256":2, "1":1, "base":5, "native":3, "cuda":9 if audit else 0.5}[mode]
        samples = [int(t * 1000)] * int(opt("-r"))
        if "--verbose" in args and not audit:
            samples[0] += 10000 if p else 20000
            if cuda and "BAD_FIRST" in env:
                samples[0] = 0
        if "BAD_SAMPLE" in env:
            samples[-1] = 0
        print(json.dumps(dict(**context, model_filename=opt("-m"), n_prompt=p, n_gen=n, n_depth=0,
                              n_gpu_layers=int(opt("-ngl")), n_threads=int(opt("-t")), backends="CUDA" if cuda else "CPU",
                              cpu_mask=opt("-C"), cpu_strict=opt("--cpu-strict") == "1",
                              samples_ns=samples)))
'''.replace("CUDA_LOG", repr(CUDA_LOG))


class Benchmark(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "secret-00001-of-00002.gguf"
        self.model.write_bytes(b"first")
        (self.root / "secret-00002-of-00002.gguf").write_bytes(b"last")
        self.out = self.root / "results" / "trial.json"
        for directory in ("cpu", "base", "native", "cuda", "upstream"):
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
        self.assertNotIn("discarded_first_ns", report)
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

    def test_cuda_timing_only(self):
        self.invoke("--cuda-dir", str(self.root/"cuda"), "--rounds", "1")
        report = json.loads(self.out.read_text())
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(report["parity"]["matching"], ["stock", "vnni256", "avx512"])
        self.assertEqual(report["timing_only"], ["cuda"])
        self.assertEqual(report["cuda"]["offloaded_layers"], 2)
        self.assertEqual(report["cuda"]["graph_preflight"]["generation"], "CUDA Graph id 2 reused")
        self.assertEqual(report["rounds_ns"][0]["cuda"]["decode"], [500])
        self.assertEqual(report["discarded_first_ns"][0]["cuda"], {"prompt": 10500, "decode": 20500})
        self.assertEqual(report["prompt"]["median_paired_avx512_over"]["cuda"], .5)

    def test_cuda_discards_first_sample_for_every_arm_and_workload(self):
        self.invoke("--cuda-dir", str(self.root/"cuda"), "--native-dir", str(self.root/"native"),
                    "--rounds", "2", "--repeats", "2")
        report = json.loads(self.out.read_text())
        self.assertEqual(report["repeats"], 2)
        self.assertEqual(len(report["discarded_first_ns"]), 2)
        expected = dict(stock=4000, vnni256=2000, avx512=1000, native=3000, cuda=500)
        for kept, dropped in zip(report["rounds_ns"], report["discarded_first_ns"], strict=True):
            self.assertEqual(list(kept), list(dropped))
            for mode, t in expected.items():
                self.assertEqual(kept[mode], dict(prompt=[t, t], decode=[t, t]))
                self.assertEqual(dropped[mode], dict(prompt=10000+t, decode=20000+t))
        for workload in ("prompt", "decode"):
            self.assertEqual(report[workload]["median_paired_avx512_over"]["cuda"], .5)

    def test_cuda_discard_still_validates_sample(self):
        with patch.dict(os.environ, BAD_FIRST="1"), self.assertRaisesRegex(ValueError, "samples"):
            self.invoke("--cuda-dir", str(self.root/"cuda"), "--rounds", "1")
        self.assertFalse(self.out.exists())

    def test_row_major_equal_layout(self):
        self.invoke("--no-repack", "--native-dir", str(self.root/"native"), "--rounds", "1")
        self.assertFalse(json.loads(self.out.read_text())["repack"])

    def test_row_major_reject_wrong_layout(self):
        for flag, reason in (("OLD_CHECKER", "row-major layout"), ("BAD_LAYOUT", "repack setting")):
            with patch.dict(os.environ, {flag: "1"}), self.assertRaisesRegex(ValueError, reason):
                self.invoke("--no-repack", "--rounds", "1")
            self.assertFalse(self.out.exists())

    def test_cuda_reject_different_context(self):
        with patch.dict(os.environ, BAD_CONTEXT="1"), self.assertRaisesRegex(ValueError, "workload"):
            self.invoke("--cuda-dir", str(self.root/"cuda"), "--rounds", "1")
        self.assertFalse(self.out.exists())

    def test_cuda_reject_fallback_ambiguous_and_missing_evidence(self):
        for old, new in [("offloaded 2/2", "offloaded 1/2"), ("assigned to device CUDA0", "assigned to device CPU"),
                         ("CUDA0 model", "CPU model"), ("CUDA0 compute", "CPU compute"),
                         ("using device CUDA0", "using device CUDA1"), ("warmup generation run", ""),
                         ("CUDA graph warmup complete", ""), ("CUDA Graph id 2 reused", ""),
                         ("2/2: starting", ""), ("load_tensors:", CUDA_LOG+"load_tensors:"),
                         ("load_tensors:", "cannot be used with preferred buffer type CUDA0, using CPU instead\nload_tensors:")]:
            log = CUDA_LOG.replace(old, new, 1)
            with self.subTest(old=old), self.assertRaises(ValueError):
                bench.cuda_evidence(log.encode(), True)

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

    def test_mapped_avx2_requires_actual_tiles(self):
        self.invoke("--no-repack", "--include-avx2", "--rounds", "1")
        report = json.loads(self.out.read_text())
        self.assertFalse(report["repack"])
        self.assertIn("llmcpu Q4_K tiled AVX2", report["parity"]["evidence"]["avx2"])
        routed = b"llmcpu Q4_K routed tiled AVX2"
        self.assertIn("llmcpu Q4_K tiled AVX2 128x256 fma tail 2", report["parity"]["evidence"]["avx2"])
        gemv = b"llmcpu Q4_K raw GEMV AVX2"
        self.assertIn(routed.decode(), bench.evidence("avx2", routed + b"\n" + gemv, no_repack=True))
        for trace in (b"llmcpu Q4_K AVX2-FMA", b"llmcpu Q4_K_tiled AVX2-FMA\nllmcpu Q4_K raw stock",
                      routed + b"\nllmcpu Q6_K dot AVX-512 VNNI"):
            with self.assertRaisesRegex(ValueError, "AVX2 dispatch"):
                bench.evidence("avx2", trace, no_repack=True)
        with self.assertRaises(ValueError):
            bench.evidence("stock", routed + b"\nllmcpu Q4_K raw stock", no_repack=True)
        for event in bench.AVX2_EVENTS:
            with self.assertRaises(ValueError):
                bench.evidence("stock", event.encode() + b"\nllmcpu Q4_K raw stock", no_repack=True)
        for mode, isa in bench.Q4_ISA.items():
            dot = f"llmcpu Q4_K raw dot {isa}".encode()
            tile = f"llmcpu Q4_K tiled {isa} 128x256 fma tail 2".encode()
            for incomplete in (dot, tile, tile+b"\nllmcpu Q4_K raw stock"):
                with self.assertRaises(ValueError):
                    bench.evidence(mode, incomplete, no_repack=True, require_q4=True)
            bench.evidence(mode, dot, no_repack=True, require_q4=True, prompt=7)
            bench.evidence(mode, dot+b"\n"+tile, no_repack=True, require_q4=True, prompt=8)

    def test_mapped_block_controls_cover_all_three_widths(self):
        for block, option in (("Q4_0", "q40"), ("Q5_0", "q50")):
            with patch.dict(os.environ, BLOCK32=block, LLMCPU_RAW_Q40="0", LLMCPU_Q50_PROMPT="0"):
                self.invoke("--no-repack", "--include-avx2", "--compare-"+option, "--rounds", "1")
            data = json.loads(self.out.read_text())
            self.out = self.root / "results" / (option + ".json")
            traces = data["parity"]["evidence"]
            for name, isa in bench.Q4_ISA.items():
                disabled = name + "_no_" + option
                self.assertIn(disabled, data["rounds_ns"][0])
                marker = (f"llmcpu {block} raw GEMV {isa}" if name != "avx512" or block == "Q4_0"
                          else "llmcpu Q5_0 16-token prompt AVX-512 VNNI")
                self.assertIn(marker, traces[name])
                self.assertNotIn(marker, traces[disabled])
                if block == "Q4_0":
                    prompt = dict(avx2="llmcpu Q4_0 raw prompt AVX2-FMA", vnni256=bench.Q40_VL,
                                  avx512="llmcpu Q4_0 raw prompt AVX-512 VNNI")[name]
                    for events in (traces, data["timing_evidence"][0]):
                        self.assertIn(prompt, events[name])
                        self.assertNotIn(prompt, events[disabled])
                with self.assertRaisesRegex(ValueError, block):
                    bench.evidence(disabled, "\n".join(traces[disabled]+[marker]).encode(),
                                   no_repack=True, compare_block=block)

    def test_q40_large_full_width_default_and_control(self):
        with patch.dict(os.environ, BLOCK32="Q4_0", Q40_SPLIT="1", LLMCPU_Q40_LARGE="0", LLMCPU_RAW_Q40="0"):
            self.invoke("--no-repack", "--compare-q40-large", "--prompt", "128", "--rounds", "1")
        data = json.loads(self.out.read_text())
        self.assertEqual(data["parity"]["matching"], ["stock", "avx512", "avx512_no_q40_large"])
        off = "avx512_no_q40_large"
        self.assertEqual(data["prompt"]["median_paired_avx512_over"][off], 1)
        for proof, groups in [(data["parity"]["evidence"], [1, 2]), (data["timing_evidence"][0], [2])]:
            for arm in ("avx512", off):
                self.assertIn("llmcpu Q4_0 raw GEMV AVX-512 VNNI", proof[arm])
                self.assertIn("llmcpu Q4_0 raw prompt AVX-512 VNNI", proof[arm])
                self.assertEqual([s for s in proof[arm] if "split prompt" in s],
                                 [f"llmcpu Q4_0 split prompt x{g} AVX-512 VNNI" for g in groups] if arm != off else [])

    def test_q40_large_requires_products_in_both_processes(self):
        for tool in ("check-desktop-logits", "llama-bench"):
            with patch.dict(os.environ, BLOCK32="Q4_0", Q40_SPLIT="1", Q40_SKIP=tool), self.assertRaisesRegex(
                    ValueError, "Q4_0 split"):
                self.invoke("--compare-q40-large", "--no-repack", "--rounds", "1")
            self.assertFalse(self.out.exists())

    def test_q40_large_groups_and_limits(self):
        base = ["llmcpu Q4_0 raw GEMV AVX-512 VNNI", "llmcpu Q4_0 raw prompt AVX-512 VNNI",
                "llmcpu Q4_0 raw rows AVX-512 VNNI"]
        one, two = [f"llmcpu Q4_0 split prompt x{i} AVX-512 VNNI" for i in (1, 2)]

        def verify(n, events, mode="avx512", checking=False):
            bench.evidence(mode, "\n".join(events).encode(), no_repack=True, compare_block="Q4_0",
                           checking=checking, prompt=n, q40_large=True)

        for n, expected in [(16, [one]), (17, [one]), (29, [one]), (31, [one]), (32, [two]),
                            (48, [one, two]), (128, [two]), (509, [one, two])]:
            verify(n, base + expected)
            verify(n, base, "avx512_no_q40_large")
            for missing in expected:
                with self.assertRaises(ValueError):
                    verify(n, base + [s for s in expected if s != missing])
        verify(128, base[:2] + [two])
        verify(513, base[:2] + [two])  # a final singleton microbatch can use GEMV
        with self.assertRaises(ValueError):
            verify(128, base[:2], "avx512_no_q40_large")
        for bad in ([one], [one, two], [two, two], [two+" extra"], ["llmcpu Q4_0 large prompt -1 x1 AVX-512 VNNI"]):
            with self.assertRaises(ValueError):
                verify(128, base + bad)
        for mode in ("avx512_no_q40_large", "avx512_no_q40"):
            with self.assertRaises(ValueError):
                verify(128, base + [two], mode)
        with self.assertRaises(ValueError):
            verify(128, base + [two], checking=True)
        for removed in base[:2]:
            with self.assertRaises(ValueError):
                verify(128, [s for s in base if s != removed] + [two])
        for extra in ((), ("--no-repack", "--only-avx2"), ("--no-repack", "--include-avx2"),
                      ("--no-repack", "--prompt", "15"), ("--no-repack", "--compare-q40")):
            with self.assertRaises(SystemExit):
                self.invoke("--compare-q40-large", *extra)

    def test_q40_prompt_preserves_generation_and_records_actual_products(self):
        for cpu in ("dual", "vex"):
            self.out = self.root / (cpu + ".json")
            with patch.dict(os.environ, BLOCK32="Q4_0", Q40_CPU=cpu, LLMCPU_RAW_Q40="0", LLMCPU_Q40_PROMPT_256="0"):
                self.invoke("--no-repack", "--compare-q40-prompt", "--rounds", "1")
            result = json.loads(self.out.read_text())
            checked = result["parity"]["evidence"]
            timed, = result["timing_evidence"]
            self.assertEqual(list(checked), ["stock", "avx2", "vnni256", "avx2_no_q40_prompt", "vnni256_no_q40_prompt"])
            self.assertEqual(list(timed), list(result["rounds_ns"][0]))
            for m in ("avx2", "vnni256"):
                off = m + "_no_q40_prompt"
                gemv = "llmcpu Q4_0 raw GEMV " + bench.Q4_ISA[m]
                prompt = "llmcpu Q4_0 raw prompt " + ("AVX2-FMA" if m == "avx2" else "AVX-VNNI")
                vl = cpu == "dual" and m == "vnni256"
                self.assertIn(prompt, checked[m])
                self.assertEqual(prompt in timed[m], not vl)
                self.assertEqual(result["prompt"][f"median_paired_{m}_over"][off], 1)
                for traces in (checked, timed):
                    self.assertIn(gemv, traces[m])
                    self.assertIn(gemv, traces[off])
                    self.assertEqual(bench.Q40_VL in traces[m], vl)
                    self.assertNotIn(prompt, traces[off])
                    self.assertNotIn(bench.Q40_VL, traces[off])

    def test_q50_prompt_isolated_from_decode(self):
        for cpu in ("dual", "evex"):
            self.out = self.root / (cpu + ".json")
            with patch.dict(os.environ, BLOCK32="Q5_0", Q40_CPU=cpu, LLMCPU_Q50_PROMPT_256="0", LLMCPU_RAW_Q50="0"):
                self.invoke("--no-repack", "--compare-q50-prompt", "--rounds", "1")
            data = json.loads(self.out.read_text())
            checked = data["parity"]["evidence"]
            timed, = data["timing_evidence"]
            self.assertEqual(list(checked), ["stock", "avx2", "vnni256", "avx2_no_q50_prompt", "vnni256_no_q50_prompt"])
            self.assertEqual(list(timed), list(data["rounds_ns"][0]))
            for mode in ("avx2", "vnni256"):
                control = mode + "_no_q50_prompt"
                gemv = "llmcpu Q5_0 raw GEMV " + bench.Q4_ISA[mode]
                strip = "llmcpu Q5_0 raw prompt " + ("AVX2-FMA" if mode == "avx2" else "AVX-VNNI")
                vl = mode == "vnni256"
                self.assertIn(strip, checked[mode])
                self.assertEqual(strip in timed[mode], not vl)
                self.assertEqual(data["prompt"][f"median_paired_{mode}_over"][control], 1)
                for traces in (checked, timed):
                    self.assertIn(gemv, traces[mode])
                    self.assertIn(gemv, traces[control])
                    self.assertEqual(bench.Q50_VL in traces[mode], vl)
                    self.assertNotIn(strip, traces[control])
                    self.assertNotIn(bench.Q50_VL, traces[control])

    def test_q50_prompt_negative_controls(self):
        with patch.dict(os.environ, BLOCK32="Q5_0", Q40_CPU="vex"), self.assertRaisesRegex(ValueError, "only-avx2"):
            self.invoke("--no-repack", "--compare-q50-prompt", "--check-only")
        for tool in ("check-desktop-logits", "llama-bench"):
            with patch.dict(os.environ, BLOCK32="Q5_0", Q50_MISSING=tool), self.assertRaisesRegex(ValueError, "Q5_0"):
                self.invoke("--no-repack", "--compare-q50-prompt", "--only-avx2", "--rounds", "1")
            self.assertFalse(self.out.exists())
        for extra in ((), ("--no-repack", "--prompt", "7"), ("--no-repack", "--compare-q50")):
            with self.assertRaises(SystemExit):
                self.invoke("--compare-q50-prompt", *extra)

    def test_q40_prompt_requires_both_processes(self):
        for tool in ("check-desktop-logits", "llama-bench"):
            with patch.dict(os.environ, BLOCK32="Q4_0", Q40_MISSING=tool), self.assertRaisesRegex(ValueError, "Q4_0"):
                self.invoke("--no-repack", "--compare-q40-prompt", "--only-avx2", "--rounds", "1")
            self.assertFalse(self.out.exists())
        with patch.dict(os.environ, BLOCK32="Q4_0"):
            self.invoke("--no-repack", "--compare-q40-prompt", "--only-avx2", "--prompt", "8", "--rounds", "1")
        data = json.loads(self.out.read_text())
        self.assertEqual(data["parity"]["matching"], ["stock", "avx2", "avx2_no_q40_prompt"])
        self.assertIn("llmcpu Q4_0 raw prompt AVX2-FMA", data["timing_evidence"][0]["avx2"])

    def test_q40_prompt_marker_boundaries(self):
        gemv = "llmcpu Q4_0 raw GEMV AVX-VNNI"
        strip = "llmcpu Q4_0 raw prompt AVX-VNNI"
        tile = bench.Q40_VL
        def verify(n, events, mode="vnni256", checking=False):
            return bench.evidence(mode, "\n".join(events).encode(), no_repack=True, compare_block="Q4_0",
                                  checking=checking, prompt=n, q40_vl=True)
        verify(7, [gemv])
        verify(8, [gemv, strip])
        verify(16, [gemv, tile])
        verify(19, [gemv, strip, tile])
        for n, events in ((7, [gemv, strip]), (8, [gemv, tile]), (8, [gemv, strip+" incorrect"]),
                          (16, [gemv, strip, bench.VL]), (16, [tile]), (16, [gemv, tile+" incorrect"])):
            with self.subTest(n=n, events=events), self.assertRaises(ValueError):
                verify(n, events)
        for events in ([gemv, tile], [gemv, strip]):
            with self.assertRaises(ValueError):
                verify(16, events, checking=True)
            with self.assertRaises(ValueError):
                verify(16, events, mode="vnni256_no_q40_prompt")
        with self.assertRaises(ValueError):
            verify(16, ["llmcpu Q4_0 raw stock", tile], mode="vnni256_no_q40")
        with self.assertRaises(ValueError):
            verify(16, ["llmcpu Q4_0 raw GEMV AVX-512 VNNI", tile], mode="avx512")
        for extra in ((), ("--no-repack", "--prompt", "7"), ("--no-repack", "--compare-q40")):
            with self.assertRaises(SystemExit):
                self.invoke("--compare-q40-prompt", *extra)

    def test_partial_or_unrelated_block_evidence_fails(self):
        with patch.dict(os.environ, BLOCK32="Q4_0", NO_TILE="1"), self.assertRaisesRegex(ValueError, "Q4_0"):
            self.invoke("--no-repack", "--compare-q40", "--rounds", "1")
        self.assertFalse(self.out.exists())
        for block in ("Q4_0", "Q5_0"):
            for marker in ("llmcpu Q8_K quantize AVX2", f"llmcpu {block}_raw AVX2-FMA"):
                with self.assertRaisesRegex(ValueError, block):
                    bench.evidence("avx2", marker.encode(), no_repack=True, compare_block=block)
            with self.assertRaises(SystemExit):
                self.invoke("--compare-" + block.lower().replace("_", ""), "--check-only")
        with self.assertRaises(SystemExit):
            self.invoke("--no-repack", "--compare-q50", "--prompt", "8")
        with self.assertRaises(ValueError):
            bench.evidence("stock", b"llmcpu Q4_0 stock\nllmcpu Q4_0 raw GEMV AVX2")

    def test_fold6_model_without_q4_k(self):
        trace = b"llmcpu Q5_K raw GEMV AVX2\nllmcpu folded Q6_K tiled prompt AVX2 128x256 fma tail 0"
        bench.evidence("avx2", trace, no_repack=True, require_q4=True, compare_fold6=True)
        with self.assertRaisesRegex(ValueError, "Q4_K"):
            bench.evidence("avx2", trace, no_repack=True, require_q4=True)

    def test_q8_avx2_separate_controls(self):
        with patch.dict(os.environ, Q8_MODEL="1", LLMCPU_Q8_ONE_AVX2="0"):
            self.invoke("--no-repack", "--only-avx2", "--compare-q8-avx2", "--rounds", "1")
        report = json.loads(self.out.read_text())
        traces = report["parity"]["evidence"]
        self.assertEqual(list(traces), ["stock", "avx2", "avx2_no_q8", "avx2_q8_prompt", "avx2_q8_gemv"])
        self.assertEqual(list(report["rounds_ns"][0]), list(traces))
        for name in list(traces)[1:]:
            self.assertEqual("llmcpu Q8_0 GEMV AVX2-FMA" in traces[name], name in ("avx2", "avx2_q8_gemv"))
            self.assertEqual("llmcpu Q8_0 prompt AVX2-FMA" in traces[name], name in ("avx2", "avx2_q8_prompt"))

    def test_q8_avx2_rejects_fallback_and_control_drift(self):
        with patch.dict(os.environ, Q8_MODEL="1", Q8_MISSING="1"), self.assertRaisesRegex(ValueError, "Q8_0"):
            self.invoke("--no-repack", "--only-avx2", "--compare-q8-avx2", "--rounds", "1")
        self.assertFalse(self.out.exists())
        for trace in (b"llmcpu Q4_K stock", b"llmcpu Q8_0 AVX2-FMA",
                      b"llmcpu Q8_0 stock\nllmcpu Q8_0 prompt AVX2-FMA",
                      b"llmcpu Q8_0 stock\nllmcpu Q8_0 GEMV AVX2-FMA"):
            with self.assertRaises(ValueError):
                bench.evidence("avx2_no_q8", trace, no_repack=True, compare_q8_avx2=True)

    def test_q8_one_products_and_schedules_in_each_process(self):
        with patch.dict(os.environ, Q8_ONE="1", LLMCPU_Q8_ONE_GRAIN="16", LLMCPU_Q8_ONE_VNNI="0"):
            self.invoke("--no-repack", "--compare-q8-one", "all", "--q8-one-grain", "96", "--rounds", "2")
        report = json.loads(self.out.read_text())
        self.assertNotIn("private", json.dumps(report))
        self.assertEqual(report["q8_one_grain"], 96)
        checked = report["parity"]["evidence"]
        self.assertEqual(list(checked), ["stock", "avx2_prior", "avx2_static", "avx2",
                                        "vnni256_prior", "vnni256_static", "vnni256", "avx512_static", "avx512"])
        self.assertEqual(report["timing_evidence"], [checked, checked])
        for isa, suffix in bench.Q8_ONE.items():
            marker = "llmcpu Q8_0 GEMV " + suffix
            self.assertIn(marker, checked[isa])
            self.assertIn(marker, checked[isa + "_static"])
            self.assertEqual(report["decode"][f"median_paired_{isa}_over"][isa + "_static"], 1)
        for mode, events in checked.items():
            self.assertEqual("llmcpu Q8_0 GEMV queue grain 96" in events, mode in bench.Q8_ONE)
        self.assertIn("llmcpu Q8_0 GEMV sequential AVX-VNNI", checked["vnni256_prior"])
        self.assertIn("llmcpu Q8_0 stock", checked["avx2_prior"])
        self.assertEqual(report["decode"]["median_paired_vnni256_static_over_prior"], 1)

    def test_q8_one_rejects_missing_queues_and_wrong_products(self):
        for tool in ("check-desktop-logits", "llama-bench"):
            with patch.dict(os.environ, Q8_ONE="1", Q8_SKIP_QUEUE=tool), self.assertRaisesRegex(ValueError, "queue"):
                self.invoke("--no-repack", "--compare-q8-one", "avx2", "--rounds", "1")
            self.assertFalse(self.out.exists())
        wide = b"llmcpu Q8_0 GEMV AVX-512 VNNI\n"
        queue = b"llmcpu Q8_0 GEMV queue grain 128\n"
        for mode, trace in (("avx512", wide + queue.replace(b"128", b"96")),
                            ("avx512_static", wide + queue), ("stock", b"llmcpu Q8_0 stock\n" + queue),
                            ("avx512", b"llmcpu Q8_0 rows AVX-512 VNNI\n" + queue),
                            ("vnni256_prior", b"llmcpu 32_value_rows AVX-VNNI"),
                            ("vnni256", b"llmcpu Q8_0 GEMV sequential AVX-VNNI\n" + queue)):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "Q8_0"):
                bench.evidence(mode, trace, no_repack=True, q8_one_grain=128)

    def test_q8_one_limits(self):
        with self.assertRaises(SystemExit):
            self.invoke("--q8-one-grain", "96")
        with self.assertRaises(SystemExit):
            self.invoke("--compare-q8-one", "avx512")
        for extra in (("--threads", "1", "--mask", "1"), ("--include-avx2",),
                      ("--q8-one-grain", "0"), ("--q8-one-grain", "33"), ("--q8-one-grain", "4104")):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.invoke("--no-repack", "--compare-q8-one", "vnni256", *extra)

    def test_q5_probe_and_q4_are_not_products(self):
        for mode, isa in bench.Q4_ISA.items():
            with self.subTest(mode=mode):
                banner = (f"llmcpu Q4_K raw GEMV {isa}\nllmcpu Q4_K tiled {isa} 128x256 fma tail 2\n"
                          "llmcpu Q5_K raw minimum fused\n").encode()
                row = f"llmcpu Q5_K raw dot {isa}\n".encode()
                tile = f"llmcpu Q5_K routed tiled {isa}\n".encode()
                stock = b"llmcpu Q5_K raw stock\n"
                for trace in (banner, banner + tile, banner + row):
                    with self.assertRaisesRegex(ValueError, "Q5_K"):
                        bench.evidence(mode, trace, compare_q5=True, no_repack=True)
                bench.evidence(mode, banner + tile + row, compare_q5=True, no_repack=True)
                bench.evidence(mode + "_no_q5", banner + stock, compare_q5=True, no_repack=True)
                for trace in (banner, banner + stock + tile, banner + stock + row):
                    with self.assertRaisesRegex(ValueError, "Q5_K"):
                        bench.evidence(mode + "_no_q5", trace, compare_q5=True, no_repack=True)

    def test_q5_control_for_each_isa(self):
        with patch.dict(os.environ, Q5_MODEL="1"):
            self.invoke("--no-repack", "--include-avx2", "--compare-q5", "--rounds", "1")
        report = json.loads(self.out.read_text())
        traces = report["parity"]["evidence"]
        for mode, isa in bench.Q4_ISA.items():
            self.assertIn(f"llmcpu Q5_K raw GEMV {isa}", traces[mode])
            self.assertIn(f"llmcpu Q5_K tiled {isa} 128x256 fma tail 2", traces[mode])
            self.assertIn("llmcpu Q5_K raw stock", traces[mode + "_no_q5"])
            self.assertIn(mode + "_no_q5", report["rounds_ns"][0])

    def test_q5_timed_fallback_aborts(self):
        with patch.dict(os.environ, Q5_MODEL="1", Q5_MISSING="1"), self.assertRaisesRegex(ValueError, "Q5_K"):
            self.invoke("--no-repack", "--only-avx2", "--compare-q5", "--rounds", "1")
        self.assertFalse(self.out.exists())

    def test_folded_q6_evidence_is_distinct_from_q4(self):
        gemv = b"llmcpu Q4_K raw GEMV AVX2\n"
        q4 = b"llmcpu Q4_K tiled AVX2\n"
        for event in (b"llmcpu folded Q6_K tiled prompt AVX2 96x256 fma tail 2",
                      b"llmcpu Q6_K routed tiled AVX2"):
            self.assertIn(event.decode(), bench.evidence("avx2", gemv + q4 + event, no_repack=True))
            with self.assertRaises(ValueError):
                bench.evidence("stock", b"llmcpu Q6_K stock\n" + event)
            with self.assertRaisesRegex(ValueError, "tiled prompts"):
                bench.evidence("avx2", gemv + event, no_repack=True)

    def test_q6_comparison_checks_controls_too(self):
        self.invoke("--no-repack", "--include-avx2", "--compare-fold6", "--rounds", "1")
        data = json.loads(self.out.read_text())
        for mode, isa in bench.Q4_ISA.items():
            control = mode + "_no_fold6"
            traces = data["parity"]["evidence"]
            marker = f"llmcpu folded Q6_K tiled prompt {isa} 96x256 fma tail 2"
            self.assertIn(marker, traces[mode])
            self.assertNotIn(marker, traces[control])
            self.assertIn(control, data["prompt"][f"median_paired_{mode}_over"])
            with self.assertRaisesRegex(ValueError, "Unexpected Q6_K tiles"):
                bench.evidence(control, "\n".join(traces[mode]).encode(), no_repack=True, compare_fold6=True)
            with self.assertRaisesRegex(ValueError, "Q6_K prompt tiles"):
                bench.evidence(mode, "\n".join(traces[control]).encode(), no_repack=True, compare_fold6=True)

    def test_bad_dispatch(self):
        narrow = b"llmcpu Q4_K AVX-VNNI\nllmcpu VNNI encoding AVX-512VL"
        wide = narrow + b"\nllmcpu Q6_K dot AVX-512 VNNI"
        fallback = b"llmcpu Q4_K AVX2-FMA\n"
        for mode, trace in [("avx512", narrow), ("stock", narrow), ("vnni256", wide),
                            ("avx2", b"llmcpu Q4_K stock"), ("avx2", b"llmcpu F32 AVX2-FMA"),
                            ("avx2", fallback + wide), ("avx2", fallback + b"llmcpu Q4_K_batch stock"),
                            ("avx2", fallback + narrow), ("stock", fallback),
                            ("native", wide), ("base", b""), ("upstream", b""),
                            ("upstream", bench.UPSTREAM.encode() + b"\n" + wide)]:
            with self.assertRaises(ValueError):
                bench.evidence(mode, trace)

    def test_previous_wide_build_requires_full_width(self):
        self.assertEqual(bench.environment("previous_avx512"), bench.environment("avx512"))
        with self.assertRaisesRegex(ValueError, "dispatch"):
            self.invoke("--previous-avx512-dir", str(self.root/"base"))
        self.invoke("--previous-avx512-dir", str(self.root/"cpu"), "--rounds", "1")
        report = json.loads(self.out.read_text())
        self.assertIn("previous_avx512", report["parity"]["matching"])
        self.assertEqual(report["prompt"]["median_paired_avx512_over"]["previous_avx512"], 1)
        self.assertEqual(report["binaries_sha256"]["previous_avx512_bench"],
                         report["binaries_sha256"]["current_bench"])

    def test_independent_upstream_is_check_only(self):
        args = ["--reference-dir", str(self.root/"upstream"), "--no-repack", "--rounds", "1"]
        with patch.dict(os.environ, BAD_REF="1"), self.assertRaisesRegex(ValueError, "differ from stock"):
            self.invoke(*args)
        self.assertFalse(self.out.exists())
        self.invoke(*args)
        data = json.loads(self.out.read_text())
        self.assertIn("upstream_checker", data["binaries_sha256"])
        self.assertIn("upstream", data["parity"]["matching"])
        self.assertNotIn("upstream", data["rounds_ns"][0])

    def test_invalid_sample(self):
        with patch.dict(os.environ, BAD_SAMPLE="1"), self.assertRaisesRegex(ValueError, "samples"):
            self.invoke("--rounds", "1")
        self.assertFalse(self.out.exists())

    def test_check_only_skips_timing_tools(self):
        binary = self.root / "cpu" / ("llama-bench" + bench.EXE)
        binary.rename(binary.with_suffix(".unused"))
        self.invoke("--check-only", "--reference-dir", str(self.root/"upstream"))
        data = json.loads(self.out.read_text())
        self.assertEqual(data["parity"]["matching"], ["stock", "vnni256", "avx512", "upstream"])
        self.assertNotIn("current_bench", data["binaries_sha256"])
        self.assertNotIn("rounds_ns", data)
        self.assertNotIn("benchmark_mask", data)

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
