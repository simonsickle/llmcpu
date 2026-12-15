"""No filesystem models, CPU timings or child processes."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_weight_layouts as b

CPU = "load_tensors:   CPU_Mapped model buffer size =     2.55 MiB"
BUFFER = "load_tensors:   CPU_REPACK model buffer size =     5.15 MiB"


def lines(kind, packed):
    ops = {"Q4_0": ["Q8_0 rows"] if packed else ["Q4_0 raw GEMV", "Q4_0 raw prompt", "Q4_0 raw rows"],
           "Q5_0": ["Q5_0 rows", "Q5_0 compact rows", "Q5_0 16-token prompt", "Q4_K GEMV" if packed else "Q4_K raw GEMV"],
           "Q4_K": ["Q4_K GEMV", "Q4_K GEMM"] if packed else ["Q4_K raw GEMV", "Q4_K tiled"],
           "Q8_0": ["Q8_0 rows", "Q8_0 16-token prompt"], "Q5_K": ["Q5_K raw GEMV", "Q5_K tiled"]}
    return ["llmcpu " + s + b.WIDE for s in ops[kind]]


class Layout(unittest.TestCase):
    def simulate(self, alias="smollm2-135m-q4-0", fault=None, scores=False):
        model = Path("/private/model.gguf")
        args = SimpleNamespace(alias=alias, bin_dir=Path("cpu"), reference_dir=Path("ref"), threads=3,
                               mask="0x15", rounds=2, steps=3, scores_only=scores)
        kind = b.MODELS[alias]
        changed = kind not in ("Q5_K", "Q8_0")
        now = SimpleNamespace(t=0., n=0)

        def probe(checker, path, threads, steps, env, mode):
            self.assertEqual(checker.parent.name, "ref" if mode == "upstream" else "cpu")
            self.assertEqual(env.get("LLMCPU_STOCK"), {"cpu": "0", "stock": "1", "upstream": None}[mode])
            mapped = env.get("LLMCPU_CHECK_ROW_MAJOR") == "1"
            packed = changed and not mapped
            trace = [CPU] + (["llmcpu checker repack disabled"] if mapped and fault != "layout" else [])
            if packed and fault != "allocation":
                trace.append(BUFFER)
            if mode == "cpu":
                trace.extend(lines(kind, packed))
            elif mode == "stock":
                trace.append("llmcpu Q6_K stock")
            elif fault != "upstream":
                trace.append(b.isa.UPSTREAM)
            score = "a" if packed else "b"
            if mode == "cpu" and fault == "score":
                score = "c"
            return dict(positions=456, width=2, logits=912, input_sha256="d"*64, top_sha256="a"*64,
                        logits_sha256=score*64), trace

        @contextmanager
        def server(*a, weights, **kw):
            mode = "repack" if weights == "auto" else weights
            self.assertTrue(kw["bench"] and kw["batch_mask"] == "0x15")
            packed = mode == "repack" and changed
            c = SimpleNamespace(started=now.t, pid=3, setup=1., weights=mode, checkpoints_disabled=True,
                                batch=dict(threads=3, mask="0x15", min_tokens=2, strict=False),
                                trace=[], packed=packed, json=lambda _, d: {"tokens": list(range(int(d["content"])))})
            now.t += 1
            now.n += 1
            yield c
            allocation = [BUFFER] if packed and fault != "server_buffer" else []
            c.evidence = [CPU] + allocation + lines(kind, packed) + c.trace + ["private path"]
            if fault == "delivery" and kw["record_ids"]:
                c.evidence.append("llmcpu delivered 8")

        def measure(c, text, steps, expected):
            value = 2 if c.packed else 1
            now.t += value
            self.assertEqual(int(text), expected)
            ids = [1, 2, value + int(fault == "repeat" and bool(c.trace))]
            c.trace.extend("llmcpu delivered " + str(i) for i in ids)
            return dict(tokens=ids, text="private output" + str(value), wall_s=value, ttft_s=value / 2,
                        timings=dict(cache_n=int(fault == "cache"), draft_n=int(fault == "draft"),
                                     predicted_n=3, prompt_n=expected, prompt_ms=value*500, predicted_ms=value*500))

        def hashes(path):
            if path == model:
                return next(iter(b.fetch_desktop.PACKAGES[alias][2].values()))
            return ("c" if path.name == b.local.EXE else "a" if path.parent.name == "cpu" else "b")*64

        def workload(c, k):
            n = 19 if k == "code" else int(k)
            return str(n), list(range(n))

        with (patch.object(b.local, "resolve_model", return_value=model),
              patch.object(b.weight_cache, "identity", return_value=dict(bytes=b.fetch_desktop.SINGLE_FILE_BYTES[alias])),
              patch.object(b.weight_cache, "sha256", side_effect=hashes),
              patch.object(b.weight_cache, "options", return_value=("adaptive" if fault == "prepared" else "repack", [])),
              patch.object(b, "time", SimpleNamespace(perf_counter=lambda: now.t)),
              patch.object(b, "probe", side_effect=probe), patch.object(b.local, "running", server),
              patch.object(b.local, "measure", measure), patch.object(b, "workload", workload),
              patch.object(b, "process_counters", return_value=dict(working_mib=120.)), redirect_stdout(io.StringIO())):
            report = b.run(args)
        self.assertEqual(now.n, 0 if scores else 5)
        self.assertNotIn("private", json.dumps(report))
        return report

    def test_layout_changes_and_paired_timing(self):
        for alias, kind in b.MODELS.items():
            with self.subTest(alias=alias):
                report = self.simulate(alias)
                same = kind in ("Q8_0", "Q5_K")
                self.assertEqual(report["parity"]["equal_logits"], same)
                self.assertTrue(report["parity"]["equal_top_ids"])
                self.assertEqual(report["requested"]["repack"], "auto")
                self.assertEqual(report["prompts"]["code"]["first_difference_zero_based"], None if same else 2)
                self.assertEqual([list(r) for r in report["rounds"]], [b.LAYOUTS, b.LAYOUTS[::-1]])
                self.assertEqual(report["summary"]["launch"]["wall_s"]["paired_repack_over_mapped"], 1 if same else 1.5)
                self.assertEqual(report["summary"]["repeat"]["wall_s"]["paired_repack_over_mapped"], 1 if same else 2)

    def test_summary_pairs_each_round(self):
        def value(n):
            return dict(setup_s=n, first_rss_mib=n, warm_rss_mib=n,
                        **{name: dict(wall_s=n) for name in ("launch", *b.REQUESTS)})
        trials = [dict(repack=value(a), mapped=value(c)) for a, c in [(10, 10), (30, 10), (40, 20), (50, 20)]]
        s = b.summarize(trials)["long"]["wall_s"]
        self.assertEqual(s["paired_repack_over_mapped"], 2.25)
        self.assertEqual(s["mapped_lower"], 3)

    def test_negative_fixtures(self):
        for case in ("allocation", "server_buffer", "layout", "score", "upstream", "delivery", "cache", "draft", "repeat"):
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.simulate(fault=case)

    def test_prepared_auto_is_not_an_ordinary_arm(self):
        data = self.simulate(fault="prepared")
        self.assertEqual(data["auto_resolves_to"], "adaptive")
        self.assertEqual(data["requested"], dict(repack="repack", mapped="mapped"))

    def test_load_evidence(self):
        self.assertEqual(b.allocations([CPU], "Q8_0", "repack"), [])
        for lines in ([], [BUFFER], [CPU, BUFFER], ["CUDA0 model buffer size = 12.75 MiB"]):
            with self.assertRaises(ValueError):
                b.allocations(lines, "Q4_0", "mapped")
        with self.assertRaises(ValueError):
            b.allocations([CPU], "Q4_0", "repack")

    def test_scores_only(self):
        self.assertNotIn("rounds", self.simulate(scores=True))

    def test_missing_product(self):
        for kind in set(b.MODELS.values()):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                b.products(["llmcpu Q6_K dot AVX-512 VNNI"], kind, "mapped", False)


if __name__ == "__main__":
    unittest.main()
