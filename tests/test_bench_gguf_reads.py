"""Check raw read accounting on tiny fixtures without evicting real files."""
from contextlib import nullcontext, redirect_stdout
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
import bench_gguf_reads as reads


class RawReads(unittest.TestCase):
    kernels = ["llmcpu Q8_0 rows AVX-512 VNNI", "llmcpu MXFP4 rows AVX-512 VNNI"]
    stream = kernels + ["llmcpu enabled GGUF expert streaming"]

    def event(self, size=reads.SINGLE, hinted=0):
        return (f"llmcpu raw GGUF demand routes 24 projections 72 selected_bytes {size} "
                f"hint_bytes {hinted} fallback 0")

    def test_graph_coverage_and_repeats(self):
        rows = [self.event(2*reads.SINGLE, 128), self.event(), self.event(2*reads.SINGLE), self.event()]
        stats = reads.proof(self.stream+rows, "layer", 2)
        self.assertEqual(stats["layer_hint_bytes"], [128, 0, 0, 0])
        self.assertEqual(reads.proof(self.kernels, "mapped", 2)["layer_selected_bytes"], [])
        reads.proof(self.stream, "projection", 2)
        reads.proof(self.stream+[self.event()]*3, "layer", 2, checks=True)
        reads.proof(self.stream+[self.event()]*len(reads.CHUNKS), "layer", None, checks=True)
        for trace, mode in ((self.stream, "mapped"), (self.kernels, "layer"),
                            (self.stream+rows, "projection"), (self.stream+rows[:-1], "layer"),
                            (self.stream[1:]+rows, "layer"), (self.stream+rows[1:]+rows[:1], "layer"),
                            (self.stream+rows+["llmcpu GGUF expert read-ahead"], "layer")):
            with self.assertRaises(ValueError):
                reads.proof(trace, mode, 2)

    def test_reject_fallback_incomplete_and_impossible_counts(self):
        for bad in (self.event().replace("fallback 0", "fallback 1"),
                    self.event().replace("72 ", "71 "), self.event().replace("24 ", "23 "),
                    self.event(0), self.event(9*reads.SINGLE), self.event(reads.SINGLE+1),
                    self.event(hinted=reads.SINGLE+1), self.event()+" extra"):
            with self.assertRaises(ValueError):
                reads.proof(self.stream+[bad, self.event()], "layer", 1)
        with self.assertRaisesRegex(ValueError, "changed"):
            reads.proof(self.stream+[self.event(2*reads.SINGLE), self.event()], "layer", 1)

    issue = ("llmcpu next plane issue cold 3 waiting 2 unavailable 1 scores 1 candidates 4 "
             "selected 3 ready 2 sent 4 expired 0 errors 0 suppressed 0")
    dry = issue.replace("issue", "observe").replace("sent 4", "sent 0")
    idle = ("llmcpu next plane issue cold 0 waiting 0 unavailable 0 scores 0 candidates 0 "
            "selected 0 ready 0 sent 0 expired 0 errors 0 suppressed 0")

    def test_next_modes_and_clean_environment(self):
        self.assertEqual(list(reads.modes()), ["mapped", "projection", "layer"])
        self.assertEqual(list(reads.modes("observe")), ["layer", "observe"])
        self.assertEqual(list(reads.modes("issue")), ["layer", "issue"])
        self.assertEqual(list(reads.modes("both", scores=True)), ["mapped", "layer", "observe", "issue"])
        with patch.dict(os.environ, LLMCPU_RAW_NEXT="issue", LLMCPU_RAW_DEMAND="0", GGML_TEST="1"):
            for mode, weights in reads.modes("both", scores=True).items():
                env = reads.environment(mode)
                self.assertNotIn("GGML_TEST", env)
                self.assertEqual(env.get("LLMCPU_RAW_NEXT"), mode if mode in reads.PLANES else None)
                self.assertEqual(env["LLMCPU_RAW_DEMAND"], "0" if mode == "mapped" else "1")
                self.assertEqual(weights, "mapped" if mode == "mapped" else "stream-gguf")

    def test_next_graph_pairing_and_cold_evidence(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        first = [self.issue, self.event(hinted=48 << 20)]
        repeat = [self.idle, self.event()]
        def proof(events, mode="issue", cold=True):
            return reads.proof(self.stream+events, mode, 1, cold=cold)

        self.assertEqual([x["sent"] for x in proof(first+repeat)["next_plane"]], [4, 0])
        self.assertEqual(proof(repeat*2, cold=False)["next_plane"][0]["candidates"], 0)
        zero = self.idle.replace("issue", "observe")
        self.assertEqual(proof([zero, first[1], zero, repeat[1]], "observe")["next_plane"][0]["scores"], 0)
        for bad in (first, first+repeat*2, first[::-1]+repeat, first[:1]+repeat[:1]+first[1:]+repeat[1:],
                    [self.dry, first[1]]+repeat, [self.idle, first[1]]+first, repeat*2):
            with self.subTest(events=bad), self.assertRaises(ValueError):
                proof(bad)
        with self.assertRaises(ValueError):
            proof(first, "layer")
        with self.assertRaises(ValueError):
            reads.proof(self.stream+[self.idle, self.event()]*(len(reads.CHUNKS)-1)+first,
                        "issue", None, checks=True)

    def test_next_impossible_counts(self):
        limit = 32 << 20
        self.assertEqual(reads.next_counts(self.dry, "observe", limit, True)["selected"], 3)
        wide = self.issue.replace("candidates 4", "candidates 8").replace("sent 4", "sent 8")
        self.assertEqual(reads.next_counts(wide, "issue", 96 << 20, False)["sent"], 8)
        for old, new in (("cold 3", "cold 24"), ("ready 2", "ready 4"), ("selected 3", "selected 5"),
                         ("sent 4", "sent 1"), ("errors 0", "errors 1"), ("expired 0", "expired 1"),
                         ("scores 1", "scores 0"), ("scores 1", "scores 2"), ("ready 2", "ready -1"),
                         ("suppressed 0", "suppressed 1"), ("waiting", "other")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                reads.next_counts(self.issue.replace(old, new), "issue", limit, True)
        for bad, mode, hints in [(wide, "issue", 96 << 20), (self.issue, "issue", limit-1),
                                 (self.issue+" extra", "issue", limit), (self.issue, "observe", limit),
                                 (self.dry.replace("sent 0", "sent 1"), "observe", limit)]:
            with self.assertRaises(ValueError):
                reads.next_counts(bad, mode, hints, True)

    def mock_trial(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(reads.local, "runtime", return_value=Path("llama-server")))
        self.enterContext(patch.object(reads.weight_cache, "identity", return_value={}))
        self.enterContext(patch.object(reads.weight_cache, "sha256", return_value="checker"))
        self.enterContext(patch.object(reads, "owned_gguf", return_value=nullcontext(lambda: 0)))
        self.enterContext(patch.object(os, "sched_getaffinity", return_value={1}, create=True))
        model = Path(next(iter(reads.fetch_desktop.PACKAGES[reads.MODEL][2])))
        return SimpleNamespace(model=model, threads=1, mask=None, next_plane="both", prompt="short",
                               rounds=2, scores="full", steps=1, drop_gguf=False, route_metadata=False)

    def test_next_rotates_against_ordinary_layer(self):
        args = self.mock_trial()
        order = []

        def launch(args, mode, prepare):
            order.append(mode)
            t = 2 if mode == "layer" else 1
            phase = dict(output_sha256="token", wall_s=t, ttft_s=t)
            return dict(input_sha256="prompt", launch=phase, first=phase, repeat=phase,
                        layer_hint_bytes=[0, 0], layer_selected_bytes=[reads.SINGLE]*2)

        with patch.object(reads, "launch", side_effect=launch):
            report = reads.run(args)
        self.assertEqual(order, ["layer", "observe", "issue", "observe", "issue", "layer"])
        self.assertEqual(report["median_paired_speedup_over_layer"]["launch_wall_s"], {"observe": 2, "issue": 2})
        changed = [launch(args, mode, None) for mode in reads.modes(args.next_plane)]
        changed[-1]["layer_selected_bytes"] = [2*reads.SINGLE]*2
        with patch.object(reads, "launch", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "Selected expert bytes"):
                reads.run(args)

    def test_next_full_scores_allow_warm_idle_graphs(self):
        args = self.mock_trial()
        scores = {"logits": 1, "logits_sha256": "abc"}

        def probe(checker, model, threads, steps, env, mode):
            lines = list(self.kernels if mode == "mapped" else self.stream)
            graph = [self.idle.replace("issue", mode)] if mode in reads.PLANES else []
            if mode != "mapped":
                lines += (graph+[self.event()])*len(reads.CHUNKS)
            return scores, lines+["llmcpu checker repack disabled"]

        sha = reads.fetch_desktop.PACKAGES[reads.MODEL][2][args.model.name]
        reference = {"model_sha256": sha, "modes": {"mapped": {"scores": scores}}}
        self.enterContext(patch.object(reads, "probe", side_effect=probe))
        with patch.object(Path, "read_text", return_value=json.dumps(reference)):
            report = reads.check_scores(args)
            self.assertEqual(list(report["modes"]), ["mapped", "layer", "observe", "issue"])
            self.assertEqual(len(report["modes"]["issue"]["next_plane"]), len(reads.CHUNKS))
            scores["logits_sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "published"):
                reads.check_scores(args)

    cold_meta = ("llmcpu route metadata cold 1 tensors 72 logical 9126912 pages 2260 "
                 "sent 2211 calls 60 moved 24 ok 1")
    warm_meta = "llmcpu route metadata cold 0 tensors 0 logical 0 pages 0 sent 0 calls 0 moved 0 ok 1"
    skipped = "llmcpu next metadata current 0 next 0 gate 1 bias 0"

    def test_metadata_environment_and_control(self):
        self.assertEqual(list(reads.modes(route_metadata=True)), ["layer", "meta"])
        modes = reads.modes("both", scores=True, route_metadata=True)
        self.assertEqual(list(modes), ["mapped", "layer", "meta", "observe", "issue"])
        with patch.dict(os.environ, LLMCPU_RAW_META="1"):
            self.assertNotIn("LLMCPU_RAW_META", reads.environment("observe"))
            for mode in modes:
                env = reads.environment(mode, route_metadata=True)
                self.assertEqual(env.get("LLMCPU_RAW_META"), "1" if mode in ("meta", "observe", "issue") else None)
                self.assertEqual(env.get("LLMCPU_RAW_NEXT"), mode if mode in reads.PLANES else None)

    def test_metadata_startup_and_coverage(self):
        rows = self.stream+[self.warm_meta, self.event(), self.event()]
        self.assertEqual(reads.proof(rows, "meta", 1)["priority"]["sent"], 0)
        for bad in (rows, self.stream+rows[-2:], rows+[self.warm_meta], self.stream+rows[-2:]+[self.warm_meta]):
            with self.assertRaises(ValueError):
                reads.proof(bad, "layer" if bad == rows else "meta", 1)
        for old, new in (("72", "71"), ("9126912", "9126911"), ("2260", "2228"), ("2260", "2329"),
                         ("2211", "2261"), ("2211", "0"), ("calls 60", "calls 73"), ("calls 60", "calls 1"),
                         ("24", "23"), ("ok 1", "ok 0"), ("cold 1", "cold 0")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                reads.priority(self.cold_meta.replace(old, new), True, True)
        with self.assertRaises(ValueError):
            reads.priority(self.warm_meta, False, True)
        with self.assertRaises(ValueError):
            reads.priority(self.warm_meta.replace("pages 0", "pages 1"), False, False)

    def test_metadata_misses_pair_with_each_graph(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        graph = [self.issue, self.skipped, self.event(hinted=48 << 20)]
        start = self.stream+["llmcpu prefetched dense GGUF tensors", self.cold_meta]
        proof = reads.proof(start+graph*2, "issue", 1, cold=True, route_metadata=True)
        self.assertEqual(proof["priority"]["sent"], 2211)
        self.assertEqual(proof["metadata_misses"], [dict(current=0, next=0, gate=1, bias=0)]*2)
        self.assertEqual(reads.proof(self.stream+graph*2, "issue", 1)["metadata_misses"], proof["metadata_misses"])
        for bad in (graph[::2], graph[::-1], [self.skipped, self.issue, graph[-1]],
                    [self.issue, self.skipped.replace("gate 1", "gate 0"), graph[-1]]):
            with self.assertRaises(ValueError):
                reads.proof(start+bad*2, "issue", 1, route_metadata=True)
        with self.assertRaises(ValueError):
            reads.proof(self.stream+graph+graph[::2], "issue", 1)

    def test_metadata_priority_rotates_with_separate_control(self):
        args = self.mock_trial()
        args.route_metadata = True
        args.rounds = 1

        def running(*argv, **options):
            plane = os.environ.get("LLMCPU_RAW_NEXT")
            priority = os.environ.get("LLMCPU_RAW_META")
            self.assertEqual(options["weights"], "stream-gguf")
            self.assertEqual(os.environ["LLMCPU_RAW_DEMAND"], "1")
            setup = [self.warm_meta] if priority else []
            graph = [self.idle.replace("issue", plane), self.skipped.replace("gate 1", "gate 0")] if plane else []
            lines = self.stream + setup + (graph+[self.event()])*2
            return nullcontext(SimpleNamespace(checkpoints_disabled=True, weights="stream-gguf", evidence=lines))

        def pair(client, prompt, steps):
            t = 1 if os.environ.get("LLMCPU_RAW_NEXT") else 2 if os.environ.get("LLMCPU_RAW_META") else 4
            phase = dict(output_sha256="token", wall_s=t, ttft_s=t)
            return dict(input_sha256="prompt", launch=phase, first=phase, repeat=phase)

        with patch.object(reads.local, "running", side_effect=running), patch.object(reads, "measure_pair", side_effect=pair):
            report = reads.run(args)
        self.assertEqual(list(report["rounds"][0]), ["layer", "meta", "observe", "issue"])
        self.assertEqual(report["median_paired_speedup_over_layer"]["repeat_ttft_s"], {"meta": 2, "observe": 4, "issue": 4})
        self.assertEqual(report["median_paired_speedup_over_meta"]["first_wall_s"], {"observe": 2, "issue": 2})

    @unittest.skipUnless(sys.platform == "linux", "Linux file advice")
    def test_cache_advice_requires_exact_owned_bytes(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.gguf"
        path.write_bytes(b"GGUF")
        sha = hashlib.sha256(b"GGUF").hexdigest()
        with patch.object(os, "posix_fadvise") as advise, patch.object(reads, "resident_pages", return_value=0):
            with reads.owned_gguf(path, sha, 4, False) as prepare:
                self.assertEqual(prepare(), 0)
            for digest, size in (("0"*64, 4), (sha, 5)):
                with self.assertRaises(ValueError), reads.owned_gguf(path, digest, size, True):
                    self.fail("Allowed an unverified GGUF")
            advise.assert_not_called()
            with reads.owned_gguf(path, sha, 4, True) as prepare:
                self.assertEqual(prepare(), 0)
                with self.assertRaises(BlockingIOError), reads.owned_gguf(path, sha, 4, True):
                    self.fail("Allowed simultaneous cache advice")
            self.assertEqual(advise.call_args.args[1:], (0, 0, os.POSIX_FADV_DONTNEED))
            os.link(path, path.with_suffix(".copy"))
            with self.assertRaisesRegex(ValueError, "private"), reads.owned_gguf(path, sha, 4, True):
                self.fail("Allowed a multiply linked file")
            advise.assert_called_once()

    @unittest.skipUnless(sys.platform == "linux", "Linux file advice")
    def test_change_and_failed_eviction(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "test.gguf"
        path.write_bytes(b"GGUF")
        sha = hashlib.sha256(b"GGUF").hexdigest()
        with patch.object(os, "posix_fadvise"), patch.object(reads, "resident_pages", return_value=1):
            with reads.owned_gguf(path, sha, 4, True) as prepare:
                with self.assertRaisesRegex(ValueError, "resident"):
                    prepare()
            with self.assertRaisesRegex(ValueError, "changed"), reads.owned_gguf(path, sha, 4, False) as prepare:
                path.write_bytes(b"changed")
                prepare()
