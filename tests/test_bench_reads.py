"""Exercise pack guards, reader accounting and request rotation without a server or cache advice."""
import contextlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_reads as reads


class ReadRequests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.model = self.folder / "test.gguf"
        self.model.write_bytes(b"source")
        self.pack = self.folder / "42.pack"
        self.pack.write_bytes(b"pack")
        self.info = dict(sources=reads.weight_cache.sources(self.model),
                         packed={self.pack.name: reads.weight_cache.identity(self.pack)},
                         sha256={str(self.model): "model", self.pack.name: reads.weight_cache.sha256(self.pack)})
        (self.folder / "manifest.json").write_text(json.dumps(self.info))

    @unittest.skipUnless(sys.platform == "linux", "Linux cache advice")
    def test_only_verified_prepared_descriptors(self):
        def advise(fd, start, size, advice):
            self.assertEqual(os.fstat(fd).st_ino, self.pack.stat().st_ino)
            self.assertEqual((start, size, advice), (0, 0, os.POSIX_FADV_DONTNEED))

        with (patch.object(os, "posix_fadvise", side_effect=advise) as drop,
              patch.object(reads, "resident_pages", return_value=1)):
            self.assertEqual(reads.prepare(self.folder, self.info, False, False), 1)
            drop.assert_not_called()
            self.assertEqual(reads.prepare(self.folder, self.info, True, True), 1)
            self.info["sha256"][self.pack.name] = "mismatch"
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                reads.prepare(self.folder, self.info, True, True)
            (self.folder / "other").hardlink_to(self.pack)
            with self.assertRaisesRegex(ValueError, "private"):
                reads.prepare(self.folder, self.info, True, False)
            for name in ("../42.pack", "test.gguf", "13.pack"):
                self.info["packed"] = {name: reads.weight_cache.identity(self.model)}
                if name == "13.pack":
                    (self.folder / name).symlink_to(self.model)
                with self.assertRaises((OSError, ValueError)):
                    reads.prepare(self.folder, self.info, True, False)
            drop.assert_called_once()

    def test_mincore_counts_low_bit_of_partial_pages(self):
        self.pack.write_bytes(bytes(reads.mmap.PAGESIZE+1))

        def mincore(address, length, vector):
            self.assertEqual(length.value, reads.mmap.PAGESIZE+1)
            vector[:] = [3, 2]
            return 0

        with patch.object(reads.ctypes, "CDLL", return_value=SimpleNamespace(mincore=mincore)), self.pack.open("rb") as f:
            self.assertEqual(reads.resident_pages(f.fileno()), 1)

    def test_mincore_windows_end_on_file_boundary(self):
        window = reads.mmap.ALLOCATIONGRANULARITY
        self.pack.write_bytes(bytes(2*window+1))
        lengths = []

        def mincore(address, length, vector):
            lengths.append(length.value)
            vector[-1] = 1
            return 0

        with (patch.object(reads, "MINCORE_WINDOW", window),
              patch.object(reads.ctypes, "CDLL", return_value=SimpleNamespace(mincore=mincore)),
              self.pack.open("rb") as f):
            self.assertEqual(reads.resident_pages(f.fileno()), 3)
        self.assertEqual(lengths, [window, window, 1])

    def test_proc_uses_parenthesized_name_and_read_bytes(self):
        stat = b"123 (worker ) thread) S 4 5 6 7 8 9 17 11 19 13\n"
        with (patch.object(Path, "read_bytes", return_value=stat),
              patch.object(Path, "read_text", return_value="rchar: 876\nread_bytes: 4096\n")):
            self.assertEqual(reads.counters(123), dict(read_bytes=4096, minor_faults=17, major_faults=19))

    def test_score_probe_checks_losers_prefix_and_exit(self):
        fake = self.folder / "check-desktop-logits"
        fake.write_bytes(b"binary")
        modes = {key: reads.MODES[key] for key in ("packed", "selected")}

        @contextlib.contextmanager
        def checker(cmd, *, env, stdout, stderr):
            self.assertEqual(cmd, [fake, self.model, "3", "3", "1", "1", "2"])
            selected = env["LLMCPU_PACK_DENSE"] == "0"
            stderr.write(b"llmcpu mapped 42.pack 4 bytes\n")
            if selected:
                stderr.write(b"llmcpu selected expert read-ahead\n")
            header = struct.pack("<4i", int(selected and fault == "prefix"), 0x4c435055, 2, 2)
            row = struct.pack("<2i2f", 0, 1, float(selected and fault == "score"), 2.)
            yield SimpleNamespace(stdout=io.BytesIO(header+row*2), kill=lambda: None,
                                  wait=lambda timeout: int(selected and fault == "exit"))

        with (patch.object(reads, "MODES", modes), patch.object(reads, "prepare", return_value=0),
              patch.object(reads.local, "runtime", return_value=fake),
              patch.object(reads.weight_cache, "check", return_value=self.folder),
              patch.object(reads.subprocess, "Popen", checker), contextlib.redirect_stdout(io.StringIO())):
            fault = ""
            result = reads.score_checks(self.model, 3, 2, True)
            self.assertEqual(result["modes"]["packed"]["scores"]["logits"], 4)
            for fault in ("prefix", "score", "exit"):
                with self.subTest(fault=fault), self.assertRaises(RuntimeError if fault=="exit" else ValueError):
                    reads.score_checks(self.model, 3, 2, True)

    def simulate(self, fault=None):
        args = SimpleNamespace(model=self.model, threads=3, mask="0x15", rounds=len(reads.MODES),
                               steps=2, prompt="tiny", drop_pack=False)
        clock = SimpleNamespace(now=0.)

        @contextlib.contextmanager
        def server(model, backend, threads, ctx, **options):
            mode = options["weights"]
            flag = int(os.environ["LLMCPU_LOOKAHEAD"])
            self.assertEqual((backend, threads, options["mask"]), ("cpu", 3, "0x15"))
            self.assertEqual((options["batch_threads"], options["batch_mask"]), (3, "0x15"))
            self.assertTrue(options["bench"])
            self.assertNotIn("LLMCPU_PREFETCH", os.environ)
            client = SimpleNamespace(json=lambda *a: {"tokens": [1]}, pid=9, setup=.2, mode=mode, started=clock.now)
            clock.now += client.setup + .1  # load plus tokenization
            yield client
            client.evidence = ["llmcpu mapped 42.pack 4 bytes"]
            if mode == "stream" and fault != "stream":
                client.evidence.append("llmcpu selected expert read-ahead")
                if os.environ["LLMCPU_PACK_DENSE"] != "0" or fault == "dense":
                    client.evidence.append("llmcpu prefetched dense pack 4096 bytes")
            if mode == "pipeline":
                client.evidence.append(f"llmcpu expert reader 24 layers lookahead {flag}")
                if fault != "shutdown":
                    client.evidence.append(f"llmcpu expert reads routes 8 replaced 4 forecasts {flag} matches {flag}"
                                           f" demand_bytes 128 forecast_bytes {flag*16} skipped_bytes 32")
                if flag >= 2 and fault != "router":
                    if fault != "missing":
                        gates = 0 if fault == "unsupported" else 23
                        client.evidence.append(f"llmcpu prepared {gates} expert read routers")
                    hits = flag + 1 if fault == "matches" else flag
                    forecasts = flag + 1 if fault == "disagree" else flag
                    client.evidence.append(f"llmcpu expert router forecasts {forecasts} matches {hits}")

        def measure(client, prompt, steps, expected):
            self.assertEqual((prompt, steps, expected), ("The", 2, 1))
            fail = fault == "tokens" and client.mode == "pipeline"
            wall = 2 if client.mode == "stream" else 1
            clock.now += wall
            return dict(ttft_s=.05, wall_s=wall, tokens=[1, 3 if fail else 2])

        samples = [dict(read_bytes=n, minor_faults=n//2, major_faults=n//8)
                   for n in [4, 20, 21, 23]] * (args.rounds*len(reads.MODES))
        with (patch.dict(os.environ, LLMCPU_PREFETCH="all"), patch.object(reads.local, "running", server),
              patch.object(reads.time, "perf_counter", side_effect=lambda: clock.now),
              patch.object(reads.local, "measure", measure), patch.object(reads, "counters", side_effect=samples),
              patch.object(reads.weight_cache, "check", return_value=self.folder),
              patch.object(reads, "prepare", return_value=1), contextlib.redirect_stdout(io.StringIO())):
            return reads.run(args)

    def test_requests_and_counter_scope(self):
        report = self.simulate()
        self.assertNotIn(str(self.folder), json.dumps(report))
        self.assertEqual([next(iter(r)) for r in report["rounds"]], list(reads.MODES))
        self.assertEqual(report["rounds"][0]["stream"]["dense_hint_bytes"], 4096)
        self.assertEqual(report["rounds"][0]["selected"]["dense_hint_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "Dense pack"):
            self.simulate("dense")
        speedups = report["median_paired_speedup_over_packed"]
        self.assertEqual(speedups["first"]["stream"], .5)
        self.assertAlmostEqual(speedups["launch"]["stream"], 1.3/2.3)
        self.assertAlmostEqual(speedups["launch_ttft"]["stream"], 1.)
        self.assertEqual(report["median_process_read_bytes"]["packed"],
                         dict(ready=4, first=16, launch=20, repeat=2, through_repeat=23))
        for batch in report["rounds"]:
            self.assertEqual(batch["history"]["reader_totals"]["forecast_bytes"], 16)
            self.assertEqual(batch["pipeline"]["reader_totals"]["forecast_bytes"], 0)
            self.assertEqual(batch["router"]["reader_totals"]["forecasts"], 2)
            self.assertEqual(batch["router"]["router_totals"], dict(forecasts=2, matches=2))
            self.assertEqual(batch["router"]["prepared_routers"], 23)
            self.assertEqual(batch["router"]["reader_layers"], [24])
            for row in batch.values():
                self.assertAlmostEqual(row["launch"]["ttft_s"], .35)
                self.assertEqual(row["first_minus_repeat"]["read_bytes"], 14)
                self.assertEqual(row["first"]["major_faults"], 2)

    def test_reject_mismatch_or_missing_proof(self):
        for fault in ("tokens", "shutdown", "stream", "router", "matches", "disagree", "unsupported", "missing"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.simulate(fault)

    def test_warm_gate_and_impossible_byte_counts(self):
        packed = {"42.pack": {"bytes": 4}}
        lines = ["llmcpu mapped 42.pack 4 bytes", "llmcpu expert reader 2 layers lookahead 2",
                 "llmcpu prepared 1 expert read routers", "llmcpu expert router forecasts 0 matches 0",
                 "llmcpu expert reads routes 2 replaced 0 forecasts 0 matches 0 "
                 "demand_bytes 0 forecast_bytes 0 skipped_bytes 4"]
        self.assertEqual(reads.evidence(lines, packed, "pipeline", 2)["prepared_routers"], 1)
        for field in ("skipped_bytes", "forecast_bytes"):
            bad = lines[:-1] + [lines[-1].replace(field+" ", field+" 1" if field=="forecast_bytes" else field+" -")]
            with self.assertRaises(ValueError):
                reads.evidence(bad, packed, "pipeline", 2)

    def test_router_requires_proof_for_each_reader(self):
        packed = {"42.pack": {"bytes": 4}, "43.pack": {"bytes": 8}}
        lines = ["llmcpu mapped 42.pack 4 bytes", "llmcpu mapped 43.pack 8 bytes",
                 "llmcpu prepared 46 expert read routers"] + [
            "llmcpu expert reader 24 layers lookahead 2",
            "llmcpu expert reads routes 6 replaced 0 forecasts 2 matches 1 "
            "demand_bytes 24 forecast_bytes 8 skipped_bytes 32",
            "llmcpu expert router forecasts 2 matches 1",
        ]*2
        result = reads.evidence(lines, packed, "pipeline", 2)
        self.assertEqual(result["router_totals"], dict(forecasts=4, matches=2))
        self.assertEqual(result["reader_totals"]["matches"], 2)
        with self.assertRaises(ValueError):
            reads.evidence(lines[:-1], packed, "pipeline", 2)
        with self.assertRaises(ValueError):
            reads.evidence(lines, packed, "pipeline", 1)


if __name__ == "__main__":
    unittest.main()
