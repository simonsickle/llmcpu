"""Exercise pack guards, reader accounting and request rotation without a server or cache advice."""
import contextlib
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

    def test_proc_uses_parenthesized_name_and_read_bytes(self):
        stat = b"123 (worker ) thread) S 4 5 6 7 8 9 17 11 19 13\n"
        with (patch.object(Path, "read_bytes", return_value=stat),
              patch.object(Path, "read_text", return_value="rchar: 876\nread_bytes: 4096\n")):
            self.assertEqual(reads.counters(123), dict(read_bytes=4096, minor_faults=17, major_faults=19))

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
                    hits = 5 if fault == "matches" else 3
                    client.evidence.append(f"llmcpu expert router forecasts 4 matches {hits}")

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
            self.assertEqual(batch["router"]["router_totals"], dict(forecasts=4, matches=3))
            self.assertEqual(batch["router"]["reader_layers"], [24])
            for row in batch.values():
                self.assertAlmostEqual(row["launch"]["ttft_s"], .35)
                self.assertEqual(row["first_minus_repeat"]["read_bytes"], 14)
                self.assertEqual(row["first"]["major_faults"], 2)

    def test_reject_mismatch_or_missing_proof(self):
        for fault in ("tokens", "shutdown", "stream", "router", "matches"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.simulate(fault)

    def test_router_requires_proof_for_each_reader(self):
        packed = {"42.pack": {"bytes": 4}, "43.pack": {"bytes": 8}}
        lines = ["llmcpu mapped 42.pack 4 bytes", "llmcpu mapped 43.pack 8 bytes"] + [
            "llmcpu expert reader 24 layers lookahead 2",
            "llmcpu expert reads routes 6 replaced 0 forecasts 2 matches 1 "
            "demand_bytes 24 forecast_bytes 8 skipped_bytes 32",
            "llmcpu expert router forecasts 5 matches 3",
        ]*2
        result = reads.evidence(lines, packed, "pipeline", 2)
        self.assertEqual(result["router_totals"], dict(forecasts=10, matches=6))
        self.assertEqual(result["reader_totals"]["matches"], 2)
        with self.assertRaises(ValueError):
            reads.evidence(lines[:-1], packed, "pipeline", 2)
        with self.assertRaises(ValueError):
            reads.evidence(lines, packed, "pipeline", 1)


if __name__ == "__main__":
    unittest.main()
