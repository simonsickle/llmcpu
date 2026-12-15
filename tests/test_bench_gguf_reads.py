"""Check raw read accounting on tiny fixtures without evicting real files."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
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
