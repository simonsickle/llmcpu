"""The graph log must distinguish checked execution from ordinary packed arithmetic."""
import unittest

import audit


class GraphEvidence(unittest.TestCase):
    def test_artifacts(self):
        data = audit.manifest()
        self.assertEqual(len(data["candidate"]), 7)
        self.assertEqual(len(data["original"]), 5)
        rows = audit.verify((audit.HERE / "graph.log").read_text().splitlines())
        self.assertEqual(len(rows), 4)

    def test_rejections(self):
        raw = (audit.HERE / "graph.log").read_text()
        for before, after in [
            ("x8 mapped fallback", "x8 mapped declined"), ("309760", "309759"),
            ("tokens=1 slots=1", "tokens=2 slots=1"), ("slots=4", "slots=1"),
            ("graphs=20", "graphs=19"), ("FP32=2004480", "FP32=1"), ("inactive=16", "inactive=0"),
            ("mapped_vs_packed=1694106", "mapped_vs_packed=0"),
            ("PASS active=1", "llmcpu MXFP4 GEMV AVX-512 VNNI\nPASS active=1"),
            ("PASS active=1", "llmcpu MXFP4 x8 mapped fallback\nPASS active=1"),
            ("mapped declined", "mapped AVX-512 VNNI"), ("llmcpu MXFP4 stock", "llmcpu MXFP4 AVX-VNNI"),
        ]:
            with self.subTest(before=before, after=after), self.assertRaises(ValueError):
                audit.verify(raw.replace(before, after, 1).splitlines())


if __name__ == "__main__":
    unittest.main()
