"""Negative controls for comparisons across independent server builds."""
from copy import deepcopy
import gzip
import unittest

import check


class RebuildTests(unittest.TestCase):
    def test_same_server(self):
        with self.assertRaises(ValueError):
            check.read_targets(("0"*64 + "  build/linux/bin/llama-server\n" +
                                "0"*64 + "  build/desktop-avx2/bin/llama-server\n").encode())

    def test_cross_build_signature(self):
        label = "reuse51-directory_granite-moe"
        raw = gzip.decompress((check.verify.RAW / (label + ".json.gz")).read_bytes())
        doc = check.verify.audit.decode(raw)
        expected = check.score_signature(doc)
        other = deepcopy(doc)
        for launch in other["rounds"][0].values():
            launch["wall_s"] += 5
            launch["rows"][0]["ttft_s"] /= 2
        self.assertEqual(check.score_signature(other), expected)
        for arm in expected:
            for field in ("ids", "scores", "tokens", "cache_n", "text_sha256"):
                with self.subTest(arm=arm, field=field):
                    row = other["rounds"][0][arm]["rows"][0]
                    original, row[field] = row[field], None
                    self.assertNotEqual(expected, check.score_signature(other))
                    row[field] = original
        other["rounds"][0]["blocks"]["trace"].pop()
        self.assertNotEqual(expected, check.score_signature(other))


if __name__ == "__main__":
    unittest.main()
