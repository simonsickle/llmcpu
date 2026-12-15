"""Offline overlap and checker-identity checks with in-memory synthetic data."""
from unittest.mock import patch
import unittest

import scores
from test_scores import fixture
import verify


def sample(mode=3,suite="pilot"):
    doc = fixture(scores.Q4,mode,suite)
    doc["checker_sha256"]["candidate"] = verify.CANDIDATE
    return doc


def sealed(doc):
    doc["payload_sha256"] = scores.fingerprint(doc)
    return scores.validate(doc)


class TestArchive(unittest.TestCase):
    @patch.object(scores,"audit",sealed)
    def test_overlap(self):
        reports = [sample(),sample(1),sample(3,"expanded")]
        rows,total = verify.verify(reports)
        self.assertEqual((len(rows),total),(3,24))
        reports[1]["results"][0]["stream_sha256"] = "e"*64
        with self.assertRaises(ValueError):
            verify.verify(reports)

    @patch.object(scores,"audit",sealed)
    def test_identity(self):
        doc = sample()
        with self.assertRaises(ValueError):
            verify.verify([doc,doc])
        doc["checker_sha256"]["candidate"] = "e"*64
        with self.assertRaises(ValueError):
            verify.verify([doc])


if __name__=="__main__":
    unittest.main()
