"""Exercise the diagnostic verifier with single-field changes and ordering errors."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import audit


class TestFallback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = audit.inputs()

    def test_identity(self):
        self.assertEqual(len(audit.native(self.bundle)), 4)

    def test_transfer(self):
        with TemporaryDirectory() as tmp:
            work = Path(tmp) / "trial"
            audit.extract(self.bundle, work)
            for name, raw in self.bundle.items():
                directory, key = name.split("/")
                if directory == "live72":
                    self.assertEqual((work / "local-runs/fused65/live72" / key).read_bytes(), raw)
                if directory == "probe" and key.endswith((".py", ".sh")):
                    self.assertEqual((work / "local-runs/slot74" / key).read_bytes(), raw)
            with self.assertRaises(FileExistsError):
                audit.extract(self.bundle, work)

    def test_instrumented_source(self):
        files = self.bundle.copy()
        name = "probe/granite_pipe.inc"
        files[name] = files[name].replace(b"overlaps(x),overlaps(ids)", b"overlaps(ids),overlaps(x)")
        with self.assertRaisesRegex(ValueError, "Probe identity"):
            audit.native(files)

    def test_rejected_log(self):
        key = "raw/pipe73-2-proof.log"
        files = self.bundle.copy()
        files[key] = files[key].replace(b"expected 5069", b"expected 4879")
        with self.assertRaisesRegex(ValueError, "pilot rejection"):
            audit.verify(files)

    def test_rows(self):
        for n in (2, 4):
            events = json.loads(self.bundle[f"raw/observed-{n}.trace.json"])
            reasons = json.loads(self.bundle[f"raw/reasons-{n}.json"])
            receipt, mismatch = audit.replay(n, events, reasons)
            self.assertEqual((receipt["lines"], receipt["q4"], receipt["q6"]), (4879, 2244, 2057))
            self.assertIn("observed 4879, expected 5069", mismatch)
            for change in ("early", "order", "extra", "score", "delivery", "guard", "microbatch"):
                with self.subTest(n=n, change=change):
                    rows, log = deepcopy(events), reasons.copy()
                    if change == "early":
                        rows[0][1].reverse()
                    elif change == "order":
                        rows[1][1][:2] = reversed(rows[1][1][:2])
                    elif change == "extra":
                        rows[-1][1].append(audit.layer(n, 23))
                    elif change == "score":
                        rows[2][2] = rows[1][2]
                    elif change == "delivery":
                        rows[0][3] = rows[1][3]
                    elif change == "guard":
                        log[0] = log[0].replace("10000", "01000")
                    elif change == "microbatch":
                        log[0], log[384] = log[384], log[0]
                    with self.assertRaises(ValueError):
                        audit.replay(n, rows, log)


if __name__ == "__main__":
    unittest.main()
