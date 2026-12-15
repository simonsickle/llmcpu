"""Exercise the offline checks without starting a model or invoking the compiler."""
import copy
import unittest

import archive
from proof import HERE, MODES, digest, panel_counts, parse, patch, proof, validate
import run


class Q8Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = proof()
        cls.records = archive.read(HERE / "raw", True)
        cls.payload, cls.log = cls.records["smoke"]
        cls.data = parse(cls.payload)

    def test_arithmetic(self):
        self.assertEqual(panel_counts(12), (2799, 2799, 5171576832))
        self.assertEqual(panel_counts(28), (2799, 2799, 12067012608))
        self.assertEqual(panel_counts(31), (2799, 2799, 13359906816))
        self.assertEqual(panel_counts(44), (3210, 2799, 14835253248))
        self.assertEqual(panel_counts(63), (3294, 2799, 22318940160))
        self.assertEqual(panel_counts(95), (3210, 2799, 13594787840))
        for n in (11, 16, 27, 32, 64):
            self.assertEqual(panel_counts(n), (0, 0, 0))

    def test_native(self):
        self.assertEqual(digest(patch()), run.PATCH)
        self.assertEqual(self.data["exe_sha256"], self.binary)
        self.assertEqual(set(self.records) - MODES.keys(), set())
        archive.check_archive(self.records, self.binary)

    def test_metadata(self):
        for field, value in (("format", True), ("rounds", 8), ("steps", 1), ("events", []),
                             ("exe_sha256", "0" * 64), ("cpus", [1, 2, 3]), ("summary", {}),
                             ("patch_sha256", "1" * 64), ("sources", {})):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate("smoke", dict(self.data, **{field: value}), self.binary)

    def test_trials(self):
        for field, value in (("arm", 0), ("round", 0), ("place", 0), ("ns", [0, 1]),
                             ("workers", [1, 2, 3]), ("output", [0, 1]),
                             ("logits_sha256", "5" * 64), ("matrix_workers", 3)):
            bad = copy.deepcopy(self.data)
            row = next(x for x in bad["rows"] if x.get("arm") == 1)
            row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate("smoke", bad, self.binary)

    def test_stable_wrong_counters(self):
        for field, delta in (("calls", 1), ("panel_macs", 32), ("mapped_workers", -3)):
            bad = copy.deepcopy(self.data)
            for row in bad["rows"]:
                if row.get("arm") == 1 and row["n"] == 12:
                    row[field] += delta
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate("smoke", bad, self.binary)

    def test_replacements(self):
        with self.assertRaises(ValueError):
            archive.merge(self.records, {"smoke": (self.payload + b" ", self.log)})
        with self.assertRaises(ValueError):
            archive.report({"smoke": (self.payload, self.log[:-1])}, self.binary)
        for data in (b'{"a":0,"a":1}', b'{"clock":NaN}'):
            with self.assertRaises(ValueError):
                parse(data)


if __name__ == "__main__":
    unittest.main()
