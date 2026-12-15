"""In-memory checks of the archived graph trial verifier. No native build needed."""
import json
import unittest

import verify


class CheckRecords(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = (verify.HERE / "raw/confirm/banks8.jsonl").read_text().splitlines()
        cls.lines = data[:72]

    def setUp(self):
        self.rows = [json.loads(line) for line in self.lines]

    def read(self):
        return verify.sample(self.rows, 8, 1, 24, 48)

    def test_confirmation(self):
        samples, changed = self.read()
        self.assertEqual(changed, 79555)
        self.assertEqual(verify.result(verify.ratios(samples)), "1.3430× (24/24)")

    def test_permutations(self):
        self.rows[0], self.rows[1] = self.rows[1], self.rows[0]
        with self.assertRaises(ValueError):
            self.read()
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.read()

    def test_bad_evidence(self):
        candidate = self.rows[2]
        for field, value in (("reference", "packed"), ("coverage", 1), ("checked_rows", 0),
                             ("slots", True), ("workers", 3.0), ("layout_delta", 0),
                             ("ms", [1.0]), ("unexpected", 0)):
            with self.subTest(field=field):
                self.rows[2] = dict(candidate, **{field: value})
                with self.assertRaises(ValueError):
                    self.read()

    def test_bad_timing(self):
        for invalid in (False, 0.0, -1.0, float("inf"), float("nan")):
            self.rows[-1]["ms"][-1] = invalid
            with self.assertRaises(ValueError):
                self.read()

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            json.loads('{"coverage":0,"coverage":92160}', object_pairs_hook=verify.unique)

    def test_projection_cost_before_ratio(self):
        cost = verify.weighted({1: {k: [1, 4] for k in verify.ARMS},
                                4: {k: [5, 1] for k in verify.ARMS}})
        self.assertEqual(cost["candidate"], [7, 9])
        cost["mapped"] = [14, 3]
        self.assertEqual(verify.ratios(cost), [2.0, 1/3])


if __name__ == "__main__":
    unittest.main()
