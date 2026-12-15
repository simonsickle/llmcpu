"""Offline checks of the archived evidence and failure cases. No compilation or graph execution."""
import unittest

import report as r


class HeadReport(unittest.TestCase):
    def test_archive(self):
        r.verify()

    def test_worker_checks(self):
        setup, binding = r.records(r.ROOT/"pilot")[:2]
        for row, change in (
            (setup, {"pack_cpus":[0,0,4]}),
            (setup, {"minor_faults":-1}),
            (binding, {"cpus":[0,0,2]}),
            (binding, {"cpus":[0,2,4]}),
            (binding, {"cpus":[4,False,2]}),
            (binding, {"cpus":[4,0,2,6]}),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                r.check_record({**row, **change})

    def test_reject_invalid_pilot(self):
        old = r.ROOT/"invalid/pilot"
        with self.assertRaisesRegex(ValueError, "worker data"):
            r.study(old, 1)
        with self.assertRaisesRegex(ValueError, "study inputs"):
            r.inputs(old, r.ROOT)

    def test_invalid_observations(self):
        row = r.records(r.ROOT/"pilot")[5]
        for value in (0, -1, float("nan"), float("inf"), False):
            with self.subTest(value=value), self.assertRaises(ValueError):
                r.check_record(dict(row, ms=[value]*6))
        with self.assertRaisesRegex(ValueError, "Duplicate JSON"):
            r.unique([("arm", "raw"), ("arm", "x32")])
        with self.assertRaisesRegex(ValueError, "records"):
            r.study(r.ROOT/"pilot", 4)

    def test_aggregates(self):
        full, small = [], []
        for name, n, outputs in (("pilot", 1, 47545344), ("reuse", 4, 332817408)):
            setup, samples, checked = r.study(r.ROOT/name, n)
            self.assertEqual(checked, outputs)
            for (k, m, _), values in samples.items():
                stats = r.contrast(values, setup[k, m]["pack_ms"])
                (small if m <= 4096 else full).append(stats)
        self.assertEqual((len(small), len(full)), (8, 8))
        self.assertEqual(sum(v["wins"] for v in full), 2)
        self.assertTrue(all(max(v["raw_first"], v["x32_first"]) < 1 and v["payback"] == "none" for v in full))
        self.assertTrue(all(v["wins"] == 8 for v in small))
        payback = [v["payback"] for v in small]
        self.assertEqual((min(payback), max(payback)), (136, 559))


if __name__ == "__main__":
    unittest.main()
