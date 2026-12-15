"""Check order and control diagnostics using small known examples."""
from statistics import median
import unittest

import check

ORDER = ["off","on"]*3+["on","off"]*3


class Tests(unittest.TestCase):
    def test_extreme_and_flat(self):
        two = check.sensitivity([2.]*12,ORDER)
        self.assertEqual(two["as_extreme"],2)
        self.assertEqual(two["above_one"],12)
        self.assertEqual(two["mad"],0.)
        flat = check.sensitivity([1.]*12,ORDER)
        self.assertEqual(flat["as_extreme"],64)
        self.assertIsNone(flat["order_r"])

    def test_pure_order(self):
        values = [2. if arm=="off" else .5 for arm in ORDER]
        r = check.sensitivity(values,ORDER)
        self.assertAlmostEqual(r["order_r"],1.)
        self.assertAlmostEqual(r["geometric_mean"],1.)
        self.assertEqual(r["as_extreme"],64)
        self.assertEqual(r["first"],{"off":2.,"on":.5})
        with self.assertRaises(ValueError):
            check.sensitivity(values,ORDER[:6]*2)

    def test_ratios_pair_before_median(self):
        active = [2.,3.,4.]*4
        controls = [.5,4.,2.]*4
        trials = []
        for i,arm,cases in check.s.schedule("complete"):
            rows = []
            for case in cases:
                gain = (active if case in check.GROUPS["active"] else controls)[i-1]
                value = gain if arm=="off" else 1.
                if case in ("warm","natural"):
                    value = 1e9
                rows.append(dict(case=case,ttft_ms=value))
            trials.append(dict(round=i,arm=arm,requests=rows))
        def statistics(values):
            return dict(wins=sum(r>1 for r in values),paired=median(values),
                        off_first=median(v for v,a in zip(values,ORDER) if a=="off"),
                        on_first=median(v for v,a in zip(values,ORDER) if a=="on"))
        table = {"active":{"ttft_ms":statistics(active)},"controls":{"ttft_ms":statistics(controls)}}
        doc = dict(trials=trials,summary=table)
        report = check.compare(doc,"ttft_ms")
        self.assertEqual(report["stats"]["relative"]["median"],2.)
        self.assertNotEqual(report["stats"]["relative"]["median"],median(active)/median(controls))
        self.assertEqual(report["pairs"][0]["ms"]["active"],dict(off=8.,on=4.))
        table["active"]["ttft_ms"]["wins"] -= 1
        with self.assertRaisesRegex(ValueError,"Different paired ratios"):
            check.compare(doc,"ttft_ms")


if __name__=="__main__":
    unittest.main()
