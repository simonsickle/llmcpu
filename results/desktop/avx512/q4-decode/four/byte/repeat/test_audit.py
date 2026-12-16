"""Exercise decision boundaries using synthetic seconds and the first two actual checks."""
from copy import deepcopy
import unittest

import audit as a


def trials(ratio):
    runs = []
    for i in range(16):
        pair = []
        for arm,d in (("plain",ratio),("x4",1)):
            row = dict(name="cache",clock=[0,1,1+d,1+d+0.1])
            pair.append(dict(arm=arm,rows=[dict(name="warm"),row,dict(row,name="brief")]))
        runs.extend(pair if i%2 else reversed(pair))
    return runs


class Test(unittest.TestCase):
    def test_original(self):
        q2,q3 = [a.record(a.HERE,m,None) for m in ("q2","q3")]
        self.assertEqual(a.measurements(q2,"total","body")[3],5)
        self.assertEqual(a.measurements(q3,"total","body")[3],4)
        self.assertAlmostEqual(a.measurements(q2,"total","body")[2],1.110724,places=5)
        self.assertAlmostEqual(a.measurements(q3,"total","body")[2],1.001343,places=5)
        self.assertGreater(a.times(q3)[0],a.times(q2)[1])

    def test_conditions(self):
        self.assertTrue(all(a.decide(trials(1.25)).values()))
        self.assertFalse(any(a.decide(trials(0.90)).values()))
        with self.assertRaises(ValueError):
            a.decide(trials(1.25)[:16])
        good,bad = trials(1.25),trials(0.90)
        self.assertTrue(a.decide(bad[:8]+good[8:])["wins"])
        self.assertFalse(a.decide(bad[:10]+good[10:])["wins"])
        order = [r if i%4<2 else bad[i] for i,r in enumerate(good)]
        self.assertFalse(a.decide(order)["both_orders"])
        by_task = deepcopy(good)
        for r in by_task:
            if r["arm"]=="plain":
                r["rows"][-1]["clock"] = [0,1,1.96,2.06]
        self.assertFalse(a.decide(by_task)["both_tasks"])
        self.assertTrue(a.decide(by_task)["generation"])


if __name__=="__main__":
    unittest.main()
