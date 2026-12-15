"""Check warm position accounting and publication arithmetic entirely in memory."""
import csv
import io
import unittest

from test_study import example
import archive
import study as s


class PositionChecks(unittest.TestCase):
    def setUp(self):
        scope=s.workload(False)
        scope.__enter__()
        self.addCleanup(scope.__exit__,None,None,None)
        self.proof,self.timing,self.digest=example("mapped",False)

    def test_positions(self):
        archive.position_check(self.timing)
        raw=archive.positions_csv({("time","mapped"):self.timing})
        rows=list(csv.DictReader(io.StringIO(raw.decode())))
        # The first request has three additional startup-related clocks.
        self.assertEqual(len(rows),8*(11+4*8))
        warm=[r for r in rows if r["case"]==s.LATE and r["metric"]=="after_first_ms"]
        self.assertEqual(len(warm),8)
        for n in range(1,5):
            pair=[r for r in warm if r["position"]==str(n)]
            self.assertEqual(len(pair),2)
            self.assertEqual(set(r["first_arm"] for r in pair),{"prior","rows"})
            self.assertTrue(all(r["winner"]=="rows" and float(r["ratio"])==625/315 for r in pair))
        by_slot=self.timing["positions"][s.req.C]["pairs"]
        by_slot[1]["slot"]=by_slot[0]["slot"]
        with self.assertRaises(ValueError):
            archive.position_check(self.timing)

    def test_ratio_control(self):
        values=self.timing["positions"][s.req.COLD]["pairs"]
        values[7]["ratios"]["wall_ms"]*=2
        with self.assertRaises(ValueError):
            archive.position_check(self.timing)

    def test_aggregate_control(self):
        trials=self.timing["trials"]
        for warm in (False,True):
            contrasts=archive.combined(trials,warm)
            self.assertEqual(contrasts["wall_ms"]["pairs"],8)
            self.assertEqual(contrasts["after_first_ms"]["paired"],3140/1580 if warm else 3765/1895)
            self.assertEqual(contrasts["after_first_ms"]["wins"],8)
        # Delay only first requests in the candidate arm. The warm
        # aggregation must not move, and the full comparison must move.
        warm=archive.combined(trials,True)
        for row in trials:
            if row["arm"]=="rows":
                row["requests"][0]["wall_ms"]+=10000
        self.assertEqual(archive.combined(trials,True),warm)
        self.assertEqual(archive.combined(trials,False)["wall_ms"]["wins"],0)


if __name__=="__main__":
    unittest.main()
