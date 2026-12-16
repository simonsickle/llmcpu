"""Test the repeat decision and independent alignment with altered inputs."""
from copy import deepcopy
import json
import unittest
import repeat as r


class TestRepeat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = {k:json.loads(r.RAW[r.parent_key(k,"json")]) for k in r.MODES}

    def test_orders(self):
        for doc in self.reports.values():
            x = r.ledgers(doc)
            for metric in r.NAMES:
                for a,b in r.PAIRS:
                    reference = doc["summary"]["total"][metric]["comparisons"][a+"/"+b].copy()
                    reference["n"] = len(reference.pop("ratios"))
                    self.assertEqual(reference,r.compare(x,metric,a,b))

    def test_clock(self):
        for field in ("place","arm","name","clock"):
            doc = deepcopy(self.reports["repack"])
            doc["rows"][13][field] = doc["rows"][14][field] if field!="name" else "warm"
            with self.assertRaises(ValueError):
                r.ledgers(doc)

    def test_replay(self):
        reused = {mode+"."+ext:r.RAW[r.parent_key(mode,ext)] for ext in ("json","log") for mode in r.MODES}
        with self.assertRaisesRegex(ValueError,"Reused or out-of-order"):
            r.evaluate(reused)
        reused["repack.log"] = reused["mapped.log"]
        with self.assertRaises(ValueError):
            r.evaluate(reused)

    def test_gate(self):
        data = {group:{k:{"plain/t0_8":dict(paired=1.05,overall=1.05,wins=23,left_first=1.03,right_first=1.01)}
                       for k in r.NAMES} for group in ("mapped-repeat","repack-repeat","repeat","combined")}
        self.assertTrue(r.gate(data,"t0_8"))
        for metric in ("body","wall"):
            for tag,key,cut in (("mapped-repeat","paired",1),("repack-repeat","paired",1),
                                ("repeat","paired",1.03),("repeat","wins",10),
                                ("repeat","left_first",1),("repeat","right_first",1),
                                ("combined","wins",20),("combined","overall",1.02)):
                tmp = deepcopy(data)
                tmp[tag][metric]["plain/t0_8"][key] = cut
                self.assertFalse(r.gate(tmp,"t0_8"))
        data["repeat"]["first"]["plain/t0_8"]["paired"] = 0.96999
        self.assertFalse(r.gate(data,"t0_8"))


if __name__=="__main__":
    unittest.main()
