"""Collector tests use synthetic rows and isolate the driver's separately tested evidence checks."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import collect as c


def example():
    rows = [dict(ids=[0]*n,cache_n=0,tokens=[41,42],scores=["a"*64,"b"*64],text="AB")
            for n in (95,96,97,127,128,128,256,257)]
    other = deepcopy(rows)
    for row,credit in zip(other,(0,0,32,0,32,64,32,0),strict=True):
        row["cache_n"] = credit
    runs = dict(recompute=dict(rows=rows),partial=dict(rows=other))
    return dict(phase="check",config=dict(model=c.MODELS["q2"]),runs=runs,summary=c.recompute(runs))


def inspect(doc,log=b"console"):
    raw = {"edges117-q2-check.json":b"record","edges117-q2-check.log":log}
    with patch.object(c.e,"validate",return_value=doc),patch.object(c.e,"console",return_value=b"console"):
        return c.replay(raw,b"pins")


class BoundaryArchive(unittest.TestCase):
    def test_coverage(self):
        doc = example()
        records = inspect(doc)
        self.assertEqual(doc["summary"]["fp32_per_arm"],2430976)
        self.assertEqual(doc["summary"]["evaluated"]["partial"],1024)
        c.gate(records,False,True)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            c.gate(records,True,True)

    def test_archive_rejection_and_count_same_history(self):
        doc = example()
        row = doc["runs"]["partial"]["rows"][2]
        row.update(scores=["c"*64,"d"*64],tokens=[43,42],text="CB")
        with self.assertRaisesRegex(ValueError,"Different result"):
            inspect(doc)
        doc["summary"] = s = c.recompute(doc["runs"])
        self.assertEqual((s["same_history"],s["changed_same_history"],s["changed_scores"]),(15,1,2))
        self.assertEqual((s["changed_tokens"],s["changed_text"]),(1,1))
        records = inspect(doc)
        self.assertIn(b"reject",c.report(records))
        c.gate(records,False,False)
        with self.assertRaisesRegex(ValueError,"rejects"):
            c.gate(records,False,True)

    def test_score_only(self):
        doc = example()
        doc["runs"]["partial"]["rows"][5]["scores"][1] = "e"*64
        self.assertEqual(c.recompute(doc["runs"])["verdict"],"reject")

    def test_bad_credit_and_inputs(self):
        for k,v in (("cache_n",64),("ids",[1]*97),("tokens",[41])):
            doc = example()
            doc["runs"]["partial"]["rows"][2][k] = v
            with self.subTest(k=k),self.assertRaises(ValueError):
                inspect(doc)

    def test_identity(self):
        doc = example()
        with self.assertRaisesRegex(ValueError,"Console"):
            inspect(doc,b"wrong")
        with self.assertRaisesRegex(ValueError,"Missing"):
            c.replay({"edges117-q2-check.json":b"record"},b"pins")
        doc["phase"] = "avx2"
        with self.assertRaisesRegex(ValueError,"dispatch"):
            inspect(doc)


if __name__=="__main__":
    unittest.main()
