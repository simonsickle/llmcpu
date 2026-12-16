"""Exercise the comparison against the previously published decisions, offline."""
import copy
import unittest
import collect as c


class Compare(unittest.TestCase):
    def setUp(self):
        self.base=c.reference("q2-proof")[0]["summary"]
        self.trial=copy.deepcopy(self.base)

    def test_trajectory(self):
        self.trial["list"]["trajectory"]="f"*64
        with self.assertRaisesRegex(ValueError,"target decisions"):
            c.compare("q2-proof",self.trial,self.base)

    def test_reverse_grade(self):
        self.trial["reverse"]["strict"]=not self.base["reverse"]["strict"]
        with self.assertRaisesRegex(ValueError,"target decisions"):
            c.compare("q2-proof",self.trial,self.base)

    def test_seed_scope(self):
        self.trial["labels"]["arms"]["both"]["accepted"]+=1
        c.compare("q2-proof",self.trial,self.base)
        with self.assertRaisesRegex(ValueError,"unaffected proposals"):
            c.compare("q3-proof",self.trial,self.base)
        self.trial["labels"]["arms"]["wide"]["accepted"]+=1
        with self.assertRaisesRegex(ValueError,"unaffected proposals"):
            c.compare("q2-proof",self.trial,self.base)

    def test_timing_gate(self):
        runs={"q2-proof":{"eligible":["labels"]},"q2-avx2":{},"q3-proof":{}}
        with self.assertRaisesRegex(ValueError,"Timing eligibility"):
            c.complete(runs)
        c.complete(runs|{"q2-time":{}})


if __name__=="__main__":
    unittest.main()
