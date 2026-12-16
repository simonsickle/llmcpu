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

    def test_rejected_fenced_guess(self):
        before=dict(identity=dict(output=[73594,2236,198,9640,220,330,74639]),rows=["a"],
                    selected=dict(seed=0),proposal=dict(trace=[[1,"literal",2,3],[3,"literal",1,2]],
                                                       offered=3,accepted=2))
        now=copy.deepcopy(before)
        now["proposal"]["trace"].append([6,"seed",12,13])
        now["proposal"]["offered"]+=12
        c.rejected_guess(now,before)
        for trial in (5,7):
            now["proposal"]["trace"][2][0]=trial
            with self.assertRaisesRegex(ValueError,"rejected seed"):
                c.rejected_guess(now,before)
        now["proposal"]["trace"][2][0]=6
        now["selected"]["seed"]=1
        with self.assertRaisesRegex(ValueError,"rejected seed"):
            c.rejected_guess(now,before)
        now["selected"]["seed"]=0
        now["rows"][0]="b"
        with self.assertRaisesRegex(ValueError,"reverse decisions"):
            c.rejected_guess(now,before)

    def test_timing_gate(self):
        runs={"q2-proof":{"eligible":["labels"]},"q2-avx2":{},"q3-proof":{}}
        with self.assertRaisesRegex(ValueError,"Timing eligibility"):
            c.complete(runs)
        c.complete(runs|{"q2-time":{}})


if __name__=="__main__":
    unittest.main()
