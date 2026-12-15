"""Independent fixtures for the eight-round opposite-order comparison."""
import unittest

import check


def launches():
    out=[]
    a,b,c,d=check.WARM
    perms=((a,b,d,c),(b,c,a,d),(c,d,b,a),(d,a,c,b))
    for i,order in enumerate(("AB","BA","BA","AB","BA","AB","AB","BA")):
        for position,arm in enumerate(order):
            mode="prior" if arm=="A" else "rows"
            # The second process pays an additive 40 ms penalty. Prior is
            # intrinsically 20 ms slower, so the winner flips with order.
            t=(120 if arm=="A" else 100)+40*position
            requests=[dict(case=q,wall_ms=t,ttft_ms=50) for q in (check.COLD,*perms[i%4])]
            out.append(dict(round=i+1,arm=mode,requests=requests))
    return out


class Checks(unittest.TestCase):
    def test_balanced(self):
        data=check.clocks(launches())
        for key,cases in check.CASES.items():
            with self.subTest(group=key):
                for metric,ratio in ((0,280/240),(1,180/140)):
                    values,center,wins,both=check.blocks(data,cases,metric)
                    self.assertEqual((values,center,wins,both),([ratio]*4,ratio,4,0))

    def test_cold_control(self):
        data=launches()
        for row in data:
            if row["arm"]=="rows":
                row["requests"][0]["wall_ms"]+=500
        pairs=check.clocks(data)
        self.assertEqual(check.blocks(pairs,check.CASES["All five"],0)[2],0)
        self.assertEqual(check.blocks(pairs,check.WARM,0)[2],4)

    def test_invalid(self):
        for key in ("round","opposite","case","clock","size"):
            trial=launches()
            if key=="round":trial[0]["round"]=0
            if key=="opposite":trial[8:10]=trial[8:10][::-1]
            if key=="case":trial[7]["requests"][1:3]=trial[7]["requests"][1:3][::-1]
            if key=="clock":trial[0]["requests"][0]["wall_ms"]=1
            if key=="size":trial.pop()
            with self.subTest(key=key), self.assertRaises(ValueError):
                check.clocks(trial)


if __name__=="__main__":
    unittest.main()
