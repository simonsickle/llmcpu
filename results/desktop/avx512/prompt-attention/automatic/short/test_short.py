"""Audit the published order, clocks, proof bindings and summary without a model."""
from copy import deepcopy
from statistics import median
import unittest
import short


class Short(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pins = (short.PARENT/"launch.sha256").read_bytes()
        cls.docs = []
        for n in (3,4):
            ref = short.refs(n,pins,None)
            data = short.verify((short.HERE/f"short-{n}.json").read_bytes(),ref)
            cls.docs.append((data,ref))

    def test_summary(self):
        for data,ref in self.docs:
            launches = data["launches"]
            self.assertEqual([r["arm"] for r in launches],
                             ["plain","auto","auto","plain","auto","plain","plain","auto"]*4)
            for name,k in (("first_ms",1),("whole_ms",2)):
                durations = [[(r["clock_ns"][k]-r["clock_ns"][0])/1e6
                              for r in launches if r["arm"]==arm] for arm in ("plain","auto")]
                ratios = [a/b for a,b in zip(*durations,strict=True)]
                m = data["summary"][name]
                self.assertEqual((m["plain"],m["auto"]),tuple(map(median,durations)))
                self.assertEqual(m["wins"],sum(x>1 for x in ratios))
                self.assertEqual(m["paired"],median(ratios))
                self.assertEqual(m["overall"],sum(durations[0])/sum(durations[1]))
                for order,idx in (("AB",(0,3)),("BA",(1,2))):
                    self.assertEqual(m["order"][order],median(x for i,x in enumerate(ratios) if i%4 in idx))

    def test_reject(self):
        for data,ref in self.docs:
            for path,wrong in [
                (("config","threads"),1), (("proofs","check"),"x"), (("driver",),"x"),
                (("launches",0,"pair"),2), (("launches",0,"arm"),"auto"),
                (("launches",0,"argv"),[]), (("launches",0,"stdout"),"Paris"),
                (("launches",0,"stderr"),data["launches"][1]["stderr"]),
                (("launches",0,"usage","inblock"),-1), (("launches",0,"exit"),1),
                (("launches",0,"clock_ns",1),1), (("launches",1,"clock_ns",0),1),
                (("summary","first_ms","wins"),-1), (("summary","loading_share"),2),
                (("launches",),data["launches"][:-1])
            ]:
                with self.subTest(path=path), self.assertRaises(ValueError):
                    changed = node = deepcopy(data)
                    for k in path[:-1]:
                        node = node[k]
                    node[path[-1]] = wrong
                    short.verify(short.chat.encode(changed),ref)


if __name__=="__main__":
    unittest.main()
