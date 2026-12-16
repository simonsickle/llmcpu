"""Offline controls and small synthetic protocol tests for the 31-token setting."""
from copy import deepcopy
import unittest

import stream as s


class Streaming(unittest.TestCase):
    def test_pins(self):
        pins = s.expected_pins()
        self.assertEqual(len(s.HASHES),9)
        self.assertIn(b"  driver/stream.py\n",pins)
        for alias in s.MODELS:
            cfg = s.config(alias,pins)
            self.assertEqual(cfg["inputs_sha256"],s.digest(pins))
            self.assertEqual(cfg["server_sha256"],"b6dde57afc969b2bd4d84fc03cd9e94af3925bc843212868ff7256f82a1d4f55")
            self.assertRaises(ValueError,s.config,alias,pins.replace(b"stream.py",b"stream.pz"))
            self.assertRaises(ValueError,s.config,alias,(s.FENCE/"launch.sha256").read_bytes())

    def test_historical_replay(self):
        for alias in s.MODELS:
            for phase in ("proof","avx2"):
                controls = s.reference(alias,phase)
                self.assertIn("direct",controls)
                self.assertIn("schema",controls)
                self.assertNotIn("medium",controls)
                s.compare(alias,phase,controls)
                for k in ("direct","schema"):
                    changed = deepcopy(controls)
                    changed[k]["list"]["rows"][0] = "!"*64
                    self.assertRaises(ValueError,s.compare,alias,phase,changed)
                for row in controls["direct"].values():
                    self.assertEqual(len(row["rows"]),len(row["identity"]["output"]))
                self.assertTrue(controls["direct"]["list"]["strict"])
                self.assertFalse(controls["direct"]["clipped"]["strict"])
                self.assertFalse(controls["direct"]["reverse"]["strict"])

    def test_protocol_isolation(self):
        self.assertIs(s.runner.p,s.p)
        self.assertIsNot(s.p,s.prior)
        self.assertIn("wide",s.prior.ARMS)
        self.assertNotIn("medium",s.prior.ARMS)
        self.assertEqual(s.ARMS,{"direct":(0,0,15),"schema":(0,0,15),"seed":(1,0,15),
                          "medium":(1,1,31),"both":(1,1,63)})
        self.assertEqual(s.schedule("proof")[0][0],list(s.ARMS))
        self.assertEqual(s.schedule("avx2")[0][0],["direct","schema","medium","both"])
        self.assertRaises(ValueError,s.schedule,"unexpected")

    def test_rotation_and_gap_statistics(self):
        schedule = s.schedule("time")
        self.assertEqual(len(schedule),4)
        groups = []
        for i,(order,cases) in enumerate(schedule):
            self.assertEqual(cases,list(s.TIMED[::1 if i%2==0 else -1]))
            self.assertEqual(set(order),set(s.ARMS)-{"direct"})
            runs = {}
            for k in order:
                sec = 2 if k=="schema" else 1
                runs[k] = dict(rows=[dict(case=case,wall_s=sec,visible_s=.1,chunk_gap_max_ms=10+i)
                                     for case in cases])
            groups.append(dict(order=order,runs=runs))
        for k in schedule[0][0]:
            self.assertEqual(sorted(order.index(k) for order,_ in schedule),list(range(4)))
            for other in set(schedule[0][0])-{k}:
                self.assertEqual(sum(order.index(k)<order.index(other) for order,_ in schedule),2)
        sample = s.p.times(groups,list(s.TIMED))["total"]["arms"]["medium"]
        for key in ("median","median_s","combined","schema_first","other_first"):
            self.assertEqual(sample[key],2)
        self.assertEqual(sample["wins"],4)
        self.assertEqual(sample["median_max_gap_ms"],11.5)
        self.assertEqual(sample["worst_gap_ms"],13)
        s.clocks(dict(rounds=groups))
        for value in (None,0,-1,False,True,float("nan"),float("inf")):
            groups[0]["runs"]["medium"]["rows"][0]["chunk_gap_max_ms"] = value
            self.assertRaises(ValueError,s.clocks,dict(rounds=groups))

    def test_width_and_clipping(self):
        def events(offer,n):
            return [s.p.DELIVER+"7"]*18+[s.p.SCHEMA+tag+" "+str(offer)
                   for tag in ("wide","source","draft")]+[s.p.BATCH+str(n)]
        self.assertEqual(s.p.proposals(events(31,32),"medium","list",None),[[18,"wide",31,32]])
        self.assertEqual(s.p.proposals(events(31,9),"medium","clipped",None),[[18,"wide",31,9]])
        self.assertRaises(ValueError,s.p.proposals,events(31,9),"medium","list",None)
        self.assertRaises(ValueError,s.p.proposals,events(63,64),"medium","list",None)
        self.assertRaises(ValueError,s.p.proposals,events(32,9),"medium","clipped",None)
        self.assertRaises(ValueError,s.p.proposals,events(31,32),"seed","list",None)

    def test_admission(self):
        def example():
            arms = {k:dict(selected=dict(seed=1,wide=int(k!="seed")),widths=[13,s.ARMS[k][2]+1])
                    for k in ("seed","medium","both")}
            return {task:dict(strict=True,arms=deepcopy(arms)) for task in s.TIMED}
        self.assertEqual(s.approved(example()),list(s.TIMED))
        for arm in ("seed","medium","both"):
            rules = example()
            rules["list"]["arms"][arm]["selected"]["seed"] = 0
            self.assertEqual(s.approved(rules),["labels"])
        for arm in ("medium","both"):
            rules = example()
            rules["labels"]["arms"][arm]["selected"]["wide"] = 0
            self.assertEqual(s.approved(rules),["list"])
            rules = example()
            rules["labels"]["arms"][arm]["widths"][-1] -= 1
            self.assertEqual(s.approved(rules),["list"])
        rules = example()
        rules["list"]["strict"] = False
        self.assertEqual(s.approved(rules),["labels"])


if __name__=="__main__":
    unittest.main()
