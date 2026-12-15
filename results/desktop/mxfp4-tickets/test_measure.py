"""Offline checks of the balanced order and count, timing and identity controls."""
import copy
import itertools
import unittest

import measure as m


def fixture():
    key = "pair3"
    shape = {"kind":"shape","inputs":2,"shared":72,"banks":72,"distinct_bytes":1586304000}
    # Shared ranks 0, 1 and 2 occur first.
    masks = {"kind":"masks", "values":[["0000000f","00000017"] for _ in range(24)]}
    traces = ["llmcpu MXFP4 AVX-VNNI","llmcpu MXFP4 rows AVX-512 VNNI"]
    widths = [0,64,160,320,480,960]
    targets = [[6480,38880],[6480,9720],[2592,3888],[1296,1944],[864,1296],[432,648]]
    controls = [masks,shape]
    for i in [0,1,2,3,4,5,5,4,3,2,1,0]:
        for v in (0,1):
            controls.append(dict(kind="check",width=widths[i],variant=v,mask=21,panels=targets[i],
                                 calls=216,scores=1658880))
    rounds = [masks,shape]
    for r in range(6):
        for index in [0,1,5,2,4,3]:
            w = widths[(index+r)%6]
            t = 10**7 if w else 2*10**7
            rounds.append(dict(kind="sample",round=r+1,width=w,scores=6635520,ns=[t,t]))
    files = {f:"1"*64 for f in ["widths.cpp","libggml.a","libggml-cpu.a","libggml-base.a","sweep"]}
    files.update({"probe":"2"*64,"graph.cpp":m.derive.BASE})
    files.update({k:v for k,v in m.sources().items() if k!="measure.py"})
    data = dict(spec=m.synthetic(key, "first"), rounds=6, reps=2, cpus=[0,2,4], source=m.sources(), build=files,
                probe=dict(rows=controls,events=traces), sweep=dict(rows=rounds,events=traces))
    data["summary"] = m.check_run(data)
    return data


class Schedule(unittest.TestCase):
    def test_route_order(self):
        for k in range(5):
            for order in ("first","last","rotate"):
                spec=m.synthetic(f"pair{k}",order)
                self.assertEqual(m.shape(spec)["shared"],24*k)
                for layer,(a,b) in enumerate(spec["masks"]):
                    active=8-k
                    shift={"first":0,"last":active-k,"rotate":layer}[order]
                    want=sum(1<<((i+shift)%active) for i in range(k))
                    self.assertEqual(int(a,16)&int(b,16),want)
                    self.assertEqual(int(a,16)|int(b,16),(1<<active)-1)

    def test_balance(self):
        square = [[(base+i)%6 for base in m.ORDER] for i in range(6)]
        self.assertTrue(all(sorted(w)==list(range(6)) for w in list(zip(*square))+square))
        self.assertEqual(sorted(p for row in square for p in itertools.pairwise(row)),
                         list(itertools.permutations(range(6),2)))
        for a,b in itertools.permutations(range(6),2):
            self.assertEqual(sum(row.index(a)<row.index(b) for row in square),3)

    def test_summary(self):
        result = m.verify(fixture())["summary"]
        self.assertEqual(result["comparisons"],(24+12+36*4)*1658880)
        self.assertEqual(result["timed"],72*1658880)
        for arm in result["by_width"][1:]:
            self.assertEqual((arm["paired"],arm["wins"],arm["baseline_first"],arm["wider_first"]),(2,6,2,2))

    def test_mutations(self):
        original=fixture()
        for mutation in (
            lambda t:t["build"].update({"graph.cpp":"a"*64}),
            lambda t:t["source"].update({"derive.py":"b"*64}),
            lambda t:t["probe"]["rows"][3].update(mask=7),
            lambda t:t["probe"]["rows"][2].update(calls=72),
            lambda t:t["probe"]["rows"][3].update(panels=[6480,9720]),
            lambda t:t["probe"]["rows"][1].update(banks=1),
            lambda t:t["probe"]["rows"][0]["values"][0].reverse(),
            lambda t:t["probe"]["events"].pop(),
            lambda t:t["sweep"]["rows"][10].update(width=960),
            lambda t:t["sweep"]["rows"][8].update(ns=[False,1]),
            lambda t:t["sweep"]["rows"][15].update(scores=0),
            lambda t:t["sweep"]["rows"].pop(),
            lambda t:t["summary"].update(timed=0),
            lambda t:t["summary"]["by_width"][1].update(paired=42),
        ):
            data=copy.deepcopy(original)
            mutation(data)
            with self.assertRaises(ValueError):
                m.verify(data)

    def test_probe(self):
        data=fixture()
        data.update(rounds=0,reps=0)
        with self.assertRaises(ValueError):
            m.check_run(data)
        data["sweep"]=None
        self.assertEqual(m.check_run(data),dict(comparisons=24*1658880))


if __name__=="__main__":
    unittest.main()
