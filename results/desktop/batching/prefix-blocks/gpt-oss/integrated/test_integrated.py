"""Model-free boundary, negative-control and paired-launch checks."""
from copy import deepcopy
import unittest

import cases
from cases import a, HERE
import gate
import recovery
import timing


class Integrated(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = HERE/"raw/ossblocks58-quick.json"
        cls.doc, _ = gate.validate(cls.path,a.FIXTURE)

    def test_cutoffs(self):
        for name, expected in [
                ("quick", [256,256]),
                ("aligned", [768,768]),
                ("edges", [0,0,0,256,256,256,0]),
                ("limits", [768,768,0,768,0])]:
            plans = cases.plans(name,[],a.FIXTURE,[1,2,3])
            cuts = [gate.credit(x[0],list(range(1,x[1]+1)),y[0])[2] for x,y in zip(plans,plans[1:])]
            self.assertEqual(cuts,expected)
        plans = recovery.plans("recovery",[],a.FIXTURE)
        rows = [gate.credit(x[0],[1,2,3,4],y[0]) for x,y in zip(plans,plans[1:])]
        self.assertEqual(rows,[(768,257,0),(768,255,768),(768,9,768)])

    def test_actual_output_length_changes_eligibility(self):
        p = list(range(510))
        self.assertEqual([gate.credit(p,[42]*n,p)[2] for n in range(1,5)], [256,256,256,0])
        self.assertEqual(gate.credit(p[:255],[1,2,3],p[:255]+[1,2,5]), (257,257,0))

    def test_score_and_eligibility(self):
        doc = deepcopy(self.doc)
        run = doc["launches"][2]
        events = run["events"]
        i = next(i for i,s in enumerate(events) if s.startswith("llmcpu slots scores "))
        events[i] = events[i].rsplit(" ",1)[0]+" "+"2"*64
        result = gate.evaluate(doc,a.FIXTURE)
        self.assertFalse(result["passed"])
        self.assertEqual(result["differences"]["reuse"][0]["same_history"],[0])
        del run["slots"][0]["llmcpu_prefix_oss"]
        with self.assertRaises(ValueError):
            gate.evaluate(doc,a.FIXTURE)

    def test_marker_and_delivery(self):
        for prefix in ("llmcpu prefix blocks ", "llmcpu delivered ", "llmcpu slots view "):
            doc = deepcopy(self.doc)
            events = doc["launches"][2]["events"]
            events.remove(next(s for s in events if s.startswith(prefix)))
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                gate.evaluate(doc,a.FIXTURE)

    def test_timing(self):
        # The short aligned probe can never authorize real timings.
        with self.assertRaises(ValueError):
            timing.protocol(self.path,a.FIXTURE)
        fixture = dict(meta=dict(self.doc["meta"],timed=True), inputs=[], protocol={}, launches=[])
        for arm in timing.ORDER:
            launch = deepcopy(self.doc["launches"][gate.ARMS.index(arm)])
            del launch["controls"]["LLMCPU_TEST_SLOT_LOGITS"]
            launch["events"] = [s for s in launch["events"] if not s.startswith("llmcpu slots ")]
            scale = 1 if arm == "reuse" else 2
            launch.update(startup=0.5,wall=scale*3)
            for row in launch["rows"]:
                row["times"] = dict(wall=scale,first=scale*.8,prompt_ms=scale*750,generation_ms=scale*150)
            fixture["launches"].append(launch)
        result = timing.evaluate(fixture,self.doc,{},a.FIXTURE)["summary"]["sequence"]
        self.assertEqual((result["paired_ratio"],result["wins"],result["mad"]),(2,4,0))
        fixture["launches"][0]["rows"][0]["times"]["first"] = 9
        with self.assertRaises(ValueError):
            timing.evaluate(fixture,self.doc,{},a.FIXTURE)


if __name__ == "__main__":
    unittest.main()
