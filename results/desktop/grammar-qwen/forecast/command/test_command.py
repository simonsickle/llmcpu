"""Recheck real JSON-list score rows with synthetic one-shot reply clocks."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest

import command as c


class Command(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The old Qwen3 experiment already issued both kinds of guesses.
        # Its synthetic command rows here never become timing evidence.
        model = "qwen3-0.6b"
        before = (c.PRIOR/"launch.sha256").read_text().splitlines()
        before.extend((c.runner.sha(c.ROOT/c.SCHEMA)+"  "+c.SCHEMA,
                       c.runner.sha(Path(c.__file__))+"  driver/command.py"))
        pins = ("\n".join(sorted(before,key=lambda row:row.split("  ",1)[1]))+"\n").encode()
        prior = json.loads(gzip.decompress((c.PRIOR/"raw/schema108-q3-proof.json.gz").read_bytes()))
        cfg = c.config(model,pins)
        scores = {}
        for arm,kind in c.ARMS.items():
            run = prior["rounds"][0]["runs"][kind]
            events = iter(run["events"])
            keep,lines = [],[]
            for row in run["rows"]:
                trial = c.p.events_for(events,row["timings"]["predicted_n"])
                if row["case"] in ("plain","list"):
                    keep.append(row)
                    lines.extend(trial)
            scores[arm] = run | dict(rows=keep,events=lines)
        refs = c.verify_scores(cfg,scores,c.reference(model))
        runs = []
        for i,arm in enumerate(c.ARMS):
            reply = scores[arm]["rows"][1]
            used = refs[arm]["proposal"]
            report = dict(weights="mapped",setup_s=1.0,batch=c.POOL,chat=reply,
                          evidence=scores[arm]["signals"]+c.trace(used))
            t = (1000+i*300)*10**9
            runs.append(dict(arm=arm,argv=c.args_for(model,arm),exit=0,stdout=reply["text"]+"\n",
                             report=report,clock_ns=[t,t+10**9,t+200*10**9],
                             status=[] if arm=="A" else [model+c.STATUS]))
        cls.pins = pins
        cls.proof = dict(phase="check",model=model,config=cfg,proof_sha256=None,scores=scores,
                         reference=c.describe(refs),runs=runs,summary={})

    def test_published_answers(self):
        for model in c.ORIGINAL:
            result = c.reference(model)
            self.assertTrue(result["strict"])
            self.assertEqual(len(result["identity"]["output"]),len(result["rows"]))
        raw = c.encode(self.proof)
        self.assertIn(c.digest(raw).encode(),c.console(c.validate(raw,self.pins)))

    def test_answer_and_trace(self):
        for what in ("reply","status","dispatch","command","cpu"):
            doc = deepcopy(self.proof)
            arm = doc["runs"][1]
            if what=="reply":
                arm["stdout"] += " "
            elif what=="status":
                arm["status"] = []
            elif what=="dispatch":
                arm["report"]["evidence"].append("llmcpu schema seed 1")
            elif what=="command":
                arm["argv"] = doc["runs"][0]["argv"]
            else:
                arm["report"]["batch"]["threads"] = 4
            with self.subTest(what=what),self.assertRaises(ValueError):
                c.validate(c.encode(doc),self.pins)

    def test_changed_score(self):
        doc = deepcopy(self.proof)
        events = doc["scores"]["B"]["events"]
        for i,event in enumerate(events):
            if event.startswith(c.p.SCORE):
                events[i] = event[:-64]+"0"*64
        with self.assertRaises(ValueError):
            c.validate(c.encode(doc),self.pins)

    def test_order_and_timing(self):
        proof = c.encode(self.proof)
        doc = self.proof | dict(scores=None,phase="time",proof_sha256=c.digest(proof),runs=[])
        for i,key in enumerate("ABBABAAB"):
            row = deepcopy(self.proof["runs"][int(key=="B")])
            t = (10000+i*300)*10**9
            row["clock_ns"] = [t,t+10**9,t+(200 if key=="A" else 100)*10**9]
            doc["runs"].append(row)
        doc["summary"] = c.analyze(doc,self.pins,proof)
        stats = c.validate(c.encode(doc),self.pins,proof)["summary"]["command_ms"]
        self.assertEqual((stats["median"],stats["a_first"],stats["b_first"],stats["wins"]),(2.,2.,2.,4))
        with self.assertRaises(ValueError):
            c.validate(c.encode(doc),self.pins)
        doc["runs"][2]["clock_ns"][0] = 1
        with self.assertRaises(ValueError):
            c.validate(c.encode(doc),self.pins,proof)


if __name__=="__main__":
    unittest.main()
