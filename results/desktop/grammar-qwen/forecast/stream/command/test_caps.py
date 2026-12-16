"""Offline checks built from the archived list decisions. No server is launched."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import caps as c


def sample(pins,model):
    # Slice real graph traces down to the plain / list / plain diagnostic.
    prior,refs = c.original(model)
    scores,runs = {},{}
    for i,(key,arm) in enumerate(c.LIMITS.items()):
        run = prior["rounds"][0]["runs"][arm]
        events = iter(run["events"])
        saved,rows = [],[]
        for row in run["rows"]:
            trace = c.p.events_for(events,row["timings"]["predicted_n"])
            if row["case"] in ("list","plain"):
                saved.extend(trace)
                rows.append(row)
        scores[arm] = run | dict(rows=rows,events=saved)

        # Only the checker consumes these synthetic CLI envelopes and clocks.
        ref = refs[arm]["list"]
        ids,prop = ref["identity"],ref["proposal"]
        t = dict(prompt_n=len(ids["prompt"]),predicted_n=len(ids["output"]),
                 draft_n=prop["offered"],draft_n_accepted=prop["accepted"])
        chat = dict(text=ids["text"],finish="stop",timings=t,ttft_s=.01,visible_s=.02,wall_s=.5,chunk_gap_max_ms=5)
        trace = ["llmcpu checked grammar head "+model,"llmcpu verification order 15","llmcpu AVX-512 VNNI"]
        report = dict(setup_s=.2,weights="mapped",batch=c.cmd.POOL,chat=chat,evidence=trace+c.cmd.trace(prop))
        status = " Schema forecast proposed an early list prefix." if key=="15" else c.cmd.STATUS
        start = (2*i+1)*10**9
        runs[key] = dict(arm="B",argv=c.argv(model,key),exit=0,stdout=ids["text"]+"\n",status=[model+status],
                         clock_ns=[start,start+10**8,start+10**9],report=report)
    doc = dict(model=model,config=c.config(model,pins),scores=scores,runs=runs)
    doc["summary"] = c.analyze(doc,pins)
    return doc


class Forecasts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = sample(PINS,c.MODELS["q3"])

    def reject(self,edit):
        body = deepcopy(self.doc)
        edit(body)
        with self.assertRaises(ValueError):
            c.validate(c.encode(body),PINS)

    def test_complete(self):
        for body in (self.doc,sample(PINS,c.MODELS["q2"])):
            result = c.validate(c.encode(body),PINS)
            s = result["summary"]
            self.assertEqual(s["63"],s["default"])
            self.assertEqual([s[k]["width"] for k in ("31","63")],[32,64])
            self.assertEqual(s["15"]["wide"],0)
            self.assertTrue(c.console(result).endswith(("PASS "+c.digest(c.encode(body))+"\n").encode()))

    def test_pin(self):
        ident = c.identity(PINS)
        for k in (c.BINARY,c.DRIVER,"src/desktop/schema_forecast.hpp"):
            with self.assertRaises(ValueError):
                c.identity(c.ledger(ident|{k:"0"*64}))

    def test_argv(self):
        self.reject(lambda doc:doc["runs"]["31"]["argv"].__setitem__(-1,"63"))
        self.reject(lambda doc:doc["runs"]["default"]["argv"].extend(["--draft-tokens","63"]))

    def test_wrong_flag_or_status(self):
        self.reject(lambda doc:doc["scores"]["seed"].update(wide=1))
        self.reject(lambda doc:doc["runs"]["31"].update(status=[]))
        self.reject(lambda doc:doc["runs"]["63"]["report"]["evidence"].pop())

    def test_score_mismatch(self):
        def change(doc):
            events = doc["scores"]["medium"]["events"]
            k = next(i for i,row in enumerate(events) if row.startswith(c.p.SCORE))
            events[k] = events[k][:-64]+"0"*64
        self.reject(change)

    def test_visible_answer(self):
        self.reject(lambda doc:doc["runs"]["15"].update(stdout="[]\n"))
        self.reject(lambda doc:doc["runs"]["default"]["report"]["chat"].update(finish="length"))

    def test_missing_controls(self):
        self.reject(lambda doc:doc["scores"].pop("medium"))
        self.reject(lambda doc:doc["runs"].pop("default"))
        self.reject(lambda doc:doc["summary"]["31"].update(fp32=0))


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    args,rest = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
