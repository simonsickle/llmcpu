"""Exercise ordered acceptance, discarded logits, report binding and grading without a model."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import records as r


def simulate(phase,arm,cases,round_no):
    signals = ["llmcpu Q4_K AVX2" if phase=="avx2" else r.FOUR]
    if arm!="direct":
        signals.append("llmcpu verification order 15")
    events,rows = [],[]
    for name in ("plain",*cases,"plain"):
        candidate = arm=="auto" and name in r.TIMED
        prompt = [8,9,list(r.TASKS).index(name)]
        if candidate:
            events.append(r.MARK)
        n = 0
        for width,got in ([(1,1),(3,2),(1,1)] if candidate else [(1,1)]*4):
            if width>1:
                events.extend([r.FORECAST+"2 candidate tokens",r.p.BATCH+"3"])
            if phase!="time":
                pp = int(n==0)
                size = len(prompt) if pp else width
                start = len(prompt)-1+n if n else 0
                events.append(f"{r.p.VIEW}0 {size} 0 {start} {pp} {width} {pp*size}")
                for i in range(width):
                    pos = len(prompt)-1+n+i
                    value = "discarded" if i>=got else name+str(pos)
                    h = r.digest(value.encode())
                    events.append(f"{r.p.SCORE}0 {pos} {pp} 151936 {h}")
            events.extend(r.p.DELIVER+str(i) for i in range(n,n+got))
            n += got
        t = dict(prompt_n=len(prompt),predicted_n=n,draft_n=2*int(candidate),draft_n_accepted=int(candidate))
        rows.append(dict(case=name,timings=t,prompt=prompt,text=r.TASKS[name][2],finish="stop",
                         ttft_s=.05,visible_s=.08,chunk_gap_max_ms=3.5+round_no,
                         wall_s=.9-.1*r.ARMS.index(arm)+round_no*.01))
    return dict(arm=arm,threads=3,mask=r.p.MASK,signals=signals,events=events,rows=rows)


def fixture(pins,key,phase,proof=None,fallback=None):
    doc = dict(phase=phase,config=r.config(key,phase,pins),rounds=[],summary={},
               proof_sha256=r.digest(proof) if proof else None,fallback_sha256=r.digest(fallback) if fallback else None)
    for i,(order,names) in enumerate(r.schedule(phase)):
        runs = {a:simulate(phase,a,names,i) for a in order}
        doc["rounds"].append(dict(order=order,cases=names,runs=runs))
    doc["summary"] = r.analyze(doc,pins,proof,fallback)
    return doc


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = fixture(PINS,"q3","check")
        cls.refs = r.encode(cls.check),r.encode(fixture(PINS,"q3","avx2"))
        cls.clock = fixture(PINS,"q3","time",*cls.refs)

    def test_pins(self):
        source = r.table(PINS)
        for k in (*r.CHANGED,r.DRIVER,"scripts/local.py"):
            with self.subTest(file=k),self.assertRaises(ValueError):
                r.identity(r.ledger(source|{k:r.BEFORE.get(k,"f"*64)}))

    def test_discarded(self):
        item = deepcopy(self.check)
        trace = item["rounds"][0]["runs"]["auto"]["events"]
        at = trace.index(r.p.BATCH+"3")
        self.assertIn(r.digest(b"discarded"),trace[at+4])
        trace[at+4] = trace[at+4][:-64]+"2"*64
        self.assertEqual(r.analyze(item,PINS),item["summary"])
        trace[at+3] = trace[at+3][:-64]+"2"*64
        self.assertEqual(r.analyze(item,PINS)["csv"]["arms"]["auto"]["matches"],3)
        with self.assertRaises(ValueError):
            r.validate(r.encode(item),PINS)

    def test_bad_response_retained(self):
        for key in r.TIMED:
            target = r.TASKS[key][2]
            for text,expected in ((target,True),(target+"\n",True),("~~~\n"+target+"\n~~~",False),
                                  (target+" ",False),(target[:-2],False)):
                self.assertEqual(r.grade(dict(case=key,finish="stop",text=text)),expected)
            self.assertFalse(r.grade(dict(case=key,finish="length",text=target)))
        item = deepcopy(self.check)
        for run in item["rounds"][0]["runs"].values():
            run["rows"][1]["text"] = "Wrong"
        self.assertFalse(r.analyze(item,PINS)["csv"]["strict"])

    def test_invalid_proposals(self):
        def reject(edit):
            item = deepcopy(self.check)
            edit(item["rounds"][0]["runs"]["auto"])
            with self.assertRaises(ValueError):
                r.validate(r.encode(item),PINS)
        reject(lambda run:run["events"].remove(r.MARK))
        reject(lambda run:run["events"].append(r.MARK))
        reject(lambda run:run["events"].remove(r.p.BATCH+"3"))
        reject(lambda run:run["signals"].remove("llmcpu verification order 15"))
        reject(lambda run:run["rows"][1]["timings"].update(draft_n_accepted=2))
        reject(lambda run:run["rows"][-1].update(text="Wrong"))
        reject(lambda run:run["rows"][2].update(text="Wrong"))
        reject(lambda run:run["rows"][0]["timings"].update(cache_n=1))

    def test_rotations(self):
        doc = r.validate(r.encode(self.clock),PINS,*self.refs)
        self.assertEqual(len(doc["rounds"]),6)
        self.assertEqual(doc["summary"]["csv"]["pairs"]["old/auto"]["wins"],6)
        for edit in (lambda g:g["order"].reverse(),lambda g:g["cases"].reverse(),
                     lambda g:g["runs"]["direct"]["rows"][1].update(wall_s=2.),
                     lambda g:g["runs"]["auto"]["rows"][1].update(text="Wrong"),
                     lambda g:g["runs"]["old"]["events"].append(r.p.SCORE+"bad")):
            changed = deepcopy(doc)
            edit(changed["rounds"][0])
            with self.assertRaises(ValueError):
                r.validate(r.encode(changed),PINS,*self.refs)
        with self.assertRaises(ValueError):
            r.validate(r.encode(doc),PINS,*self.refs[::-1])


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",required=True,type=Path)
    arg,rest = parser.parse_known_args()
    PINS = arg.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
