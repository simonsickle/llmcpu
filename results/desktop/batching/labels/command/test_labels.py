"""Model-free checks for label, graph and queue clock verification."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import labels as q


def synthetic(m,i,arm):
    x,expected = q.QUESTIONS[i]
    grammar,steps = q.policy(x,arm)
    ids = [5,10,12,20,i+30]
    label = expected if i!=2 else "Account management"  # Preserve a matching wrong choice.
    total = 7 if i==14 else 2 if i==12 else 4
    count = min(total,steps)
    stop = "limit" if count<total else "eos"
    text = label[:count] if stop=="limit" else label
    answer = q.output(x,label,text,stop,len(ids),count)
    trace = []
    for j in range(count):
        first = int(j==0)
        n = len(ids) if first else 1
        pos = len(ids)-1+j
        h = q.digest(f"{i}/{j}".encode())
        trace += [f"llmcpu slots view 0 {n} 0 {0 if first else pos} {first} 1 {n*first}",
                  f"llmcpu slots scores 0 {pos} {first} {m['width']} {h}",
                  f"llmcpu delivered {100*i+j}"]
    return dict(id=x["id"],ids=ids,grammar=grammar,steps=steps,answer=answer,trace=trace,
                template="<user>"+q.prompt(x)+"</user>")


def fixture(pins,key,phase,proof=None,fallback=None):
    m = q.config(key,pins,phase)
    doc = dict(phase=phase,config=m,launches=[],summary={})
    if phase=="time":
        doc["proofs"] = dict(check=q.digest(proof),avx2=q.digest(fallback))
        ref = q.gold(m,pins,proof,fallback)
    for j,(pair,arm) in enumerate(q.schedule(phase)):
        e = dict(pair=pair,arm=arm,argv=q.command(m,arm))
        if not pair:
            rows = [synthetic(m,i,arm) for i in (*range(16),0)]
            isa = "AVX2" if phase=="avx2" else "AVX-512 VNNI"
            e.update(launch=deepcopy(q.contract(m)),rows=rows,markers=["llmcpu Q4_K raw GEMV "+isa],
                     stdout=q.w.stdout(r["answer"] for r in rows))
        else:
            interval = 80 if arm=="full" else [40,100,80,40][pair-1]
            t = [(j+1)*10**10+i*interval*10**6 for i in range(18)]
            t[11] = t[10]  # Two lines in one read.
            e.update(clock_ns=t,stdout=ref[arm],stderr="",exit=0)
        doc["launches"].append(e)
    doc["summary"] = q.analyze(doc,pins,proof,fallback)
    return doc


class Labels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.full = fixture(PINS,"granite","check")
        cls.avx2 = fixture(PINS,"granite","avx2")
        cls.refs = tuple(map(q.encode,(cls.full,cls.avx2)))
        cls.timed = fixture(PINS,"granite","time",*cls.refs)

    def reject(self,doc):
        refs = self.refs if doc["phase"]=="time" else ()
        with self.assertRaises(ValueError):
            q.validate(q.encode(doc),PINS,*refs)

    def test_reset_and_inputs(self):
        messages = [json.loads(line) for line in q.inputs().splitlines()]
        self.assertEqual(messages,[x for x,_ in q.QUESTIONS])
        self.assertEqual(q.inputs(True).splitlines(),q.inputs().splitlines()+q.inputs().splitlines()[:1])
        caps = [q.policy(x,"bounded")[1] for x in messages]
        self.assertEqual(caps,[1]*12+[8,8,6,6])
        for key in q.MODELS:
            for phase in ("check","avx2"):
                doc = fixture(PINS,key,phase)
                self.assertEqual(q.validate(q.encode(doc),PINS),doc)
                self.assertEqual(doc["summary"]["total"]["correct"],15)
                self.assertEqual(doc["summary"]["route"]["bounded"],12)
                self.assertEqual(doc["summary"]["shared"]["bounded_eos"],3)
                self.assertEqual(doc["summary"]["route"]["fp32"],12*doc["config"]["width"])
                self.assertEqual(len(q.console(doc).splitlines()),3)

    def test_changed_answer(self):
        for field,bad in (("model_text","Card "),("stop","eos"),("label","Card charged twice"),
                          ("prompt_tokens",7),("generated_tokens",5)):
            doc = deepcopy(self.full)
            launch = doc["launches"][1]
            launch["rows"][14]["answer"][field] = bad
            launch["stdout"] = q.w.stdout(x["answer"] for x in launch["rows"])
            with self.subTest(field=field):
                self.reject(doc)

    def test_score_prefix_and_reset(self):
        for j,bad in enumerate(("0","f"*64,"999")):
            for i in (1,16):
                doc = deepcopy(self.full)
                trace = doc["launches"][1]["rows"][i]["trace"]
                trace[j] = trace[j].rsplit(" ",1)[0]+" "+bad
                self.reject(doc)
        doc = deepcopy(self.full)
        doc["launches"][0]["rows"].pop()
        self.reject(doc)

    def test_settings(self):
        for key,bad in (("steps",2),("grammar",'root ::= "Other"'),("template",""),("ids",[1,2,3,4,5])):
            doc = deepcopy(self.full)
            doc["launches"][1]["rows"][1][key] = bad
            self.reject(doc)
        for key in ("flags","slot","affinity","probes","extra","controls"):
            doc = deepcopy(self.full)
            doc["launches"][1]["launch"][key] = None
            self.reject(doc)
        doc = deepcopy(self.avx2)
        doc["launches"][1]["markers"] = self.full["launches"][1]["markers"]
        self.reject(doc)

    def test_clocks(self):
        doc = q.validate(q.encode(self.timed),PINS,*self.refs)
        self.assertEqual(len(doc["launches"]),8)
        for k,v in q.METRICS.items():
            timing = doc["summary"][k+"_ms"]
            self.assertEqual(timing["full"],v*80)
            self.assertEqual(timing["bounded"],v*60)
            self.assertEqual(timing["wins"],2)
            self.assertEqual(timing["full_first"],2)
            self.assertEqual(timing["bounded_first"],.9)
        for key,bad in (("stdout",""),("pair",3),("arm","full"),("clock_ns",[1]),("exit",1)):
            doc = deepcopy(self.timed)
            doc["launches"][1][key] = bad
            self.reject(doc)
        doc = deepcopy(self.timed)
        doc["launches"][1]["clock_ns"][0] = doc["launches"][0]["clock_ns"][-1]
        self.reject(doc)
        doc = deepcopy(self.timed)
        doc["launches"][1]["stdout"] = doc["launches"][0]["stdout"]
        self.reject(doc)

    def test_binding(self):
        files = q.table(PINS)
        for name in (*q.CHANGED,q.DRIVER,"scripts/local.py"):
            with self.assertRaises(ValueError):
                q.identity(q.ledger(files|{name:"0"*64}))
        for proofs in ((None,None),self.refs[::-1],(self.refs[0],q.encode(fixture(PINS,"q3","avx2")))):
            with self.assertRaises(ValueError):
                q.validate(q.encode(self.timed),PINS,*proofs)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
