"""Exercise the recorded full-directory replay, grading and synthetic fresh-command clocks."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import table as t


def fixture(key,pins,phase="check",proof=None):
    doc,old = t.header(key,phase,pins,proof)
    for i,(pair,arm) in enumerate(t.schedule(phase)):
        payload,answers = t.expected(arm)
        if arm=="full":
            stdout = t.reference(key)["runs"][1]["stdout"]
            stderr = t.chat.status(t.MODELS[key],"reuse")
        else:
            rows = [dict(id=json.loads(q)["id"],response=a,stop="eos",prompt_tokens=63,generated_tokens=2)
                    for q,a in zip(payload.splitlines(),answers,strict=True)]
            stdout = t.chat.base.encode(rows)
            stderr = t.status(key,arm,63)[0]
        # Deliberately disagree on one pair. The median ratio need
        # not equal the ratio of total duration over all launches.
        tick = (10+pair if arm=="full" else (21 if pair==3 else 3+pair))*1000000
        doc["launches"].append(dict(pair=pair,arm=arm,filter=t.filter_command(arm),command=t.command(key),
                                    stdin=t.digest(payload),stdout=stdout,stderr=stderr,exit=0,
                                    line_ns=[tick*(n+1) for n in range(len(answers))],
                                    finish_ns=tick*(len(answers)+1)+i*500000))
    doc["summary"] = t.analyze(key,phase,doc["launches"],old)
    return t.encode(doc)


class Tables(unittest.TestCase):
    def test_original(self):
        for k,v in (("q2",1),("q3",2)):
            data = fixture(k,PINS)
            proof = t.validate(data,PINS)
            self.assertEqual(proof["summary"]["full"]["exact"],v)
            self.assertEqual(proof["summary"]["full"]["expected"],["Paris","R201","Kite"])
            self.assertEqual(proof["summary"]["focus"]["expected"],proof["summary"]["full"]["expected"])
            self.assertEqual(proof["summary"]["extra"]["exact"],12)
            self.assertEqual(proof["summary"]["focus"]["prompts"],189)
            self.assertIn(t.digest(data).encode(),t.console(proof))
            self.assertEqual(t.reference(k)["stdin"].encode(),t.expected("full")[0])

    def test_directory(self):
        csv,primary,extra = t.dataset()
        self.assertEqual(len(csv.splitlines()),145)
        self.assertEqual(t.inputs("focus"),t.inputs("full"))
        self.assertEqual(len(primary.splitlines()),3)
        qs = [json.loads(s)["prompt"] for s in extra.splitlines()]
        self.assertEqual(len(set(qs)),12)
        self.assertFalse(set(qs)&{json.loads(s)["prompt"] for s in primary.splitlines()})
        for branch in ("East","West","North","South","Lake","Hill"):
            self.assertEqual(sum(q.endswith(" "+branch+"?") for q in qs),2)
        for field in ("city","team","desk"):
            self.assertEqual(sum(f"the {field} for" in q for q in qs),4)
        for arm in ("focus","extra"):
            _,questions = t.inputs(arm)
            for sent,original in zip(t.expected(arm)[0].splitlines(),questions.splitlines(),strict=True):
                instruction,header,row,space,question = json.loads(sent)["prompt"].splitlines()
                self.assertEqual((instruction,header,space,question),
                                 (t.INSTRUCTION,t.HEADER,"",json.loads(original)["prompt"]))
                self.assertIn(row.encode(),csv.splitlines())
                self.assertIn(row.split(";")[0],question)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"sample"
            t.materialize(root)
            for name,data in zip(("staff.csv","questions.jsonl","extra.jsonl"),t.dataset(),strict=True):
                self.assertEqual((root/name).read_bytes(),data)
            with self.assertRaises(FileExistsError):
                t.materialize(root)

    def test_grade_separate(self):
        doc = json.loads(fixture("q3",PINS))
        row = doc["launches"][1]
        row["stdout"] = row["stdout"].replace("R201","R999")
        doc["summary"] = t.analyze("q3","check",doc["launches"],None)
        result = t.validate(t.encode(doc),PINS)["summary"]["focus"]
        self.assertEqual((result["eos"],result["exact"]),(3,2))
        doc["summary"]["focus"]["exact"] = 3
        with self.assertRaises(ValueError):
            t.validate(t.encode(doc),PINS)

    def test_parameters_and_replies(self):
        source = json.loads(fixture("q3",PINS))
        for change in ("id","bytes","count","order","namespace","env","filter","input","ctx","stderr","exit","driver"):
            doc = deepcopy(source)
            full,focus,_ = doc["launches"]
            if change=="id":
                focus["stdout"] = focus["stdout"].replace("Amina","Clara")
            if change=="bytes":
                full["stdout"] = full["stdout"].replace("Paris","P")
            if change=="count":
                focus["stdout"] = focus["stdout"].replace('"prompt_tokens": 63','"prompt_tokens": 512')
            if change=="order": doc["launches"].reverse()
            if change=="namespace": focus["arm"]="full"
            if change=="env": focus["extra"]=[]
            if change=="filter": focus["filter"]=full["filter"]
            if change=="input": focus["stdin"]=full["stdin"]
            if change=="ctx": full["command"].pop()
            if change=="stderr": focus["stderr"]=full["stderr"]
            if change=="exit": focus["exit"]=1
            if change=="driver": doc["config"]["driver_sha256"]="0"*64
            with self.subTest(change=change), self.assertRaises(ValueError):
                t.validate(t.encode(doc),PINS)

    def test_clocks(self):
        proof = fixture("q2",PINS)
        data = fixture("q2",PINS,"time",proof)
        timed = t.validate(data,PINS,proof)
        self.assertEqual(len(timed["launches"]),8)
        self.assertEqual({x["wins"] for x in timed["summary"].values()},{3})
        self.assertNotEqual(timed["summary"]["first"]["paired"],timed["summary"]["first"]["overall"])
        for wrong in (None,fixture("q3",PINS)):
            with self.assertRaises(ValueError):
                t.validate(data,PINS,wrong)
        for change in ("proof","pair","ends","item","wait","equal","order","missing","grade","median","slow"):
            doc = deepcopy(timed)
            x = doc["launches"][1]
            if change=="proof": doc["proof"]="1"*64
            if change=="pair": x["pair"]=2
            if change=="ends": x["finish_ns"]=1
            if change=="item": x["line_ns"].pop()
            if change=="wait": x["line_ns"].reverse()
            if change=="equal": x["line_ns"][0]=False
            if change=="order": doc["launches"].reverse()
            if change=="missing": doc["launches"].pop()
            if change=="grade": x["stdout"]=x["stdout"].replace("R201","R999")
            if change=="median": doc["summary"]["first"]["paired"]=1.0
            if change=="slow": doc["summary"]["finish"]["wins"]=4
            with self.subTest(change=change),self.assertRaises(ValueError):
                t.validate(t.encode(doc),PINS,proof)

    def test_identity(self):
        files = t.table(PINS)
        for key in (t.BINARY,t.DRIVER,"scripts/local.py","src/desktop/slot_context.inc"):
            with self.assertRaises(ValueError):
                t.identity(t.ledger(files|{key:"0"*64}))
        with self.assertRaises(ValueError):
            t.identity(t.ledger({k:v for k,v in files.items() if k!=t.FILTER}))


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
