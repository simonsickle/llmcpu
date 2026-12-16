"""Use real earlier responses and synthetic changed-prompt replies. No model is required."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import collect as c
from collect import v


def fixture(key):
    runs = []
    for case,arm in v.CASES:
        entry = v.command(key,case,arm)
        if arm=="original":
            ref = v.previous(key)[case]
            entry.update(stdout=ref["stdout"],stderr=ref["stderr"],exit=0)
        else:
            _,payload,targets = v.setup(case,arm)
            output = v.lines(dict(id=json.loads(raw)["id"],response=text,stop="eos",prompt_tokens=61,generated_tokens=4)
                             for raw,text in zip(payload.splitlines(),targets,strict=True))
            entry.update(stdout=output,stderr=v.t.status(key,case,61)[0],exit=0)
        runs.append(entry)
    return dict(config=v.config(key,v.PINS),runs=runs,summary=v.analyze(key,runs))


class Values(unittest.TestCase):
    def test_only_instruction_changes(self):
        for case in ("focus","extra"):
            _,a,av = v.setup(case,"original")
            _,b,bv = v.setup(case,"value")
            self.assertEqual(av,bv)
            self.assertEqual(a,v.t.expected(case)[0])
            self.assertEqual(a.replace(v.t.INSTRUCTION.encode(),v.VALUE.encode()),b)
        raw,qs = v.inventory()
        self.assertEqual(len(raw.splitlines()),25)
        self.assertEqual(len({json.loads(q)["id"] for q in qs.splitlines()}),10)
        _,payload,targets = v.setup("stock","value")
        self.assertEqual(len(targets),10)
        self.assertTrue(any(not x.isascii() for x in targets))
        self.assertTrue(any(x.isdecimal() for x in targets))
        for q,item in zip(qs.splitlines(),payload.splitlines(),strict=True):
            text,header,row,empty,question = json.loads(item)["prompt"].splitlines()
            self.assertEqual((text,header,empty,question),(v.VALUE,"SKU;Warehouse;Units;Bin","",json.loads(q)["prompt"]))
            self.assertIn(row.encode(),raw.splitlines()[1:])

    def test_counts(self):
        for key,score in (("q2",12),("q3",15)):
            doc = v.validate(v.encode(fixture(key)))
            self.assertEqual(c.counts(doc,"original"),(15,score,15,0,0))
            self.assertEqual(c.counts(doc,"value"),(15,15,15,15-score,0))
            self.assertEqual(c.counts(doc,"stock"),(10,10,10,0,0))
            # EOS and an exact response are different claims.
            changed = doc["runs"][1]
            answers = [json.loads(s) for s in changed["stdout"].splitlines()]
            answers[0].update(response="City: Paris")
            answers[1].update(stop="limit",generated_tokens=16)
            changed["stdout"] = v.lines(answers)
            doc["summary"] = v.analyze(key,doc["runs"])
            self.assertEqual(c.counts(v.validate(v.encode(doc)),"value"),(15,14,14,15-score,1))

    def test_reject(self):
        good = fixture("q3")
        for change in ("input","instruction","earlier","order","exit","key","summary","prompt","slots","pins"):
            data = deepcopy(good)
            a,b,_,_,transfer = data["runs"]
            if change=="input": b["stdin"]=a["stdin"]
            if change=="instruction": b["filter"]=a["filter"]
            if change=="earlier": a["stdout"]=a["stdout"].replace("Paris","A")
            if change=="order": data["runs"].reverse()
            if change=="exit": a["exit"]=1
            if change=="key": transfer["stdout"]=transfer["stdout"].replace("PX-","XX-")
            if change=="summary": data["summary"]["stock-value"]["exact"]=8
            if change=="prompt": transfer["stdout"]=transfer["stdout"].replace('"prompt_tokens": 61','"prompt_tokens": 0')
            if change=="slots": b["command"].pop()
            if change=="pins": data["config"]["pins"]="0"*64
            with self.subTest(change=change),self.assertRaises(ValueError):
                v.validate(v.encode(data))

    def test_incremental(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            dest = root/"study"
            dest.mkdir()
            for name in c.TOOLS:
                (dest/name).write_text(name)
            for name,key in c.CASES.items():
                doc = fixture(key)
                path = root/(name+".json")
                path.write_bytes(v.encode(doc))
                path.with_suffix(".log").write_bytes(v.console(doc))
                c.main(["--add",str(path),"--compare",str(root)],dest)
            c.main(["--complete"],dest)
            path.with_suffix(".log").write_bytes(b"x")
            with self.assertRaises(ValueError):
                c.main(["--compare",str(root)],dest)
            (dest/"summary.md").write_text("changed")
            with self.assertRaises(ValueError):
                c.main([],dest)


if __name__=="__main__":
    unittest.main()
