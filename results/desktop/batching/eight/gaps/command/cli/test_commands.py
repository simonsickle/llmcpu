"""Offline mutations for the JSON Lines command comparison."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import commands as c


def answers():
    gold,lines = {},[]
    for i,(k,_,cap) in enumerate(c.QUESTIONS):
        text = "東京" if i%2 else "A\nB"
        n,stop = (cap,"limit") if i%2 else (2,"eos")
        gold[k] = dict(text_sha256=c.digest(text.encode()),stop=stop,prompt_n=23,output_n=n)
        lines.append(json.dumps(dict(id=k,response=text,stop=stop,prompt_tokens=23,generated_tokens=n)))
    return gold,"\n".join(lines)+"\n"


def fixture(key,phase,proof=None):
    _,stdout = answers()
    launches = []
    order = c.schedule(phase)
    for i,(n,arm) in enumerate(order):
        status = c.LABELS[key]+" Indexed slot attention ran.\n" if arm=="gaps" else ""
        t = [100,50,100,100,50,75,50,80][i]
        launches.append(dict(pair=n,arm=arm,argv=c.argv(key,arm),code=0,stdout=stdout,stderr=status,
                             line_ns=[t//2+x for x in range(16) for _ in range(2)],wall_ns=t))
    return dict(config=c.config(key),phase=phase,check=c.digest(proof) if proof else None,
                launches=launches,summary=c.summary(key,phase,launches))


class Commands(unittest.TestCase):
    def setUp(self):
        self.key = "granite"
        m,h,gold = c.reference(self.key)
        self.assertEqual({r["case"] for r in gold.values()},{k for k,_,_ in c.QUESTIONS})
        control = patch.object(c,"reference",return_value=(m,h,answers()[0]))
        control.start()
        self.addCleanup(control.stop)
        self.check = fixture(self.key,"check")
        self.proof = c.encode(self.check)
        self.timed = fixture(self.key,"time",self.proof)

    def test_input(self):
        rows = [json.loads(line) for line in c.questions().splitlines()]
        self.assertEqual([(r["id"],r["prompt"],r["steps"]) for r in rows],list(c.QUESTIONS))
        self.assertEqual(c.argv(self.key,"gaps"),["-B",c.SCRIPT,"granite-moe","--mask","0x15","--slot-gaps"])

    def test_clocks(self):
        doc = c.validate(c.encode(self.timed),self.proof)
        self.assertEqual(doc["summary"]["whole"]["ratios"],[2,1,1.5,0.625])
        self.assertEqual(doc["summary"]["whole"]["AB"],1.3125)
        self.assertEqual(doc["summary"]["whole"]["BA"],1.25)
        self.assertEqual(doc["summary"]["whole"]["wins"],2)
        self.assertEqual(doc["summary"]["whole"]["paired"],1.25)
        for k,v in (("wall_ns",30),("wall_ns",True),("line_ns",[2,1]*16),
                    ("line_ns",[0]*32),("line_ns",[3]*31),("line_ns",[1.0]*32),
                    ("code",1),("arm","gaps"),("argv",[]),("pair",True)):
            doc = deepcopy(self.timed)
            doc["launches"][0][k] = v
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.validate(c.encode(doc),self.proof)

    def test_records(self):
        changed = deepcopy(self.timed)
        changed["summary"]["whole"]["overall"] += 0.01
        with self.assertRaises(ValueError):
            c.validate(c.encode(changed),self.proof)
        with self.assertRaises(ValueError):
            c.validate(c.encode(self.timed))
        other = deepcopy(self.check)
        other["launches"][0]["wall_ns"] += 10
        with self.assertRaises(ValueError):
            c.validate(c.encode(self.timed),c.encode(other))
        for kind in ("model_sha256","input_sha256","driver_sha256","proof_sha256","server_sha256","pins_sha256"):
            doc = deepcopy(self.check)
            doc["config"][kind] = "f"*64
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                c.validate(c.encode(doc))

    def test_output(self):
        check = c.validate(self.proof)
        final = check["launches"][-1]
        lines = final["stdout"].splitlines(keepends=True)
        mutations = [lines[:-1],lines[:1]+lines,lines[::-1],[lines[0][:-1]]+lines[1:]]
        for field,v in (("id","another"),("stop","word"),("response",""),("prompt_tokens",21),
                        ("generated_tokens",True),("extra",1)):
            mutations.append([json.dumps(json.loads(lines[0])|{field:v})+"\n"]+lines[1:])
        for rows in mutations:
            doc = deepcopy(check)
            doc["launches"][-1]["stdout"] = "".join(rows)
            with self.assertRaises(ValueError):
                c.validate(c.encode(doc))
        for i,v in [(2,""),(2,final["stderr"]*2),(2,"not observed\n"),(0,final["stderr"])]:
            doc = deepcopy(check)
            doc["launches"][i]["stderr"] = v
            with self.assertRaises(ValueError):
                c.validate(c.encode(doc))


if __name__=="__main__":
    unittest.main()
