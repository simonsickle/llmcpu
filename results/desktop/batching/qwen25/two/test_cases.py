"""Offline regression tests for the two Qwen2.5 queues and score oracles."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

import cases as c


class TestCases(unittest.TestCase):
    def test_payloads(self):
        fixtures={
            "balanced":(883,"2760746f69d92cccee60ab9a69b71d39aad528aaa3b76b1499fecbc44e8424a2"),
            "mixed":(697,"012da00e0eb64619ecc80db7fa17424ef8f0cb0b6ecead3f5ba7b91b2704bdd9"),
        }
        self.assertEqual(c.CASES,tuple(fixtures))
        for case,expected in fixtures.items():
            data=c.payload(case)
            self.assertEqual((len(data),sha256(data).hexdigest()),expected)
            self.assertEqual([json.loads(s) for s in data.splitlines()],c.tasks(case))
        with self.assertRaises(ValueError):
            c.tasks("unknown")

    def test_reference(self):
        expected={
            "balanced":(223,128,0,"27054112068316f3483025aa2ec7293988cd9e896a564df23c0eca2282ed131e"),
            "mixed":(323,48,4,"7dd15b00d462032c8e06786a4287827756179f414a610470f420468c08fed89e"),
        }
        for case,target in expected.items():
            rows=c.reference(case)
            actual=(sum(r["prompt_n"] for r in rows),sum(len(r["scores_sha256"]) for r in rows),
                    sum(r["stop"]=="eos" for r in rows),c.manifest_hash(rows))
            self.assertEqual(actual,target)
        eos=[r["text_sha256"] for r in c.reference("mixed") if r["stop"]=="eos"]
        self.assertEqual(eos,[sha256(text.encode()).hexdigest() for text in ("Paris","OK","4","Yes.")])

    def test_pins(self):
        for path in c.PINS:
            with patch.dict(c.PINS,{path:"0"*64}),self.assertRaises(ValueError):
                c.reference("mixed" if path in (c.SHORT,c.NATURAL) else "balanced")

    def source(self):
        data=json.loads(gzip.decompress(c.pinned(c.CHECK)))
        replies=data["rows"][0]["replies"]
        scores=[s.split()[-1] for s in data["launches"]["solo"]["trace"] if s.startswith("llmcpu slots scores ")]
        rows=[dict(id=r["name"],response=r["text"],stop=r["stop"],prompt_tokens=r["prompt_n"],
                   generated_tokens=r["predicted_n"]) for r in replies]
        turns=[dict(case=r["name"],ids=r["ids"],tokens=r["tokens"],scores_sha256=scores[64*i:64*(i+1)])
               for i,r in enumerate(replies)]
        return rows,turns

    def test_answers(self):
        rows,_=self.source()
        c.verify_rows("balanced",rows)
        for wrong in (rows[::-1],rows[:-1],rows+rows):
            with self.assertRaises(ValueError):
                c.verify_rows("balanced",wrong)
        for key,value in (("response",rows[1]["response"].rstrip()),("generated_tokens",64.0),
                          ("prompt_tokens",49),("stop","eos"),("extra",None),("id","cache")):
            with self.assertRaises(ValueError):
                c.verify_rows("balanced",[rows[0],dict(rows[1],**{key:value})])

    def test_turns(self):
        _,turns=self.source()
        c.verify_turns("balanced",turns)
        hashed=deepcopy(turns)
        for row in hashed:
            row["input_sha256"]=c.ids_hash(row.pop("ids"))
        c.verify_turns("balanced",hashed)
        for key,value in (("tokens",turns[0]["tokens"][:-1]),("case","brief"),("input_sha256","0"*64),
                          ("ids",turns[0]["ids"][1:]),("tokens",[True]),("output_n",64.0),
                          ("scores_sha256",turns[0]["scores_sha256"][::-1])):
            with self.assertRaises(ValueError):
                c.verify_turns("balanced",[dict(turns[0],**{key:value}),turns[1]])

    def test_alternate_scores_still_require_ids(self):
        _,turns=self.source()
        turns[0]["scores_sha256"][0]="0"*64
        c.verify_turns("balanced",turns,scores=False)
        with self.assertRaises(ValueError):
            c.verify_turns("balanced",turns)
        turns[0]["tokens"][0]+=1
        with self.assertRaises(ValueError):
            c.verify_turns("balanced",turns,scores=False)


if __name__=="__main__":
    unittest.main()
