"""Check the four-slot command's inputs and both historical comparison sets."""
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess as sp
import sys
import unittest
from unittest.mock import patch

import cases as c


def prior(name):
    return json.loads(gzip.decompress(c.pinned(name)))


class TestCases(unittest.TestCase):
    def test_payloads(self):
        fixtures={
            "balanced":(1070,"d9ca42f497c7fb2c7dc71495c7c3b433cb6b772968c6edefe298e4c708cfb381"),
            "mixed":(697,"012da00e0eb64619ecc80db7fa17424ef8f0cb0b6ecead3f5ba7b91b2704bdd9"),
        }
        self.assertEqual(c.CASES,tuple(fixtures))
        for case,expected in fixtures.items():
            data=c.payload(case)
            self.assertEqual((len(data),sha256(data).hexdigest()),expected)
            self.assertEqual([json.loads(s) for s in data.splitlines()],c.tasks(case))
            out=sp.check_output([sys.executable,"-BS",Path(c.__file__).resolve(),case])
            self.assertEqual(out,data)
        with self.assertRaises(ValueError):
            c.tasks("unknown")

    def test_reference(self):
        expected={
            "balanced":(307,256,0,"954679a2cc5dfd81140104db07dd54e7df77f72f3916c5d5b0d3da6cdcbd0021"),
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
            case="balanced" if path==c.LONG or path.startswith(c.FOUR) else "mixed"
            with self.subTest(path=path),patch.dict(c.PINS,{path:"0"*64}),self.assertRaises(ValueError):
                c.reference(case)

    def test_common_prefixes(self):
        # The two short requests now have 64-token caps. Compare their
        # original prefixes and both complete longer turns with the older
        # four-client server experiment, including every token's scores.
        older=prior(c.NATURAL)
        four=prior(c.CHECK)
        prior_rows={r["name"]:r for r in four["rows"][0]["replies"]}
        wanted={r["id"]:r["prompt"] for r in c.tasks("balanced")}
        scores={r["case"]:r["scores_sha256"] for r in c.reference("balanced")}
        matches={}
        for e in older["launches"]:
            if e["arm"]!="solo":
                continue
            events=iter([s.split()[-1] for s in e["trace"] if s.startswith("llmcpu slots scores ")])
            for r in e["rows"]:
                n=len(r["tokens"])
                values=[next(events) for _ in range(n)]
                key=r["answer"]["id"]
                if key in wanted:
                    old=prior_rows[key]
                    self.assertEqual(r["ids"],old["ids"])
                    self.assertEqual(r["tokens"],old["tokens"][:n])
                    self.assertEqual(values,scores[key][:n])
                    self.assertTrue(old["text"].startswith(r["answer"]["response"]))
                    matches[key]=n
            self.assertEqual(list(events),[])
        self.assertEqual(matches,dict(cache=64,brief=64,count=11,plan=13))

    def test_invalid_streams(self):
        for ids in (None,[],[True],[0.0],[-1],[c.WIDTH]):
            with self.subTest(ids=ids),self.assertRaises(ValueError):
                c.ids_hash(ids)
        for values in (None,[],["A"*64],["?"*64],["0"*65],["a"*63],[True]):
            self.assertFalse(c.scores_valid(values,1))

    def test_serial_ownership(self):
        solo,=[e for e in prior(c.NATURAL)["launches"] if e["case"]=="mixed" and e["arm"]=="solo"]
        queue=c.tasks("mixed")
        rows,trace=solo["rows"],solo["trace"]
        self.assertEqual(c.serial(queue,rows,trace),c.reference("mixed"))
        for events in (trace[1:],trace[:-1],trace+trace[:3],trace[::-1]):
            with self.assertRaises(ValueError):
                c.serial(queue,rows,events)
        for i in range(3):
            events=trace.copy()
            events[i]=events[i][:-1]+"!"
            with self.assertRaises(ValueError):
                c.serial(queue,rows,events)
        for invalid in (rows[::-1],rows+rows[:1],rows[:-1]):
            with self.assertRaises(ValueError):
                c.serial(queue,invalid,trace)
        for field,value in (("id","count"),("stop","limit"),("prompt_tokens",0),("generated_tokens",32)):
            bad=deepcopy(rows)
            bad[0]["answer"][field]=value
            with self.assertRaises(ValueError):
                c.serial(queue,bad,trace)
        # A matching delivery marker alone cannot turn an ordinary token
        # into the end-of-generation ID in the earlier natural control.
        bad,events=deepcopy(rows),trace.copy()
        bad[0]["tokens"][-1]=1
        events[5]="llmcpu delivered 1"
        with self.assertRaises(ValueError):
            c.serial(queue,bad,events)

    def test_mismatched_archived_cpu(self):
        read=c.pinned
        for case,prefix in (("balanced",c.FOUR),("mixed",c.TWO)):
            for phase in ("avx2","vl"):
                path=prefix+phase+".json.gz"
                doc=prior(path)
                if case=="balanced":
                    doc["rows"][0]["replies"][0]["text"]+="!"
                else:
                    solo,=[e for e in doc["launches"] if e["case"]==case and e["arm"]=="solo"]
                    solo["trace"][1]=solo["trace"][1][:-64]+"a"*64
                changed=gzip.compress(json.dumps(doc).encode())
                def edited(key):
                    return changed if key==path else read(key)
                with patch.object(c,"pinned",edited),self.assertRaisesRegex(ValueError,"CPU controls"):
                    c.reference(case)


if __name__=="__main__":
    unittest.main()
