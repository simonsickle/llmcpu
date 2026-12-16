"""Offline mutation checks for the two-file addition, grading and timing archive."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest

import collect as c
import test_table

PINS = None


def reports(key="q2"):
    proof = test_table.fixture(key,PINS)
    timed = test_table.fixture(key,PINS,"time",proof)
    packed = {}
    for label,body in (("check",proof),("time",timed)):
        entry = json.loads(body)
        for ext,raw in (("json",body),("log",c.t.console(entry))):
            packed[c.name(key+"-"+label,ext)] = gzip.compress(raw,mtime=0)
    return packed


class Archive(unittest.TestCase):
    def test_additions(self):
        delta = "".join(f"diff --git a/{k} b/{k}\nnew file mode 100644\nindex 0000000..abcdeff\n"
                        f"--- /dev/null\n+++ b/{k}\n@@ -0,0 +1,2 @@\n+hello\n+\n" for k in c.NEW).encode()
        self.assertEqual(c.additions(delta),{k:c.digest(b"hello\n\n") for k in c.NEW})
        for changed in (delta+b"extra\n", delta[:-1], delta.replace(b"+hello",b"-hello"),
                        delta.replace(b"100644",b"100755"),delta.replace(b"+1,2",b"+1,3"),
                        delta.replace(b"tests/",b"scripts/")):
            with self.assertRaises(ValueError):
                c.additions(changed)

    def test_grades(self):
        doc = json.loads(test_table.fixture("q2",PINS))
        for row in doc["launches"]:
            good = doc["summary"][row["arm"]]
            c.grade(row,good)
            for k in ("eos","prompts","exact","generated"):
                with self.assertRaises(ValueError):
                    c.grade(row,good|{k:good[k]+1})
            bad = deepcopy(good)
            bad["expected"][0] += "!"
            with self.assertRaises(ValueError):
                c.grade(row,bad)

    def test_unequal_pairs(self):
        order = ["full","focus","focus","full"]
        a,b = [1,30,40,50],[4,30,5,20]
        runs = []
        for i,first in enumerate(order):
            rows = []
            for arm,seconds in (("full",a[i]),("focus",b[i])):
                x = seconds*1000000000
                rows.append(dict(pair=i+1,arm=arm,line_ns=[x,2*x,3*x],finish_ns=4*x))
            runs.extend(rows if first=="full" else rows[::-1])
        expected = {k:dict(full=35*m,focus=12.5*m,paired=1.75,full_first=1.375,focus_first=4.5,
                           ratios=[.25,1,8,2.5],wins=2,overall=121/59)
                    for k,m in (("first",1),("last",3),("finish",4))}
        doc = dict(launches=runs,summary=expected)
        c.clocks(doc)
        for metric in ("first","last","finish"):
            for field in expected[metric]:
                altered = deepcopy(doc)
                entry = altered["summary"][metric]
                if field=="ratios":
                    entry[field].reverse()
                else:
                    entry[field] += 1
                with self.assertRaises(ValueError):
                    c.clocks(altered)

    def test_incremental_replay(self):
        q2,q3 = reports("q2"),reports("q3")
        records = c.replay(q2|q3,PINS)
        self.assertEqual(records.keys(),c.CASES.keys())
        self.assertIn(b"Selected, extra questions",c.report(records))
        self.assertEqual(set(c.replay(q2,PINS)),{"q2-check","q2-time"})
        for bad in ({"bad":b"?"}, {c.name("q2-check","log"):b"changed\n"}):
            with self.assertRaises(ValueError):
                c.replay(q2|{k:gzip.compress(v) for k,v in bad.items()},PINS)
        for bad in ({k:v for k,v in q2.items() if "check" not in k},
                    {k:v for k,v in q2.items() if k!=c.name("q2-time","log")}):
            with self.assertRaises(ValueError):
                c.replay(bad,PINS)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    args,other = parser.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*other])
