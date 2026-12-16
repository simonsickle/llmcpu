"""Recompute comparisons and reject changed workload and gate records offline."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import collect as c
import test_pipes

PINS = None


def fixture(key):
    p = c.t
    a = test_pipes.fixture(key,pins=PINS)
    b = test_pipes.fixture(key,"avx2",PINS)
    times = test_pipes.fixture(key,"time",PINS,a,b)
    raw = {}
    for phase,body,refs in (("check",a,()),("avx2",b,()),("time",times,(a,b))):
        raw[c.name(key+"-"+phase,"json")] = body
        raw[c.name(key+"-"+phase,"log")] = p.console(p.validate(body,PINS,*refs))
    return raw


class Publication(unittest.TestCase):
    def test_reports(self):
        records = c.replay(fixture("granite")|fixture("q3"),PINS)
        self.assertEqual(set(records), set(c.CASES))
        summary = c.report(records).decode()
        self.assertEqual(summary.count("Whole command"),4)
        self.assertEqual(summary.count("After first reply"),4)
        self.assertIn("4/6",summary)
        self.assertIn("3/6",summary)

    def test_clocks(self):
        rows = fixture("q3")
        data = c.t.validate(*(rows[c.name("q3-time","json")],PINS,
                              rows[c.name("q3-check","json")],rows[c.name("q3-avx2","json")]))
        c.clocks(data)
        for k in ("overall","paired","wins","solo_first","live_first","live_ms","solo_ms"):
            other = deepcopy(data)
            other["summary"]["times"]["live8"]["later"][k] += 1
            with self.subTest(key=k), self.assertRaisesRegex(ValueError,"duration ratios"):
                c.clocks(other)
        data["launches"].reverse()
        with self.assertRaisesRegex(ValueError,"Unbalanced"):
            c.clocks(data)

    def test_missing_and_crossed(self):
        a,b = fixture("granite"),fixture("q3")
        for suffix in ("check","avx2"):
            short = {k:v for k,v in a.items() if suffix not in k}
            with self.assertRaisesRegex(ValueError,"Missing"):
                c.replay(short,PINS)
        for k in ("check","avx2","time"):
            for ext in ("json","log"):
                crossed = a|{c.name("granite-"+k,ext):b[c.name("q3-"+k,ext)]}
                with self.assertRaises(ValueError):
                    c.replay(crossed,PINS)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("--pins",type=Path,required=True)
    opts,left = parser.parse_known_args()
    PINS = opts.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*left])
