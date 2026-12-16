"""Offline admission, workload and timing checks using synthetic scores and clocks."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import unittest

import collect as c
from collect import build, prefill as p
from test_prefill import fixture


def sample(tag):
    normal = fixture(PINS,tag,"check")
    fallback = fixture(PINS,tag,"avx2")
    timed = fixture(PINS,tag,"time",normal,fallback)
    raw = {}
    for phase,body in zip(("check","avx2","time"),(normal,fallback,timed)):
        key = f"{tag}-{phase}"
        raw[c.name(key,"json")] = body
        raw[c.name(key,"log")] = p.console(json.loads(body))
    return raw


class Report(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = sample("q2")
        cls.timed = cls.data[c.name("q2-time","json")]

    def test_order_and_totals(self):
        records = c.replay(self.data|sample("q3"),PINS)
        self.assertEqual(records.keys(),c.CASES.keys())
        self.assertEqual(records["q2-time"]["summary"]["short"]["tokens"],80)
        self.assertEqual(records["q3-time"]["summary"]["long"]["tokens"],1593)
        self.assertEqual(records["q3-time"]["summary"]["total"]["tokens"],1673)
        body = c.report(records)
        self.assertEqual(body.count(b"| total |"),8)
        self.assertIn(b"qwen2.5-1.5b",body)
        self.assertIn(b"qwen3-4b",body)
        self.assertEqual(body.count(b"| 697 |"),2)

    def test_reject_changed_files(self):
        for extra in ({"unexpected":b""},{c.name("q2-check","log"):b""},
                      {c.name("q2-time","log"):b"wrong\n"},
                      {c.name("q2-time","json"):self.data[c.name("q2-check","json")]}):
            with self.assertRaises(ValueError):
                c.replay(self.data|extra,PINS)
        for phase in ("check","avx2"):
            incomplete = {k:v for k,v in self.data.items() if phase not in k}
            with self.assertRaises(ValueError):
                c.replay(incomplete,PINS)

    def test_reject_clock_and_summary(self):
        for field in ("wins","ratios","plain_first","w16_first","overall","paired","plain","w16",
                      "tokens","tps","width","cache","order","prompt_ms","wall"):
            with self.subTest(field=field):
                doc = json.loads(self.timed)
                s = doc["summary"]["short"]
                stats = s["first"]
                run = doc["launches"][0]
                row = run["rows"][1]
                if field=="ratios":
                    stats[field][0] += 1
                elif field in stats:
                    stats[field] += 1
                elif field=="tokens":
                    s[field] += 1
                elif field=="tps":
                    s[field]["plain"] += 100
                elif field=="width":
                    row["ids"].pop()
                elif field=="cache":
                    row["cache_n"] = 1
                elif field=="order":
                    run["pair"] += 1
                elif field=="prompt_ms":
                    row[field] += 100
                elif field=="wall":
                    row["clock"][-1] += 10
                with self.assertRaises(ValueError):
                    c.verify_times(doc)

    def test_build_inputs(self):
        receipt = dict(options=build.four.build.OPTIONS,server="c"*64,checker="d"*64,
                       source="e"*64,patch="f"*64,helpers=build.helpers(),
                       units={k:dict(includes=v,command=f"cc -O3 -DNDEBUG -c $ROOT/{k} -o result",
                                     object=str(i)*64) for i,(k,v) in enumerate(build.UNITS.items())},
                       generated=dict.fromkeys(build.four.build.GENERATED,"a"*64),
                       database="b"*64,tools=dict.fromkeys(("cc","c++","cmake","ninja"),"release"))
        args = [receipt[k] for k in ("server","source","patch")]
        build.check(build.encode(receipt),*args)
        for key,val in (("helpers",{}),("source","0"*64),("server","0"*64),("patch","0"*64),
                        ("units",{}),("generated",{}),("options",{})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                build.check(build.encode(receipt|{key:val}),*args)
        receipt["units"]["src/desktop/kquants_vl.S"]["includes"] = []
        with self.assertRaises(ValueError):
            build.check(build.encode(receipt),*args)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
