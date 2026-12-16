"""Replay the new questions over synthetic traces from the original protocol."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c

r = c.r
fixture = c.helper("test_records.py","82529044fe4fd113539602a0451e2091631b02439b2996ceb2b9961f3506b19f").fixture


def files(doc):
    key = doc["config"]["key"]+"-"+doc["phase"]
    return {c.name(key,"json"):r.encode(doc),c.name(key,"log"):r.console(doc)}


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.raw = {}
        for tag in r.MODELS:
            check = fixture(cls.pins,tag,"check")
            avx2 = fixture(cls.pins,tag,"avx2")
            timing = fixture(cls.pins,tag,"time",r.encode(check),r.encode(avx2))
            cls.raw.update(files(check)|files(avx2)|files(timing))
        cls.proof,cls.timing = check,timing

    def test_inputs(self):
        meta = {"original.sha256":c.examples.OLD,"launch.sha256":self.pins}
        self.assertEqual(c.manifest(meta,None)["launch"],r.digest(self.pins))
        with self.assertRaises(ValueError):
            c.manifest(meta|{"original.sha256":self.pins},None)
        for key in (r.BINARY,r.DRIVER,"driver/examples.py","cases/questions.json"):
            altered = r.ledger(r.table(self.pins)|{key:"8"*64})
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.manifest(meta|{"launch.sha256":altered},None)

    def test_replay(self):
        records = c.prior.replay(self.raw,self.pins)
        self.assertEqual(set(records),set(c.prior.CASES))
        body = c.report(records)
        self.assertNotIn(b"CSV",body)
        self.assertNotIn(b"json196-",body)
        for part in (b"Original records",b"New records",b"6/6",b"examples298-q3-time.log.gz"):
            self.assertIn(part,body)
        for key in ("q2-check.log","q3-time.json","q2-avx2.json"):
            name = "examples298-"+key
            with self.subTest(name=name),self.assertRaises(ValueError):
                c.prior.replay(self.raw|{name:self.raw[name]+b" "},self.pins)

    def test_same_wrong_answer(self):
        doc = deepcopy(self.proof)
        for run in doc["rounds"][0]["runs"].values():
            run["rows"][1]["text"] = 'print("City: Paris")'
        doc["summary"] = r.analyze(doc,self.pins)
        text = c.report(c.prior.replay(files(doc),self.pins))
        self.assertIn(b"| 4/4 | 4/4 | Fail |",text)
        doc["summary"]["csv"]["strict"] = True
        with self.assertRaises(ValueError):
            c.prior.replay(files(doc),self.pins)

    def test_independent_counts_and_pairs(self):
        check = deepcopy(self.proof)
        check["summary"]["code"]["arms"]["auto"]["matches"] -= 1
        with self.assertRaises(ValueError):
            c.prior.diagnostics(check)
        timing = deepcopy(self.timing)
        timing["summary"]["csv"]["pairs"]["old/auto"]["wins"] = 1
        with self.assertRaises(ValueError):
            c.prior.intervals(timing)
        with self.assertRaises(ValueError):
            c.prior.replay(files(self.proof)|files(self.timing),self.pins)

    def test_export(self):
        with TemporaryDirectory() as t:
            tmp = Path(t)
            for key,body in self.raw.items():
                (tmp/key).write_bytes(body)
            for tool in c.archive.TOOLS:
                (tmp/tool).write_text("fixture\n")
            paths = [str(tmp/k) for k in self.raw if k.endswith(".json")]
            c.archive.main(["--pins",str(PINS),"--link",str(c.BASE/"launch.sha256"),
                            "--add",paths[0],"--require","q2-check"],folder=tmp)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=tmp)
            c.archive.main(["--add",*paths[1:],"--compare",t,"--complete"],folder=tmp)
            c.archive.main(["--complete"],folder=tmp)
            (tmp/"summary.md").write_text("different\n")
            with self.assertRaises(ValueError):
                c.archive.main([],folder=tmp)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,default=c.HERE/"launch.sha256")
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
