"""Offline receipt tests, including both possible outcomes of the timing gate."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_ready as examples

r = c.r


def capture(doc):
    return {c.name(doc["phase"],"json"):r.encode(doc),c.name(doc["phase"],"log"):r.console(doc)}


class Archive(unittest.TestCase):
    def test_gate_closed(self):
        doc = examples.fixture(mixed=(12,12,0,0,0,0,0))
        raw = capture(doc)
        records = c.replay(raw,examples.PINS)
        self.assertIn(b"gate stayed closed",c.report(records))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            proof = folder/c.name("check","json")
            proof.write_bytes(r.encode(doc))
            p = folder/"launch.sha256"
            p.write_bytes(examples.PINS)
            self.assertTrue(c.closed(folder,["--add",str(proof),"--pins",str(p)]))
            (folder/"SHA256SUMS").touch()
            (folder/"raw").mkdir()
            (folder/"raw/ready138-check.json.gz").write_bytes(gzip.compress(r.encode(doc),mtime=0))
            self.assertTrue(c.closed(folder,[]))
        with self.assertRaises(ValueError):
            c.replay(raw|capture(examples.fixture(r.encode(doc))),examples.PINS)

    def test_full_archive(self):
        proof = examples.fixture()
        rows = capture(proof)
        self.assertIn(b"pending",c.report(c.replay(rows,examples.PINS)))
        timing = examples.fixture(r.encode(proof))
        timing["launches"][0] = examples.entry("time","layer",duration=8)
        timing["launches"][3] = examples.entry("time","layer",duration=0.25)
        timing["summary"] = r.summary(timing)
        raw = rows|capture(timing)
        checked = c.replay(raw,examples.PINS)
        self.assertIn(b"5/6",c.report(checked))
        for key in raw:
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.replay({k:v for k,v in raw.items() if k!=key},examples.PINS)
        with self.assertRaises(ValueError):
            c.replay(raw|{c.name("time","log"):b"unverified\n"},examples.PINS)
        for k in ("wins","layer","active","paired","ratios","layer_first","active_first","combined"):
            alternate = deepcopy(timing)
            alternate["summary"]["first_decode_s"][k] = -1
            with self.subTest(key=k),self.assertRaises(ValueError):
                c.audit_metrics(alternate)

    def test_classifier_and_missing_control(self):
        proof = examples.fixture()
        for field in ("warm","cold","mixed","reordered","steps","ready_experts","routes","hints"):
            alternate = deepcopy(proof)
            alternate["launches"][2]["coverage"]["decode"][field] += 1
            with self.subTest(key=field),self.assertRaises(ValueError):
                c.audit_metrics(alternate)
        proof["summary"]["gate_open"] = False
        with self.assertRaises(ValueError):
            c.audit_metrics(proof)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,unknown = cli.parse_known_args()
    examples.PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*unknown])
