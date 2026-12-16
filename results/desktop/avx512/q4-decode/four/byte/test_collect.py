"""Exercise both real input identities and synthetic eight-pair comparisons."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import unittest

import collect
import test_gemv

tests = collect.build.helper("test_collect.py","6e9fc9e45c419e3c2f3e8b8b0d42a30ae77d6330bc6aa342da3ee75bdb440f62")


class Replay(tests.Replay):
    def test_replay(self):
        records = collect.archive.replay(self.files,test_gemv.PINS)
        table = collect.report(records).decode()
        for term in ("Byte-dot marker","B requests byte dot products","qwen3-4b"):
            self.assertIn(term,table)
        self.assertNotIn("single-row code",table)
        self.assertNotIn("Q5_K",table)
        self.assertEqual(records.keys(),collect.CASES.keys())
        self.assertEqual(table.count("4/8"),24)
        self.assertEqual(table.count("eight A/B"),2)
        for key in ("q2","q3"):
            self.assertEqual(records[key+"-check"]["summary"]["fp32"],128*151936)
            self.assertEqual(records[key+"-avx2"]["summary"]["markers"]["x4"],0)
            self.assertEqual(records[key+"-time"]["summary"]["total"]["wall"]["paired"],1.25)

    def test_reject_incomplete(self):
        for key in collect.CASES:
            for ext in ("log","json"):
                files = self.files.copy()
                files.pop(collect.name(key,ext))
                with self.assertRaises(ValueError):
                    collect.archive.replay(files,test_gemv.PINS)
            if not key.endswith("-time"):
                files = self.files.copy()
                for ext in ("log","json"):
                    files.pop(collect.name(key,ext))
                with self.assertRaises(ValueError):
                    collect.archive.replay(files,test_gemv.PINS)
        with self.assertRaises(ValueError):
            collect.archive.replay(self.files|{collect.name("q3-check","log"):b"changed"},test_gemv.PINS)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=Path(__file__).with_name("launch.sha256"))
    args,rest = cli.parse_known_args()
    test_gemv.PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*rest])
