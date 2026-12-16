"""Exercise new inputs and replay the original graph and rotation tests without models."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import examples as e
from examples import r


def previous_tests():
    src = e.ORIGINAL/"test_records.py"
    raw = src.read_bytes()
    r.need(r.digest(raw)=="82529044fe4fd113539602a0451e2091631b02439b2996ceb2b9961f3506b19f",
           "Different JSON protocol tests")
    mod = ModuleType("test_records")
    with patch.dict(sys.modules,{"records":r}):
        exec(compile(raw,str(src),"exec"),mod.__dict__)
    return mod


previous = previous_tests()
Records = previous.Records


class Examples(unittest.TestCase):
    def test_tasks(self):
        base = r.tasks()
        for key in ("plain","negative"):
            self.assertEqual(base[key],r.TASKS[key])
        self.assertEqual(tuple(e.ALIASES.values()),r.TIMED)
        seen = set()
        for key,first in zip(r.TIMED,("Paris: Amina","Boston: Alice"),strict=True):
            prompt,_,target,budget = r.TASKS[key]
            self.assertEqual(budget,256)
            instructions,source = prompt.split("\n\n")
            self.assertNotIn(":\n",instructions)
            self.assertNotIn("\n```",instructions)
            rows = json.loads(source)
            self.assertEqual(len(rows),16)
            self.assertEqual(instructions.count("print("),1)
            self.assertTrue(instructions.endswith(f'print("{first}")'))
            lines = target.splitlines()
            for row,line in zip(rows,lines,strict=True):
                self.assertEqual(line,'print("{}: {}")'.format(row["City"],row["Name"]))
                self.assertEqual(line in instructions,row==rows[0])
                for value in row.values():
                    self.assertNotIn(value,seen)
                    seen.add(value)
            self.assertFalse(r.grade(dict(case=key,finish="stop",text=lines[0])))
        self.assertEqual(r.TASKS["csv"][2],base["code"][2])
        self.assertEqual(r.TASKS["csv"][0].split("\n\n")[1],base["code"][0].split("\n\n")[1])

    def test_inputs(self):
        pins = previous.PINS
        self.assertEqual(r.identity(pins)["launch"],r.digest(pins))
        with self.assertRaises(ValueError):
            r.identity(e.OLD)
        for k in e.extra():
            files = r.table(pins)
            files[k] = "a"*64
            with self.assertRaises(ValueError):
                r.identity(r.ledger(files))
        with patch.dict(r.TASKS,{"csv":r.tasks()["csv"]}),self.assertRaises(ValueError):
            r.identity(pins)

    def test_source_checks(self):
        # Supply checksums for a fictitious build directory. A rebuilt
        # server may differ, but every file still has to match its ledger.
        files = r.table(e.OLD)
        source = Path("test-build")
        files[r.BINARY] = "1"*64
        real = r.runner.sha

        def fake(path):
            if path.is_relative_to(source):
                return files[str(path.relative_to(source))]
            return real(path)

        with patch.object(r.runner,"sha",fake),patch.object(r.os,"access",return_value=True):
            pins = r.prepare(source,e.ORIGINAL,files[r.BINARY])
            self.assertEqual(e.original(pins),r.ledger(files))
            self.assertEqual(r.snapshot(source,pins),r.identity(pins))
            files[r.BINARY] = "2"*64
            with self.assertRaises(ValueError):
                r.snapshot(source,pins)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path)
    arg,rest = parser.parse_known_args()
    previous.PINS = arg.pins.read_bytes() if arg.pins else r.ledger(r.table(e.OLD)|e.extra())
    unittest.main(argv=[sys.argv[0],*rest])
