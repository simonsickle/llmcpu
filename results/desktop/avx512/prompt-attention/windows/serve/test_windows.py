"""Replay synthetic score traces and intercept the launcher before process creation."""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import windows as w

with patch.dict(sys.modules,{"rows":w.rows}):
    fixtures = w.parent("test_rows","9a14f2c8cabba3ab3100c02707b7797b4fc1c21cca5d76847b6c291728b6a97f")
SOURCE = None
PINS = w.PINS


def example(variant):
    with w.driver(w.PINS) as (p,_,bank,anchors):
        doc = fixtures.example(p,bank,anchors,avx2=variant=="restricted")
        doc["server_sha256"] = w.SERVERS[variant]
        return doc


class Windows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = {k:example(k) for k in w.SERVERS}

    def test_identity(self):
        for k,doc in self.docs.items():
            w.verify(doc,PINS,w.SERVERS[k])
            self.assertIn("windows.py",doc["tools"])
            self.assertEqual(doc["summary"]["compared_fp32"],1_823_232)
            self.assertEqual(doc["summary"]["vectors_per_arm"],12)
            self.assertEqual(doc["settings"]["avx2"],k=="restricted")
            self.assertEqual({x:doc["sources"][x] for x in PINS},w.PINS)
        with self.assertRaises(ValueError):
            w.verify(self.docs["normal"],PINS,w.SERVERS["external"])
        with self.assertRaises(ValueError):
            w.verify(self.docs["normal"],{},w.SERVERS["normal"])

    def test_direct_and_restricted(self):
        with w.driver(PINS) as (p,_,_,anchors):
            for key,operation in (("external","remove"),("restricted","append")):
                for marker in (w.rows.PACK,w.rows.MARK,w.rows.MASK):
                    bad = deepcopy(self.docs[key])
                    getattr(bad["launches"]["wide"]["events"],operation)(marker)
                    with self.assertRaises(ValueError):
                        w.check(p,bad,w.SERVERS[key],anchors)
            for change in (
                lambda d:d["tools"].pop("windows.py"),
                lambda d:d["summary"]["scores"]["512"].reverse(),
                lambda d:d["sources"].pop("src/desktop/fa512_external.cpp"),
                lambda d:d["launches"]["plain"]["events"].append(w.rows.PACK),
                lambda d:d["launches"]["wide"]["env"].pop("LLMCPU_FA512_MASK"),
                lambda d:d["rows"][-1].update(truncated=True),
            ):
                bad = deepcopy(self.docs["external"])
                change(bad)
                with self.assertRaises(ValueError):
                    w.check(p,bad,w.SERVERS["external"],anchors)

    def test_executable_resolution(self):
        class Stop(Exception): pass
        root = (SOURCE or w.ROOT).resolve()
        with patch.object(sys,"path",[str(root/"tests"),*sys.path]), w.driver(PINS) as (p,serve,_,_):
            import slot_replay as rr
            self.assertEqual(rr.ROOT,root)
            if SOURCE:
                self.assertEqual(p.source(root),p.PINS)
            # The real resolver requires an existing file. The mock prevents
            # even a failed attempt to execute the selected path.
            args = SimpleNamespace(binary=Path(__file__).resolve(),model=Path("/unused")/p.FILENAME)
            for avx2 in (True,False):
                cfg = p.config("check","mapped",avx2)
                for arm in w.rows.ARMS:
                    rec = {}
                    with ExitStack() as stack,patch.object(subprocess,"Popen",side_effect=Stop) as spawn,\
                            self.assertRaises(Stop):
                        serve.start(stack,rr,args,cfg,arm,rec)
                    self.assertEqual(spawn.call_args.args[0][0],str(args.binary))
                    self.assertEqual(rec["env"],p.controls(cfg,arm))
                    self.assertEqual(rec["flags"],p.flags("mapped"))


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=w.HERE.parent/"after.sha256")
    parser.add_argument("--source",type=Path)
    args,rest = parser.parse_known_args()
    PINS,SOURCE = w.read_pins(args.pins),args.source
    unittest.main(argv=[sys.argv[0],*rest])
