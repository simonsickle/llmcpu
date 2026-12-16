"""Check the public archive writer with temporary synthetic streams only."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import collect
import four
from test_four import example,SERVER

PINS=four.HERE/"after.sha256"


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with four.driver(four.read_pins(PINS)) as (p,serve,ids,anchors):
            cls.payloads={}
            for label in ("check","time","avx2"):
                proof=cls.payloads["check"][0] if label=="time" else None
                doc=example(p,ids,anchors,proof,label=="avx2")
                # The controller preserves request and launcher insertion order in raw reports.
                # The archive manifest, unlike a live capture, sorts dictionary keys.
                raw=(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
                with redirect_stdout(StringIO()) as console:
                    four.show(p,serve,doc,raw)
                cls.payloads[label]=(raw,console.getvalue().encode())

    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.folder=self.root/"serve"
        self.folder.mkdir()
        for file in collect.FIXED:
            (self.folder/file).write_bytes((four.HERE/file).read_bytes())
        (self.root/"build.json").write_text(json.dumps(dict(binary=SERVER)))
        (self.root/"after.sha256").write_bytes(PINS.read_bytes())
        self.items={}
        for label,payloads in self.payloads.items():
            path=self.root/(collect.LABELS[label]+".json")
            path.write_bytes(payloads[0])
            path.with_suffix(".log").write_bytes(payloads[1])
            self.items[label]=path
        self.enterContext(patch.object(collect,"HERE",self.folder))
        self.enterContext(patch.object(collect,"NATIVE",self.root))

    def call(self,*args):
        with patch.object(sys,"argv",["collect.py",*map(str,args)]),redirect_stdout(StringIO()):
            collect.main()

    def test_append(self):
        self.call("--initialize","--add",self.items["check"],"--pins",PINS,"--server-sha",SERVER)
        with self.assertRaises(ValueError):
            self.call("--complete")
        self.call("--add",self.items["time"],self.items["avx2"],"--complete","--require","avx2")
        self.call("--compare",self.root,"--complete","--require","avx2")
        summary=(self.folder/"summary.md").read_text()
        for expected in ("4.0000×","8/8","Pair | Tile","Hint | Both","Tile | Both",
                         "0 / 1 / 1 / 1 / 1","0 / 0 / 1 / 0 / 1","0 / 0 / 0 / 1 / 1"):
            self.assertIn(expected,summary)
        self.items["time"].with_suffix(".log").write_bytes(b"edited\n")
        with self.assertRaises(ValueError):
            self.call("--compare",self.root)
        with self.assertRaises(ValueError):
            self.call("--add",self.items["time"])
        (self.folder/"summary.md").write_text("guess")
        with self.assertRaises(ValueError):
            self.call()

    def test_prerequisites(self):
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.items["time"])
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.items["check"],"--require","avx2")
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",self.items["check"],"--server-sha","2"*64)
        check=self.items["check"]
        check.with_suffix(".log").write_bytes(b"edited\n")
        with self.assertRaises(ValueError):
            self.call("--initialize","--add",check)
        self.assertFalse((self.folder/"raw").exists())


if __name__=="__main__":
    parser=ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    args,rest=parser.parse_known_args()
    PINS=args.pins
    unittest.main(argv=[sys.argv[0],*rest])
