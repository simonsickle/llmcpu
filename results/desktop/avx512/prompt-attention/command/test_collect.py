"""Check archive creation, immutable originals and full offline transcript replay."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import collect
import chat
import test_chat


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.input = Path(tmp.name)
        self.root = self.input/"archive"
        self.root.mkdir()
        for name in collect.FIXED:
            (self.root/name).write_bytes((collect.HERE/name).read_bytes())
        context = patch.object(collect,"HERE",self.root)
        context.start()
        self.addCleanup(context.stop)

        pins = self.input/"fixture.sha256"
        pins.write_text("2"*64+"  scripts/local.py\n")
        ids = chat.identities(SimpleNamespace(pins=pins,server_sha="3"*64,pack=True,uniform_mask=True))
        self.flags = ["--pins",str(pins),"--server-sha","3"*64,"--pack","--uniform-mask"]
        sample = test_chat.Commands()
        sample.expected = chat.reference()
        check = sample.example()
        timing = sample.example(proof=json.dumps(check).encode())
        self.check = self.write("cli99-check",dict(check,inputs=ids))
        timing.update(inputs=ids,proof_sha256=chat.digest(self.check))
        self.time = self.write("cli99-time",timing,["--proof",self.check])
        self.first = ["--initialize",*self.flags,"--add",self.check,"--compare",self.input]

    def write(self,stem,doc,extra=()):
        path = self.input/(stem+".json")
        path.write_text(json.dumps(doc)+"\n")
        transcript = sp.check_output([sys.executable,"-BS",chat.__file__,"audit","--out",path,*self.flags,*extra])
        path.with_suffix(".log").write_bytes(transcript)
        return path

    def invoke(self,*args):
        with redirect_stdout(StringIO()):
            collect.main(list(map(str,args)))

    def test_append(self):
        self.invoke(*self.first)
        raw = self.root/"raw/cli99-check.json.gz"
        initial = raw.read_bytes()
        self.assertEqual(gzip.decompress(initial),self.check.read_bytes())
        self.invoke("--add",self.time,"--complete","--compare",self.input)
        self.invoke("--complete")
        self.invoke("--add",self.check)
        self.assertEqual(raw.read_bytes(),initial)
        self.assertIn("| Launch to process exit | 10000.00 | 5000.00 | 2.0000× | 4/4 |",
                      (self.root/"summary.md").read_text())

    def test_preconditions(self):
        with self.assertRaises(ValueError):
            self.invoke("--initialize",*self.flags,"--add",self.time)
        self.invoke(*self.first)
        for flags in [self.first, ["--complete"], ["--server-sha","1"*64]]:
            with self.assertRaises(ValueError):
                self.invoke(*flags)
        self.check.with_suffix(".rejected.json").touch()
        with self.assertRaises(ValueError):
            self.invoke("--compare",self.input)

    def test_transcript(self):
        self.invoke(*self.first)
        self.time.with_suffix(".log").write_text("missing evidence\n")
        with self.assertRaises(ValueError):
            self.invoke("--add",self.time)
        self.assertFalse((self.root/"raw/cli99-time.json.gz").exists())
        self.check.write_bytes(self.check.read_bytes()+b" ")
        with self.assertRaises(ValueError):
            self.invoke("--add",self.check)
        self.invoke()
        (self.root/"summary.md").write_text("unverified\n")
        with self.assertRaises(ValueError):
            self.invoke()


if __name__ == "__main__":
    unittest.main()
