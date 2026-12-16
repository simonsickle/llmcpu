"""Exercise staged source recovery and append-only command replay without launching a model."""
from difflib import unified_diff
import gzip
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import collect as c
import chat
# Earlier launchers put their own helper directories first.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_chat import document


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.study = root/"study"
        self.study.mkdir()
        for k in c.FIXED:
            (self.study/k).write_bytes((c.HERE/k).read_bytes())
        base = root/"base"
        base.mkdir()
        c.previous(base)
        lines,edits = [],[]
        for k in sorted(c.CHANGES):
            old = (base/k).read_text().splitlines(keepends=True)
            new = ["# synthetic fixture\n",*old]
            edits.extend(unified_diff(old,new,"a/"+k,"b/"+k))
            lines.append(c.digest("".join(new).encode())+"  "+k+"\n")
        self.pins,self.patch = root/c.PINS,root/"release.patch"
        self.pins.write_text("".join(lines))
        self.patch.write_text("".join(edits))
        self.check,self.time = [root/(label+".json") for label in c.PHASES]
        self.initial = ["--initialize","--pins",str(self.pins),"--patch",str(self.patch),
                        "--server-sha",chat.BINARY,"--add",str(self.check)]
        self.inputs = chat.identities(SimpleNamespace(pins=self.pins,server_sha=chat.BINARY))

    def make(self,path):
        timing = path==self.time
        doc = document(self.inputs,chat.reference(),self.check.read_bytes() if timing else None)
        path.write_text(json.dumps(doc,sort_keys=True,indent=2)+"\n")
        proof = ["--proof",self.check] if timing else []
        transcript = sp.check_output([sys.executable,"-BS",chat.__file__,"audit","--pins",self.pins,
                                      "--server-sha",chat.BINARY,"--out",path,*proof])
        path.with_suffix(".log").write_bytes(transcript)

    def replay(self,*args):
        c.main([str(a) for a in args],self.study)

    def test_incremental(self):
        self.make(self.check)
        self.replay(*self.initial)
        with self.assertRaises(ValueError):
            self.replay("--complete")
        self.make(self.time)
        self.replay("--add",self.time,"--complete","--compare",self.root)
        self.replay("--complete")
        self.assertEqual(gzip.decompress((self.study/c.PATCH).read_bytes()),self.patch.read_bytes())
        for phase in c.PHASES:
            for k in c.names(phase):
                self.assertEqual(gzip.decompress((self.study/"raw"/(k+".gz")).read_bytes()),
                                 (self.root/k).read_bytes())
        page = self.study/"summary.md"
        self.assertIn("Launch to first stdout byte",page.read_text())
        page.write_bytes(page.read_bytes()+b"\n")
        with self.assertRaises(ValueError):
            self.replay()

    def test_changed_source(self):
        pin = self.pins.read_bytes()
        c.reconstruct(pin,self.patch.read_bytes())
        wrong = (b"0" if pin[:1]!=b"0" else b"1")+pin[1:]
        with self.assertRaises(ValueError):
            c.reconstruct(wrong,self.patch.read_bytes())

    def test_rejected_or_altered(self):
        self.make(self.check)
        marker = self.check.with_suffix(".rejected.json")
        marker.write_text("{}")
        with self.assertRaises(ValueError):
            self.replay(*self.initial)
        self.assertFalse((self.study/"raw").exists())
        # Use a fresh directory to keep the rejected input unchanged.
        alt = self.root/"altered"
        alt.mkdir()
        for k in c.names(c.PHASES[0]):
            (alt/k).write_bytes((self.root/k).read_bytes())
        (alt/self.check.with_suffix(".log").name).write_bytes(b"other\n")
        with self.assertRaises(ValueError):
            self.replay(*self.initial[:-1],alt/self.check.name)
        self.assertFalse((self.study/"raw").exists())

    def test_originals(self):
        self.make(self.check)
        self.replay(*self.initial)
        self.check.write_bytes(self.check.read_bytes()+b" ")
        for args in [("--compare",self.root),("--add",self.check),("--server-sha","a"*64)]:
            with self.assertRaises(ValueError):
                self.replay(*args)
        self.replay()


if __name__=="__main__":
    unittest.main()
