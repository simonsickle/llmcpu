"""Verify the chat archive with two synthetic command reports, no weights or server."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import check as c
import collect
from test_check import fixture,H,PINS


class Archive(unittest.TestCase):
    def setUp(self):
        folder=TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root=Path(folder.name)
        self.raw=self.root/"originals"
        self.raw.mkdir()
        self.pins=self.raw/"input.sha256"
        self.pins.write_bytes(PINS)
        for k in collect.FIXED:
            (self.root/k).write_bytes((collect.HERE/k).read_bytes())
        self.paths=[]
        for label,model in collect.LABELS.items():
            doc=fixture(model)
            path=self.raw/(label+".json")
            path.write_text(json.dumps(doc))
            out=StringIO()
            with redirect_stdout(out):
                c.show(doc,PINS,H)
            path.with_suffix(".log").write_text(out.getvalue())
            self.paths.append(path)

    def call(self,*args):
        with redirect_stdout(StringIO()):
            collect.main([str(x) for x in args],self.root)

    def add(self,name):
        self.call("--pins",self.pins,"--server-sha",H,"--add",name)

    def test_append(self):
        self.add(self.paths[0])
        self.call()
        with self.assertRaisesRegex(ValueError,"Missing model"):
            self.call("--complete")
        self.add(self.paths[1])
        self.call("--complete","--compare",self.raw)

    def test_changed_original(self):
        self.add(self.paths[0])
        self.paths[0].with_suffix(".log").write_text("Changed\n")
        with self.assertRaisesRegex(ValueError,"Changed capture"):
            self.add(self.paths[0])
        self.call()

    def test_rejected(self):
        self.paths[0].with_suffix(".rejected.json").write_text("{}")
        with self.assertRaisesRegex(ValueError,"rejected"):
            self.add(self.paths[0])

    def test_changed_summary(self):
        self.add(self.paths[0])
        (self.root/"summary.md").write_text("Changed")
        with self.assertRaisesRegex(ValueError,"Archive changed"):
            self.call()


if __name__=="__main__":
    unittest.main()
