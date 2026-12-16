"""Test incremental imports and the complete chain of four earlier synthetic prefill studies."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect
import mathrows as run
import test_mathrows

rows = collect.rows
shared = rows.mask.packed.shared("test_collect","022d3f68018578b8733e8be73159e709172a5f397c243668143273e788e234c6")
with patch.dict(sys.modules,{"rows":rows}):
    reference = run.parent("test_rows","9a14f2c8cabba3ab3100c02707b7797b4fc1c21cca5d76847b6c291728b6a97f")


if __name__=="__main__":
    args,rest = shared.settings(run.HERE)

    class Archive(shared.Cases,unittest.TestCase):
        study = collect.study
        compare = staticmethod(collect.common.compare)
        server = test_mathrows.SERVER
        pins = args.pins

        @classmethod
        def setUpClass(cls):
            cls.payloads = shared.data(cls.study,test_mathrows.example,cls.pins)
            cls.controls = {}
            earlier,fixtures = cls.study.base,reference
            for tag in ("rows","mask","pack","tile"):
                pins = earlier.folder/"after.sha256"
                cls.controls[tag] = earlier,shared.data(earlier,fixtures.example,pins)
                earlier = earlier.base
                if earlier:
                    fixtures = fixtures.fixtures

        def archive(self,directory,driver,stem,base):
            if driver is run:
                return collect.ReductionArchive(directory,base)
            if driver is rows:
                return collect.prior.RowsArchive(directory,base)
            if driver is rows.mask:
                return collect.prior.prior.MaskArchive(directory,base)
            return collect.common.Archive(directory,driver,stem,base)

        def setUp(self):
            temp = TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root = Path(temp.name)
            base = None
            for tag,(archive,records) in reversed(self.controls.items()):
                # These studies have two-file manifests. The reductions have four.
                with patch.object(self,"pins",archive.folder/"after.sha256"):
                    base,paths = self.prepare(archive,self.root/tag,records,base)
                with redirect_stdout(StringIO()):
                    base.main(["--initialize","--add",str(paths["check"]),str(paths["avx2"])])
            self.target,self.paths = self.prepare(self.study,self.root/"reductions",self.payloads,base)

        def test_control_hashes_and_selections(self):
            self.call("--initialize","--add",*self.paths.values(),"--complete","--require","avx2")
            captures = json.loads((self.target.folder/"captures.json").read_bytes())["captures"]
            for key in ("check","avx2"):
                for tag,(_,records) in self.controls.items():
                    self.assertEqual(captures[key][tag+"_sha256"],collect.common.digest(records[key][0]))
            table = (self.target.folder/"summary.md").read_text()
            self.assertIn("| 1 / 1 | 1 / 1 | 1 / 1 | 0 / 1 | 0 / 1 |",table)
            self.assertIn("| 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |",table)
            self.assertIn("| Full response | 180.000 | 90.000 | 2.0000× |",table)

        def test_changed_history(self):
            old = self.target.base
            while old:
                path = old.folder/"summary.md"
                original = path.read_bytes()
                path.write_text("changed")
                with self.assertRaisesRegex(ValueError,"Changed archive"):
                    self.call("--initialize","--add",self.paths["check"])
                self.assertFalse((self.target.folder/"raw").exists())
                path.write_bytes(original)
                old = old.base

        def test_rejected_batch(self):
            self.call("--initialize","--add",self.paths["check"])
            folder = self.target.folder
            before = (folder/"captures.json").read_bytes()
            self.paths["time"].with_suffix(".rejected.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Unresolved rejection"):
                self.call("--add",self.paths["avx2"],self.paths["time"])
            self.assertEqual((folder/"captures.json").read_bytes(),before)
            self.assertFalse((folder/self.target.names("avx2")[0]).exists())
            self.call("--compare",self.root)

    unittest.main(argv=[sys.argv[0],*rest])
