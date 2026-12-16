"""Use four temporary, synthetic archives to test the combined comparison."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect
import rows
import test_rows

shared = rows.mask.packed.shared("test_collect","022d3f68018578b8733e8be73159e709172a5f397c243668143273e788e234c6")


if __name__=="__main__":
    args,rest = shared.settings(rows.HERE)

    class Archive(shared.Cases,unittest.TestCase):
        study = collect.study
        compare = staticmethod(collect.common.compare)
        server = test_rows.SERVER
        pins = args.pins

        @classmethod
        def setUpClass(cls):
            cls.payloads = shared.data(cls.study,test_rows.example,cls.pins)
            cls.controls = {}
            previous,fixtures = cls.study.base,test_rows.fixtures
            for label in ("mask","pack","tile"):
                cls.controls[label] = previous,shared.data(previous,fixtures.example,cls.pins)
                previous = previous.base
                if previous:
                    fixtures = fixtures.fixtures

        def archive(self,directory,driver,stem,base):
            if driver is rows:
                return collect.RowsArchive(directory,base)
            if driver is rows.mask:
                return collect.prior.MaskArchive(directory,base)
            return collect.common.Archive(directory,driver,stem,base)

        def setUp(self):
            temp = TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root = Path(temp.name)
            parent = None
            for tag,(archive,records) in reversed(self.controls.items()):
                parent,paths = self.prepare(archive,self.root/tag,records,parent)
                with redirect_stdout(StringIO()):
                    parent.main(["--initialize","--add",str(paths["check"]),str(paths["avx2"])])
            self.target,self.paths = self.prepare(self.study,self.root/"rows",self.payloads,parent)

        def test_identities_and_totals(self):
            self.call("--initialize","--add",*self.paths.values(),"--complete","--require","avx2")
            captures = json.loads((self.target.folder/"captures.json").read_bytes())["captures"]
            for key in ("check","avx2"):
                for tag,(_,docs) in self.controls.items():
                    self.assertEqual(captures[key][tag+"_sha256"],collect.common.digest(docs[key][0]))
            totals = collect.workload(json.loads(self.payloads["time"][0]))
            self.assertEqual(totals,{"plain":(0.36,36.,180.),"wide":(0.18,18.,90.)})
            page = (self.target.folder/"summary.md").read_text()
            self.assertIn("| Full response | 180.000 | 90.000 | 2.0000× |",page)

        def test_reject_changed_controls(self):
            old = self.target.base
            while old:
                path = old.folder/"summary.md"
                original = path.read_bytes()
                path.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError,"Changed archive"):
                    self.call("--initialize","--add",self.paths["check"])
                self.assertFalse((self.target.folder/"raw").exists())
                path.write_bytes(original)
                old = old.base

    unittest.main(argv=[sys.argv[0],*rest])
