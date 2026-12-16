"""Build the three prefill archives in a temporary directory using synthetic streams."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect
import mask
import test_mask

shared = mask.packed.shared("test_collect","022d3f68018578b8733e8be73159e709172a5f397c243668143273e788e234c6")


if __name__=="__main__":
    args,rest = shared.settings(mask.HERE)

    class Archive(shared.Cases,unittest.TestCase):
        study = collect.study
        compare = staticmethod(collect.common.compare)
        server = test_mask.SERVER
        pins = args.pins

        @classmethod
        def setUpClass(cls):
            cls.payloads = shared.data(cls.study,test_mask.example,cls.pins)
            cls.packed = shared.data(cls.study.base,test_mask.fixtures.example,cls.pins)
            cls.tiles = shared.data(cls.study.base.base,test_mask.fixtures.fixtures.example,cls.pins)

        def archive(self,directory,driver,stem,base):
            if driver is mask:
                return collect.MaskArchive(directory,base)
            return collect.common.Archive(directory,driver,stem,base)

        def setUp(self):
            temp = TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            self.root = Path(temp.name)
            parent = None
            for tag,archive,records in (("tile",self.study.base.base,self.tiles),
                                        ("pack",self.study.base,self.packed)):
                parent,paths = self.prepare(archive,self.root/tag,records,parent)
                with redirect_stdout(StringIO()):
                    parent.main(["--initialize","--add",str(paths["check"]),str(paths["avx2"])])
            self.target,self.paths = self.prepare(self.study,self.root/"mask",self.payloads,parent)

        def test_both_identities(self):
            self.call("--initialize","--add",self.paths["check"],self.paths["avx2"])
            captures = json.loads((self.target.folder/"captures.json").read_bytes())["captures"]
            for key,item in captures.items():
                self.assertEqual(item["tile_sha256"],collect.common.digest(self.tiles[key][0]))
                self.assertEqual(item["pack_sha256"],collect.common.digest(self.packed[key][0]))
                self.assertNotEqual(item["tile_sha256"],item["pack_sha256"])

        def test_reject_changed_controls(self):
            for old in (self.target.base,self.target.base.base):
                page = old.folder/"summary.md"
                original = page.read_bytes()
                page.write_bytes(b"edited")
                with self.assertRaisesRegex(ValueError,"Changed archive"):
                    self.call("--initialize","--add",self.paths["check"])
                self.assertFalse((self.target.folder/"raw").exists())
                page.write_bytes(original)

    unittest.main(argv=[sys.argv[0],*rest])
