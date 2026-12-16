"""Reconstruct both prefill archives in a temporary directory and require matching controls."""
import sys
import unittest

import collect
import pack
import test_pack

common = pack.shared("test_collect","022d3f68018578b8733e8be73159e709172a5f397c243668143273e788e234c6")


if __name__=="__main__":
    args,rest = common.settings(pack.HERE)
    class Archive(common.Cases,unittest.TestCase):
        study = collect.study
        archive = collect.shared.Archive
        compare = staticmethod(collect.shared.compare)
        fixture = staticmethod(test_pack.example)
        original = staticmethod(test_pack.fixtures.example)
        pins = args.pins
        server = test_pack.SERVER

        def test_missing_baseline(self):
            source = self.target.base
            (source.folder/"summary.md").write_text("edited")
            with self.assertRaisesRegex(ValueError,"Changed archive"):
                self.call("--initialize","--add",self.paths["check"])
            self.assertFalse((self.target.folder/"raw").exists())
    unittest.main(argv=[sys.argv[0],*rest])
