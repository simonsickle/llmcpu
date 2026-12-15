"""Check the archived source patch without a Git checkout, model or native server."""
import gzip
import json
import unittest

import verify as v


class Tests(unittest.TestCase):
    def test_receipts(self):
        v.verify()

    def test_exact_application(self):
        folder = v.HERE
        meta = json.loads((folder/"source.json").read_bytes())
        edit = meta["source_edits"]
        before = gzip.decompress((folder/"receipts/batch_prompts.py.gz").read_bytes())
        patch = gzip.decompress((folder/"00-window.patch.gz").read_bytes())
        files = v.rebuild(before,patch,edit)
        self.assertIn(b"--prefix-window",files[v.CLIENT])
        self.assertIn(b"prefix_order",files[v.TEST])
        for parent,delta in ((before+b"\n",patch),
                             (before,patch.replace(b"+73,36",b"+72,36")),
                             (before,patch.replace(b"-73,10",b"-73,11")),
                             (before,patch.replace(b"prefix_order",b"reorder",1)),
                             (before,patch.replace(b"/dev/null",b"old.py"))):
            with self.assertRaises(ValueError):
                v.rebuild(parent,delta,edit)

    def test_context(self):
        with self.assertRaisesRegex(ValueError,"context mismatch"):
            v.apply(b"wrong\n",[b"-1,1 +1,1 @@\n expected\n"])


if __name__=="__main__":
    unittest.main()
