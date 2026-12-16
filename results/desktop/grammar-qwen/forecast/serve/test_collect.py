"""Small synthetic archive tests. The protocol suite tests actual trace semantics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c


class Archive(unittest.TestCase):
    def test_missing_prerequisites(self):
        for key in ("q3-avx2","q2-time"):
            files = {c.name(key,ext):b"unused" for ext in ("json","log")}
            with self.assertRaisesRegex(ValueError,"Missing automatic"):
                c.replay(files,b"")
        with self.assertRaisesRegex(ValueError,"Incomplete or unknown"):
            c.replay({c.name("q3-proof","json"):b"unused"},b"")

    def test_model_and_console(self):
        doc = dict(phase="proof",config=dict(model="qwen3-0.6b"),summary={})
        with patch.object(c.p,"validate",return_value=doc),patch.object(c.p,"console",return_value=b"ok\n"):
            files = {c.name("q2-proof",ext):b"ok\n" for ext in ("json","log")}
            with self.assertRaisesRegex(ValueError,"Wrong model"):
                c.replay(files,b"")
            files = {c.name("q3-proof",ext):b"ok" for ext in ("json","log")}
            with self.assertRaisesRegex(ValueError,"Different console"):
                c.replay(files,b"")

    def test_conditional_timing(self):
        rows = {"q3-proof":{"eligible":["list"]},"q2-proof":{"eligible":[]},
                "q3-avx2":{},"q2-avx2":{}}
        self.assertRaises(ValueError,c.complete,rows)
        rows["q3-time"] = {}
        c.complete(rows)
        rows["q2-time"] = {}
        self.assertRaises(ValueError,c.complete,rows)

    def test_rejected_capture(self):
        with TemporaryDirectory() as d:
            path = Path(d)/c.name("q3-proof","json")
            path.with_suffix(".rejected.json").write_bytes(b"rejected")
            with self.assertRaisesRegex(ValueError,"Rejected capture"):
                c.original(path)


if __name__=="__main__":
    unittest.main()
