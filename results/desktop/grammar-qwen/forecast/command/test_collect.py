"""Check command archive assembly independently of live model execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c


def pair(key):
    return {c.name(key,"json"):key.encode(),c.name(key,"log"):b"good\n"}


class Archive(unittest.TestCase):
    def test_require_complete_pair_and_check(self):
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            c.replay({c.name("q3-check","json"):b"checked"},b"pins")
        with self.assertRaisesRegex(ValueError,"Missing command check"):
            c.replay(pair("q2-time"),b"pins")

    def test_model_and_transcript(self):
        doc = dict(phase="check",model="qwen2.5-1.5b",reference={},summary={})
        with patch.object(c.command,"validate",return_value=doc), patch.object(c.command,"console",return_value=b"bad"):
            with self.assertRaisesRegex(ValueError,"Wrong model"):
                c.replay(pair("q3-check"),b"pins")
            with self.assertRaisesRegex(ValueError,"Different transcript"):
                c.replay(pair("q2-check"),b"pins")

    def test_timing_uses_original_check(self):
        def validate(raw,pins,proof):
            self.assertEqual(pins,b"pins")
            tag,phase = raw.decode().split("-")
            self.assertEqual(proof,(tag+"-check").encode() if phase=="time" else None)
            return dict(phase=phase,model=c.MODELS[tag],reference={},summary={})
        with patch.object(c.command,"validate",validate), patch.object(c.command,"console",return_value=b"good\n"):
            raw = pair("q3-time")|pair("q2-check")|pair("q3-check")|pair("q2-time")
            self.assertEqual(set(c.replay(raw,b"pins")),set(c.CASES))

    def test_rejected_report(self):
        with TemporaryDirectory() as work:
            path = Path(work)/c.name("q3-check","json")
            path.with_suffix(".rejected.json").write_text("rejected")
            with self.assertRaisesRegex(ValueError,"Rejected"):
                c.read_pair(path)


if __name__=="__main__":
    unittest.main()
