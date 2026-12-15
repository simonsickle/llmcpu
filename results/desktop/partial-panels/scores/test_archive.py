"""Exercise archive rejection rules without model files or native code."""
import json
import unittest

import archive
from test_verify import sample
import scores


def pair(mode=3):
    doc = sample(mode)
    doc["payload_sha256"] = scores.fingerprint(doc)
    return (json.dumps(doc,indent=2)+"\n").encode(),archive.transcript(doc)


class TestArchive(unittest.TestCase):
    def test_capture(self):
        captures = {"pad59-check-pilot-q4":pair(),"pad59-check-pilot-q4-1":pair(1)}
        docs,total = archive.audit_records(captures)
        self.assertEqual(total,2)
        self.assertIn(b"8,964,224",archive.summary(docs,total))
        self.assertEqual(set(docs),set(captures))

    def test_incomplete_or_wrong_capture(self):
        raw,log = pair()
        stem = "pad59-check-pilot-q4"
        for key,value in ((stem+"extra",(raw,log)),(stem+"-1",(raw,log)),(stem,(raw,log[:-1])),
                          (stem,(raw+b"\n",log)),(stem,(raw.replace(b'"model":',b'"model":"x","model":'),log))):
            with self.assertRaises(ValueError):
                archive.audit_records({key:value})


if __name__=="__main__":
    unittest.main()
