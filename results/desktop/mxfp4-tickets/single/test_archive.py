"""Adversarial controls for the recorded native receipts and launch transcripts."""
import unittest

import archive as a
import single as s


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = s.reference()
        cls.proof = (a.RAW/"decode61-proof.json").read_bytes()
        cls.report = s.load((a.RAW/"decode61-time.json").read_bytes())
        cls.summary = s.validate(cls.report,cls.ref,cls.proof)
        cls.transcript = (a.RAW/"decode61-time.txt").read_bytes()
        cls.link = (a.RAW/"build.sha256").read_bytes()

    def check(self,link,transcript):
        a.compare(self.report,self.summary,self.ref,link,transcript)

    def test_exact(self):
        self.check(self.link,self.transcript)

    def test_changed_transcript(self):
        fake=self.transcript.replace(b'"wins":',b'"wins":0,"other":',1)
        for bad in (fake,self.transcript[:-1],b"extra\n"+self.transcript):
            with self.assertRaises(ValueError):
                self.check(self.link,bad)

    def test_wrong_binary(self):
        exe=self.report["executables"]["time"].encode()
        for bad in (self.link.replace(exe,b"0"*64), self.link+self.link, self.link.splitlines()[0]):
            with self.assertRaises(ValueError):
                self.check(bad,self.transcript)

    def test_incomplete_run(self):
        trials=self.report["trials"]
        for bad in (trials[:-1],trials[::-1]):
            with self.assertRaises(ValueError):
                s.validate({**self.report,"trials":bad},self.ref,self.proof)


if __name__=="__main__":
    unittest.main()
