"""Rebuild checks using the original Granite score reports in memory."""
import json
import unittest

import check


def encode(doc):
    with check.s.workload(False):
        return (json.dumps(doc,allow_nan=False).encode(), check.archive.transcript(doc))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = check.files(check.MODEL/"raw")
        cls.name = check.NAMES[0]
        cls.doc = check.decode(cls.original[cls.name])

    def copy_report(self):
        return json.loads(self.original[self.name][0])

    def test_new_build_and_clocks(self):
        doc = self.copy_report()
        doc["identity"]["files"]["server"] = "a"*64
        doc["identity"]["files"]["checker"] = "b"*64
        for arm in doc["trials"]:
            arm["setup_ms"] /= 2
            for row in arm["requests"]:
                row["start_ms"] += 100
        _, info = check.compare(self.name,self.original[self.name],encode(doc))
        self.assertEqual(info["server_values_per_arm"],9_437_760)

    def test_signature(self):
        for path in (("identity","files","scripts/local.py"), ("trials",0,"kernels",0),
                     ("trials",0,"placement","leader",0), ("trials",1,"placement","args","--cpu-strict"),
                     ("trials",1,"scores","15x32",0), ("fixed","rows","values","input_sha256"),
                     ("replay","15x64","top",0), ("trials",0,"requests",0,"stream_ids",0),
                     ("trials",1,"requests",2,"text_sha256")):
            bad = self.copy_report()
            part = bad
            for k in path[:-1]:
                part = part[k]
            part[path[-1]] = None
            with self.subTest(field=path):
                self.assertNotEqual(check.signature(self.doc),check.signature(bad))

    def test_changed_both_arms(self):
        # A change to the first prediction can preserve within-build
        # agreement yet differ from the separately tested reference.
        doc = self.copy_report()
        for arm in doc["trials"]:
            arm["scores"]["509x32"][0] = "e"*64
        with check.s.workload(False):
            check.s.verify(doc)
        with self.assertRaisesRegex(ValueError,"Changed build"):
            check.compare(self.name,self.original[self.name],encode(doc))

    def test_two_workers_only(self):
        for key,value in (("threads",3),("mask","0x15"),("ubatch",512),("short",True),
                          ("process_mask_check",False)):
            doc = self.copy_report()
            doc["identity"]["settings"][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                check.decode(encode(doc))

    def test_wrong_layout_or_console(self):
        row = self.original[self.name]
        with self.assertRaises(ValueError):
            check.compare(self.name,row,self.original[check.NAMES[1]])
        with self.assertRaises(ValueError):
            check.compare(self.name,row,(row[0],row[1]+b" "))
        with self.assertRaises(ValueError):
            check.check({self.name:row})


if __name__=="__main__":
    unittest.main()
