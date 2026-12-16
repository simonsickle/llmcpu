"""Check seal reconstruction, evidence linkage and console bytes without a model."""
from contextlib import redirect_stdout
from io import StringIO
import json
import sys
import unittest
from unittest.mock import patch

import archive as a
from archive import c,r
import fresh
from test_compare import simulated
from test_kv import fixture


def encoded(doc):
    return (json.dumps(doc,separators=(",",":"))+"\n").encode()


def archive(linked=False):
    extra={}
    original=None
    if linked:
        original=encoded(fixture(model=c.MODEL,prefix=0))
        extra["primary.json.gz"]=a.packed(original)
    doc=simulated(primary=original)
    timed=simulated(False,proof=encoded(doc),primary=original)
    for label,report in (("check",doc),("time",timed)):
        extra[label+".json.gz"]=a.packed(encoded(report))
        extra[label+".log"]=a.rendered(report)
    return doc,timed,extra


class Archive(unittest.TestCase):
    def test_native_and_complete(self):
        for linked in (True,False):
            doc,_,inputs=archive(linked)
            files,empty=a.generate(doc["build"],{})
            self.assertFalse(empty)
            self.assertIn("149,760",files["summary.md"].decode())
            files,reports=a.generate(doc["build"],inputs)
            self.assertEqual(len(reports),2)
            self.assertIn("3.0000×",files["summary.md"].decode())
            self.assertEqual(r.read(files["manifest.json"])["captures"]["time"]["proof_sha256"],
                             r.sha(encoded(doc)))

    def test_stdout(self):
        doc,timed,_=archive()
        for sample in (doc,timed):
            console=StringIO()
            args=["compare.py","audit","--out","test.json"]
            if sample is timed:
                args+=["--proof","check.json"]
            def read(path):
                if path.name=="test.json":
                    return encoded(sample)
                if path.name=="check.json":
                    return encoded(doc)
                return real(path)
            real=c.Path.read_bytes
            with patch.object(c.Path,"read_bytes",read),patch.object(sys,"argv",args),redirect_stdout(console):
                c.main()
            self.assertTrue(a.rendered(sample).endswith(console.getvalue().encode()))

    def test_missing_or_modified(self):
        doc,_,files=archive(True)
        for key in files:
            edited=files.copy()
            del edited[key]
            with self.subTest(key=key),self.assertRaises(ValueError):
                a.generate(doc["build"],edited)
        files["time.log"]+=b"different\n"
        with self.assertRaisesRegex(ValueError,"console"):
            a.generate(doc["build"],files)

    def test_local_recipe(self):
        runner=(a.HERE/"compare.py").read_bytes()
        for key in ("quad","bridge.o"):
            runner=fresh.replace(runner,c.BINARY[key],"f"*64)
        self.assertIn(c.BINARY["quad.cpp"].encode(),runner)
        self.assertIn(c.BINARY["reducer.inc"].encode(),runner)
        program=(c.gen.BASE/"run.py").read_bytes()
        program=fresh.replace(program,r.PINS["static.sha256"],"e"*64)
        fresh.replace(program,r.UPSTREAM,"d"*64)
        self.assertEqual(fresh.manifest({"abc":"123"}),b"123  abc\n")


if __name__=="__main__":
    unittest.main()
