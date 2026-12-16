"""Offline regression checks for the additional file mapping."""
from copy import deepcopy
import gzip
import json
import unittest

from check import HERE, RAW, summaries, validate_memo
import resident as r


class Mapping(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packed={"raw/"+k+".gz":(HERE/"raw"/(k+".gz")).read_bytes() for k in RAW}
        cls.raw=gzip.decompress(cls.packed["raw/resident.json.gz"])
        cls.doc=r.validate(cls.raw)
        cls.memo=json.loads(gzip.decompress(cls.packed["raw/mapping.json.gz"]))

    def test_report(self):
        for k,v in summaries(self.packed).items():
            self.assertEqual(v,(HERE/k).read_bytes())

    def test_bounds(self):
        for field,value in [("before",-1),("after",r.PAGES+1),("before",True),("start",self.memo["end"]),
                            ("end",self.memo["start"]),("bytes",1),("sha256","0"*64),
                            ("driver","0"*64),("report","0"*64)]:
            with self.subTest(field=field),self.assertRaises(ValueError):
                validate_memo(r.encode(self.memo | {field:value}),self.raw,self.doc)

    def test_clock_and_cache(self):
        for field in ("ns","resident"):
            doc=deepcopy(self.doc)
            doc["observations"][6]["after"][field]=-1
            with self.assertRaises(ValueError):
                r.validate(r.encode(doc))

    def test_transcript(self):
        with self.assertRaises(ValueError):
            summaries(self.packed|{"raw/resident.log.gz":gzip.compress(b"")})


if __name__=="__main__":
    unittest.main()
