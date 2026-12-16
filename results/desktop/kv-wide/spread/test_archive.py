"""Synthetic records stay in memory. No server process or model is needed."""
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
import sys
import unittest
from unittest.mock import patch

import archive as a
from archive import b


class Records(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        meta, drivers = b.check()
        cls.meta = dict(meta, binary="0"*64)
        ctx = b.runtime(drivers,meta["sources"])
        cls.api = ctx.__enter__()
        cls.addClassCleanup(ctx.__exit__,None,None,None)
        cls.fixture = {}
        for n, (p, serve) in cls.api.items():
            with patch.dict(sys.modules, {"protocol":p,"serve":serve}):
                cls.fixture[n] = b.module(f"synthetic_{n}",p.HERE/"test_serve.py").fixture

    def sample(self, key, proof=None):
        cfg = a.spec(key)
        n = cfg["workers"]
        doc = self.fixture[n](cfg["phase"],cfg["avx2"],proof,cfg["weights"])
        raw = json.dumps(doc,separators=(",",":")).encode()+b"\n"
        console = StringIO()
        with redirect_stdout(console):
            self.api[n][1].show(doc,raw)
        return {"json":gzip.compress(raw,mtime=0),"log":gzip.compress(console.getvalue().encode(),mtime=0)}

    def test_full_coverage(self):
        items = {}
        for n in range(1,5):
            for layout in ("mapped","repack"):
                name = f"{n}-{layout}"
                items[name+"-check"] = first = self.sample(name+"-check")
                items[name+"-time"] = self.sample(name+"-time",gzip.decompress(first["json"]))
        with self.assertRaises(ValueError):
            a.requirements(items,True,[])
        items["2-mapped-avx2-check"] = self.sample("2-mapped-avx2-check")
        a.requirements(items,True,["kvspread80-3-mapped-time.json","4-repack-check"])
        index, docs = a.verify(self.meta,self.api,items)
        self.assertEqual(len(index),17)
        self.assertEqual(a.summary(docs).count(b"1.0000"),96)
        with self.assertRaises(ValueError):
            a.requirements(items,False,["3-mapped-smoke"])

    def test_proof_and_label(self):
        checked = self.sample("2-mapped-check")
        timed = self.sample("2-mapped-time",gzip.decompress(checked["json"]))
        for wrong in ({"2-mapped-time":timed},
                      {"1-mapped-check":checked},
                      {"2-repack-check":checked},
                      {"2-mapped-avx2-check":checked},
                      {"2-mapped-check":checked,"2-mapped-time":self.sample("2-mapped-smoke")}):
            with self.subTest(files=sorted(wrong)), self.assertRaises(ValueError):
                a.verify(self.meta,self.api,wrong)
        with self.assertRaises(ValueError):
            a.verify(dict(self.meta,binary="1"*64),self.api,{"2-mapped-check":checked})

    def test_counters_and_transcripts(self):
        smoke = self.sample("1-repack-smoke")
        for field in ("json","log"):
            changed = deepcopy(smoke)
            changed[field] = gzip.compress(gzip.decompress(changed[field])+b"\n",mtime=0)
            with self.assertRaises(ValueError):
                a.verify(self.meta,self.api,{"1-repack-smoke":changed})
        for wrong in ("1-mapped-avx2-time","5-mapped-check","2-mapped","01-mapped-time","3-gguf-check"):
            with self.assertRaises(ValueError):
                a.spec(wrong)

    def test_malformed_build(self):
        logs = b.unpack(self.meta,"logs")
        for name in ("kv512.log","test2.log","driver-check.log","binaries.sha256","compile.log"):
            with self.subTest(record=name),self.assertRaises(ValueError):
                b.check_logs(self.meta,{**logs,name:""})


if __name__ == "__main__":
    unittest.main()
