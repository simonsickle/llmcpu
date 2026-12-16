"""Exercise receipt validation in memory without writing any capture or model file."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import unittest

import collector as c
from test_hint import example

h = c.h
CHECK = "3-mapped-check"
TIME = "3-mapped-time"


def pack(p, serve, control, doc):
    raw = (json.dumps(doc,separators=(",",":"))+"\n").encode()
    log = c.transcript(p,serve,doc,control,raw)
    return {ext:gzip.compress(data,mtime=0) for ext,data in (("json",raw),("log",log))}


class Collect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with h.driver(3,"mapped",False) as (p,serve,old,label):
            check = example(p,old)
            first = pack(p,serve,label,check)
            timed = example(p,old,proof=gzip.decompress(first["json"]))
            cls.records = {TIME:pack(p,serve,label,timed),CHECK:first}
            cls.sources = p.PINS.copy()

    def test_labels_and_proof(self):
        index,docs = c.verify(self.records)
        self.assertEqual(index[TIME]["args"]["proof"],CHECK)
        self.assertEqual(index[CHECK]["control"],"server/check-mapped")
        self.assertEqual(index[CHECK]["json"]["sha256"],docs[TIME]["proof_sha256"])
        self.assertIn(b"8/8",c.summary(index,docs))
        index,docs = c.verify({CHECK:self.records[CHECK]})
        self.assertIn(b"No timing result",c.summary(index,docs))
        for invalid in ("3-mapped-avx2-time","5-mapped-check","2-mapped-time2","2-packed-check","../3-mapped-check"):
            with self.assertRaises(ValueError):
                c.spec(invalid)
        with self.assertRaises(ValueError):
            c.verify({TIME:self.records[TIME]})

    def test_corruption(self):
        for edit in (
            lambda d:d[CHECK].pop("log"),
            lambda d:d[CHECK].update(log=d[TIME]["log"]),
            lambda d:d[TIME].update(json=d[CHECK]["json"]),
            lambda d:d.update({"3-repack-check":d.pop(CHECK)}),
            lambda d:d.update({"2-mapped-check":d.pop(CHECK)}),
            lambda d:d.update({"3-mapped-avx2-check":d.pop(CHECK)}),
        ):
            records = deepcopy(self.records)
            edit(records)
            with self.assertRaises(ValueError):
                c.verify(records)

    def test_new_build_only_parity_fails(self):
        with h.driver(3,"mapped",False) as (p,serve,old,label):
            doc = example(p,old)
            for row in doc["rows"]:
                row["text"] += "!"
            p.verify(doc)
            changed = pack(p,serve,label,doc)
        with self.assertRaises(ValueError):
            c.verify({CHECK:changed})

    def test_immutable_append(self):
        original = self.records[CHECK]
        class Memory:
            name = c.PREFIX+CHECK+".json"
            stem = Path(name).stem
            extra = b""
            def with_suffix(self,suffix):
                self.ext = suffix[1:]
                return self
            def read_bytes(self):
                return gzip.decompress(original[self.ext])+self.extra

        source = Memory()
        records = c.append({},[source])
        self.assertEqual(c.append(records,[source]),records)
        source.extra = b" "
        with self.assertRaises(ValueError):
            c.append(records,[source])

    def test_native_receipt(self):
        before = json.loads((h.WIDE/"spread/build.json").read_bytes())["sources"]
        after = {k:self.sources[k] for k in ("src/desktop/kv512.inc","src/desktop/grouped_attention.inc",
                                             "tests/paired_attention.inc","tests/prefetch_attention.inc")}
        base = dict(tree=h.TREE,binary=h.SERVER,before=before,after=after,sources=self.sources)
        c.link(base,self.sources,after)
        for edit in (
            lambda m:m.update(tree="0"*64),
            lambda m:m.update(binary="0"*64),
            lambda m:m["before"].update({"src/desktop/kv512.inc":"0"*64}),
            lambda m:m["after"].update({"tests/prefetch_attention.inc":"0"*64}),
            lambda m:m["sources"].pop("tests/slot_replay.py"),
            lambda m:m["sources"].update({"src/desktop/slots.cmake":"0"*64}),
        ):
            changed = deepcopy(base)
            edit(changed)
            with self.assertRaises(ValueError):
                c.link(changed,self.sources,after)


if __name__=="__main__":
    unittest.main()
