"""Offline tests. Run after the native checks have been archived."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
import summarize


def line(row):
    return json.dumps(row,separators=(",",":"))+"\n"


def receipts(data):
    names=[*c.COMMON,*sorted(k for k in data if k.endswith(".jsonl"))]
    data["SHA256SUMS"]=c.ledger({k:c.digest(data[k].encode()) for k in names})


def fixture(mode,native):
    data={k:native[k] for k in c.COMMON}
    console=""
    for case,name in zip(c.plans(mode),c.samples(mode),strict=True):
        k,m,n,b,r,v,s,seed=case
        scores=b*m*n
        plan=dict(kind="plan",cpu=1,width=k,rows=m,inputs=n,banks=b,pairs=r,visits=v,input_step=s,
                  seed=seed,weight_bytes=m*b*17*k//32,input_span=b*8*s*34*k//32,
                  original_panel=k//64*(128*n+64),compact_panel=k//64*(64*n+64),reference_scores=scores)
        raw=line(plan)
        for i in range(r):
            raw+=line(dict(kind="pair",id=i+1,first="compact" if (i^seed)&1 else "original",
                           original_ns=2000*v,compact_ns=1000*v))
        end=line(dict(kind="pass",checked_scores=2*scores*(r+1)))
        data[name]=raw+end
        console+=end
    receipts(data)
    with TemporaryDirectory() as temp:
        c.supply(Path(temp),data,data)
        text=StringIO()
        with patch.object(sys,"argv",["summarize.py",temp]),redirect_stdout(text):
            summarize.main()
    data["console.txt"]=console+text.getvalue()
    return data


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native=c.unpack((c.HERE/c.FIRST).read_bytes())
        cls.raw=fixture("quick",cls.native)

    def test_recorded(self):
        blobs=c.load()
        self.assertEqual(c.unpack(blobs[c.FIRST]),self.native)
        self.assertEqual(c.check_native(self.native)["objects"]["probe"],c.EXE)

    def test_wrong_library_or_transcript(self):
        for k in ("static.sha256","binary.sha256","build.log","probe.sha256",
                  "guards/stock.log","guards/normal.log","original.inc"):
            data=self.native.copy()
            data[k]+="\n"
            with self.subTest(name=k), self.assertRaises(ValueError):
                c.check_native(data)

    def test_every_sweep(self):
        for mode,cases,pairs in (("quick",8,96),("stream",4,48),("confirm",8,192)):
            raw=fixture(mode,self.native)
            info,table=c.check_sweep(mode,raw,self.native)
            self.assertEqual(info["cases"],cases)
            self.assertEqual(info["pairs"],pairs)
            self.assertEqual(table.count("| 2.0000 | 0.0000 |"),cases)
            self.assertEqual(c.unpack(c.compressed(raw)),raw)

    def test_wide_format_and_counts(self):
        k=c.samples("quick")[0]
        for index,field,value in ((0,"cpu",2),(0,"width",2048),(0,"original_panel",1),
                                  (0,"compact_panel",1),(0,"reference_scores",0),(1,"id",True),
                                  (1,"first","compact"),(1,"original_ns",0),(1,"compact_ns",-1),
                                  (-1,"checked_scores",1)):
            data=self.raw.copy()
            rows=[json.loads(row) for row in data[k].splitlines()]
            rows[index][field]=value
            data[k]="".join(line(row) for row in rows)
            receipts(data)
            with self.subTest(field=field), self.assertRaises(ValueError):
                c.check_sweep("quick",data,self.native)

    def test_different_binary_and_console(self):
        for key in (*c.COMMON,"console.txt","SHA256SUMS"):
            data=self.raw.copy()
            data[key]+="changed\n"
            if key!="SHA256SUMS":
                receipts(data)
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.check_sweep("quick",data,self.native)

    def test_missing_and_extra_runs(self):
        data=self.raw.copy()
        first=c.samples("quick")[0]
        del data[first]
        receipts(data)
        with self.assertRaises(ValueError):
            c.check_sweep("quick",data,self.native)
        with self.assertRaises(ValueError):
            c.check_sweep("quick",self.raw|{"extra.jsonl":self.raw[first]},self.native)
        with self.assertRaises(ValueError):
            c.check_sweep("stream",self.raw,self.native)


if __name__=="__main__":
    unittest.main()
