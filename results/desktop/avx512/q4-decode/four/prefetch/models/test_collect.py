"""Model-free checks of the kernel receipt, score provenance and paired clocks."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_ahead as examples


def metadata(pins):
    folder = pins.parent
    if (folder/"base.txt").is_file():
        return {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()}
    meta = {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values() if k not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


def runs(tag):
    check,avx2 = (examples.fixture(tag,k) for k in ("check","avx2"))
    time = examples.fixture(tag,"time",check,avx2)
    def pair(phase,raw):
        key = tag+"-"+phase
        return {c.name(key,"json"):raw,c.name(key,"log"):c.ahead.console(json.loads(raw))}
    return pair("check",check),pair("avx2",avx2),pair("time",time)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS)
        cls.pins = examples.PINS = PINS.read_bytes()
        cls.normal,cls.restricted,cls.timed = runs("q2")

    def test_sources(self):
        c.manifest(self.meta,None)
        for k,bad in (("base.txt",b"a"*64+b"\n"),("native.log",b""),("parent.sha256",b""),("source.sha256",b""),
                      ("before.sha256",b""),("after.sha256",b""),("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{k:bad},None)

    def test_build(self):
        original = json.loads(self.meta["build.json"])
        def reject(info):
            with self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(info)},None)
        for k,bad in (("options",{}),("units",{}),("generated",{}),("loops",{}),("server","e"*64),
                      ("source","a"*64),("patch","0"*64),("checker",c.build.old["checker"])):
            reject(original|{k:bad})
        for path in ("src/desktop/dispatch.cpp",c.build.ASSEMBLY,"tests/kquants.cpp"):
            info = deepcopy(original)
            info["units"][path]["object"] = c.build.old["units"][path]["object"]
            reject(info)
        for arm in c.ARMS:
            for key in ("code","constants","hints","bytes"):
                info = deepcopy(original)
                info["loops"][arm][key] = None
                reject(info)

    def test_prerequisites(self):
        a,b,timing = self.normal,self.restricted,self.timed
        x,y,clock = runs("q3")
        for bad in (a,b,a|y,b|x,x|y):
            with self.assertRaises(ValueError):
                c.replay(bad|timing,self.pins)
        for bad in ({"unknown.log":b""},{c.name("q2-check","log"):b""},x|{c.name("q2-check","json"):b""}):
            with self.assertRaises(ValueError):
                c.replay(a|bad,self.pins)
        records = c.replay(a|b|timing|x|y|clock,self.pins)
        self.assertEqual(records.keys(),c.CASES.keys())
        text = c.report(records)
        self.assertEqual(text.count(b"| t0_2 | t1_6 |"),10)
        self.assertEqual(text.count(b"| 3/3 | 1/3 | 1/3 |"),2)
        self.assertEqual(text.count(b"| 0/3 | 0/3 | 0/3 |"),2)

    def test_order(self):
        self.assertEqual(len(set(c.ORDER)),6)
        for subset in c.ORDER[::2],c.ORDER[1::2]:
            for column in zip(*subset,strict=True):
                self.assertEqual(set(column),set(c.ARMS))
        data = [dict(t0_2=2,t1_6=1 if s.index("t0_2")<s.index("t1_6") else 4) for s in c.ORDER]
        p = c.paired(data,"t0_2","t1_6")
        self.assertEqual((p["paired"],p["wins"],p["x4_first"],p["variant_first"],p["overall"]),(1.25,3,2,.5,.8))

    def test_samples(self):
        original = self.timed[c.name("q2-time","json")]
        for arm in c.ARMS[1:]:
            for k in ("paired","overall","x4_first","variant_first","wins","ratios","x4","variant","extra"):
                doc = json.loads(original)
                doc["summary"]["total"]["body"][arm][k] = -1
                with self.subTest(stat=k,arm=arm),self.assertRaises(ValueError):
                    c.verify_times(doc)
        for field,bad in (("pair",2),("arm","t1_6"),("rows",[])):
            doc = json.loads(original)
            doc["launches"][0][field] = bad
            with self.assertRaises(ValueError):
                c.verify_times(doc)

    def test_gaps(self):
        doc = json.loads(self.timed[c.name("q2-time","json")])
        launch = doc["launches"][0]
        for i,row in enumerate(launch["rows"][1:],1):
            # Both waits outside the reply exceed every token gap.
            row["clock"] = [0,*[100+j*i for j in range(len(row["tokens"]))],500]
        spans = c.elapsed(launch)
        self.assertEqual([spans[k]["gap"] for k in ("cache","brief","total")],[1,2,2])
        launch["rows"][1]["clock"][2] = 0
        with self.assertRaises(ValueError):
            c.elapsed(launch)

    def test_readback(self):
        with TemporaryDirectory() as work,redirect_stdout(StringIO()):
            root = Path(work)
            folder = root/"archive"
            folder.mkdir()
            opts = []
            for key,k in c.archive.INPUTS.items():
                path = root/key
                path.write_bytes(self.meta[k] if key!="patch" else gzip.decompress(self.meta[k]))
                opts += ["--"+key,str(path)]
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            for filename,body in self.normal.items():
                (root/filename).write_bytes(body)
            opts += ["--add",str(root/c.name("q2-check","json")),"--compare",str(root),"--require","q2-check"]
            c.main(opts,folder)
            c.main([],folder)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)
            (root/c.name("q2-check","rejected.json")).write_bytes(b"rejected")
            with self.assertRaises(ValueError):
                c.main(opts,folder)
            (folder/"summary.md").write_bytes(b"changed\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    a,rest = cli.parse_known_args()
    PINS = a.pins
    unittest.main(argv=[sys.argv[0],*rest])
