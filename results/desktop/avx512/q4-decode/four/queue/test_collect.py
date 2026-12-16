"""Exercise archived model traces with synthetic dispatch evidence and clocks."""
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import collect as c
from collect import build, four, schedule
import test_schedule as fixtures


def metadata():
    parent = schedule.PARENT
    after = {k:"c"*64 for k in c.EDITED}
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in sorted(after)).encode()
    source = schedule.ledger(parent|after)
    server = "d"*64
    launch = parent|after|{schedule.BINARY:server,schedule.DRIVER:c.digest(Path(schedule.__file__).read_bytes())}
    units = {k:dict(command=f"cc -O3 -DNDEBUG -o out -c $ROOT/{k}", object=str(i)*64, includes=v)
             for i,(k,v) in enumerate(four.build.UNITS.items())}
    info = dict(options=four.build.OPTIONS,server=server,source=c.digest(source),patch=c.digest(delta),
                tools=dict.fromkeys(("cc","c++","cmake","ninja"),"version"),database="a"*64,
                generated=dict.fromkeys(four.build.GENERATED,"b"*64),units=units,checker="c"*64)
    return {"source.sha256":source,"parent.sha256":schedule.ledger(parent),
            "before.sha256":schedule.ledger({k:parent[k] for k in c.EDITED}),"after.sha256":schedule.ledger(after),
            "launch.sha256":schedule.ledger(launch),"base.txt":(c.BASE+"\n").encode(),"native.log":c.native.expected(),
            "release.patch.gz":gzip.compress(delta,mtime=0),"build.json":build.encode(info)}


def runs(tag):
    normal,restricted = (fixtures.fixture(tag,k) for k in ("check","avx2"))
    timed = fixtures.fixture(tag,"time",normal,restricted)
    def pair(phase,body):
        key = tag+"-"+phase
        return {c.name(key,"json"):body,c.name(key,"log"):schedule.console(json.loads(body))}
    return pair("check",normal),pair("avx2",restricted),pair("time",timed)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = fixtures.PINS = metadata()["launch.sha256"]
        cls.normal,cls.restricted,cls.timed = runs("q2")

    def test_sources(self):
        meta = metadata()
        c.manifest(meta,None)
        for k,bad in (("base.txt",b"a"*64+b"\n"),("native.log",meta["native.log"][:-1]),
                      ("parent.sha256",b""),("source.sha256",b""),("before.sha256",b""),("after.sha256",b""),
                      ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(meta|{k:bad},None)

    def test_build(self):
        meta = metadata()
        original = meta["build.json"]
        for k,bad in (("options",{}),("units",{}),("generated",{}),("checker","d"*64),
                      ("server","e"*64),("source","a"*64),("patch","0"*64),("checker",build.old["checker"])):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(meta|{"build.json":build.encode(json.loads(original)|{k:bad})},None)
        for path in ("src/desktop/dispatch.cpp","src/desktop/matrix.cpp","tests/kquants.cpp"):
            for field,bad in (("includes",[]),("object",build.old["units"][path]["object"])):
                with self.subTest(path=path,field=field),self.assertRaises(ValueError):
                    info = json.loads(original)
                    info["units"][path][field] = bad
                    c.manifest(meta|{"build.json":build.encode(info)},None)

    def test_prerequisites(self):
        auto,avx2,timing = self.normal,self.restricted,self.timed
        q3,other,clock = runs("q3")
        for bad in (auto,avx2,auto|other,avx2|q3,q3|other):
            with self.assertRaises(ValueError):
                c.replay(bad|timing,self.pins)
        for bad in ({"unknown.log":b""},{c.name("q2-check","log"):b""},q3|{c.name("q2-check","json"):b""}):
            with self.assertRaises(ValueError):
                c.replay(auto|bad,self.pins)
        records = c.replay(auto|avx2|timing|q3|other|clock,self.pins)
        self.assertEqual(records.keys(),c.CASES.keys())
        text = c.report(records).decode()
        self.assertEqual(text.count("| 1.2500× | 3/6 | 2.0000× | 0.5000× | 0.8000× |"),28)
        self.assertEqual(text.count("| 1/1 | 0/1 |"),2)
        self.assertEqual(text.count("| 0/0 | 0/0 |"),2)

    def test_statistics(self):
        original = self.timed[c.name("q2-time","json")]
        for k,v in (("paired",.8),("overall",1.25),("fixed_first",.5),("queue_first",2),("wins",6),
                    ("ratios",[2]*6),("fixed",0),("queue",0),("other",0)):
            doc = json.loads(original)
            doc["summary"]["total"]["body"][k] = v
            with self.subTest(stat=k),self.assertRaises(ValueError):
                c.verify_times(doc)
        for k,v in (("pair",2),("arm","queue"),("rows",[])):
            doc = json.loads(original)
            doc["launches"][0][k] = v
            with self.subTest(launch=k),self.assertRaises(ValueError):
                c.verify_times(doc)

    def test_gaps(self):
        doc = json.loads(self.timed[c.name("q2-time","json")])
        for launch in doc["launches"]:
            # Six gaps above the other 104. The largest gap is unique.
            clock = launch["rows"][1]["clock"]
            step = clock[2]-clock[1]
            for j in range(2,14,2):
                clock[j] += step*(.75 if j==12 else .5)
        gaps = c.verify_times(doc)
        self.assertEqual(gaps["p95"]["fixed"],3)
        self.assertEqual(gaps["max"]["fixed"],3.5)
        self.assertEqual(gaps["max"]["ratios"],[2,.5,.5,2,2,.5])
        clock[2] = clock[1]-1
        with self.assertRaises(ValueError):
            c.verify_times(doc)

    def test_readback(self):
        with TemporaryDirectory() as work,redirect_stdout(StringIO()):
            root = Path(work)
            folder = root/"archive"
            folder.mkdir()
            meta = metadata()
            opts = []
            for key,k in c.archive.INPUTS.items():
                p = root/key
                p.write_bytes(meta[k] if key!="patch" else gzip.decompress(meta[k]))
                opts += ["--"+key,str(p)]
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            key = "q2-check"
            for filename,body in self.normal.items():
                (root/filename).write_bytes(body)
            opts += ["--add",str(root/c.name(key,"json")),"--compare",str(root),"--require",key]
            c.main(opts,folder)
            c.main([],folder)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)
            rejected = root/c.name(key,"rejected.json")
            rejected.write_bytes(b"rejected")
            with self.assertRaises(ValueError):
                c.main(opts,folder)
            path = folder/"summary.md"
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    unittest.main()
