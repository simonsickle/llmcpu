"""Offline checks for the launcher change, report selection and timing table."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c


def files(old):
    old_sources = c.chat.table(c.chat.SOURCE.read_bytes())
    parent = {k:h for k,h in old_sources.items() if not k.startswith(("driver/","build/"))}
    parent.update(c.chat.CSV_FILES)
    parent.update({"src/desktop/"+k:"b"*64 for k in ("gap_plan.hpp","gap_rows.cmake","gap_matrix.inc")})
    after = dict.fromkeys(c.FILES,"c"*64)
    server = {c.BINARY:"d"*64}
    old.write_bytes(c.ledger(parent|server|{"driver/gaps.py":"e"*64}))
    pins = c.ledger(parent|after|server|{c.chat.DRIVER:c.digest(Path(c.chat.__file__).read_bytes())})
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in c.FILES).encode()
    return {"source.sha256":c.ledger(parent|after),"parent.sha256":c.ledger(parent),"base.txt":b"1"*64+b"\n",
            "before.sha256":c.ledger({k:parent[k] for k in c.FILES}),"after.sha256":c.ledger(after),
            "launch.sha256":pins,"release.patch.gz":gzip.compress(delta,mtime=0)}


def pair(key):
    n,phase = c.CASES[key]
    launches = []
    if phase=="time":
        metric = dict(plain=4,auto=5,paired=1.25,combined=.8,ratios=[2,.5,.5,2],wins=2,plain_first=2,auto_first=.5)
        summary = {k:dict(first_ms=metric,whole_ms=metric|dict(plain=8,auto=10)) for k in ("short","article")}
        for case in summary:
            for i,arm in enumerate(("plain","auto","auto","plain","auto","plain","plain","auto")):
                start = (len(launches)+1)*100_000_000
                duration = (4 if arm=="plain" else 2 if i in (1,7) else 8)*1_000_000
                launches.append(dict(case=case,pair=i//2+1,arm=arm,
                                     clock_ns=[start,start+duration,start+2*duration]))
    else:
        turn = dict(prompt=25,cached=8,predicted=1,fp32=151936)
        summary = {k:dict(turns=[turn]*count,fp32=count*151936)
                   for k,count in (("short",1),("article",1),("follow",2))}
    doc = dict(config=dict(threads=n),phase=phase,summary=summary,launches=launches)
    return {c.name(key,"json"):json.dumps(doc).encode(),c.name(key,"log"):key.encode()}


class Archive(unittest.TestCase):
    def setUp(self):
        self.w = Path(self.enterContext(TemporaryDirectory()))
        old = self.w/"prior.sha256"
        self.meta = files(old)
        self.enterContext(patch.object(c,"PRIOR",old))
        self.validate = self.enterContext(patch.object(c.chat,"validate",side_effect=lambda b,*args:json.loads(b)))
        self.enterContext(patch.object(c.chat,"console",
                          side_effect=lambda d:f"{d['config']['threads']}-{d['phase']}".encode()))

    def test_build(self):
        c.manifest(self.meta,None)
        for k,v in (("parent.sha256",b""),("source.sha256",b""),("before.sha256",b""),("after.sha256",b""),
                    ("base.txt",b"main\n"),("release.patch.gz",gzip.compress(b"diff --git a/y b/y\n"))):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{k:v},None)
        for path in (c.BINARY,"Makefile",*c.FILES,*c.chat.CSV_FILES):
            changed = c.table(self.meta["launch.sha256"])|{path:"0"*64}
            with self.subTest(path=path),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":c.ledger(changed)},None)

    def test_records(self):
        good = pair("3-check")
        self.assertEqual(list(c.replay(good,b"pins")),["3-check"])
        for bad in ({},good|{"extra":b""},good|{c.name("3-check","log"):b""},
                    {c.name("3-check","json"):b""},dict(zip(good,pair("4-check").values())),
                    dict(zip(good,pair("3-avx2").values()))):
            with self.assertRaises(ValueError):
                c.replay(bad,b"pins")

    def test_dependencies(self):
        a,b,t = (pair("4-"+mode) for mode in ("check","avx2","time"))
        for bad in (a,b,a|pair("3-avx2"),b|pair("3-check")):
            with self.assertRaises(ValueError):
                c.replay(bad|t,b"pins")
        c.replay(a|b|t,b"pins")
        self.validate.assert_called_with(t["chat133-4-time.json"],b"pins",
                                         a["chat133-4-check.json"],b["chat133-4-avx2.json"])

    def test_summary(self):
        records = c.replay(pair("3-check")|pair("3-avx2")|pair("3-time"),b"pins")
        text = c.report(records).decode()
        self.assertIn("| follow | 50 | 16 | 2 | 303,872 |",text)
        self.assertIn("| 1.2500× | 2/4 | 2.0000× | 0.5000× | 0.8000× |",text)
        doc = json.loads(pair("3-time")["chat133-3-time.json"])
        metric = doc["summary"]["article"]["first_ms"]
        for field in ("paired","wins","plain_first","auto_first","combined","plain","auto"):
            with self.subTest(field=field),patch.dict(metric,{field:0}),self.assertRaises(ValueError):
                c.verify_times(doc)
        doc["launches"][0]["clock_ns"][1] += 1
        with self.assertRaises(ValueError):
            c.verify_times(doc)
        records["3-avx2"]["summary"]["short"]["fp32"] += 1
        with self.assertRaises(ValueError):
            c.report(records)

    def test_incremental(self):
        out = self.w/"archive"
        out.mkdir()
        for k in c.archive.TOOLS:
            (out/k).write_text(k)
        opts = []
        for flag,k in c.archive.INPUTS.items():
            data = self.meta[k]
            (self.w/k).write_bytes(gzip.decompress(data) if flag=="patch" else data)
            opts.extend(["--"+flag,str(self.w/k)])
        reports = []
        for key in c.CASES:
            reports.append(str(self.w/c.name(key,"json")))
            for f,data in pair(key).items():
                (self.w/f).write_bytes(data)
        first,rest = reports[0],reports[1:]
        with self.assertRaises(ValueError):
            c.main([*opts,"--add",first,"--complete"],out)
        self.assertFalse((out/"raw").exists())
        c.main([*opts,"--add",first],out)
        failed = Path(rest[0]).with_suffix(".rejected.json")
        failed.write_text("{}")
        with self.assertRaises(ValueError):
            c.main(["--add",rest[0]],out)
        failed.unlink()
        c.main(["--add",*rest,"--complete","--compare",str(self.w)],out)
        c.main(["--complete"],out)
        Path(first).with_suffix(".log").write_text("changed")
        with self.assertRaises(ValueError):
            c.main(["--compare",str(self.w)],out)
        (out/"summary.md").write_text("changed")
        with self.assertRaises(ValueError):
            c.main([],out)


if __name__=="__main__":
    unittest.main()
