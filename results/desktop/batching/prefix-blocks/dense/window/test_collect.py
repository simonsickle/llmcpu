"""Offline integrity checks for the dense Qwen prompt grouping study."""
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
from test_window import fixture


def files():
    original = c.table((c.ROOT/c.PRIOR).read_bytes())
    server = original.pop(c.BINARY)
    original.pop("driver/gaps.py")
    before = {k:original[k] for k in c.FILES}
    after = dict.fromkeys(c.FILES,"c"*64)
    pins = c.ledger(original|after|{c.BINARY:server,c.window.DRIVER:c.digest(Path(c.window.__file__).read_bytes())})
    delta = "".join(f"diff --git a/{k} b/{k}\n" for k in c.FILES).encode()
    return {"source.sha256":c.ledger(original|after),"parent.sha256":c.ledger(original),
            "base.txt":(c.BASE+"\n").encode(),"before.sha256":c.ledger(before),"after.sha256":c.ledger(after),
            "launch.sha256":pins,"release.patch.gz":gzip.compress(delta,mtime=0)}


def captures(pins):
    records = {}
    for model in ("q2","q3"):
        refs = []
        for phase in ("check","avx2","time"):
            key = model+"-"+phase
            doc = fixture(model,pins,phase,*(refs if phase=="time" else ()))
            raw = c.window.encode(doc)
            refs.append(raw)
            records[key] = {c.name(key,"json"):raw,c.name(key,"log"):c.window.console(doc)}
    return records


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = files()
        cls.pins = cls.meta["launch.sha256"]
        cls.data = captures(cls.pins)

    def test_build(self):
        c.manifest(self.meta,None)
        for k,v in (("parent.sha256",b""),("source.sha256",b""),("before.sha256",b""),("after.sha256",b""),
                    ("base.txt",b"1"*64+b"\n"),("release.patch.gz",gzip.compress(b"diff --git a/y b/y\n"))):
            with self.subTest(k=k),self.assertRaises((ValueError,KeyError)):
                c.manifest(self.meta|{k:v},None)
        for path in (c.BINARY,"Makefile",*c.FILES,"scripts/table_prompts.py","tests/test_table_prompts.py"):
            changed = c.table(self.pins)|{path:"0"*64}
            with self.subTest(path=path),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":c.ledger(changed)},None)

    def test_server_source(self):
        # Changing a native file consistently across all three ledgers
        # must still fail when the public server came from another tree.
        for file in ("src/desktop/dispatch.cpp","src/desktop/gap_plan.hpp","Makefile"):
            changed = {k:c.ledger(c.table(self.meta[k])|{file:"0"*64})
                       for k in ("launch.sha256","parent.sha256","source.sha256")}
            with self.subTest(file=file),self.assertRaises(ValueError):
                c.manifest(self.meta|changed,None)

    def test_records(self):
        good = self.data["q2-check"]
        self.assertEqual(list(c.replay(good,self.pins)),["q2-check"])
        for bad in ({},good|{"extra":b""},good|{c.name("q2-check","log"):b""},
                    {c.name("q2-check","json"):b""},dict(zip(good,self.data["q3-check"].values())),
                    dict(zip(good,self.data["q2-avx2"].values()))):
            with self.assertRaises(ValueError):
                c.replay(bad,self.pins)

    def test_dependencies(self):
        a,b,t = (self.data["q3-"+phase] for phase in ("check","avx2","time"))
        for bad in (a,b,a|self.data["q2-avx2"],b|self.data["q2-check"]):
            with self.assertRaises(ValueError):
                c.replay(bad|t,self.pins)
        c.replay(a|b|t,self.pins)

    def test_block_boundaries(self):
        for n in (0,1,255,256,257,511,512,513,1024,1025):
            a = [1]*n
            self.assertEqual(c.credit(a,a),256*max(0,(n-1)//256))
        self.assertEqual(c.credit([1]*512+[2],[1]*512+[3]),512)
        a,b = [1]*257,[2]*257
        self.assertEqual(c.ceiling([a,b]*4,True),1536)
        self.assertEqual(c.ceiling([a,b,a,a],True),256)
        self.assertEqual(c.ceiling([a,b,a,a],False),512)

    def test_credits_and_scores(self):
        data = self.data["q2-check"]
        doc = c.window.validate(data[c.name("q2-check","json")],self.pins)
        self.assertEqual(set(c.verify_checks(doc)),set(c.SIZES))
        for case in c.SIZES:
            run = next(x for x in doc["launches"] if x["case"]==case and x["arm"]=="window")
            row = run["rows"][1]
            s = doc["summary"][case]
            with patch.dict(row,{"cached":row["cached"]+256}),self.assertRaises(ValueError):
                c.verify_checks(doc)
            with patch.dict(row,{"ids":row["ids"][:-1]}),self.assertRaises(ValueError):
                c.verify_checks(doc)
            trace = [line+"1" if line.startswith("llmcpu delivered ") else line for line in row["trace"]]
            with patch.dict(row,{"trace":trace}),self.assertRaises(ValueError):
                c.verify_checks(doc)
            with patch.dict(s,{"fp32":s["fp32"]+1}),self.assertRaises(ValueError):
                c.verify_checks(doc)

    def test_summary(self):
        a,b,t = (self.data["q2-"+phase] for phase in ("check","avx2","time"))
        records = c.replay(a|b|t,self.pins)
        text = c.report(records).decode()
        self.assertIn("| Second answer |",text)
        self.assertIn("| Last answer |",text)
        self.assertIn("| First answer | 0.100 | 0.080 | 1.255× | 4/4 | 1.296× | 1.255× | 1.250× |",text)
        self.assertEqual(records["q2-check"]["maximum"],{"eight":3840,"tail":1536})
        self.assertEqual(len(records["q2-time"]["intervals"]),8)
        for args in records["q2-check"]["commands"].values():
            self.assertEqual(args["window"],args["plain"]+["--prefix-window","8"])
        doc = c.window.validate(t[c.name("q2-time","json")],self.pins,
                                a[c.name("q2-check","json")],b[c.name("q2-avx2","json")])
        metric = doc["summary"]["second_ms"]
        for field in ("paired","wins","plain_first","window_first","combined","plain","window","ratios"):
            with self.subTest(field=field),patch.dict(metric,{field:None}),self.assertRaises(ValueError):
                c.verify_times(doc)
        rows = doc["launches"]
        with patch.dict(rows[0],{"arm":"window"}),self.assertRaises(ValueError):
            c.verify_times(doc)
        rows[0]["clock_ns"][2] += 1
        with self.assertRaises(ValueError):
            c.verify_times(doc)
        records["q2-avx2"]["summary"]["eight"]["fp32"] += 1
        with self.assertRaises(ValueError):
            c.report(records)

    def test_incremental(self):
        self.w = Path(self.enterContext(TemporaryDirectory()))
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
            for f,data in self.data[key].items():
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
