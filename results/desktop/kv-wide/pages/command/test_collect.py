"""Offline mutation and append-only tests for the short Qwen chat records."""
from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
from test_quick import generate


def metadata(folder):
    if (folder/"base.txt").is_file():
        return {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()}
    meta = {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()
            if k not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS.parent)
        cls.pins = PINS.read_bytes()
        cls.raw = {}
        for tag in c.TAGS:
            deps = []
            for phase in ("check","avx2","time"):
                key = tag+"-"+phase
                raw = generate(tag,phase,cls.pins,*(deps if phase=="time" else ()))
                cls.raw[key] = {c.name(key,"json"):raw,c.name(key,"log"):c.q.console(json.loads(raw))}
                deps.append(raw)

    def test_manifest(self):
        c.manifest(self.meta,None)
        for key,bad in (("base.txt",b"0"*64+b"\n"),("parent.sha256",b""),("source.sha256",b""),
                        ("before.sha256",b""),("after.sha256",b""),
                        ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(key=key),self.assertRaises((ValueError,KeyError)):
                c.manifest(self.meta|{key:bad},None)
        for file in (c.q.BINARY,c.q.DRIVER,"src/desktop/kv_pages.hpp",*c.FILES):
            other = c.ledger(c.table(self.pins)|{file:"f"*64})
            with self.subTest(file=file),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":other},None)

    def test_records(self):
        good = self.raw["small-check"]
        self.assertEqual(list(c.replay(good,self.pins)),["small-check"])
        for bad in ({},good|{"extra":b""},good|{c.name("small-check","log"):b""},
                    dict(zip(good,self.raw["four-check"].values(),strict=True)),
                    dict(zip(good,self.raw["small-avx2"].values(),strict=True))):
            with self.assertRaises(ValueError):
                c.replay(bad,self.pins)

    def test_timing_requires_both_controls(self):
        a,b,t = (self.raw["q2-"+k] for k in ("check","avx2","time"))
        for bad in (a,b,a|self.raw["q3-avx2"],b|self.raw["q3-check"]):
            with self.assertRaises(ValueError):
                c.replay(bad|t,self.pins)

    def test_recount(self):
        data = self.raw["four-check"]
        doc = json.loads(data[c.name("four-check","json")])
        rows,s = doc["launches"],doc["summary"]
        c.checks(rows,s,448)
        for row,key,value in ((rows[0],"vmhwm_kib",[0]),(rows[1],"evidence",[]),
                              (s["short8192"],"mapped_bytes",1),(s["cache"],"fp32",1)):
            with self.subTest(key=key),patch.dict(row,{key:value}),self.assertRaises(ValueError):
                c.checks(rows,s,448)
        doc = json.loads(self.raw["q3-time"][c.name("q3-time","json")])
        rows,s = doc["launches"],doc["summary"]
        c.timings(rows,s)
        for metric in ("first_ms","whole_ms","minflt","cpu_ms","setup_ms"):
            for key in ("plain","pages","ratios","paired","wins","combined","plain_first","pages_first"):
                with self.subTest(m=metric,k=key),patch.dict(s["short4096"][metric],{key:-1}),self.assertRaises(ValueError):
                    c.timings(rows,s)
        with patch.dict(rows[0],{"pair":3}),self.assertRaises(ValueError):
            c.timings(rows,s)

    def test_append_only(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        for capture in self.raw.values():
            for key,data in capture.items():
                (root/key).write_bytes(data)
        out = root/"archive"
        out.mkdir()
        for k in c.archive.TOOLS:
            (out/k).write_text(k)
        args = []
        for flag,k in c.archive.INPUTS.items():
            value = self.meta[k]
            (root/k).write_bytes(gzip.decompress(value) if flag=="patch" else value)
            args.extend(["--"+flag,str(root/k)])
        def add(keys):
            return ["--add",*[str(root/c.name(k,"json")) for k in keys]]
        c.archive.main(args+add(["small-check"]),out)
        with self.assertRaises(ValueError):
            c.archive.main(["--complete"],out)
        c.archive.main(add(self.raw)+["--complete","--compare",str(root)],out)
        c.archive.main(["--complete"],out)
        text = (out/"summary.md").read_text()
        for label in ("qwen3-0.6b on 4 workers","qwen3-4b on 3 workers","Minor faults","A peak MiB","First byte ms"):
            self.assertIn(label,text)
        path = root/c.name("small-check","log")
        path.write_bytes(b"other")
        with self.assertRaises(ValueError):
            c.archive.main(add(["small-check"]),out)
        with self.assertRaises(ValueError):
            c.archive.main(["--compare",str(root)],out)
        (out/"summary.md").write_text(text+"\n")
        with self.assertRaises(ValueError):
            c.archive.main([],out)


if __name__=="__main__":
    p = ArgumentParser(add_help=False)
    p.add_argument("--pins",type=Path,default=c.HERE/"launch.sha256")
    args,rest = p.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
