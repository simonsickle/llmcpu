"""Offline checks of source, dispatch, score and timing evidence for fresh Qwen launches."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import collect as c
from test_start import generate


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.meta = {"launch.sha256":cls.pins,"link.json":(PINS.parent/"link.json").read_bytes()}
        cls.raw = {}
        for tag in c.MODELS:
            deps = []
            for phase in ("check","avx2","time"):
                k = tag+"-"+phase
                body = generate(tag,phase,cls.pins,*(deps if phase=="time" else ()))
                cls.raw[k] = {c.name(k,"json"):body,c.name(k,"log"):c.q.console(json.loads(body))}
                deps.append(body)

    def test_binding(self):
        c.manifest(self.meta,None)
        for file in (c.q.DRIVER,c.q.BINARY,"src/desktop/vocab.hpp","scripts/local.py"):
            pins = c.q.ledger(c.q.table(self.pins)|{file:"e"*64})
            with self.subTest(file=file),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":pins},None)
        info = json.loads(self.meta["link.json"])
        for field in ("server","checker","object","member","build"):
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.manifest(self.meta|{"link.json":c.link.encode(info|{field:"x"})},None)

    def test_phases(self):
        a,b,t = (self.raw["q2-"+phase] for phase in ("check","avx2","time"))
        self.assertEqual(len(c.replay(a|b|t,self.pins)),3)
        for bad in ({},a|{"extra":b""},a|{c.name("q2-check","log"):b""},a|t,b|t,
                    a|self.raw["q3-avx2"]|t,b|self.raw["small-check"]|t,dict(zip(a,b.values()))):
            with self.assertRaises(ValueError):
                c.replay(bad,self.pins)

    def test_scores(self):
        key = "small-check"
        doc = json.loads(self.raw[key][c.name(key,"json")])
        c.check_rows(doc)
        a,b = doc["launches"]
        turn = doc["summary"][c.CASE]["turns"][0]
        for row,field,bad in ((a,"controls",{}),(b,"stdout","Lyon\n"),(turn,"predicted",3),
                              (turn,"scores_sha256","0"*64),(turn,"ids_sha256","1"*64),
                              (b,"evidence",b["evidence"]+[c.INDEX])):
            with self.subTest(k=field),patch.dict(row,{field:bad}),self.assertRaises(ValueError):
                c.check_rows(doc)

    def test_pairs(self):
        key = "q3-time"
        doc = json.loads(self.raw[key][c.name(key,"json")])
        c.check_rows(doc)
        for field in ("first_ms","whole_ms"):
            m = doc["summary"][c.CASE][field]
            for k in ("plain","index","plain_first","index_first","ratios","paired","wins","combined"):
                with self.subTest(k=k),patch.dict(m,{k:-1}),self.assertRaises(ValueError):
                    c.check_rows(doc)
        for key,bad in (("markers",[]),("pair",2),("clock_ns",[1,2,3])):
            with self.subTest(k=key),patch.dict(doc["launches"][1],{key:bad}),self.assertRaises(ValueError):
                c.check_rows(doc)

    def test_append(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        out = root/"archive"
        out.mkdir()
        for item in c.archive.TOOLS:
            (out/item).write_text(item)
        names = []
        for key,data in self.raw.items():
            names.append(str(root/c.name(key,"json")))
            for filename,body in data.items():
                (root/filename).write_bytes(body)
        c.archive.main(["--pins",str(PINS),"--link",str(PINS.parent/"link.json"),"--add",names[0]],out)
        with self.assertRaises(ValueError):
            c.archive.main(["--complete"],out)
        c.archive.main(["--complete","--add",*names,"--compare",str(root)],out)
        c.archive.main(["--complete"],out)
        report = out/"summary.md"
        self.assertIn("Paired A/B",report.read_text())
        (root/c.name("small-check","log")).write_bytes(b"changed")
        for argv in (["--compare",str(root)],["--add",names[0]]):
            with self.assertRaises(ValueError):
                c.archive.main(argv,out)
        report.write_text("changed")
        with self.assertRaises(ValueError):
            c.archive.main([],out)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=c.HERE/"launch.sha256")
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
