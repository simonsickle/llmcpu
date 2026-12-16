"""Offline mutation tests using the driver fixtures and the measured build receipt."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_prompt as examples

r = c.r


def capture(doc):
    return {c.name(doc["phase"],"json"):r.encode(doc), c.name(doc["phase"],"log"):r.console(doc)}


def metadata(path):
    folder = path.parent
    if (folder/"base.txt").is_file():
        return {name:(folder/name).read_bytes() for name in c.archive.INPUTS.values()}
    meta = {name:(folder/name).read_bytes() for name in c.archive.INPUTS.values()
            if name not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS)
        cls.pins = PINS.read_bytes()
        cls.proof = examples.fixture(cls.pins,"check")
        cls.avx2 = examples.fixture(cls.pins,"avx2")
        cls.time = examples.fixture(cls.pins,"time",r.encode(cls.proof),r.encode(cls.avx2))
        cls.raw = capture(cls.proof)|capture(cls.avx2)|capture(cls.time)

    def test_manifest(self):
        meta = self.meta
        c.manifest(meta,None)
        for key,bad in (("base.txt",b"0"*64+b"\n"),("parent.sha256",b""),("source.sha256",b""),
                        ("before.sha256",b""),("after.sha256",b""),("native.log",b"PASS\n"),
                        ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(meta|{key:bad},None)

    def test_build(self):
        info = json.loads(self.meta["build.json"])
        for k,v in (("server","9"*64),("loops",{}),("source","8"*64),
                    ("database","missing"),("patch","a"*64),("options",{}),("tools",{})):
            altered = c.build.encode(info|{k:v})
            with self.subTest(key=k), self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":altered},None)

    def test_kernels(self):
        info = json.loads(self.meta["build.json"])
        for symbol in info["loops"]:
            for field in ("code","constants","bytes"):
                changed = deepcopy(info)
                changed["loops"][symbol][field] = "changed"
                with self.subTest(kernel=symbol,field=field),self.assertRaises(ValueError):
                    c.manifest(self.meta|{"build.json":c.build.encode(changed)},None)
        for k in c.ADDED:
            altered = r.ledger(r.table(self.meta["after.sha256"])|{k:"0"*64})
            with self.assertRaises(ValueError):
                c.manifest(self.meta|{"after.sha256":altered},None)

    def test_append_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for key,value in self.raw.items():
                (root/key).write_bytes(value)
            folder = root/"archive"
            folder.mkdir()
            files = {f:(c.HERE/f).read_bytes() if (c.HERE/f).is_file() else b"fixture\n"
                     for f in c.archive.TOOLS}
            for f,body in (self.meta|files).items():
                (folder/f).write_bytes(body)
            (folder/"raw").mkdir()
            for f,body in self.raw.items():
                if f.startswith("mx205-check"):
                    (folder/"raw"/(f+".gz")).write_bytes(gzip.compress(body,mtime=0))
            packed = {p.stem:p.read_bytes() for p in (folder/"raw").iterdir()}
            generated,records = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),packed)
            self.assertEqual(list(records),["check"])
            for f,body in generated.items():
                (folder/f).write_bytes(body)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--add",str(root/"mx205-time.json")],folder=folder)
            c.archive.main(["--add",str(root/"mx205-avx2.json"),str(root/"mx205-time.json"),
                            "--compare",str(root),"--complete"],folder=folder)
            c.archive.main(["--complete"],folder=folder)
            self.assertIn("First to last token",(folder/"summary.md").read_text())
            (folder/"summary.md").write_text("edited\n")
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)

    def test_originals(self):
        raw = self.raw
        c.replay(raw,self.pins)
        for k in raw:
            with self.subTest(missing=k), self.assertRaises(ValueError):
                c.replay({s:v for s,v in raw.items() if s!=k},self.pins)
            with self.subTest(altered=k), self.assertRaises(ValueError):
                c.replay(raw|{k:raw[k]+b" "},self.pins)
        with self.assertRaises(ValueError):
            c.replay(raw|{"extra":b""},self.pins)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/"mx205-check.json"
            p.with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.archive.pair(p)

    def test_scores(self):
        for raw in (self.proof,self.avx2):
            for field in ("requests","prompt","cached","generated","fp32"):
                doc = deepcopy(raw)
                doc["summary"][field] += 1
                with self.subTest(key=field),self.assertRaises(ValueError):
                    c.independent(doc)
            doc = deepcopy(raw)
            first = doc["rows"][0]["scores"]
            first[0] = "1"*64 if first[0]=="0"*64 else "0"*64
            with self.assertRaises(ValueError):
                c.independent(doc)

    def test_activation(self):
        for original in (self.proof,self.avx2,self.time):
            doc = deepcopy(original)
            doc["rows"][0]["triple"] = True
            with self.assertRaises(ValueError):
                c.independent(doc)
        for row_key in ("prompt_n","cached","predicted_n","output_sha256","text_sha256"):
            doc = deepcopy(self.proof)
            doc["rows"][0][row_key] = "wrong"
            with self.subTest(field=row_key),self.assertRaises(ValueError):
                c.independent(doc)

    def test_intervals(self):
        for field in c.INTERVALS:
            for metric in ("plain_ms","triple_ms","ratios","median_ratio","wins","combined","plain_first","triple_first"):
                doc = deepcopy(self.time)
                doc["summary"]["metrics"]["767"][field][metric] = -1
                with self.subTest(field=field,metric=metric),self.assertRaises(ValueError):
                    c.clocks(doc)
        for key,value in (("pair",2),("place",1),("arm","unknown")):
            doc = deepcopy(self.time)
            item = next(x for x in doc["rows"] if x["pair"]==0)
            item[key] = value
            with self.subTest(field=key),self.assertRaises(ValueError):
                c.clocks(doc)
        doc = deepcopy(self.time)
        next(x for x in doc["rows"] if x["pair"]==3)["clocks"]["arrival_ns"][0] = 0
        with self.assertRaises(ValueError):
            c.clocks(doc)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
