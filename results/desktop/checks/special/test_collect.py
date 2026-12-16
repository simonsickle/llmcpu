"""Check replay, raw receipts and paired arithmetic without accessing a model."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_index as examples


def metadata(path):
    folder = path.parent
    if (folder/"base.txt").is_file():
        return {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()}
    meta = {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()
            if k not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


def capture(doc):
    return {c.name(doc["phase"],"json"):c.r.encode(doc), c.name(doc["phase"],"log"):c.r.console(doc)}


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS)
        cls.pins = PINS.read_bytes()
        cls.check = examples.fixture(cls.pins,"check")
        cls.time = examples.fixture(cls.pins,"time",c.r.encode(cls.check))
        cls.raw = capture(cls.check)|capture(cls.time)

    def test_manifest(self):
        c.manifest(self.meta,None)
        for key,bad in (("base.txt",b"0"*64+b"\n"),("parent.sha256",b""),("source.sha256",b""),
                        ("before.sha256",b""),("after.sha256",b""),("native.log",b"PASS\n"),
                        ("release.patch.gz",gzip.compress(b"diff --git a/x b/x\n"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(self.meta|{key:bad},None)

    def test_build(self):
        info = json.loads(self.meta["build.json"])
        for key,value in (("checker","a"*64),("command","c++ -O3 -march=native"),("source","0"*64),
                          ("database","bad"),("patch","1"*64),("header",""),("options",{}),("tools",{})):
            bad = c.build.encode(info|{key:value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":bad},None)

    def test_originals(self):
        c.replay(self.raw,self.pins)
        for k in self.raw:
            with self.subTest(missing=k), self.assertRaises(ValueError):
                c.replay({s:v for s,v in self.raw.items() if s!=k},self.pins)
            with self.subTest(altered=k), self.assertRaises(ValueError):
                c.replay(self.raw|{k:self.raw[k]+b" "},self.pins)
        with self.assertRaises(ValueError):
            c.replay(self.raw|{"extra":b""},self.pins)

    def test_append_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for k,v in self.raw.items():
                (root/k).write_bytes(v)
            folder = root/"archive"
            folder.mkdir()
            for k in c.archive.TOOLS:
                (folder/k).write_bytes((c.HERE/k).read_bytes() if (c.HERE/k).exists() else b"fixture\n")
            for k,v in self.meta.items():
                (folder/k).write_bytes(v)
            (folder/"raw").mkdir()
            packed = {k:gzip.compress(v,mtime=0) for k,v in capture(self.check).items()}
            for k,v in packed.items():
                (folder/"raw"/(k+".gz")).write_bytes(v)
            generated,_ = c.archive.generate(folder,self.meta,c.manifest(self.meta,None),packed)
            for k,v in generated.items():
                (folder/k).write_bytes(v)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder=folder)
            c.archive.main(["--add",str(root/"index194-time.json"),"--compare",str(root),"--complete"],folder=folder)
            c.archive.main(["--complete"],folder=folder)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.archive.main([],folder=folder)
            (root/"index194-time.rejected.json").write_text("{}")
            with self.assertRaises(ValueError):
                c.archive.pair(root/"index194-time.json")

    def test_controls(self):
        for doc in self.check,self.time:
            for key,bad in (("arm","other"),("trace",["wrong"]),("stream",{}),("clock_ns",[100,1])):
                changed = deepcopy(doc)
                changed["launches"][0][key] = bad
                with self.subTest(phase=doc["phase"],key=key), self.assertRaises(ValueError):
                    c.independent(changed)
            wrong = deepcopy(doc)
            wrong["summary"]["smollm2-135m"]["direct"] = True
            with self.assertRaises(ValueError):
                c.independent(wrong)

    def test_index_and_payload(self):
        for doc in self.check,self.time:
            altered = deepcopy(doc)
            sample = altered["summary"]["qwen3-0.6b"]
            sample["stream"]["sha256"] = "f"*64
            for row in altered["launches"]:
                if row["model"]=="qwen3-0.6b":
                    row["stream"] = sample["stream"]
            with self.assertRaises(ValueError):
                c.independent(altered)
        earlier = deepcopy(self.check)
        earlier["launches"][3]["trace"][0] = "llmcpu direct BPE pieces"
        with self.assertRaises(ValueError):
            c.independent(earlier)

    def test_clocks(self):
        for kind in ("load_us","whole_ms"):
            for key in ("plain","auto","wins","combined","ratios","paired","plain_first","auto_first"):
                changed = deepcopy(self.time)
                changed["summary"]["qwen3-4b"][kind][key] = -1
                with self.subTest(field=kind,key=key), self.assertRaises(ValueError):
                    c.independent(changed)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
