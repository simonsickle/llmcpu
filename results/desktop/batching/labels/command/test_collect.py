"""Exercise literal labels, answer grades and paired clocks without a model."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
from test_labels import fixture


def metadata(folder):
    if (folder/"base.txt").is_file():
        return {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values()}
    meta = {k:(folder/k).read_bytes() for k in c.archive.INPUTS.values() if k not in ("base.txt","release.patch.gz")}
    meta["base.txt"] = (folder/"base").read_bytes()
    meta["release.patch.gz"] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
    return meta


def samples(pins,tag):
    normal = fixture(pins,tag,"check")
    fallback = fixture(pins,tag,"avx2")
    timed = fixture(pins,tag,"time",c.q.encode(normal),c.q.encode(fallback))
    def raw(doc):
        key = tag+"-"+doc["phase"]
        return {c.name(key,"json"):c.q.encode(doc),c.name(key,"log"):c.q.console(doc)}
    return raw(normal),raw(fallback),raw(timed)


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = metadata(PINS.parent)
        cls.pins = PINS.read_bytes()
        cls.check,cls.fallback,cls.timing = samples(cls.pins,"granite")
        cls.doc = fixture(cls.pins,"granite","check")
        cls.clock = fixture(cls.pins,"granite","time",cls.check[c.name("granite-check","json")],
                            cls.fallback[c.name("granite-avx2","json")])

    def test_source(self):
        result = c.manifest(self.meta,None)
        self.assertEqual(result["server"],c.table(self.pins)[c.q.BINARY])
        for key,bad in (("base.txt",b"0"*64+b"\n"),("before.sha256",b"other"),("parent.sha256",b""),
                        ("after.sha256",b""),("source.sha256",b""),("release.patch.gz",gzip.compress(b""))):
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{key:bad},None)
        for file in (c.q.BINARY,c.q.DRIVER,*c.NEW,"src/desktop/dispatch.cpp"):
            changed = c.ledger(c.table(self.pins)|{file:"0"*64})
            with self.subTest(file=file),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":changed},None)

    def test_budget(self):
        for choices,expected in ((["Invoice","Invoice dispute","Quote"],8),
                                 (["Card declined","Delivery delay","Card charged twice"],6),
                                 (["Account","Billing","Delivery"],1),(["A"*128,"A"*127],128)):
            self.assertEqual(c.budget(choices),expected)
            self.assertEqual(c.budget(choices[::-1]),expected)

    def test_prefix(self):
        for key in ("trace","grammar","steps","answer","ids"):
            doc = deepcopy(self.doc)
            row = doc["launches"][1]["rows"][1]
            if key=="trace":
                row[key][1] += "changed"
            elif key=="answer":
                row[key]["model_text"] = ""
            else:
                row[key] = None
            with self.subTest(field=key),self.assertRaises(ValueError):
                c.grade(doc,49155)
        changed = deepcopy(self.doc)
        changed["launches"][1]["rows"][-1]["steps"] = -1
        with self.assertRaises(ValueError):
            c.grade(changed,49155)

    def test_grades(self):
        for group in ("route","shared","total"):
            for key in ("rows","fp32","correct","full","bounded","full_eos","bounded_eos","prompts"):
                doc = deepcopy(self.doc)
                doc["summary"][group][key] += 1
                with self.subTest(group=group,key=key),self.assertRaises(ValueError):
                    c.grade(doc,49155)
        with self.assertRaises(ValueError):
            c.grade(self.doc,151936)

    def test_commands(self):
        for metric in c.METRICS:
            for key in ("full","bounded","ratios","wins","paired","combined","full_first","bounded_first"):
                doc = deepcopy(self.clock)
                doc["summary"][metric][key] = -1
                with self.subTest(metric=metric,key=key),self.assertRaises(ValueError):
                    c.clocks(doc)
        for key,bad in (("pair",2),("arm","bounded"),("clock_ns",[1]),("exit",1)):
            doc = deepcopy(self.clock)
            doc["launches"][0][key] = bad
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.clocks(doc)

    def test_proofs(self):
        a,b,t = self.check,self.fallback,self.timing
        x,y,z = samples(self.pins,"q3")
        for bad in (a,b,a|y,b|x,x|y):
            with self.assertRaises(ValueError):
                c.replay(bad|t,self.pins)
        for bad in ({"unknown.log":b""},{c.name("granite-check","log"):b""}):
            with self.assertRaises(ValueError):
                c.replay(a|bad,self.pins)
        u,v,w = samples(self.pins,"q2")
        records = c.replay(a|b|t|x|y|z|u|v|w,self.pins)
        self.assertEqual(records.keys(),c.CASES.keys())
        self.assertEqual(c.report(records).count(b"| Process exit |"),3)

    def test_append(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            folder = root/"archive"
            folder.mkdir()
            opts = []
            for key,k in c.archive.INPUTS.items():
                path = root/key
                path.write_bytes(self.meta[k] if key!="patch" else gzip.decompress(self.meta[k]))
                opts += ["--"+key,str(path)]
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            for filename,body in self.check.items():
                (root/filename).write_bytes(body)
            target = root/c.name("granite-check","json")
            opts += ["--add",str(target),"--compare",str(root),"--require","granite-check"]
            c.archive.main(opts,folder)
            c.archive.main([],folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)
            target.with_suffix(".rejected.json").write_bytes(b"rejected")
            with self.assertRaises(ValueError):
                c.archive.main(opts,folder)
            (folder/"summary.md").write_bytes(b"changed\n")
            with self.assertRaises(ValueError):
                c.archive.main([],folder)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--pins",type=Path,required=True)
    a,rest = cli.parse_known_args()
    PINS = a.pins
    unittest.main(argv=[sys.argv[0],*rest])
