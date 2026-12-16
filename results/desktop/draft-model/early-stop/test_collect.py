"""Check immutable records, discarded score rows and terminal proposal accounting offline."""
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
import test_stop as examples

r = c.r
PINS = c.HERE/"launch.sha256"


def metadata(folder):
    data = {}
    for name in c.archive.INPUTS.values():
        p = folder/name
        if name=="base.txt" and not p.exists():
            p = folder/"base"
        if name=="release.patch.gz" and not p.exists():
            data[name] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
        else:
            data[name] = p.read_bytes()
    return data


def changed(line):
    return line[:-1]+("a" if line[-1]!="a" else "b")


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.meta = metadata(PINS.parent)
        cls.docs = {k:examples.fixture(cls.pins,k) for k in c.CASES}
        cls.raw = {}
        for k,doc in cls.docs.items():
            cls.raw[c.name(k,"json")] = r.encode(doc)
            cls.raw[c.name(k,"log")] = r.console(doc)

    def test_source(self):
        c.manifest(self.meta,None)
        for name in ("base.txt","parent.sha256","source.sha256","before.sha256","after.sha256","native.log"):
            with self.subTest(name=name),self.assertRaises(ValueError):
                c.manifest(self.meta|{name:b""},None)
        raw = gzip.decompress(self.meta["release.patch.gz"])
        with self.assertRaises(ValueError):
            c.manifest(self.meta|{"release.patch.gz":gzip.compress(raw+b"\n")},None)

    def test_build(self):
        original = json.loads(self.meta["build.json"])
        for k in ("server","source","sampler","units","generated","options"):
            bad = {} if isinstance(original[k],dict) else changed(original[k])
            with self.subTest(field=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(original|{k:bad})},None)

    def test_replay(self):
        results = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(results),c.CASES)
        for record in results.values():
            events = record["evidence"]["events"]
            self.assertFalse(events["direct"] or events["draft1"])
            for key in ("draft2","draft4"):
                self.assertTrue(events[key])
                self.assertTrue(all(1<=e["position"]<e["width"]<=c.ARMS[key] for e in events[key]))
        for key,body in self.raw.items():
            with self.subTest(missing=key),self.assertRaises(ValueError):
                c.replay({k:v for k,v in self.raw.items() if k!=key},self.pins)
            with self.subTest(changed=key),self.assertRaises(ValueError):
                c.replay(self.raw|{key:body+b" "},self.pins)
        with self.assertRaises(ValueError):
            c.replay(self.raw|{"stop210-time.json":b"{}"},self.pins)

    def test_early_position(self):
        for phase,source in self.docs.items():
            for index in (2,3):
                doc = deepcopy(source)
                trace = doc["launches"][index]["trace"]
                i = next(i for i,x in enumerate(trace) if x.startswith(c.EARLY))
                width = int(trace[i].split()[-1])
                trace[i] = f"{c.EARLY}{width} {width}"
                with self.subTest(phase=phase,arm=index),self.assertRaises(ValueError):
                    c.independent(doc)

    def test_delivered_and_discarded_rows(self):
        doc = deepcopy(self.docs["check"])
        expected = c.independent(doc)
        lines = doc["launches"][2]["trace"]
        end = next(i for i,x in enumerate(lines) if x.startswith(c.EARLY))
        self.assertTrue(lines[end-1].startswith(c.graphs.SCORE))
        # The last score of this batch cannot have produced a delivered ID.
        lines[end-1] = changed(lines[end-1])
        self.assertEqual(c.independent(doc),expected)
        start = max(i for i in range(end) if lines[i].startswith(c.graphs.BATCH))
        self.assertTrue(lines[start+1].startswith(c.graphs.SCORE))
        lines[start+1] = changed(lines[start+1])
        with self.assertRaises(ValueError):
            c.independent(doc)

    def test_counts(self):
        source = self.docs["avx2"]
        for k in source["summary"]["arms"]["draft4"]:
            doc = deepcopy(source)
            doc["summary"]["arms"]["draft4"][k] = -1
            with self.subTest(field=k),self.assertRaises(ValueError):
                c.independent(doc)
        for k in ("prompt_n","predicted_n","cache_n","draft_n","draft_n_accepted"):
            doc = deepcopy(source)
            doc["launches"][1]["rows"][0][k] += 1
            with self.subTest(field=k),self.assertRaises(ValueError):
                c.independent(doc)

    def test_append(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            folder = root/"archive"
            folder.mkdir()
            for k in c.archive.TOOLS:
                (folder/k).write_bytes(k.encode())
            for name,body in self.raw.items():
                (root/name).write_bytes(body)
            opts = []
            for flag,name in c.archive.INPUTS.items():
                path = root/flag
                data = self.meta[name]
                path.write_bytes(gzip.decompress(data) if flag=="patch" else data)
                opts += ["--"+flag,str(path)]
            first,last = [root/c.name(k,"json") for k in c.CASES]
            c.archive.main(opts+["--add",str(first),"--require","check"],folder)
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)
            c.archive.main(["--add",str(last),"--complete","--compare",str(root)],folder)
            c.archive.main(["--complete"],folder)
            first.with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.archive.main(["--compare",str(root)],folder)
            (folder/"summary.md").write_bytes(b"changed\n")
            with self.assertRaises(ValueError):
                c.archive.main(["--complete"],folder)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
