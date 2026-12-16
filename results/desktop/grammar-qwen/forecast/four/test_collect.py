"""Exercise the collector on synthetic score records and clocks, without a server."""
from argparse import ArgumentParser
from copy import deepcopy
import gzip
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_large as examples

r = c.r


def capture(doc):
    k = doc["phase"]
    return {c.name(k,"json"):r.encode(doc),c.name(k,"log"):r.console(doc)}


def metadata():
    pins = examples.PINS
    ids = r.identity(pins)
    parent = (c.DENSE/"gpt-oss/layer-queue/source.sha256").read_bytes()
    old,files = r.table(parent),r.table(pins)
    code = r.ledger({k:files[k] for k in old})
    patch = "".join(f"diff --git a/{name} b/{name}\n" for name in sorted(c.EDITED)).encode()
    generated = {k:"4"*64 for k in ("desktop-context.cpp","desktop-server.cpp",
                                    "desktop-model.cpp","desktop-speculative.cpp")}
    units = {}
    for k in c.build.UNITS:
        path = "src/desktop/"+k if k=="suffix.cpp" else "build/linux/"+k
        deps = ["$ROOT/"+path]
        if k!="desktop-model.cpp":
            deps.append("$ROOT/"+c.build.HEADER)
        units[k] = dict(command="c++ -O3 -DNDEBUG -c -o $ROOT/unit.o "+deps[0],
                        source=generated.get(k,files["src/desktop/suffix.cpp"]),inputs=deps,object="5"*64)
    build = dict(tools={k:"fixture" for k in ("cc","c++","cmake","ninja")},options=c.build.OPTIONS,
                 database="6"*64,server=ids["server"],units=units,generated=generated,
                 source=ids["source"],patch=c.digest(patch))
    return {"launch.sha256":pins,"base.txt":(c.BASE+"\n").encode(),"parent.sha256":parent,
            "source.sha256":code,"native.log":c.native.expected(),"release.patch.gz":gzip.compress(patch,mtime=0),
            "before.sha256":r.ledger({k:old[k] for k in c.EDITED}),
            "after.sha256":r.ledger({k:files[k] for k in c.EDITED}),"build.json":c.build.encode(build)}


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.check = examples.fixture("check")
        cls.avx2 = examples.fixture("avx2")
        cls.timed = examples.fixture("time",r.encode(cls.check),r.encode(cls.avx2))

    def test_build(self):
        meta = metadata()
        self.assertEqual(c.manifest(meta,None)["parent"],c.PARENT)
        for k in ("parent.sha256","native.log","source.sha256","base.txt","before.sha256","after.sha256"):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(meta|{k:b""},None)
        with self.assertRaises(ValueError):
            c.manifest(meta|{"release.patch.gz":gzip.compress(b"diff --git a/x b/x\n")},None)
        obj = c.json.loads(meta["build.json"])
        for k,v in (("options",{}),("generated",{}),("units",{}),("source","0"*64),
                    ("patch","1"*64),("database","bad"),("server","2"*64)):
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(meta|{"build.json":c.build.encode(obj|{k:v})},None)
        for k,v in (("inputs",[]),("command","c++ -O3 -DNDEBUG -c -o $ROOT/a -march=native"),("source","3"*64)):
            other = deepcopy(obj)
            other["units"]["desktop-speculative.cpp"][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):
                c.manifest(meta|{"build.json":c.build.encode(other)},None)

    def test_all_phases(self):
        proof = capture(self.check)
        both = proof|capture(self.avx2)
        for partial in (proof,capture(self.avx2),both):
            self.assertIn(b"pending",c.report(c.replay(partial,examples.PINS)))
        rows = both|capture(self.timed)
        table = c.report(c.replay(rows,examples.PINS))
        self.assertIn(b"Process exit",table)
        self.assertIn(b"Longest chunk gap",table)
        for key in rows:
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.replay({k:v for k,v in rows.items() if k!=key},examples.PINS)
        for key in ("list159-time.log","unexpected.log"):
            with self.assertRaises(ValueError):
                c.replay(rows|{key:b"bad\n"},examples.PINS)

    def test_gate_closed(self):
        closed = examples.fixture("check",closed=True)
        records = capture(closed)|capture(self.avx2)
        self.assertIn(b"gate stayed closed",c.report(c.replay(records,examples.PINS)))
        with self.assertRaises(ValueError):
            c.replay(records|capture(self.timed),examples.PINS)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"raw").mkdir()
            (folder/"launch.sha256").write_bytes(examples.PINS)
            for k in ("check","avx2"):
                p = folder/c.name(k,"json")
                p.write_bytes(records[p.name])
                if k=="avx2":
                    self.assertEqual(c.required(folder,["--add",str(p),"--complete"]),c.PHASES[:2])
                (folder/"raw"/(p.name+".gz")).write_bytes(gzip.compress(records[p.name]))
            self.assertEqual(c.required(folder,["--complete"]),c.PHASES[:2])
            p = folder/"raw"/"list159-check.json.gz"
            p.write_bytes(gzip.compress(r.encode(self.check)))
            self.assertEqual(c.required(folder,["--complete"]),c.PHASES)

    def test_decisions(self):
        for field in ("prompt","answer","fp32_per_arm","trajectory"):
            altered = deepcopy(self.check)
            altered["summary"]["list"][field] = -1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.diagnostics(altered)
        for field in ("accepted","offered","widths"):
            altered = deepcopy(self.check)
            altered["summary"]["list"]["arms"]["medium"][field] = [0] if field=="widths" else -1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.diagnostics(altered)
        altered = deepcopy(self.check)
        events = altered["rounds"][0]["runs"]["schema"]["events"]
        for prefix in ("llmcpu delivered ","llmcpu slots scores "):
            i = next(i for i,x in enumerate(events) if x.startswith(prefix))
            old = events[i]
            events[i] = old.rsplit(" ",1)[0]+(" -1" if "delivered" in old else " changed")
            with self.subTest(prefix=prefix),self.assertRaises(ValueError):
                c.diagnostics(altered)
            events[i] = old

    def test_clocks(self):
        for metric in c.METRICS:
            for k in ("wins","paired","a_first","b_first","combined","ratios"):
                trial = deepcopy(self.timed)
                trial["summary"][metric]["pairs"]["direct/medium"][k] = -1
                with self.subTest(metric=metric,k=k),self.assertRaises(ValueError):
                    c.intervals(trial)
        trial = deepcopy(self.timed)
        trial["rounds"][0]["runs"]["schema"]["clock_ns"][1] += 1
        with self.assertRaises(ValueError):
            c.intervals(trial)
        trial = deepcopy(self.timed)
        trial["rounds"].reverse()
        with self.assertRaises(ValueError):
            c.intervals(trial)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,required=True)
    args,unknown = parser.parse_known_args()
    examples.PINS = args.pins.read_bytes()
    unittest.main(argv=[sys.argv[0],*unknown])
