"""Offline checks for the screen, native binding, slot ownership and six paired rounds."""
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
import test_pairs as examples

r = c.r
PINS = c.HERE/"launch.sha256"


def metadata(folder):
    data = {}
    for name in c.archive.INPUTS.values():
        path = folder/name
        if name=="base.txt" and not path.is_file():
            path = folder/"base"
        if name=="release.patch.gz" and not path.is_file():
            data[name] = gzip.compress((folder/"release.patch").read_bytes(),mtime=0)
        else:
            data[name] = path.read_bytes()
    return data


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.meta = metadata(PINS.parent)
        cls.docs,cls.raw = {},{}
        for k in c.CASES:
            refs = [cls.raw[c.name(t,"json")] for t in c.CASES[:2]] if k=="time" else []
            doc = examples.fixture(cls.pins,k,*refs)
            cls.docs[k] = doc
            cls.raw[c.name(k,"json")] = r.encode(doc)
            cls.raw[c.name(k,"log")] = r.console(doc)

    def test_screen(self):
        decision = c.screening()
        self.assertEqual(decision["qualified"],["split","t0_2","t1_4","t1_6"])
        self.assertEqual(decision["selected"],["split","t0_2"])
        self.assertEqual(decision["timings"],c.build.identity.receipt["logs"]["timings.tsv"])

    def test_manifest(self):
        c.manifest(self.meta,None)
        for k in ("source.sha256","base.txt","native.log","parent.sha256","before.sha256","after.sha256"):
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{k:b""},None)
        with self.assertRaises(ValueError):
            c.manifest(self.meta|{"release.patch.gz":gzip.compress(b"diff --git a/x b/x\n")},None)

    def test_build(self):
        original = json.loads(self.meta["build.json"])
        def reject(info):
            with self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(info)},None)
        for fn in c.build.identity.NAMES:
            for k in ("size","sha256","table_reads","tables_sha256"):
                info = deepcopy(original)
                info["identity"]["functions"][fn][k] = None
                reject(info)
        for k,v in (("source","0"*64),("options",{}),("units",{}),("checker",original["server"]),("tools",{})):
            reject(original|{k:v})

    def test_graphs(self):
        for phase in c.CASES[:2]:
            source = self.docs[phase]
            c.independent(source)
            for field in ("slot","tokens","ids","text"):
                doc = deepcopy(source)
                reply = doc["rows"][2]["replies"][0]
                reply[field] = 1 if field=="slot" else reply[field]+("!" if field=="text" else [1])
                with self.subTest(phase=phase,field=field),self.assertRaises(ValueError):
                    c.independent(doc)
            for prefix in ("llmcpu slots order ","llmcpu slots scores ","llmcpu delivered "):
                doc = deepcopy(source)
                trace = doc["launches"]["split"]["trace"]
                i = next(i for i,x in enumerate(trace) if x.startswith(prefix))
                trace[i] = trace[i][:-1]+("1" if trace[i][-1]=="0" else "0")
                with self.subTest(phase=phase,prefix=prefix),self.assertRaises(ValueError):
                    c.independent(doc)

    def test_decode_deltas(self):
        for field in ("tokens_predicted_total","prompt_tokens_total","prompt_tokens_cached_total",
                      "n_decode_total","spec_decode_num_draft_tokens_total"):
            doc = deepcopy(self.docs["time"])
            doc["rows"][10]["metrics"][field] += 1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.independent(doc)

    def test_balance(self):
        self.assertEqual(len(set(c.ORDER)),6)
        for subset in (c.ORDER[::2],c.ORDER[1::2]):
            for col in zip(*subset,strict=True):
                self.assertEqual(set(col),set("ABC"))
        samples = [{k:2 if k=="A" else 1 if s.index("A")<s.index("B") else 4 for k in s} for s in c.ORDER]
        stats = c.paired(samples,"A","B")
        self.assertEqual((stats["paired"],stats["wins"],stats["left_first"],stats["right_first"],
                          stats["overall"]),(1.25,3,2,.5,.8))

    def test_crossed_clocks(self):
        # The newsletter returns its first token later but finishes earlier.
        ms = 10**6
        def reply(name,start,arrivals,end):
            return dict(name=name,clocks=dict(start_ns=start*ms,arrival_ns=[v*ms for v in arrivals],end_ns=end*ms))
        cache = reply("cache",20,range(30,94),130)
        brief = reply("brief",25,[40+min(i,48) for i in range(64)],125)
        for replies in ([cache,brief],[brief,cache]):
            self.assertEqual(c.elapsed(dict(origin_ns=10*ms,replies=replies)),
                             dict(first_ms=30,body_ms=53,wall_ms=120,cache_ms=110,brief_ms=100))

    def test_clocks(self):
        source = self.docs["time"]
        c.verify_times(source)
        for field in c.METRICS:
            for key in ("paired","wins","ratios","overall","left_first","right_first"):
                doc = deepcopy(source)
                doc["summary"]["metrics"][field]["comparisons"]["split/t0_2"][key] = None
                with self.subTest(interval=field,statistic=key),self.assertRaises(ValueError):
                    c.verify_times(doc)
        for field in ("calls","pair","place","n2"):
            doc = deepcopy(source)
            doc["rows"][4][field] += 1
            with self.subTest(field=field),self.assertRaises(ValueError):
                c.independent(doc)
        doc = deepcopy(source)
        doc["rows"][3]["replies"][0]["clocks"]["arrival_ns"][0] = 0
        with self.assertRaises(ValueError):
            c.verify_times(doc)

    def test_replay(self):
        records = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(records),c.CASES)
        self.assertIn("Combined tokens/s",c.report(records).decode())
        for k,v in self.raw.items():
            with self.subTest(missing=k),self.assertRaises(ValueError):
                c.replay({s:x for s,x in self.raw.items() if s!=k},self.pins)
            with self.subTest(altered=k),self.assertRaises(ValueError):
                c.replay(self.raw|{k:v+b" "},self.pins)
        for k in ("check","avx2"):
            with self.subTest(missing=k),self.assertRaises(ValueError):
                c.replay({s:x for s,x in self.raw.items() if not s.startswith("dual213-"+k)},self.pins)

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
            a,b,t = [str(root/c.name(k,"json")) for k in c.CASES]
            c.main(opts+["--add",a,"--require","check"],folder)
            for flags in (["--complete"],["--add",t]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,t,"--complete","--compare",str(root)],folder)
            c.main(["--complete"],folder)
            Path(b).with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.main(["--compare",str(root)],folder)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
