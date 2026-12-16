"""Model-free tests for the Qwen2.5 CLI archive, both clocks and graph ownership."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
from itertools import permutations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_serve as examples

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
            refs = [cls.raw[c.name(t,"json")] for t in c.CHECKS] if k in c.TIMED else []
            doc = examples.fixture(cls.pins,k,*refs)
            cls.docs[k] = doc
            cls.raw[c.name(k,"json")] = r.encode(doc)
            cls.raw[c.name(k,"log")] = r.console(doc)

    def test_selection(self):
        picks = c.selection()
        self.assertEqual({k:d["selected"] for k,d in picks.items()},dict(check="split",avx2="group",vl="group"))

    def test_historical(self):
        old = json.loads(gzip.decompress(c.cases.pinned(c.cases.CHECK)))
        rows = [x|dict(answer=dict(response=x["text"])) for x in old["rows"][0]["replies"]]
        e = dict(arm="solo",rows=rows,trace=old["launches"]["solo"]["trace"])
        scores,calls,pairs = c.graph_scores(e)
        self.assertEqual((calls,pairs),(128,0))
        def check():
            return c.history(c.REFERENCE["balanced"],zip(rows,scores,strict=True))
        self.assertEqual(check(),{})
        rows[0]["answer"]["response"] += "!"
        scores[1][0] = "f"*64
        self.assertEqual(check(),dict(cache=["text"],brief=["scores"]))

    def test_manifest(self):
        c.manifest(self.meta,None)
        for k in ("source.sha256","base.txt","native.log","parent.sha256","before.sha256","after.sha256"):
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{k:b""},None)
        with self.assertRaises(ValueError):
            c.manifest(self.meta|{"release.patch.gz":gzip.compress(b"diff --git a/x b/x\n")},None)
        for k in (r.CASE_DRIVER,r.DRIVER,r.BINARY):
            wrong = r.ledger(r.table(self.pins)|{k:"a"*64})
            with self.subTest(file=k),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":wrong},None)

    def test_native_identity(self):
        data = json.loads(self.meta["build.json"])
        files = r.table(self.pins)
        for family,count in (("wide",4),("narrow",10)):
            functions = data["identity"][family]["functions"]
            self.assertEqual(len(functions),count)
            for name,values in functions.items():
                for key,value in values.items():
                    values[key] = None
                    with self.subTest(name=name,key=key),self.assertRaises(ValueError):
                        c.build.check_build(c.build.encode(data),files,c.SOURCE,c.PATCH)
                    values[key] = value

    def test_slot_history(self):
        for case in ("balanced","mixed"):
            def copy():
                doc = deepcopy(self.docs["check"])
                return doc,next(e for e in doc["launches"] if e["case"]==case and e["arm"]=="tuned")
            for prefix in ("llmcpu slots order ","llmcpu slots scores ","llmcpu delivered "):
                doc,e = copy()
                trace = e["trace"]
                i = next(i for i,x in enumerate(trace) if x.startswith(prefix))
                trace[i] = trace[i][:-1]+("1" if trace[i][-1]=="0" else "0")
                with self.subTest(case=case,prefix=prefix),self.assertRaises(ValueError):
                    c.diagnostic(doc)
            for k in ("ids","slot","tokens"):
                doc,e = copy()
                row = e["rows"][-1]
                if k=="slot":
                    row[k] ^= 1
                else:
                    row[k][0] ^= 1
                with self.subTest(case=case,key=k),self.assertRaises(ValueError):
                    c.diagnostic(doc)

    def test_operators(self):
        for phase in c.CHECKS:
            for k in ("env","kernels","flags","metrics","stdout","stderr"):
                doc = deepcopy(self.docs[phase])
                e = doc["launches"][2]
                if k=="env":
                    e[k]["LLMCPU_AVX512"] = "512"
                elif k=="kernels":
                    e[k] = []
                elif k=="flags":
                    e["launch"]["controls"].pop("LLMCPU_Q4_TWO")
                elif k=="metrics":
                    e[k]["n_decode_total"] += 1
                else:
                    e[k] += "\n"
                with self.subTest(phase=phase,key=k),self.assertRaises(ValueError):
                    c.diagnostic(doc)

    def test_balance(self):
        self.assertEqual(set(c.ORDER),{"".join(p) for p in permutations("ABC")})
        for parity in (0,1):
            for col in zip(*c.ORDER[parity::2],strict=True):
                self.assertEqual(set(col),set("ABC"))
        rounds = [{k:2 if k=="A" else 1 if seq.index("A")<seq.index("B") else 4 for k in seq} for seq in c.ORDER]
        stats = c.wide.paired(rounds,"A","B")
        self.assertEqual((stats["paired"],stats["wins"],stats["left_first"],stats["right_first"],
                          stats["overall"]),(1.25,3,2,.5,.8))

    def test_clocks(self):
        for phase,key in c.TIMED.items():
            ref = c.diagnostic(self.docs[key])
            c.clocks(self.docs[phase],ref)
            for k in ("pair","case","stdout","order","clock_ns","overlap"):
                doc = deepcopy(self.docs[phase])
                runs = doc["launches"]
                if k=="order":
                    runs[3],runs[4] = runs[4],runs[3]
                elif k=="clock_ns":
                    runs[2][k][-1] += 10**7
                elif k=="overlap":
                    runs[1]["clock_ns"][0] = runs[0]["clock_ns"][0]
                else:
                    runs[0][k] = None if k!="stdout" else ""
                with self.subTest(phase=phase,field=k),self.assertRaises(ValueError):
                    c.clocks(doc,ref)
            for k in ("wins","ratios","overall","paired","left_first","right_first"):
                doc = deepcopy(self.docs[phase])
                doc["summary"]["mixed"]["whole_ms"]["comparisons"]["plain/tuned"][k] = 0
                with self.subTest(phase=phase,stat=k),self.assertRaises(ValueError):
                    c.clocks(doc,ref)

    def test_replay(self):
        results = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(results),c.CASES)
        self.assertIn("C tokens/s",c.report(results).decode())
        for k in ("serve230-unknown.json",c.name("check","log")):
            with self.assertRaises(ValueError):
                c.replay(self.raw|{k:b"unexpected"},self.pins)
        for phase in c.TIMED:
            raw = {c.name(phase,e):self.raw[c.name(phase,e)] for e in ("json","log")}
            with self.assertRaises(ValueError):
                c.replay(raw,self.pins)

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
            files = [str(root/c.name(k,"json")) for k in c.CASES]
            c.main(opts+["--add",files[0],"--require","check"],folder)
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)
            c.main(["--add",*files[1:],"--complete","--compare",str(root)],folder)
            self.assertEqual(len(list((folder/"raw").glob("*.gz"))),12)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.main(["--complete"],folder)


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,default=PINS)
    args,rest = cli.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
