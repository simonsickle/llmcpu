"""Offline checks for sealed deployment, delivered work and paired one-token comparisons."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction
import gzip
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_draft as examples

r=c.r
PINS=c.HERE/"launch.sha256"


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins=PINS.read_bytes()
        cls.meta={}
        for key,name in c.archive.INPUTS.items():
            path=PINS.parent/name
            if key=="link" and not path.is_file():
                path=PINS.parent/"base"
            cls.meta[name]=path.read_bytes()
        cls.docs,cls.raw={},{}
        for k in c.CASES:
            refs=[cls.raw[c.name(t,"json")] for t in c.CASES[:2]] if k=="time" else []
            doc=examples.fixture(cls.pins,k,*refs)
            cls.docs[k]=doc
            cls.raw[c.name(k,"json")]=r.encode(doc)
            cls.raw[c.name(k,"log")]=r.console(doc)

    def test_same_deployment(self):
        info=c.manifest(self.meta,None)
        self.assertEqual((info["server"],info["source"]),(r.SERVER,r.SOURCE))
        for name,body in self.meta.items():
            with self.subTest(file=name),self.assertRaises(ValueError):
                c.manifest(self.meta|{name:body+b" "},None)
        for key in (r.BINARY,r.DRIVER,r.TRACE_DRIVER,"scripts/local.py"):
            pins=r.ledger(r.table(self.pins)|{key:"0"*64})
            with self.subTest(changed=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":pins},None)

    def test_target_ledger(self):
        for k in c.CASES:
            doc=self.docs[k]
            c.independent(doc)
            for field in ("views","offered","accepted","draft_us","verify_us"):
                copy=deepcopy(doc)
                copy["summary"]["launches"][2]["counts"][1][field]+=1
                with self.subTest(phase=k,field=field),self.assertRaises(ValueError):
                    c.independent(copy)
            for prefix in ("llmcpu delivered ","llmcpu window ","llmcpu simple reused ","llmcpu verified batch "):
                copy=deepcopy(doc)
                lines=next(x["trace"] for x in copy["launches"] if x["cap"])
                lines.pop(next(i for i,x in enumerate(lines) if x.startswith(prefix)))
                with self.subTest(phase=k,prefix=prefix),self.assertRaises(ValueError):
                    c.independent(copy)

    def test_unused_score_rows(self):
        for k in ("check","avx2"):
            doc=deepcopy(self.docs[k])
            gold=c.independent(doc)
            lines=doc["launches"][3]["trace"]
            i=next(j for j,x in enumerate(lines) if x.startswith("llmcpu window 1 0 "))
            # The second row on rejection describes a discarded branch.
            for j in (i-2,i-3):
                self.assertTrue(lines[j].startswith("llmcpu slots scores "))
                lines[j]=lines[j][:-64]+"f"*64
                if j==i-2:
                    self.assertEqual(c.independent(doc),gold)
                else:
                    with self.assertRaises(ValueError):
                        c.independent(doc)

    def test_clock_and_arm_changes(self):
        for key in ("ttft_ns","decode_ns","wall_ns","continuations","views","accepted"):
            doc=deepcopy(self.docs["time"])
            doc["summary"]["launches"][1]["metrics"]["total"][key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):
                c.independent(doc)
        for name in c.CASES:
            for mutation in ("order","isa","marker"):
                doc=deepcopy(self.docs[name])
                run=doc["launches"][0]
                if mutation=="order":
                    run["place"]=1
                if mutation=="isa":
                    run["controls"]["LLMCPU_VNNI"]="1"
                if mutation=="marker":
                    run["kernels"].append("llmcpu Q4_K two split AVX-512 VNNI")
                with self.subTest(case=name,change=mutation),self.assertRaises(ValueError):
                    c.independent(doc)

    def test_ratios(self):
        pairs=[{"a":200,"b":100} if i%2 else {"b":400,"a":200} for i in range(8)]
        p=c.paired(pairs,"a","b")
        self.assertEqual([p[k] for k in ("wins","paired","left_first","right_first","overall")],
                         [4,Fraction(5,4),2,Fraction(1,2),Fraction(4,5)])
        with self.assertRaises(ValueError):
            c.paired([pairs[0]]*8,"a","b")
        with self.assertRaises(ValueError):
            c.paired(pairs[:-1],"a","b")
        ties=c.paired([dict.fromkeys(row,25) for row in pairs],"a","b")
        self.assertEqual(ties["wins"],0)

    def test_predeclared_rule(self):
        good=dict(wins=6,paired=Fraction(1031,1000),left_first=2,right_first=2,overall=2)
        whole=dict(paired=1)
        tasks=[Fraction(98,100),1,2]
        self.assertTrue(c.screen(good,whole,tasks)["passed"])
        for field,low in (("wins",5),("paired",Fraction(103,100)),("left_first",1),
                          ("right_first",1),("overall",1)):
            with self.subTest(field=field):
                self.assertFalse(c.screen(good|{field:low},whole,tasks)["passed"])
        self.assertFalse(c.screen(good,dict(paired=Fraction(999,1000)),tasks)["passed"])
        self.assertFalse(c.screen(good,whole,[1,2,Fraction(979,1000)])["passed"])

    def test_confirmed_cost(self):
        base=dict(outputs=48,continuations=47,offered=30,accepted=16,views=32,
                  wall_ns=96_000_000,decode_ns=47_000_000)
        # The median of the combined timers differs from adding the
        # individual medians. The last unpaired token takes no window.
        runs=[base|dict(draft_us=x,verify_us=y) for x,y in ((100,800),(200,700),(300,8000),(4000,10))]
        p=c.progress(runs)
        self.assertEqual((p["confirmed"],p["singletons"],p["decode_ms_per_token"],p["wall_ms_per_token"]),
                         (46,1,1,2))
        self.assertAlmostEqual(p["window_ms_per_token"],2455/46000)
        with self.assertRaises(ValueError):
            c.progress([x|{"offered":32} for x in runs])
        with self.assertRaises(ValueError):
            c.progress([x|{"offered":28} for x in runs])

    def test_replay(self):
        records=c.replay(self.raw,self.pins)
        self.assertEqual(tuple(records),c.CASES)
        self.assertIn("Cost per confirmed token",c.report(records).decode())
        self.assertEqual(records["time"]["evidence"]["answers"],records["check"]["evidence"]["answers"])
        self.assertEqual(records["time"]["evidence"]["decisions"],records["check"]["evidence"]["decisions"])
        self.assertEqual(len(records["time"]["timings"]["screen"]),6)
        for name,data in self.raw.items():
            with self.subTest(missing=name),self.assertRaises(ValueError):
                c.replay({k:v for k,v in self.raw.items() if k!=name},self.pins)
            with self.subTest(changed=name),self.assertRaises(ValueError):
                c.replay(self.raw|{name:data+b" "},self.pins)
        for key in c.CASES[:2]:
            with self.subTest(missing=key),self.assertRaises(ValueError):
                c.replay({k:v for k,v in self.raw.items() if not k.startswith("cap231-"+key)},self.pins)

    def test_append_only(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root=Path(tmp)
            folder=root/"public"
            folder.mkdir()
            for name in c.archive.TOOLS:
                path=c.HERE/name
                if not path.is_file():
                    path=Path(r.__file__).with_name(name)
                (folder/name).write_bytes(path.read_bytes())
            for name,data in self.raw.items():
                (root/name).write_bytes(data)
            options=[]
            for flag,name in c.archive.INPUTS.items():
                path=root/flag
                path.write_bytes(self.meta[name])
                options+=["--"+flag,str(path)]
            a,b,t=[str(root/c.name(k,"json")) for k in c.CASES]
            c.main(options+["--add",a,"--require","check"],folder)
            saved=(folder/"raw/cap231-check.json.gz").read_bytes()
            self.assertEqual(gzip.decompress(saved),self.raw["cap231-check.json"])
            for flags in (["--complete"],["--add",t],["--require","avx2"]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,"--compare",str(root)],folder)
            c.main(["--add",t,"--complete","--compare",str(root)],folder)
            c.main(["--complete","--add",a,b,t],folder)
            self.assertEqual((folder/"raw/cap231-check.json.gz").read_bytes(),saved)
            Path(b).with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.main(["--compare",str(root)],folder)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    parser=ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    args,rest=parser.parse_known_args()
    PINS=args.pins
    unittest.main(argv=[sys.argv[0],*rest])
