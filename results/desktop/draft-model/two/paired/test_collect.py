"""Offline checks for release metadata, delivered work and paired one-token comparisons."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction
import gzip
import json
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
            if key=="patch" and not path.is_file():
                cls.meta[name]=gzip.compress((PINS.parent/"release.patch").read_bytes(),mtime=0)
            else:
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
        self.assertEqual((info["server"],info["source"]),(r.identity(self.pins)["server_sha256"],r.SOURCE))
        for name,body in self.meta.items():
            bad=gzip.compress(gzip.decompress(body)+b" ") if name=="release.patch.gz" else body+b" "
            with self.subTest(file=name),self.assertRaises(ValueError):
                c.manifest(self.meta|{name:bad},None)
        original=json.loads(self.meta["build.json"])
        for key in ("server","source","sampler","units","generated","options"):
            bad={} if isinstance(original[key],dict) else "a"*64
            with self.subTest(build=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(original|{key:bad})},None)
        for key in (r.BINARY,r.DRIVER,r.TRACE_DRIVER,"scripts/local.py"):
            pins=r.ledger(r.table(self.pins)|{key:"0"*64})
            with self.subTest(changed=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":pins},None)

    def test_target_ledger(self):
        for k in c.CASES:
            doc=self.docs[k]
            c.independent(doc)
            for field in ("views","offered","accepted","paired","draft_us","verify_us"):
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

    def test_deferred_updates(self):
        for k in c.CASES:
            for change in ("missing","added","shifted","switch","kernel"):
                doc=deepcopy(self.docs[k])
                launch=next(x for x in doc["launches"] if x["arm"]=="paired")
                lines=launch["trace"]
                if change=="missing":
                    lines.remove(c.PAIR)
                elif change=="added":
                    lines.append(c.PAIR)
                elif change=="shifted":
                    lines.remove(c.PAIR)
                    lines.insert(0,c.PAIR)
                elif change=="switch":
                    del launch["controls"]["LLMCPU_SIMPLE_PAIR"]
                else:
                    launch["kernels"].remove("llmcpu simple pair enabled")
                with self.subTest(phase=k,change=change),self.assertRaises(ValueError):
                    c.independent(doc)
        # Even a correct all-rejections trace cannot demonstrate pairing.
        verdicts={task:[0,0] for task in c.prior.LENGTHS}
        counts=[dict(paired=0) for _ in verdicts]
        run=dict(arm="paired",trace=[c.BATCH]*(len(verdicts)*2))
        self.assertEqual(c.paired_calls(run,counts,verdicts),0)
        doc=deepcopy(self.docs["time"])
        for launch in doc["summary"]["launches"]:
            for clock in launch["metrics"].values():
                clock["paired"]=0
        result=c.comparisons(doc)
        self.assertFalse(result["exercised"])
        self.assertFalse(result["qualifies"])

    def test_unused_score_rows(self):
        for k in ("check","avx2"):
            doc=deepcopy(self.docs[k])
            gold=c.independent(doc)
            lines=doc["launches"][2]["trace"]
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
        for key in ("ttft_ns","decode_ns","wall_ns","continuations","views","accepted","paired"):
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
        pairs=[{"a":200,"b":100} if i%2 else {"b":400,"a":200} for i in range(6)]
        p=c.paired(pairs,"a","b")
        self.assertEqual([p[k] for k in ("wins","paired","left_first","right_first","overall")],
                         [3,Fraction(5,4),2,Fraction(1,2),Fraction(4,5)])
        with self.assertRaises(ValueError):
            c.paired([pairs[0]]*6,"a","b")
        with self.assertRaises(ValueError):
            c.paired(pairs[:-1],"a","b")
        ties=c.paired([dict.fromkeys(row,25) for row in pairs],"a","b")
        self.assertEqual(ties["wins"],0)

    def test_predeclared_rule(self):
        good=dict(wins=5,paired=Fraction(1031,1000),left_first=2,right_first=2,overall=2)
        whole=dict(paired=1)
        tasks=[Fraction(98,100),1,2]
        self.assertTrue(c.screen(good,whole,tasks)["passed"])
        for field,low in (("wins",4),("paired",Fraction(103,100)),("left_first",1),
                          ("right_first",1),("overall",1)):
            with self.subTest(field=field):
                self.assertFalse(c.screen(good|{field:low},whole,tasks)["passed"])
        self.assertFalse(c.screen(good,dict(paired=Fraction(999,1000)),tasks)["passed"])
        self.assertFalse(c.screen(good,whole,[1,2,Fraction(979,1000)])["passed"])

    def test_confirmed_cost(self):
        base=dict(outputs=48,continuations=47,offered=30,accepted=16,views=32,paired=15,
                  wall_ns=96_000_000,decode_ns=47_000_000)
        # The median of the combined timers differs from adding the
        # individual medians. The last unpaired token takes no window.
        runs=[base|dict(draft_us=x,verify_us=y) for x,y in ((100,800),(200,700),(300,8000),(4000,10))]
        p=c.progress(runs)
        self.assertEqual((p["confirmed"],p["singletons"],p["decode_ms_per_token"],p["wall_ms_per_token"]),
                         (46,1,1,2))
        self.assertAlmostEqual(p["window_ms_per_token"],2455/46000)
        self.assertEqual((p["paired"],p["fills"]),(15,1))
        with self.assertRaises(ValueError):
            c.progress([x|{"paired":17} for x in runs])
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
        self.assertEqual(len(records["time"]["timings"]["screen"]),3)
        self.assertTrue(records["time"]["timings"]["qualifies"])
        rounds=records["time"]["evidence"]["measured_pairs"]
        self.assertEqual(len(rounds),6)
        self.assertTrue(all(n>0 for n in rounds))
        for count in range(1,len(records)+1):
            md=c.report(dict(list(records.items())[:count])).decode()
            for paragraph in md.split("\n\n"):
                if paragraph.startswith("|"):
                    self.assertEqual(len({row.count("|") for row in paragraph.splitlines()}),1)
        # A valid timing result is retained even if C loses every pair.
        failed=deepcopy(self.docs["time"])
        for run in failed["summary"]["launches"]:
            if run["arm"]=="paired":
                for item in run["metrics"].values():
                    item["decode_ns"]*=10
                    item["wall_ns"]*=10
        result=c.comparisons(failed)
        self.assertFalse(result["qualifies"])
        self.assertFalse(result["screen"]["eager/paired"]["passed"])
        for name,data in self.raw.items():
            with self.subTest(missing=name),self.assertRaises(ValueError):
                c.replay({k:v for k,v in self.raw.items() if k!=name},self.pins)
            with self.subTest(changed=name),self.assertRaises(ValueError):
                c.replay(self.raw|{name:data+b" "},self.pins)
        for key in c.CASES[:2]:
            with self.subTest(missing=key),self.assertRaises(ValueError):
                c.replay({k:v for k,v in self.raw.items() if not k.startswith("pair242-"+key)},self.pins)

    def test_append_only(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root=Path(tmp)
            folder=root/"public"
            folder.mkdir()
            for name in c.archive.TOOLS:
                path=next(root/name for root in (c.HERE,Path(r.__file__).parent,
                                                  Path(c.native.__file__).parent,c.archive.HERE)
                          if (root/name).is_file())
                (folder/name).write_bytes(path.read_bytes())
            for name,data in self.raw.items():
                (root/name).write_bytes(data)
            options=[]
            for flag,name in c.archive.INPUTS.items():
                path=root/flag
                data=self.meta[name]
                path.write_bytes(gzip.decompress(data) if flag=="patch" else data)
                options+=["--"+flag,str(path)]
            a,b,t=[str(root/c.name(k,"json")) for k in c.CASES]
            c.main(options+["--add",a,"--require","check"],folder)
            saved=(folder/"raw/pair242-check.json.gz").read_bytes()
            self.assertEqual(gzip.decompress(saved),self.raw["pair242-check.json"])
            for flags in (["--complete"],["--add",t],["--require","avx2"]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,"--compare",str(root)],folder)
            c.main(["--add",t,"--complete","--compare",str(root)],folder)
            c.main(["--complete","--add",a,b,t],folder)
            self.assertEqual((folder/"raw/pair242-check.json.gz").read_bytes(),saved)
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
