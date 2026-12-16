"""Offline checks of the adaptive decision ledger, timing rule and archive."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
from fractions import Fraction
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import collect as c
import test_draft as samples
import test_trace as trace

r = c.r
PINS = c.HERE/"launch.sha256"


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.meta = {}
        for flag,name in c.archive.INPUTS.items():
            path = PINS.parent/name
            if not path.is_file() and flag=="link":
                path = PINS.parent/"base"
            if not path.is_file() and flag=="patch":
                cls.meta[name] = gzip.compress((PINS.parent/"release.patch").read_bytes(),mtime=0)
            else:
                cls.meta[name] = path.read_bytes()
        cls.docs,cls.raw = {},{}
        for phase in c.CASES:
            refs = [cls.raw[c.name(t,"json")] for t in c.CASES[:2]] if phase=="time" else []
            doc = samples.fixture(cls.pins,phase,*refs)
            cls.docs[phase] = doc
            cls.raw[c.name(phase,"json")] = r.encode(doc)
            cls.raw[c.name(phase,"log")] = r.console(doc)

    def test_release(self):
        info = c.manifest(self.meta,None)
        self.assertEqual(info["server"],r.identity(self.pins)["server_sha256"])
        self.assertEqual(info["source"],r.SOURCE)
        for name,body in self.meta.items():
            bad = gzip.compress(gzip.decompress(body)+b" ") if name=="release.patch.gz" else body+b" "
            with self.subTest(file=name),self.assertRaises(ValueError):
                c.manifest(self.meta|{name:bad},None)
        for key in (r.BINARY,r.DRIVER,r.TRACE_DRIVER,*c.CHANGES,"scripts/local.py"):
            pins = r.ledger(r.table(self.pins)|{key:"0"*64})
            with self.subTest(file=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":pins},None)
        build = json.loads(self.meta["build.json"])
        for key in ("server","source","sampler","units","generated","options"):
            bad = {} if isinstance(build[key],dict) else "0"*64
            with self.subTest(field=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"build.json":c.build.encode(build|{key:bad})},None)

    def test_observed_prefix(self):
        miss,partial,hit = [3,0,1,False],[3,2,3,False],[1,1,2,False]
        self.assertEqual(c.adaptive_width([],3),(0,0,1))
        self.assertEqual(c.adaptive_width([hit]*2,3),(2,2,3))
        self.assertEqual(c.adaptive_width([partial],3),(2,3,1))
        self.assertEqual(c.adaptive_width([miss,hit],3),(1,2,1))
        self.assertEqual(c.adaptive_width([miss]*8+[hit]*14,2),(14,16,1))
        self.assertEqual(c.adaptive_width([hit]*20+[partial],3),(15,16,3))
        # In a full history, 11 and 12 hits give opposite choices.
        for h in range(17):
            history = [miss]*(16-h)+[hit]*h
            self.assertEqual(c.adaptive_width(history,3),(h,16,3 if h>=12 else 1))

    def test_cpu_and_order(self):
        for phase,doc in self.docs.items():
            for change in ("order","rotation","wrong flag","missing flag","kernel","fallback"):
                bad = deepcopy(doc)
                run = next(x for x in bad["launches"] if x["arm"]=="adaptive")
                if change=="order":
                    run["place"]+=1
                elif change=="rotation":
                    run["rows"][1:5]=run["rows"][4:5]+run["rows"][1:4]
                elif change=="wrong flag":
                    bad["launches"][0]["controls"]["LLMCPU_SIMPLE_ADAPT"]="1"
                elif change=="missing flag":
                    del run["controls"]["LLMCPU_SIMPLE_ADAPT"]
                elif change=="kernel":
                    run["kernels"].append("llmcpu Q4_K four split AVX-512 VNNI")
                else:
                    run["controls"]["LLMCPU_AVX512"]="1"
                with self.subTest(phase=phase,change=change),self.assertRaises(ValueError):
                    c.independent(bad)

    def test_decision_order_and_counts(self):
        for phase,doc in self.docs.items():
            i = next(i for i,e in enumerate(doc["launches"]) if e["arm"]=="adaptive")
            run = doc["launches"][i]
            counts = doc["summary"]["launches"][i]["counts"]
            for key in ("views","offered","accepted","bonuses","matched_eog","four","draft_us",
                        "verify_us","score_rows","discarded"):
                bad = deepcopy(counts)
                bad[1][key]+=1
                with self.subTest(phase=phase,key=key),self.assertRaises(ValueError):
                    c.decision_rows(run,bad,phase=="time")
            seq = run["trace"]
            for prefix in (c.ADAPT,c.BATCH,"llmcpu simple reused ","llmcpu window ","llmcpu delivered "):
                j = next(i for i,e in enumerate(seq) if e.startswith(prefix))
                for replacement in ([],[seq[j]]*2,[seq[j]+" "],[seq[j+1],seq[j]]):
                    with self.subTest(phase=phase,prefix=prefix),self.assertRaises(ValueError):
                        c.decision_rows(run|{"trace":seq[:j]+replacement+seq[j+1:]},counts,phase=="time")
            # Correct width with an invented history still fails.
            for j in (seq.index(c.ADAPT+"0 0 1"),next(i for i,e in enumerate(seq) if e.startswith(c.ADAPT) and e.endswith(" 3"))):
                bad = seq.copy()
                h,n,width = map(int,seq[j].removeprefix(c.ADAPT).split())
                bad[j]=f"{c.ADAPT}{h+1} {n} {width}"
                with self.assertRaises(ValueError):
                    c.decision_rows(run|{"trace":bad},counts,phase=="time")

    def test_score_credit(self):
        for phase in ("check","avx2"):
            doc = deepcopy(self.docs[phase])
            gold = c.independent(doc)
            for run in doc["launches"][1:]:
                # The first arithmetic response ends at the next token.
                # Only the first row after the prompt is committed.
                seq = run["trace"]
                j = next(i for i,line in enumerate(seq) if line.startswith(c.BATCH))
                for k in range(j+1,j+1+int(seq[j].split()[-1])):
                    old = seq[k]
                    self.assertTrue(old.startswith("llmcpu slots scores "))
                    seq[k] = old[:-1]+("a" if old[-1]!="a" else "b")
                    if k==j+1:
                        with self.assertRaises(ValueError):
                            c.independent(doc)
                    else:
                        self.assertEqual(c.independent(doc),gold)
                    seq[k] = old

    def test_fixed_and_adaptive_tails(self):
        # A miss at every position exhausts a 96-token budget without
        # widening D. C can still offer two guesses at the boundary.
        for arm,tail in (("quad",[3,2,1]),("adaptive",[1,1,1])):
            run = trace.launch(trace.TIMED,arm,1,accept=False)
            events = iter(run["trace"])
            counts = [r.trace.replay(row,events,3,True,arm=="adaptive")[1] for row in run["rows"]]
            self.assertIsNone(next(events,None))
            decisions,_ = c.decision_rows(run,counts,True)
            self.assertEqual([x[0] for x in decisions["python"][-3:]],tail)
            metric = c.durations(run["rows"],counts)
            row = c.windows(dict(round=1,metrics=metric,counts=counts))["python"]
            p = c.progress([row]*8)
            self.assertEqual((p["singletons"],p["confirmed"],p["checks"]),(1,94,94))

    def test_timed_controls(self):
        for key in ("ttft_ns","decode_ns","wall_ns","outputs","continuations","views","accepted",
                    "bonuses","four","matched_eog","verify_us","draft_us"):
            doc = deepcopy(self.docs["time"])
            doc["summary"]["launches"][2]["metrics"]["total"][key] += 1
            with self.subTest(field=key),self.assertRaises(ValueError):
                c.independent(doc)
        bad = deepcopy(self.docs["time"])
        bad["launches"][0]["rows"][1]["clock"]["arrivals_ns"].reverse()
        with self.assertRaises(ValueError):
            c.independent(bad)

    def test_thresholds(self):
        good = dict(wins=6,paired=Fraction(1030001,1000000),left_first=2,right_first=2,overall=Fraction(10101,10000))
        whole = dict(paired=1)
        tasks = [Fraction(95,100),1,1,2]
        self.assertTrue(c.screen(good,whole,tasks)["passed"])
        for field,low in (("paired",Fraction(103,100)),("wins",5),("left_first",1),("right_first",1),
                          ("overall",Fraction(101,100))):
            with self.subTest(field=field):
                self.assertFalse(c.screen(good|{field:low},whole,tasks)["passed"])
        self.assertFalse(c.screen(good,dict(paired=Fraction(999,1000)),tasks)["passed"])
        self.assertFalse(c.screen(good,whole,[1,1,1,Fraction(949,1000)])["passed"])

    def test_verdict(self):
        for arm in c.ARMS[:-1]:
            doc = deepcopy(self.docs["time"])
            for run in doc["summary"]["launches"]:
                if run["arm"]==arm:
                    for values in run["metrics"].values():
                        values["decode_ns"]//=2
            stats = c.comparisons(doc)
            self.assertFalse(stats["qualifies"])
            self.assertEqual([k for k in c.ARMS[:-1] if not stats["screen"][k+"/adaptive"]["passed"]],[arm])
            self.assertTrue(any("| Miss |" in line for line in c.timing_lines(stats)))

    def test_replay(self):
        records = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(records),c.CASES)
        stats = records["time"]["timings"]
        self.assertTrue(stats["qualifies"])
        for key in ("answers","decisions"):
            self.assertEqual(records["time"]["evidence"][key],records["check"]["evidence"][key])
        for arm,expected in (("quad",(0,0,50)),("adaptive",(58,0,14))):
            work = stats["tasks"]["total"]["progress"][arm]
            self.assertEqual((work["w1"],work["w2"],work["w3"]),expected)
            self.assertEqual(sum(stats["deliveries"][arm]["total"]),work["w3"])
            self.assertEqual(work["confirmed"]+work["singletons"],work["continuations"])
        for count in range(1,4):
            md = c.report(dict(list(records.items())[:count])).decode()
            self.assertIn("Responses and format checks",md)
            for paragraph in md.split("\n\n"):
                if paragraph.startswith("|"):
                    self.assertEqual(len({row.count("|") for row in paragraph.splitlines()}),1)
        for key in ("check","avx2"):
            missing = {k:v for k,v in self.raw.items() if not k.startswith("adapt281-"+key)}
            with self.assertRaises(ValueError):
                c.replay(missing,self.pins)
        for phase in c.CASES:
            with self.assertRaises(ValueError):
                c.replay(self.raw|{c.name(phase,"log"):b"other"},self.pins)

    def test_observations(self):
        self.assertEqual(c.structure("advice","a b. c? d!"),"4 words, 3 punctuation endings")
        code = "def clamp(value, low, high): return min(high, max(low, value))"
        self.assertIn("requested arguments",c.structure("python",code))
        self.assertIn("did not parse",c.structure("python","###\n~~~"+code))
        data = '{"WEST":71,"EAST":68,"NORTH":72,"SOUTH":70,"LOBBY":64,"ROOF":43,"TOWER":51,"BRIDGE":60}'
        self.assertEqual(c.structure("records",data),"Exact JSON readings")
        for bad in ('{"WEST":71,'+data[1:],data.replace("68","68.0000000000000001"),data[:-1]):
            self.assertNotEqual(c.structure("records",bad),"Exact JSON readings")
        self.assertIn("retained",c.structure("translation","08:45 6 08:30"))
        self.assertIn("extra",c.structure("translation","08:45 6 08:30 6"))
        lines = []
        c.replies(lines,{k:dict(text="<script/>",tokens=5,stop="eos") for k in c.TASKS})
        self.assertNotIn("<script/>","".join(lines))

    def test_append_only(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            folder = root/"public"
            folder.mkdir()
            for name in c.archive.TOOLS:
                path = next(p/name for p in (c.HERE,Path(r.__file__).parent,
                                                Path(c.native.__file__).parent,c.archive.HERE)
                            if (p/name).is_file())
                (folder/name).write_bytes(path.read_bytes())
            for name,data in self.raw.items():
                (root/name).write_bytes(data)
            options = []
            for flag,name in c.archive.INPUTS.items():
                path = root/flag
                data = self.meta[name]
                path.write_bytes(gzip.decompress(data) if flag=="patch" else data)
                options += ["--"+flag,str(path)]
            a,b,t = [str(root/c.name(k,"json")) for k in c.CASES]
            c.main(options+["--add",a,"--require","check"],folder)
            saved = (folder/"raw/adapt281-check.json.gz").read_bytes()
            self.assertEqual(gzip.decompress(saved),self.raw["adapt281-check.json"])
            for flags in (["--complete"],["--add",t],["--require","avx2"]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,"--compare",str(root)],folder)
            c.main(["--add",t,"--complete","--compare",str(root)],folder)
            c.main(["--complete","--add",a,b,t],folder)
            self.assertEqual((folder/"raw/adapt281-check.json.gz").read_bytes(),saved)
            self.assertTrue(json.loads((folder/"captures.json").read_bytes())["captures"]["time"]["timings"]["qualifies"])
            Path(b).with_suffix(".rejected.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                c.main(["--compare",str(root)],folder)
            (folder/"summary.md").write_text("changed\n")
            with self.assertRaises(ValueError):
                c.main([],folder)


if __name__=="__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pins",type=Path,default=PINS)
    args,rest = parser.parse_known_args()
    PINS = args.pins
    unittest.main(argv=[sys.argv[0],*rest])
