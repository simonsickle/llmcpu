"""Exercise the independent natural-stop ledger and all timing decision boundaries offline."""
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
from unittest.mock import patch

import collect as c
import test_draft as examples
import test_trace as trace

r = c.r
PINS = c.HERE/"launch.sha256"


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pins = PINS.read_bytes()
        cls.meta = {}
        for key,name in c.archive.INPUTS.items():
            path = PINS.parent/name
            if key=="link" and not path.is_file():
                path = PINS.parent/"base"
            cls.meta[name] = path.read_bytes()
        cls.docs,cls.raw = {},{}
        for k in c.CASES:
            refs = [cls.raw[c.name(t,"json")] for t in c.CASES[:2]] if k=="time" else []
            doc = examples.fixture(cls.pins,k,*refs)
            cls.docs[k] = doc
            cls.raw[c.name(k,"json")] = r.encode(doc)
            cls.raw[c.name(k,"log")] = r.console(doc)

    def test_pinned_release(self):
        info = c.manifest(self.meta,None)
        self.assertEqual((info["server"],info["source"]),(r.SERVER,r.SOURCE))
        for name,body in self.meta.items():
            with self.subTest(file=name),self.assertRaises(ValueError):
                c.manifest(self.meta|{name:body+b" "},None)
        for key in (r.BINARY,r.DRIVER,r.TRACE_DRIVER,"scripts/local.py","src/desktop/simple_pair.cmake"):
            pins = r.ledger(r.table(self.pins)|{key:"0"*64})
            with self.subTest(changed=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":pins},None)
        read = Path.read_bytes
        for name in ("SHA256SUMS","launch.sha256","build.json","native.log","draft.py","trace.py"):
            def modified(p):
                return read(p)+(b" " if p==c.PRIOR/name else b"")
            with patch.object(Path,"read_bytes",modified),self.subTest(file=name),self.assertRaises(ValueError):
                c.manifest(self.meta,None)

    def test_rotations_and_controls(self):
        for k in c.CASES:
            doc = self.docs[k]
            result = c.independent(doc)
            self.assertEqual(len(result["measured_pairs"]),12 if k=="time" else 1)
            self.assertTrue(all(x>0 for x in result["measured_pairs"]))
            for change in ("arm","order","rotation","switch","isa","marker","kernel"):
                changed = deepcopy(doc)
                run = next(x for x in changed["launches"] if x["arm"]=="paired")
                if change=="arm":
                    run["arm"]="x4"
                elif change=="order":
                    run["place"]=1
                elif change=="rotation":
                    run["rows"][1:5]=run["rows"][4:5]+run["rows"][1:4]
                elif change=="switch":
                    del run["controls"]["LLMCPU_SIMPLE_PAIR"]
                elif change=="isa":
                    run["controls"]["LLMCPU_VNNI"]="1"
                elif change=="marker":
                    run["kernels"].remove("llmcpu simple pair enabled")
                else:
                    run["kernels"].append("llmcpu Q4_K two split AVX-512 VNNI")
                with self.subTest(phase=k,change=change),self.assertRaises(ValueError):
                    c.independent(changed)

    def test_trace_changes(self):
        for k in c.CASES:
            doc = self.docs[k]
            i = next(i for i,x in enumerate(doc["launches"]) if x["arm"]=="paired")
            run = doc["launches"][i]
            counts = doc["summary"]["launches"][i]["counts"]
            for field in ("views","accepted","offered","draft_us","verify_us","discarded",
                          "paired","score_rows","bonuses"):
                bad = deepcopy(counts)
                bad[1][field] += 1
                with self.subTest(phase=k,count=field),self.assertRaises(ValueError):
                    c.decision_rows(run,bad,k=="time")
            for prefix in (c.PAIR,c.BATCH,"llmcpu simple reused ","llmcpu window ","llmcpu delivered "):
                lines = run["trace"].copy()
                j = next(j for j,x in enumerate(lines) if x.startswith(prefix))
                for changed in (lines[:j]+lines[j+1:],lines[:j]+[lines[j]]+lines[j:],
                                lines[:j]+[lines[j+1],lines[j]]+lines[j+2:]):
                    with self.subTest(phase=k,prefix=prefix),self.assertRaises(ValueError):
                        c.decision_rows(run|{"trace":changed},counts,k=="time")

    def test_unused_score_rows(self):
        for k in ("check","avx2"):
            doc = deepcopy(self.docs[k])
            gold = c.independent(doc)
            logs = doc["launches"][2]["trace"]
            # The first arithmetic answer matches its end token. A separate
            # rejected proposal has a second row on the wrong branch.
            hit = next(i for i,x in enumerate(logs) if x.startswith("llmcpu window 1 1 "))
            miss = next(i for i,x in enumerate(logs) if x.startswith("llmcpu window 1 0 "))
            self.assertEqual(logs[hit+1],"llmcpu delivered 151645")
            for i in (hit,miss):
                for j in (i-2,i-3):
                    self.assertTrue(logs[j].startswith("llmcpu slots scores "))
                    original = logs[j]
                    logs[j] = original[:-64]+"f"*64
                    if j==i-2:
                        self.assertEqual(c.independent(doc),gold)
                    else:
                        with self.assertRaises(ValueError):
                            c.independent(doc)
                    logs[j] = original

    def test_every_stop_length(self):
        # Exhaust every natural termination length as well as the budget
        # boundary. A rejected branch consumes two scores for one delivery.
        for length in range(2,97):
            for hit in (False,True):
                with patch.dict(trace.LENGTHS,dict.fromkeys(c.TASKS,length)):
                    run = trace.launch(trace.AUTO,"paired",accept=hit)
                counts = []
                for row in run["rows"]:
                    n = len(row["tokens"])
                    offers = (n-1)//2 if hit and n==96 else n//2 if hit else min(n-1,row["cap"]-2)
                    hits = offers if hit else 0
                    bonus = int(hit and n%2==0 and n<row["cap"])
                    views = n-hits+bonus
                    counts.append(dict(views=views,offered=offers,accepted=hits,
                         paired=max(0,hits-1),decisions=[int(hit)]*offers,bonuses=bonus,
                         draft_us=101*offers,verify_us=153*offers,score_rows=views+offers,
                         discarded=offers-hits+bonus))
                with self.subTest(length=length,hit=hit):
                    _,scores = c.decision_rows(run,counts,False)
                    self.assertEqual([len(scores[k]) for k in c.TASKS],[length]*4)

    def test_elapsed(self):
        for key in ("ttft_ns","decode_ns","wall_ns","outputs","continuations","views","accepted",
                    "bonuses","paired","verify_us","draft_us"):
            doc = deepcopy(self.docs["time"])
            doc["summary"]["launches"][1]["metrics"]["total"][key] += 1
            with self.subTest(changed=key),self.assertRaises(ValueError):
                c.independent(doc)
        for field in ("start_ns","arrivals_ns","end_ns"):
            doc = deepcopy(self.docs["time"])
            clock = doc["launches"][1]["rows"][1]["clock"]
            if field=="arrivals_ns":
                clock[field].reverse()
            else:
                clock[field] = 0
            with self.subTest(clock=field),self.assertRaises(ValueError):
                c.independent(doc)

    def test_exact_ratios(self):
        pairs = [{"a":200,"b":100} if i%2 else {"b":400,"a":200} for i in range(12)]
        p = c.paired(pairs,"a","b")
        self.assertEqual([p[k] for k in ("wins","paired","left_first","right_first","overall")],
                         [6,Fraction(5,4),2,Fraction(1,2),Fraction(4,5)])
        for rows in ([pairs[0]]*12,pairs[:-1],[{"a":0,"b":1},*pairs[1:]]):
            with self.assertRaises(ValueError):
                c.paired(rows,"a","b")
        ties = c.paired([dict.fromkeys(row,25) for row in pairs],"a","b")
        self.assertEqual(ties["wins"],0)

    def test_all_thresholds(self):
        good = dict(wins=9,paired=Fraction(1030001,1000000),left_first=2,right_first=2,overall=Fraction(10101,10000))
        whole,direct = dict(paired=1),dict(paired=Fraction(98,100))
        tasks,counts = [Fraction(97,100),1,1,2],[1]*12
        self.assertTrue(all(c.screen(good,whole,direct,tasks,counts).values()))
        for field,low in (("paired",Fraction(103,100)),("wins",8),("left_first",1),("right_first",1),
                          ("overall",Fraction(101,100))):
            with self.subTest(field=field):
                self.assertFalse(all(c.screen(good|{field:low},whole,direct,tasks,counts).values()))
        bad = (dict(paired=Fraction(999,1000)),dict(paired=Fraction(979,1000)),
               [1,1,1,Fraction(969,1000)],[1]*11+[0])
        for i,item in enumerate(bad):
            values = [whole,direct,tasks,counts]
            values[i] = item
            with self.subTest(value=i):
                self.assertFalse(all(c.screen(good,*values).values()))

    def test_delivered_progress(self):
        base = dict(outputs=11,continuations=10,offered=7,accepted=4,views=8,paired=3,
                    bonuses=1,wall_ns=22_000_000,decode_ns=10_000_000)
        runs = [base|dict(draft_us=x,verify_us=y) for x,y in ((100,800),(200,700),(300,8000),(4000,10))]
        p = c.progress(runs)
        self.assertEqual((p["confirmed"],p["singletons"],p["decode_ms_per_token"],p["wall_ms_per_token"]),
                         (10,0,1,2))
        self.assertAlmostEqual(p["window_ms_per_token"],2455/10000)
        self.assertAlmostEqual(p["tokens_per_window"],10/7)
        for change in (dict(views=7),dict(bonuses=0),dict(paired=4),dict(offered=5)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                c.progress([row|change for row in runs])

    def test_replay(self):
        records = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(records),c.CASES)
        stats = records["time"]["timings"]
        self.assertTrue(all(stats["checks"].values()))
        self.assertTrue(stats["qualifies"])
        self.assertEqual(records["time"]["evidence"]["answers"],records["check"]["evidence"]["answers"])
        self.assertEqual(records["time"]["evidence"]["decisions"],records["check"]["evidence"]["decisions"])
        self.assertEqual(records["check"]["evidence"]["quality"],records["avx2"]["evidence"]["quality"])
        expected = stats["tasks"]["total"]["progress"]["paired"]
        self.assertEqual((expected["outputs"],expected["bonuses"],expected["paired"]),(130,2,40))
        for count in range(1,4):
            md = c.report(dict(list(records.items())[:count])).decode()
            self.assertIn("Responses and format checks",md)
            for paragraph in md.split("\n\n"):
                if paragraph.startswith("|"):
                    self.assertEqual(len({row.count("|") for row in paragraph.splitlines()}),1)
        for key in ("check","avx2"):
            missing = {k:v for k,v in self.raw.items() if not k.startswith("follow260-"+key)}
            with self.assertRaises(ValueError):
                c.replay(missing,self.pins)
        for key in c.CASES:
            log = c.name(key,"log")
            with self.assertRaises(ValueError):
                c.replay(self.raw|{log:b"invalid"},self.pins)

    def test_report_losses(self):
        doc = deepcopy(self.docs["time"])
        for run in doc["summary"]["launches"]:
            if run["arm"]=="paired":
                for values in run["metrics"].values():
                    values["decode_ns"]*=10
                    values["wall_ns"]*=10
        stats = c.comparisons(doc)
        self.assertFalse(stats["qualifies"])
        self.assertEqual(stats["tasks"]["total"]["metrics"]["decode_ns"]["comparisons"]["eager/paired"]["wins"],0)
        self.assertTrue(any("| Miss |" in line for line in c.timing_lines(stats)))

    def test_append_only(self):
        with TemporaryDirectory() as tmp,redirect_stdout(StringIO()):
            root = Path(tmp)
            folder = root/"public"
            folder.mkdir()
            for name in c.archive.TOOLS:
                path = next(p/name for p in (c.HERE,Path(r.__file__).parent) if (p/name).is_file())
                (folder/name).write_bytes(path.read_bytes())
            for name,data in self.raw.items():
                (root/name).write_bytes(data)
            options = []
            for flag,name in c.archive.INPUTS.items():
                path = root/flag
                path.write_bytes(self.meta[name])
                options += ["--"+flag,str(path)]
            a,b,t = [str(root/c.name(k,"json")) for k in c.CASES]
            c.main(options+["--add",a,"--require","check"],folder)
            saved = (folder/"raw/follow260-check.json.gz").read_bytes()
            self.assertEqual(gzip.decompress(saved),self.raw["follow260-check.json"])
            for flags in (["--complete"],["--add",t],["--require","avx2"]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,"--compare",str(root)],folder)
            c.main(["--add",t,"--complete","--compare",str(root)],folder)
            c.main(["--complete","--add",a,b,t],folder)
            self.assertEqual((folder/"raw/follow260-check.json.gz").read_bytes(),saved)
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
