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
        # Synthetic tokens and scores have no prior capture. The real
        # history comparison has separate tests against both CPU paths.
        cls.enterClassContext(patch.object(r.history,"compare",side_effect=lambda doc:
            dict(quality=r.history.quality.inspect(doc["launches"][0]["rows"]))))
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
        for key in (r.BINARY,r.DRIVER,r.TRACE_DRIVER,r.HISTORY_DRIVER,"scripts/local.py","src/desktop/dispatch.cpp"):
            pins = r.ledger(r.table(self.pins)|{key:"0"*64})
            with self.subTest(changed=key),self.assertRaises(ValueError):
                c.manifest(self.meta|{"launch.sha256":pins},None)
        read = Path.read_bytes
        for file in [*(c.PRIOR/k for k in ("SHA256SUMS","launch.sha256","build.json","native.log","four.py")),
                     c.CHATS/"SHA256SUMS",c.CHATS/"conversion.json"]:
            def modified(p):
                return read(p)+(b" " if p==file else b"")
            with patch.object(Path,"read_bytes",modified),self.subTest(file=file),self.assertRaises(ValueError):
                c.manifest(self.meta,None)

    def test_rotations_and_controls(self):
        for k in c.CASES:
            doc = self.docs[k]
            result = c.independent(doc)
            self.assertEqual(result["history"] is None,k=="time")
            self.assertEqual(result["scores"] is None,k=="time")
            for change in ("arm","order","rotation","switch","isa","marker","kernel"):
                changed = deepcopy(doc)
                run = next(x for x in changed["launches"] if x["arm"]=="quad")
                if change=="arm":
                    run["arm"]="direct"
                elif change=="order":
                    run["place"]+=1
                elif change=="rotation":
                    run["rows"][1:5]=run["rows"][4:5]+run["rows"][1:4]
                elif change=="switch":
                    del run["controls"]["LLMCPU_Q4_FOUR"]
                elif change=="isa":
                    run["controls"]["LLMCPU_VNNI"]="1"
                elif change=="marker":
                    run["kernels"].append("llmcpu Q4_K four split AVX-512 VNNI")
                else:
                    run["kernels"].append("llmcpu Q4_K two invalid")
                with self.subTest(phase=k,change=change),self.assertRaises(ValueError):
                    c.independent(changed)

    def test_trace_changes(self):
        for k in c.CASES:
            doc = self.docs[k]
            i = next(i for i,x in enumerate(doc["launches"]) if x["arm"]=="quad")
            run = doc["launches"][i]
            counts = doc["summary"]["launches"][i]["counts"]
            for field in ("views","accepted","offered","draft_us","verify_us","discarded",
                          "matched_eog","four","score_rows","bonuses"):
                bad = deepcopy(counts)
                bad[1][field] += 1
                with self.subTest(phase=k,count=field),self.assertRaises(ValueError):
                    c.decision_rows(run,bad,k=="time")
            for prefix in (c.BATCH,"llmcpu simple reused ","llmcpu window ","llmcpu delivered "):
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
            # The first arithmetic answer has just one delivery after
            # prefill. Only one of the four target rows can earn credit.
            start = logs.index("llmcpu verified batch 4")+1
            for j in range(start,start+4):
                self.assertTrue(logs[j].startswith("llmcpu slots scores "))
                original = logs[j]
                logs[j] = original[:-1]+("a" if original[-1]!="a" else "b")
                if j==start:
                    with self.assertRaises(ValueError):
                        c.independent(doc)
                else:
                    self.assertEqual(c.independent(doc),gold)
                logs[j] = original

    def test_old_one_token_ledger(self):
        # Replay unmodified records of genuine deliveries through the
        # new multi-width verifier without launching a model.
        for phase in ("check","avx2"):
            doc,_ = r.history.reference(phase)
            for i,arm in enumerate(("direct","one")):
                launch = doc["launches"][i]|{"arm":arm}
                counts = deepcopy(doc["summary"]["launches"][i]["counts"])
                for count in counts:
                    count.pop("paired")
                    count.update(matched_eog=0,four=0)
                    count["decisions"] = [[1,hit,1+hit,False] for hit in count["decisions"]]
                    if count["bonuses"]:
                        count["decisions"][-1][2] = 1
                choices,hashes = c.decision_rows(launch,counts,False)
                self.assertEqual(sum(map(len,hashes.values())),227)
                self.assertEqual(sum(map(len,choices.values())),130 if i else 0)
                if i:
                    self.assertEqual(hashes,direct)
                else:
                    direct = hashes

    def test_elapsed(self):
        for key in ("ttft_ns","decode_ns","wall_ns","outputs","continuations","views","accepted",
                    "bonuses","four","matched_eog","verify_us","draft_us"):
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
        pairs = [{"a":200,"b":100} if i%2 else {"b":400,"a":200} for i in range(8)]
        p = c.paired(pairs,"a","b")
        self.assertEqual([p[k] for k in ("wins","paired","left_first","right_first","overall")],
                         [4,Fraction(5,4),2,Fraction(1,2),Fraction(4,5)])
        for rows in ([pairs[0]]*8,pairs[:-1],[{"a":0,"b":1},*pairs[1:]]):
            with self.assertRaises(ValueError):
                c.paired(rows,"a","b")
        ties = c.paired([dict.fromkeys(row,25) for row in pairs],"a","b")
        self.assertEqual(ties["wins"],0)

    def test_all_thresholds(self):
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

    def test_delivered_progress(self):
        # Four windows offer 3+3+3+2 guesses. Seven matches include
        # an end token that leaves no room for the target's bonus.
        base = dict(outputs=11,continuations=10,offered=11,accepted=7,views=5,w1=0,w2=1,w3=3,four=3,
                    bonuses=1,matched_eog=0,wall_ns=22_000_000,decode_ns=10_000_000)
        runs = [base|dict(draft_us=x,verify_us=y) for x,y in ((100,800),(200,700),(300,8000),(4000,10))]
        p = c.progress(runs)
        self.assertEqual((p["confirmed"],p["singletons"],p["decode_ms_per_token"],p["wall_ms_per_token"]),
                         (10,0,1,2))
        self.assertAlmostEqual(p["window_ms_per_token"],2455/10000)
        self.assertAlmostEqual(p["tokens_per_window"],10/4)
        for change in (dict(views=7),dict(bonuses=0),dict(four=4),dict(offered=5),dict(w2=2),dict(matched_eog=1)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                c.progress([row|change for row in runs])

    def test_clipped_tail(self):
        # Rejection at every step forces a three to two to one proposal
        # transition and a final direct step in the 96-token chat.
        run = trace.launch(trace.TIMED,"quad",1,accept=False)
        events = iter(run["trace"])
        counts = [r.trace.replay(row,events,3,True)[1] for row in run["rows"]]
        self.assertIsNone(next(events,None))
        choices,_ = c.decision_rows(run,counts,True)
        self.assertEqual([x[0] for x in choices["python"]],[3]*92+[2,1])
        metrics = c.durations(run["rows"],counts)
        window = c.windows(dict(round=1,metrics=metrics,counts=counts))
        p = c.progress([window["python"]]*8)
        self.assertEqual((p["w1"],p["w2"],p["w3"],p["singletons"]),(1,1,92,1))
        self.assertEqual((p["checks"],p["confirmed"],p["offered"]),(94,94,279))
        self.assertEqual(p["tokens_per_window"],1)

    def test_replay(self):
        records = c.replay(self.raw,self.pins)
        self.assertEqual(tuple(records),c.CASES)
        stats = records["time"]["timings"]
        self.assertTrue(stats["qualifies"])
        self.assertTrue(all(stats["screen"][k+"/quad"]["passed"] for k in c.ARMS[:-1]))
        self.assertEqual(records["time"]["evidence"]["answers"],records["check"]["evidence"]["answers"])
        self.assertEqual(records["time"]["evidence"]["decisions"],records["check"]["evidence"]["decisions"])
        expected = stats["tasks"]["total"]["progress"]["quad"]
        self.assertEqual((expected["outputs"],expected["bonuses"],expected["matched_eog"]),(130,1,1))
        self.assertEqual((expected["accepted"],expected["offered"],expected["checks"]),(76,150,50))
        bins = stats["deliveries"]["total"]
        self.assertEqual(sum(bins),expected["w3"])
        self.assertEqual(sum(i*v for i,v in enumerate(bins,1)),expected["confirmed"])
        for count in range(1,4):
            md = c.report(dict(list(records.items())[:count])).decode()
            self.assertIn("Responses and format checks",md)
            for paragraph in md.split("\n\n"):
                if paragraph.startswith("|"):
                    self.assertEqual(len({row.count("|") for row in paragraph.splitlines()}),1)
        for key in ("check","avx2"):
            missing = {k:v for k,v in self.raw.items() if not k.startswith("width271-"+key)}
            with self.assertRaises(ValueError):
                c.replay(missing,self.pins)
        for key in c.CASES:
            log = c.name(key,"log")
            with self.assertRaises(ValueError):
                c.replay(self.raw|{log:b"invalid"},self.pins)

    def test_delivery_counts(self):
        doc = deepcopy(self.docs["time"])
        launches = doc["summary"]["launches"]
        run = next(x for x in launches if x["arm"]=="quad")
        run["counts"][1]["decisions"][0][2] = 0
        with self.assertRaises(ValueError):
            c.yield_counts(launches)

    def test_report_losses(self):
        doc = deepcopy(self.docs["time"])
        for run in doc["summary"]["launches"]:
            if run["arm"]=="quad":
                for values in run["metrics"].values():
                    values["decode_ns"]*=10
                    values["wall_ns"]*=10
        stats = c.comparisons(doc)
        self.assertFalse(stats["qualifies"])
        self.assertEqual(stats["tasks"]["total"]["metrics"]["decode_ns"]["comparisons"]["one/quad"]["wins"],0)
        self.assertTrue(any("| Miss |" in line for line in c.timing_lines(stats)))

    def test_each_control_matters(self):
        for arm in c.ARMS[:-1]:
            doc = deepcopy(self.docs["time"])
            for run in doc["summary"]["launches"]:
                if run["arm"]==arm:
                    for values in run["metrics"].values():
                        values["decode_ns"]//=2
            stats = c.comparisons(doc)
            self.assertFalse(stats["qualifies"])
            self.assertEqual([k for k in c.ARMS[:-1] if not stats["screen"][k+"/quad"]["passed"]],[arm])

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
            saved = (folder/"raw/width271-check.json.gz").read_bytes()
            self.assertEqual(gzip.decompress(saved),self.raw["width271-check.json"])
            for flags in (["--complete"],["--add",t],["--require","avx2"]):
                with self.assertRaises(ValueError):
                    c.main(flags,folder)
            c.main(["--add",b,"--compare",str(root)],folder)
            c.main(["--add",t,"--complete","--compare",str(root)],folder)
            c.main(["--complete","--add",a,b,t],folder)
            self.assertEqual((folder/"raw/width271-check.json.gz").read_bytes(),saved)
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
