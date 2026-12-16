"""Check the dense prefix verifier offline using archived scores and synthetic timing."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import partial as t


def fixture_rows(model,avx2,arm,scores):
    rows = t.reference(model,avx2)
    previous = []
    for row in rows:
        ids = row["ids"]
        if arm=="partial" and previous:
            # Enumerate possible final cut positions independently of the
            # arithmetic in the controller. These documents have two hits.
            count = max(end for end in range(512,min(len(ids),len(previous))-63,32)
                        if ids[:end]==previous[:end])
            row.update(cache_n=count,prompt_n=len(ids)-count)
        if not scores:
            del row["scores"]
            row.update(ttft_s=0.12,wall_s=0.20,prompt_ms=110.0,predicted_ms=60.0)
        previous = ids
    return rows


def report(model,phase,pins,proof=None,fallback=None):
    meta = t.experiment(phase,model,pins,proof,fallback)
    cfg = meta["config"]
    scores = phase!="time"
    avx2 = cfg["avx2"]
    events = ["llmcpu Q4_K raw GEMV "+("AVX2" if avx2 else "AVX-512 VNNI"),"llmcpu greedy AVX2"]
    templates = {}
    for arm in t.ARMS:
        rows = fixture_rows(model,avx2,arm,scores)
        templates[arm] = dict(rows=rows,events=events,exit_status=0,status=[],
                              launch=t.contract(cfg,arm,scores),trace=t.trace(rows,cfg,arm,scores))
    rounds = []
    for i,order in enumerate(t.schedule(phase)):
        group = dict(order=order.copy(),runs={})
        for arm in order:
            run = deepcopy(templates[arm])
            if not scores:
                run.update(setup_s=0.02,queue_s=3.0 if not i else 1.0 if arm=="blocks" else 0.75)
            group["runs"][arm] = run
        rounds.append(group)
    return meta|dict(rounds=rounds,summary=t.analyze(meta,rounds))


class Partial(unittest.TestCase):
    def test_credit_boundaries(self):
        for common,before,after,count in (
            (0,0,742,0), (560,741,742,544), (575,741,742,544), (576,741,742,576),
            (738,741,742,672), (767,768,768,704), (768,770,769,768), (741,741,769,512),
            (767,768,769,512), (600,606,741,512), (608,608,741,544), (580,580,608,512),
            (2048,2048,2048,1984), (2047,2049,2048,1792),
        ):
            with self.subTest(common=common,before=before,after=after):
                self.assertEqual(t.aligned(common,before,after),count)
                self.assertEqual(t.aligned(common,after,before),count)

    def test_archived_reference(self):
        for model in t.MODELS.values():
            for phase in ("check","avx2"):
                with self.subTest(model=model,phase=phase):
                    data = report(model,phase,PINS)
                    doc = t.validate(t.encode(data),PINS)
                    self.assertIn(b"PASS ",t.console(doc))
                    totals = doc["summary"]
                    self.assertEqual(totals["inputs"],2225)
                    self.assertEqual(totals["cached"]["blocks"],1024)
                    self.assertEqual(totals["evaluated"]["blocks"],1201)
                    self.assertLess(totals["evaluated"]["partial"],1201)
                    self.assertEqual(totals["fp32_per_arm"],151936*12)
                    self.assertEqual(totals["output_ids"],12)
                    self.assertEqual(len(totals["trajectory"]),64)

    def test_scores_and_ids(self):
        for phase in ("check","avx2"):
            for key in ("scores","tokens"):
                doc = report(t.MODELS["q3"],phase,PINS)
                for arm in t.ARMS:
                    run = doc["rounds"][0]["runs"][arm]
                    row = run["rows"][1]
                    row[key][-1] = "0"*64 if key=="scores" else row[key][-1]^1
                    run["trace"] = t.trace(run["rows"],doc["config"],arm,True)
                with self.subTest(phase=phase,key=key), self.assertRaisesRegex(ValueError,key+" differ"):
                    t.validate(t.encode(doc),PINS)

    def test_reject_dispatch_and_slot_changes(self):
        original = report(t.MODELS["q2"],"avx2",PINS)
        for key in ("tile","model","control","flags","isa","trace","status","affinity","exit"):
            data = deepcopy(original)
            run = data["rounds"][0]["runs"]["partial"]
            launch = run["launch"]
            if key=="tile":
                launch["slot"]["llmcpu_prefix_partial"] = 16
            elif key=="model":
                launch["slot"]["llmcpu_prefix_dense"] = t.MODELS["q3"]
            elif key=="control":
                del launch["controls"]["LLMCPU_PREFIX_PARTIAL"]
            elif key=="isa":
                run["events"][0] = "llmcpu Q4_K raw GEMV AVX-512 VNNI"
            elif key=="status":
                run["status"].append("ignored")
            elif key=="trace":
                run["trace"].pop()
            elif key=="exit":
                run["exit_status"] = 4
            else:
                launch[key] = launch[key][1:]
            with self.subTest(key=key),self.assertRaises(ValueError):
                t.validate(t.encode(data),PINS)

    def test_altered_credit(self):
        for arm in t.ARMS:
            doc = report(t.MODELS["q2"],"check",PINS)
            run = doc["rounds"][0]["runs"][arm]
            row = run["rows"][1]
            row["cache_n"] -= 32
            row["prompt_n"] += 32
            with self.assertRaises(ValueError):
                t.validate(t.encode(doc),PINS)

    def test_prerequisites_and_clocks(self):
        model = t.MODELS["q3"]
        proof,fallback = [t.encode(report(model,phase,PINS)) for phase in ("check","avx2")]
        doc = report(model,"time",PINS,proof,fallback)
        raw = t.encode(doc)
        metrics = t.validate(raw,PINS,proof,fallback)["summary"]["queue_s"]
        self.assertEqual(metrics["wins"],4)
        for k in ("blocks_first","partial_first","combined","paired"):
            self.assertAlmostEqual(metrics[k],4/3)
        other = t.encode(report(t.MODELS["q2"],"avx2",PINS))
        for a,b in ((None,None),(proof,None),(fallback,proof),(proof,proof),(proof,other)):
            with self.assertRaises(ValueError):
                t.validate(raw,PINS,a,b)
        for key in ("order","clock","summary","duplicate"):
            data = deepcopy(doc)
            if key=="order":
                data["rounds"][1]["order"].reverse()
            elif key=="clock":
                data["rounds"][-1]["runs"]["blocks"]["queue_s"] = 1.7
            elif key=="summary":
                data["summary"]["queue_s"]["wins"] = 2
            altered = t.encode(data)
            if key=="duplicate":
                altered = b'{"phase":"check",'+altered[1:]
            with self.subTest(key=key),self.assertRaises(ValueError):
                t.validate(altered,PINS,proof,fallback)

    def test_launch_manifest(self):
        entries = t.identity(PINS)
        for name in ("driver/partial.py","scripts/fetch_desktop.py","scripts/local.py"):
            changed = entries.copy()
            changed[name] = t.baseline()[name] if name=="scripts/local.py" else "0"*64
            with self.subTest(name=name),self.assertRaises(ValueError):
                t.identity(t.ledger(changed))
        doc = report(t.MODELS["q3"],"check",PINS)
        entries[t.BINARY] = "0"*64
        with self.assertRaises(ValueError):
            t.validate(t.encode(doc),t.ledger(entries))


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
