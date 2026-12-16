"""Use the earlier real responses and synthetic CPU settings to exercise offline checks."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import unittest

import tuned as t


def report(ctx,phase,pins,proof=None,fallback=None):
    meta = t.experiment(phase,ctx,pins,proof,fallback)
    cfg = meta["config"]
    p,_ = t.protocol(ctx)
    rows = t.reference(ctx,cfg["avx2"])
    scores = phase!="time"
    if not scores:
        for row in rows:
            row.pop("scores")
            row.update(ttft_s=0.12,wall_s=0.20,prompt_ms=110.0,predicted_ms=60.0)
    base = ["llmcpu greedy AVX2"]
    if ctx==2048:
        base.append("llmcpu Q4_K raw GEMV "+("AVX2" if cfg["avx2"] else "AVX-512 VNNI"))
    else:
        isa = "AVX2-FMA" if cfg["avx2"] else "AVX-512 VNNI"
        for task in ("prompt" if cfg["avx2"] else "16-token prompt","GEMV"):
            base.append("llmcpu Q8_0 "+task+" "+isa)
    rounds = []
    for i,order in enumerate(t.schedule(phase)):
        group = dict(order=order,runs={})
        for arm in order:
            events = sorted(base+[t.FEATURES[k] for k in t.features(cfg,arm)])
            run = dict(rows=deepcopy(rows),events=events,exit_status=0,status=t.status(cfg,arm),
                       launch=t.contract(cfg,arm,scores),trace=p.trace(rows,cfg,"reuse",scores))
            if not scores:
                run.update(setup_s=0.02,queue_s=3.0 if not i else 1.0 if arm=="plain" else 0.75)
            group["runs"][arm] = run
        rounds.append(group)
    return meta|dict(rounds=rounds,summary=t.analyze(meta,rounds))


class Tuned(unittest.TestCase):
    def test_directories(self):
        for ctx,credit in ((2048,1024),(4096,5632),(8192,9728)):
            for phase in ("avx2","check"):
                with self.subTest(ctx=ctx,phase=phase):
                    data = report(ctx,phase,PINS)
                    doc = t.validate(t.encode(data),PINS)
                    self.assertEqual(doc["summary"]["cached"],credit)
                    self.assertEqual(doc["summary"]["fp32_per_arm"],151936*(12 if ctx==2048 else 24))
                    self.assertIn(b"PASS ",t.console(doc))
                    self.assertEqual(len(doc["summary"]["markers"]),
                                     0 if phase=="avx2" else {2048:3,4096:5,8192:6}[ctx])

    def test_changed_score(self):
        for phase in ("check","avx2"):
            data = report(4096,phase,PINS)
            arm = data["rounds"][0]["runs"]["tuned"]
            arm["rows"][2]["scores"][-1] = "0"*64
            p,_ = t.protocol(4096)
            arm["trace"] = p.trace(arm["rows"],data["config"],"reuse",True)
            with self.assertRaisesRegex(ValueError,"scores differ"):
                t.validate(t.encode(data),PINS)

    def test_dispatch_and_placement(self):
        original = report(8192,"check",PINS)
        for field in ("marker","status","affinity","flags","controls","exit_status"):
            data = deepcopy(original)
            arm = data["rounds"][0]["runs"]["tuned"]
            if field=="marker":
                arm["events"].remove(t.FEATURES["long"])
            elif field=="status":
                arm["status"].pop()
            elif field=="exit_status":
                arm[field] = 4
            elif field=="controls":
                arm["launch"][field]["LLMCPU_FA512_MAX"] = "1"
            else:
                arm["launch"][field] = arm["launch"][field][1:]
            with self.subTest(field=field), self.assertRaises(ValueError):
                t.validate(t.encode(data),PINS)

    def test_cache_charged_twice(self):
        doc = report(2048,"check",PINS)
        for arm in t.ARMS:
            row = doc["rounds"][0]["runs"][arm]["rows"][1]
            row["cache_n"] -= 256
            row["prompt_n"] += 256
        with self.assertRaisesRegex(ValueError,"Cache credit"):
            t.validate(t.encode(doc),PINS)

    def test_timing(self):
        proof,fallback = [t.encode(report(2048,k,PINS)) for k in ("check","avx2")]
        data = report(2048,"time",PINS,proof,fallback)
        raw = t.encode(data)
        doc = t.validate(raw,PINS,proof,fallback)
        m = doc["summary"]["queue_s"]
        self.assertEqual(m["wins"],4)
        for k in ("plain_first","tuned_first","combined","paired"):
            self.assertAlmostEqual(m[k],4/3)
        with self.assertRaises(ValueError):
            t.validate(raw,PINS,proof,proof)
        data["rounds"][-1]["runs"]["plain"]["queue_s"] = 1.7
        with self.assertRaises(ValueError):
            t.validate(t.encode(data),PINS,proof,fallback)

    def test_manifest(self):
        pins = t.identity(PINS)
        pins[t.BINARY] = "0"*64
        with self.assertRaises(ValueError):
            t.identity(t.ledger(pins))


if __name__=="__main__":
    cli = ArgumentParser(add_help=False)
    cli.add_argument("--pins",type=Path,required=True)
    args,rest = cli.parse_known_args()
    PINS = args.pins.read_bytes()
    unittest.main(argv=[__file__,*rest])
